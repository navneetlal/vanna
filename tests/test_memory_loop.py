"""Trace logging, automatic past queries, and human-only saving of queries."""

import io
import json
import sqlite3
import uuid
from typing import Any, List

import pytest

from starquery import Agent, AgentConfig
from starquery.core import trace
from starquery.core.enhancer import (
    DefaultLlmContextEnhancer,
    LlmContextEnhancer,
    PastQueriesContextEnhancer,
)
from starquery.core.enhancer.past_queries import PAST_QUERIES_HEADING
from starquery.core.feedback import (
    ConversationNotFound,
    latest_answer_query,
    record_feedback,
)
from starquery.core.llm import LlmMessage, LlmRequest, LlmResponse, LlmService
from starquery.core.registry import ToolRegistry
from starquery.core.storage import Message
from starquery.core.tool import ToolCall, ToolContext
from starquery.core.user import RequestContext, User, UserResolver
from starquery.glossary import Glossary, GlossaryContextEnhancer
from starquery.integrations.local import LocalFileSystem
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.integrations.sqlite import SqliteRunner
from starquery.tools import RunSqlTool

USER = User(id="ana", group_memberships=["analyst"])


@pytest.fixture
def trace_lines():
    """Capture trace events as parsed JSON records."""
    stream = io.StringIO()
    handler = trace.enable_trace_logging(stream)
    records: List[dict] = []

    def read() -> List[dict]:
        records[:] = [json.loads(x) for x in stream.getvalue().splitlines() if x]
        return records

    yield read
    trace.trace_logger.removeHandler(handler)
    trace.trace_logger.setLevel("NOTSET")
    trace.trace_logger.propagate = True


async def _save(memory, question, sql, *, tool_name="run_sql"):
    await memory.save_tool_usage(
        question=question,
        tool_name=tool_name,
        args={"sql": sql},
        context=ToolContext(
            user=USER,
            conversation_id="c",
            request_id=str(uuid.uuid4()),
            agent_memory=memory,
        ),
    )


def _user(text: str) -> LlmMessage:
    return LlmMessage(role="user", content=text)


# --------------------------------------------------------------------- trace


class TestTrace:
    def test_silent_unless_enabled(self, capsys):
        trace.begin_question(
            conversation_id="c", request_id="r", user_id="u", question="q"
        )
        assert capsys.readouterr().err == ""

    def test_events_carry_ids_and_dedupe(self, trace_lines):
        trace.begin_question(
            conversation_id="c1", request_id="r1", user_id="u1", question="hi"
        )
        trace.emit("glossary", once_key="g", terms=["a"])
        trace.emit("glossary", once_key="g", terms=["b"])
        trace.emit("sql", conversation_id="c2", sql="SELECT 1")
        question, glossary, sql = trace_lines()
        assert question["event"] == "question" and question["question"] == "hi"
        assert (glossary["conversation_id"], glossary["request_id"]) == ("c1", "r1")
        assert glossary["terms"] == ["a"]
        assert sql["conversation_id"] == "c2" and sql["user_id"] == "u1"

    def test_enable_is_idempotent(self, trace_lines):
        assert trace.enable_trace_logging() is trace.enable_trace_logging()


# -------------------------------------------------------------- past queries


class TestPastQueries:
    async def test_similar_question_gets_approved_sql(self, trace_lines):
        memory = DemoAgentMemory()
        await _save(
            memory, "total revenue by region", "SELECT region, SUM(x) FROM t GROUP BY 1"
        )
        enhancer = PastQueriesContextEnhancer(memory, min_similarity=0.5)
        trace.begin_question(
            conversation_id="c", request_id="r", user_id="ana", question=""
        )

        out = await enhancer.enhance_user_messages(
            [_user("total revenue by region please")], USER
        )
        text = out[0].content
        assert text.startswith(
            "total revenue by region please\n\n" + PAST_QUERIES_HEADING
        )
        assert (
            "Q: total revenue by region\nSQL:\nSELECT region, SUM(x) FROM t GROUP BY 1"
            in text
        )
        event = [r for r in trace_lines() if r["event"] == "past_queries"][0]
        assert event["queries"][0]["question"] == "total revenue by region"

    async def test_unrelated_question_is_untouched(self):
        memory = DemoAgentMemory()
        await _save(memory, "total revenue by region", "SELECT 1")
        enhancer = PastQueriesContextEnhancer(memory, min_similarity=0.5)
        messages = [_user("how many warehouses are in germany")]
        assert await enhancer.enhance_user_messages(messages, USER) == messages

    async def test_context_is_stable_across_calls(self):
        """New approvals must not change a question already sent (prompt cache)."""
        memory = DemoAgentMemory()
        await _save(memory, "orders per day", "SELECT d, COUNT(*) FROM o GROUP BY d")
        enhancer = PastQueriesContextEnhancer(memory, min_similarity=0.5)
        first = await enhancer.enhance_user_messages([_user("orders per day")], USER)
        await _save(memory, "orders per day", "SELECT other FROM o")
        second = await enhancer.enhance_user_messages([_user("orders per day")], USER)
        assert first == second

    async def test_duplicates_and_other_tools_are_dropped(self):
        memory = DemoAgentMemory()
        await _save(memory, "orders per day", "SELECT  d FROM o")
        await _save(memory, "orders per day!", "select d from o")
        await _save(memory, "orders per day", "x", tool_name="other_tool")
        enhancer = PastQueriesContextEnhancer(memory, min_similarity=0.5)
        out = await enhancer.enhance_user_messages([_user("orders per day")], USER)
        assert out[0].content.count("Q: ") == 1

    async def test_memory_failure_leaves_question_alone(self):
        class Broken(DemoAgentMemory):
            async def search_similar_usage(self, *args: Any, **kwargs: Any):
                raise RuntimeError("down")

        enhancer = PastQueriesContextEnhancer(Broken())
        messages = [_user("orders per day")]
        assert await enhancer.enhance_user_messages(messages, USER) == messages

    async def test_glossary_matches_the_question_not_the_attached_sql(self):
        """'region' appears only in the attached SQL, so no glossary entry."""
        memory = DemoAgentMemory()
        await _save(memory, "sales per day", "SELECT region FROM t")
        glossary = Glossary.from_yaml(
            "terms:\n  - term: region\n    definition: Sales region.\n"
        )
        enhancer = GlossaryContextEnhancer(
            glossary,
            inner=PastQueriesContextEnhancer(memory, min_similarity=0.5),
            max_prompt_chars=1,  # force per-question matching
        )
        out = await enhancer.enhance_user_messages([_user("sales per day")], USER)
        assert PAST_QUERIES_HEADING in out[0].content
        assert "Glossary entries" not in out[0].content


# ------------------------------------------------------------------ feedback


def _tool_call(call_id: str, sql: str) -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id=call_id, name="run_sql", arguments={"sql": sql})],
    )


def _tool_result(call_id: str, success: bool) -> Message:
    return Message(
        role="tool", content="...", tool_call_id=call_id, metadata={"success": success}
    )


class TestLatestAnswerQuery:
    def test_last_successful_select_after_latest_question(self):
        messages = [
            Message(role="user", content="old question"),
            _tool_call("a", "SELECT old"),
            _tool_result("a", True),
            Message(role="user", content="revenue by day"),
            _tool_call("b", "DESCRIBE shop.orders"),
            _tool_result("b", True),
            _tool_call("c", "SELECT day, SUM(x) FROM t GROUP BY 1"),
            _tool_result("c", True),
            _tool_call("d", "SELECT broken"),
            _tool_result("d", False),
            Message(role="assistant", content="Revenue peaked on the 14th."),
        ]
        assert latest_answer_query(messages) == (
            "revenue by day",
            "SELECT day, SUM(x) FROM t GROUP BY 1",
        )

    def test_no_successful_query(self):
        messages = [
            Message(role="user", content="q"),
            _tool_call("a", "SELECT 1"),
            _tool_result("a", False),
        ]
        assert latest_answer_query(messages) == ("q", None)


class FakeAgent:
    """What record_feedback needs from an Agent."""

    def __init__(self, conversation_store, memory):
        self.conversation_store = conversation_store
        self.agent_memory = memory


async def _stored_conversation(sql: str = "SELECT 1"):
    from starquery.core.storage import Conversation
    from starquery.integrations.local import MemoryConversationStore

    store = MemoryConversationStore()
    conversation = Conversation(id="conv", user=USER, messages=[])
    conversation.add_message(Message(role="user", content="revenue by day"))
    conversation.add_message(_tool_call("a", sql))
    conversation.add_message(_tool_result("a", True))
    await store.update_conversation(conversation)
    return store


class TestRecordFeedback:
    async def test_up_saves_the_query(self, trace_lines):
        memory = DemoAgentMemory()
        agent = FakeAgent(await _stored_conversation("SELECT day FROM t"), memory)
        outcome = await record_feedback(agent, USER, "conv", "up", comment="right")
        assert outcome.saved and outcome.sql == "SELECT day FROM t"
        saved = (await memory.get_recent_memories(_ctx(memory)))[0]
        assert (saved.question, saved.args) == (
            "revenue by day",
            {"sql": "SELECT day FROM t"},
        )
        assert saved.metadata["approved_by"] == "ana"
        event = [r for r in trace_lines() if r["event"] == "feedback"][0]
        assert event["saved"] is True and event["comment"] == "right"

    async def test_down_saves_nothing(self):
        memory = DemoAgentMemory()
        agent = FakeAgent(await _stored_conversation(), memory)
        outcome = await record_feedback(agent, USER, "conv", "down")
        assert not outcome.saved
        assert await memory.get_recent_memories(_ctx(memory)) == []

    async def test_only_approvers_save(self):
        memory = DemoAgentMemory()
        agent = FakeAgent(await _stored_conversation(), memory)
        outcome = await record_feedback(
            agent, USER, "conv", "up", approver_groups=["data-team"]
        )
        assert not outcome.saved and "approvers" in outcome.reason
        lead = User(id="lead", group_memberships=["data-team"])
        store = agent.conversation_store
        conversation = await store.get_conversation("conv", USER)
        conversation.user = lead
        await store.update_conversation(conversation)
        assert (
            await record_feedback(
                agent, lead, "conv", "up", approver_groups=["data-team"]
            )
        ).saved

    async def test_unknown_conversation(self):
        agent = FakeAgent(await _stored_conversation(), DemoAgentMemory())
        with pytest.raises(ConversationNotFound):
            await record_feedback(agent, USER, "nope", "up")


def _ctx(memory) -> ToolContext:
    return ToolContext(
        user=USER, conversation_id="c", request_id="r", agent_memory=memory
    )


# ---------------------------------------------------------------- end to end


class ScriptedLlm(LlmService):
    """Runs ``sql`` with run_sql, then answers; records every request."""

    def __init__(self, sql: str):
        self.sql = sql
        self.requests: List[LlmRequest] = []

    async def send_request(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        if request.messages[-1].role == "tool":
            return LlmResponse(content="Here you go.", finish_reason="stop")
        return LlmResponse(
            tool_calls=[
                ToolCall(
                    id=f"call-{len(self.requests)}",
                    name="run_sql",
                    arguments={"sql": self.sql},
                )
            ],
            finish_reason="tool_use",
        )

    async def stream_request(self, request: LlmRequest):  # type: ignore[override]
        yield  # pragma: no cover

    async def validate_tools(self, tools: List[Any]) -> List[str]:
        return []


class Resolver(UserResolver):
    async def resolve_user(self, request_context: RequestContext) -> User:
        return USER


async def test_approved_answer_is_reused_and_traced(tmp_path, trace_lines):
    from fastapi.testclient import TestClient

    from starquery.servers.fastapi import StarQueryFastAPIServer

    db = tmp_path / "shop.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE orders (day TEXT, amount REAL);"
        "INSERT INTO orders VALUES ('2026-11-01', 10), ('2026-11-02', 5);"
    )
    conn.close()
    sql = "SELECT day, SUM(amount) AS revenue FROM orders GROUP BY day ORDER BY day"

    tools = ToolRegistry()
    tools.register_local_tool(
        RunSqlTool(
            sql_runner=SqliteRunner(database_path=str(db)),
            file_system=LocalFileSystem(working_directory=str(tmp_path / "files")),
        ),
        access_groups=["analyst"],
    )
    memory = DemoAgentMemory()
    llm = ScriptedLlm(sql)
    enhancer: LlmContextEnhancer = PastQueriesContextEnhancer(
        memory, inner=DefaultLlmContextEnhancer(memory), min_similarity=0.5
    )
    agent = Agent(
        llm_service=llm,
        tool_registry=tools,
        user_resolver=Resolver(),
        agent_memory=memory,
        llm_context_enhancer=enhancer,
        config=AgentConfig(stream_responses=False),
    )

    # 1. Answer a question; nothing is saved by the model.
    async for _ in agent.send_message(
        RequestContext(), "revenue by day", conversation_id="conv-1", request_id="req-1"
    ):
        pass
    assert await memory.get_recent_memories(_ctx(memory)) == []

    # 2. The user approves the answer through the API.
    client = TestClient(StarQueryFastAPIServer(agent).create_app())
    response = client.post(
        "/api/starquery/v2/feedback", json={"conversation_id": "conv-1", "rating": "up"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["saved"] is True and response.json()["sql"] == sql
    missing = client.post(
        "/api/starquery/v2/feedback", json={"conversation_id": "nope", "rating": "up"}
    )
    assert missing.status_code == 404

    # 3. A similar question gets the approved query without any tool call.
    async for _ in agent.send_message(
        RequestContext(), "revenue by day please", conversation_id="conv-2"
    ):
        pass
    first_request = llm.requests[-2]
    assert f"SQL:\n{sql}" in first_request.messages[-1].content

    events = trace_lines()
    by_kind = [(r["event"], r["conversation_id"]) for r in events]
    assert ("question", "conv-1") in by_kind and ("feedback", "conv-1") in by_kind
    sql_event = next(r for r in events if r["event"] == "sql")
    assert sql_event["request_id"] == "req-1"
    assert sql_event["success"] is True and sql_event["row_count"] == 2
    past = [r for r in events if r["event"] == "past_queries"]
    assert past[0]["queries"] == []  # first question: nothing approved yet
    assert past[-1]["queries"][0]["question"] == "revenue by day"
