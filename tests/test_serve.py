"""Shared-token auth, conversation ownership, and the starquery-serve entry point."""

import sqlite3
import uuid
from typing import Any, List

import pytest

from starquery import Agent, AgentConfig
from starquery.core.llm import LlmRequest, LlmResponse, LlmService
from starquery.core.registry import ToolRegistry
from starquery.core.storage import Conversation, Message
from starquery.core.tool import ToolCall
from starquery.core.user import (
    AuthenticationError,
    RequestContext,
    SharedTokenUserResolver,
    User,
)
from starquery.integrations.local import (
    FileSystemConversationStore,
    LocalFileSystem,
    MemoryConversationStore,
)
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.integrations.sqlite import SqliteRunner
from starquery.tools import RunSqlTool

TOKEN = "t" * 40


def _ctx(**headers: str) -> RequestContext:
    return RequestContext(headers=headers)


def _auth(user: str = "ana", token: str = TOKEN, **extra: str) -> dict:
    return {"authorization": f"Bearer {token}", "x-starquery-user": user, **extra}


# ------------------------------------------------------------------ resolver


class TestSharedTokenUserResolver:
    async def test_names_the_user_from_the_header(self):
        resolver = SharedTokenUserResolver(TOKEN)
        user = await resolver.resolve_user(_ctx(**_auth("ana@example.com")))
        assert user.id == "ana@example.com"
        assert user.group_memberships == ["user"]

    async def test_header_names_are_case_insensitive(self):
        resolver = SharedTokenUserResolver(TOKEN)
        user = await resolver.resolve_user(
            _ctx(Authorization=f"bearer {TOKEN}", **{"X-StarQuery-User": "bo"})
        )
        assert user.id == "bo"

    async def test_adds_requested_groups(self):
        resolver = SharedTokenUserResolver(TOKEN)
        user = await resolver.resolve_user(
            _ctx(**_auth(**{"x-starquery-groups": "analysts, user ,finance"}))
        )
        assert user.group_memberships == ["user", "analysts", "finance"]

    @pytest.mark.parametrize(
        "headers, message",
        [
            ({"x-starquery-user": "ana"}, "Bearer"),
            ({"authorization": TOKEN, "x-starquery-user": "ana"}, "Bearer"),
            ({"authorization": "Basic abc", "x-starquery-user": "ana"}, "Bearer"),
            (_auth(token="x" * 40), "invalid token"),
            (_auth(token=TOKEN + "x"), "invalid token"),
            ({"authorization": f"Bearer {TOKEN}"}, "missing"),
            (_auth(user="  "), "missing"),
            (_auth(user="../etc"), "must be"),
            (_auth(user="a b"), "must be"),
            (_auth(user="a" * 129), "must be"),
            (_auth(**{"x-starquery-groups": "ok,bad group"}), "invalid group"),
        ],
    )
    async def test_refuses(self, headers, message):
        resolver = SharedTokenUserResolver(TOKEN)
        with pytest.raises(AuthenticationError, match=message):
            await resolver.resolve_user(_ctx(**headers))

    async def test_allowed_groups_limits_what_a_caller_may_claim(self):
        resolver = SharedTokenUserResolver(TOKEN, allowed_groups=["analysts"])
        ok = await resolver.resolve_user(
            _ctx(**_auth(**{"x-starquery-groups": "analysts"}))
        )
        assert "analysts" in ok.group_memberships
        with pytest.raises(AuthenticationError, match="not allowed"):
            await resolver.resolve_user(
                _ctx(**_auth(**{"x-starquery-groups": "approvers"}))
            )

    def test_short_token_is_rejected(self):
        with pytest.raises(ValueError, match="32"):
            SharedTokenUserResolver("short")


# ----------------------------------------------------------- conversations


def _conversation(conversation_id: str, user_id: str, text: str) -> Conversation:
    return Conversation(
        id=conversation_id,
        user=User(id=user_id),
        messages=[Message(role="user", content=text)],
    )


@pytest.mark.parametrize(
    "make_store",
    [lambda tmp: MemoryConversationStore(), FileSystemConversationStore],
    ids=["memory", "file"],
)
async def test_store_refuses_another_users_conversation_id(tmp_path, make_store):
    store = make_store(tmp_path)
    await store.update_conversation(_conversation("c1", "ana", "ana's secret"))

    with pytest.raises(PermissionError):
        await store.update_conversation(_conversation("c1", "bo", "hello"))

    assert await store.get_conversation("c1", User(id="bo")) is None
    kept = await store.get_conversation("c1", User(id="ana"))
    assert [m.content for m in kept.messages] == ["ana's secret"]


@pytest.mark.parametrize("bad", ["../escape", "a/b", "", "x" * 129, "a.b"])
async def test_file_store_refuses_ids_that_are_not_plain_names(tmp_path, bad):
    store = FileSystemConversationStore(str(tmp_path / "conversations"))
    with pytest.raises(ValueError):
        await store.get_conversation(bad, User(id="ana"))
    assert not (tmp_path / "escape").exists()


# --------------------------------------------------------------------- HTTP


class AnswerWithSql(LlmService):
    def __init__(self, sql: str):
        self.sql = sql

    async def send_request(self, request: LlmRequest) -> LlmResponse:
        if request.messages[-1].role == "tool":
            return LlmResponse(content="Here you go.", finish_reason="stop")
        return LlmResponse(
            tool_calls=[
                ToolCall(id="call-1", name="run_sql", arguments={"sql": self.sql})
            ],
            finish_reason="tool_use",
        )

    async def stream_request(self, request: LlmRequest):  # type: ignore[override]
        yield  # pragma: no cover

    async def validate_tools(self, tools: List[Any]) -> List[str]:
        return []


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    from starquery.servers.fastapi import StarQueryFastAPIServer

    db = tmp_path / "shop.db"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE t (n INT); INSERT INTO t VALUES (1), (2);")
    conn.close()

    tools = ToolRegistry()
    tools.register_local_tool(
        RunSqlTool(
            sql_runner=SqliteRunner(database_path=str(db)),
            file_system=LocalFileSystem(working_directory=str(tmp_path / "files")),
        ),
        access_groups=["user"],
    )
    agent = Agent(
        llm_service=AnswerWithSql("SELECT SUM(n) AS total FROM t"),
        tool_registry=tools,
        user_resolver=SharedTokenUserResolver(TOKEN),
        conversation_store=FileSystemConversationStore(str(tmp_path / "conv")),
        agent_memory=DemoAgentMemory(),
        config=AgentConfig(stream_responses=False),
    )
    return TestClient(StarQueryFastAPIServer(agent).create_app())


def _texts(body: dict) -> str:
    return " ".join(str(c.get("simple") or c.get("rich")) for c in body["chunks"])


def test_every_endpoint_needs_the_token(client):
    chat = {"message": "total?"}
    for path, body in [
        ("/api/starquery/v2/chat_poll", chat),
        ("/api/starquery/v2/chat_sse", chat),
        ("/api/starquery/v2/feedback", {"conversation_id": "c1", "rating": "up"}),
    ]:
        response = client.post(path, json=body, headers={"x-starquery-user": "ana"})
        assert response.status_code == 401, path
        assert response.headers["www-authenticate"] == "Bearer"

    wrong = client.post(
        "/api/starquery/v2/chat_poll", json=chat, headers=_auth(token="w" * 40)
    )
    assert wrong.status_code == 401 and wrong.json()["detail"] == "invalid token"
    assert client.get("/health").status_code == 200


def test_websocket_needs_the_token(client):
    with client.websocket_connect(
        "/api/starquery/v2/chat_websocket", headers={"x-starquery-user": "ana"}
    ) as ws:
        ws.send_json({"message": "total?"})
        reply = ws.receive_json()
    assert reply["type"] == "error" and reply["data"]["status"] == 401


def test_users_keep_their_own_conversations(client):
    asked = client.post(
        "/api/starquery/v2/chat_poll",
        json={"message": "total?", "conversation_id": "c1"},
        headers=_auth("ana"),
    )
    assert asked.status_code == 200, asked.text
    assert "Here you go." in _texts(asked.json())

    streamed = client.post(
        "/api/starquery/v2/chat_sse",
        json={"message": "total?", "conversation_id": "c2"},
        headers=_auth("ana"),
    )
    assert streamed.status_code == 200 and "[DONE]" in streamed.text

    # bo cannot rate or continue ana's conversation.
    rated = client.post(
        "/api/starquery/v2/feedback",
        json={"conversation_id": "c1", "rating": "up"},
        headers=_auth("bo"),
    )
    assert rated.status_code == 404
    hijack = client.post(
        "/api/starquery/v2/chat_poll",
        json={"message": "and now?", "conversation_id": "c1"},
        headers=_auth("bo"),
    )
    assert "Here you go." not in _texts(hijack.json())

    # ana's conversation is untouched and still hers.
    mine = client.post(
        "/api/starquery/v2/feedback",
        json={"conversation_id": "c1", "rating": "up"},
        headers=_auth("ana"),
    )
    assert mine.status_code == 200, mine.text
    assert mine.json()["question"] == "total?"


def test_conversation_ids_must_be_plain_names(client):
    for path, body in [
        ("/api/starquery/v2/chat_poll", {"message": "x", "conversation_id": "../x"}),
        ("/api/starquery/v2/feedback", {"conversation_id": "a/b", "rating": "up"}),
    ]:
        assert client.post(path, json=body, headers=_auth()).status_code == 422


def test_new_conversation_gets_a_full_uuid_that_continues_it(client):
    first = client.post(
        "/api/starquery/v2/chat_poll", json={"message": "total?"}, headers=_auth()
    ).json()
    conversation_id = first["conversation_id"]
    assert str(uuid.UUID(conversation_id)) == conversation_id
    assert {c["conversation_id"] for c in first["chunks"]} == {conversation_id}

    again = client.post(
        "/api/starquery/v2/chat_poll",
        json={"message": "and again?", "conversation_id": conversation_id},
        headers=_auth(),
    ).json()
    assert again["conversation_id"] == conversation_id
    rated = client.post(
        "/api/starquery/v2/feedback",
        json={"conversation_id": conversation_id, "rating": "down"},
        headers=_auth(),
    )
    assert rated.json()["question"] == "and again?"


# -------------------------------------------------------------- entry point


def _starrocks_env(monkeypatch):
    pytest.importorskip("anthropic")
    pytest.importorskip("pymysql")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("STARROCKS_HOST", "starrocks.invalid")
    monkeypatch.setenv("STARROCKS_USER", "reader")
    monkeypatch.setenv("STARROCKS_DATABASES", "analytics")
    monkeypatch.delenv("STARROCKS_MEMORY_DATABASE", raising=False)
    for name in (
        "STARQUERY_CONVERSATIONS_DIR",
        "STARQUERY_APPROVER_GROUPS",
        "STARQUERY_ALLOWED_GROUPS",
        "STARQUERY_CORS_ORIGINS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_serve_requires_a_token(monkeypatch):
    _starrocks_env(monkeypatch)
    from starquery.serve import create_server

    monkeypatch.delenv("STARQUERY_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="STARQUERY_API_TOKEN"):
        create_server()


def test_serve_builds_from_env(monkeypatch, tmp_path):
    _starrocks_env(monkeypatch)
    from starquery.serve import create_server

    monkeypatch.setenv("STARQUERY_API_TOKEN", TOKEN)
    monkeypatch.setenv("STARQUERY_CONVERSATIONS_DIR", str(tmp_path / "conv"))
    monkeypatch.setenv("STARQUERY_APPROVER_GROUPS", "analysts")
    monkeypatch.setenv("STARQUERY_ALLOWED_GROUPS", "analysts,finance")
    monkeypatch.setenv("STARQUERY_CORS_ORIGINS", "https://ui.example")

    server = create_server({"feedback": {"comment": "kept"}})

    resolver = server.agent.user_resolver
    assert isinstance(resolver, SharedTokenUserResolver)
    assert resolver.allowed_groups == {"analysts", "finance"}
    assert isinstance(server.agent.conversation_store, FileSystemConversationStore)
    assert server.chat_handler.approver_groups == ["analysts"]
    assert server.config["feedback"] == {
        "comment": "kept",
        "approver_groups": ["analysts"],
    }
    assert server.config["cors"] == {
        "enabled": True,
        "allow_origins": ["https://ui.example"],
    }
    server.create_app()  # CORS settings are accepted
