"""Tests for the business glossary: loading, prompt text, matching, checks, CLI."""

from pathlib import Path
from typing import Any, List, Optional, Sequence

import pandas as pd
import pytest
from click.testing import CliRunner

from starquery.core.enhancer import DefaultLlmContextEnhancer, LlmContextEnhancer
from starquery.core.llm import LlmMessage, LlmRequest, LlmResponse
from starquery.core.llm.base import LlmService
from starquery.core.user import User
from starquery.glossary import (
    CONTEXT_HEADING,
    Glossary,
    GlossaryContextEnhancer,
    GlossaryMatcher,
    check_against_database,
    check_offline,
    glossary_prompt_section,
    render_glossary,
)
from starquery.glossary.__main__ import cli

EXAMPLE_FILE = Path(__file__).parent.parent / "docs" / "glossary.example.yaml"

GLOSSARY_YAML = """
instructions: Fiscal years start on April 1.
terms:
  - term: GMV
    synonyms: [gross sales, gross merchandise value]
    definition: Value of paid orders before refunds.
    kind: metric
    sql: SUM(shop.orders.gross_amount)
    tables: [shop.orders]
  - term: active customer
    synonyms: [live client]
    definition: Customer with a paid order in the last 90 days.
    kind: filter
    sql: shop.orders.status = 'PAID'
    tables: [shop.orders]
  - term: region
    definition: Sales region of the customer.
    kind: dimension
    sql: crm.customers.sales_region
    tables: [crm.customers]
joins:
  - condition: shop.orders.customer_id = crm.customers.id
    note: many orders per customer
examples:
  - question: GMV by month this year
    sql: SELECT date_trunc('month', created_at) AS m, SUM(gross_amount) FROM shop.orders GROUP BY 1
"""


def _glossary() -> Glossary:
    return Glossary.from_yaml(GLOSSARY_YAML)


# ------------------------------------------------------------------- loading


def test_example_file_is_valid():
    glossary = Glossary.load(EXAMPLE_FILE)
    assert len(glossary.terms) >= 5 and glossary.joins and glossary.examples
    assert check_offline(glossary) == []


def test_load_merges_files_and_directories(tmp_path):
    (tmp_path / "a.yaml").write_text(
        "instructions: Rule A.\nterms:\n  - {term: GMV, definition: d}\n"
    )
    (tmp_path / "b.yml").write_text(
        "instructions: Rule B.\nterms:\n  - {term: churn, definition: d}\n"
    )
    (tmp_path / "ignored.txt").write_text("not yaml")
    extra = tmp_path / "extra.yaml"
    extra.write_text("examples:\n  - {question: q, sql: SELECT 1}\n")
    sub = tmp_path / "dir"
    sub.mkdir()
    (sub / "x.yaml").write_text((tmp_path / "a.yaml").read_text().replace("GMV", "NPS"))

    glossary = Glossary.load([str(tmp_path), sub, extra])
    assert [t.term for t in glossary.terms] == ["GMV", "churn", "NPS"]
    assert glossary.instructions == "Rule A.\n\nRule B.\n\nRule A."
    # extra.yaml is in tmp_path too, so its example is loaded twice
    assert len(glossary.examples) == 2


@pytest.mark.parametrize(
    "yaml_text, message",
    [
        (
            "terms:\n  - {term: GMV, definition: d}\n  - {term: gross, synonyms: [gmv], definition: d}",
            "defined by both",
        ),
        ("terms:\n  - {term: GMV, definition: d, sql: SUM(x)}", "'kind'"),
        (
            "terms:\n  - {term: GMV, definition: d, kind: metric, sql: 'SUM(x); DROP t'}",
            "';'",
        ),
        ("terms:\n  - {term: GMV, definiton: d}", "definiton"),
        ("terms:\n  - {term: GMV, definition: d, kind: total}", "kind"),
        ("joins:\n  - on: a.b.c = d.e.f", "condition"),
        ("- just a list", "mapping"),
    ],
)
def test_invalid_glossaries_are_rejected(yaml_text, message):
    with pytest.raises(ValueError, match=message):
        Glossary.from_yaml(yaml_text)


def test_load_reports_file_and_missing_paths(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("terms:\n  - {term: GMV}")
    with pytest.raises(ValueError, match="bad.yaml"):
        Glossary.load(bad)
    with pytest.raises(ValueError, match="no such file"):
        Glossary.load(tmp_path / "missing.yaml")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .yaml"):
        Glossary.load(empty)


# ---------------------------------------------------------------- prompt text


def test_render_glossary():
    text = render_glossary(_glossary())
    assert text.startswith("Business glossary. These definitions are authoritative")
    assert "House rules:\nFiscal years start on April 1." in text
    assert (
        "- GMV (also: gross sales, gross merchandise value) [metric]: "
        "Value of paid orders before refunds.\n"
        "  SQL: SUM(shop.orders.gross_amount)\n"
        "  Tables: shop.orders"
    ) in text
    assert (
        "- shop.orders.customer_id = crm.customers.id  -- many orders per customer"
        in text
    )
    assert "Q: GMV by month this year\nSQL: SELECT date_trunc" in text


def test_prompt_section_whole_or_summary():
    glossary = _glossary()
    assert glossary_prompt_section(glossary) == render_glossary(glossary)
    assert glossary_prompt_section(None) is None
    assert glossary_prompt_section(Glossary()) is None

    summary = glossary_prompt_section(glossary, max_prompt_chars=100)
    assert summary is not None
    assert "defines 3 terms and 1 trusted examples" in summary
    assert CONTEXT_HEADING in summary
    # rules and joins apply to every question, so they stay in the system prompt
    assert "Fiscal years start on April 1." in summary
    assert "shop.orders.customer_id = crm.customers.id" in summary
    assert "SUM(shop.orders.gross_amount)" not in summary


async def test_starrocks_prompt_builder_includes_glossary_and_rules():
    pytest.importorskip("pymysql")
    from starquery.integrations.starrocks import (
        STARROCKS_SQL_RULES,
        StarRocksSystemPromptBuilder,
    )

    builder = StarRocksSystemPromptBuilder(glossary=_glossary())
    prompt = await builder.build_system_prompt(User(id="u"), [])
    assert prompt is not None
    assert render_glossary(_glossary()) in prompt
    assert "ask one short clarifying question" in STARROCKS_SQL_RULES
    assert "state any assumption" in STARROCKS_SQL_RULES


# ------------------------------------------------------------------ matching


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What were Gross Sales last month?", ["GMV"]),
        ("gmv by region", ["GMV", "region"]),
        ("Show GMVs", ["GMV"]),
        ("how many live clients do we have", ["active customer"]),
        ("ACTIVE-CUSTOMER count", ["active customer"]),
        ("regional managers", []),  # whole words only
        ("grossest sales", []),
    ],
)
async def test_lexical_term_matching(question, expected):
    found = await GlossaryMatcher(_glossary()).match(question)
    assert sorted(t.term for t in found.terms) == sorted(expected)


async def test_example_matching_by_word_overlap():
    matcher = GlossaryMatcher(_glossary())
    assert (await matcher.match("GMV by month for this year")).examples
    assert not (await matcher.match("GMV by region")).examples


class KeywordEmbedder:
    """Embeds by keyword buckets, so 'meaning' is predictable in tests."""

    name = "keywords"
    buckets = [("revenue", "sales", "gmv", "turnover"), ("customer", "client", "buyer")]

    def __init__(self, fail: bool = False):
        self.calls: List[List[str]] = []
        self.fail = fail

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding service down")
        return [
            [float(any(w in t.lower() for w in bucket)) for bucket in self.buckets]
            + [0.1]
            for t in texts
        ]


async def test_semantic_matching_catches_paraphrases_and_indexes_once():
    embedder = KeywordEmbedder()
    matcher = GlossaryMatcher(_glossary(), embedder, min_similarity=0.9)
    found = await matcher.match("What was our turnover in Q3?")
    assert [t.term for t in found.terms] == ["GMV"]
    assert [e.question for e in found.examples] == ["GMV by month this year"]

    await matcher.match("buyers in EMEA")
    await matcher.match("buyers in EMEA")  # cached
    # one call to index the glossary, then one per distinct question
    assert len(embedder.calls) == 3
    assert len(embedder.calls[0]) == 4  # 3 terms + 1 example


async def test_semantic_failure_falls_back_to_names():
    matcher = GlossaryMatcher(_glossary(), KeywordEmbedder(fail=True))
    found = await matcher.match("gross sales by region")
    assert sorted(t.term for t in found.terms) == ["GMV", "region"]


# ------------------------------------------------------------------ enhancer


class RecordingEnhancer(LlmContextEnhancer):
    def __init__(self):
        self.calls = 0

    async def enhance_system_prompt(self, system_prompt, user_message, user):
        return system_prompt + " +memory"

    async def enhance_user_messages(self, messages, user):
        self.calls += 1
        return messages


def _messages() -> List[LlmMessage]:
    return [
        LlmMessage(role="user", content="gross sales by region"),
        LlmMessage(role="assistant", content="gross sales were 10"),
        LlmMessage(role="user", content="thanks"),
    ]


async def test_enhancer_is_noop_when_glossary_is_in_system_prompt():
    inner = RecordingEnhancer()
    enhancer = GlossaryContextEnhancer(_glossary(), inner=inner)
    assert enhancer.in_system_prompt
    user = User(id="u")
    assert await enhancer.enhance_system_prompt("base", "q", user) == "base +memory"
    messages = _messages()
    assert await enhancer.enhance_user_messages(messages, user) == messages
    assert inner.calls == 1


async def test_enhancer_attaches_matches_to_each_user_message_deterministically():
    enhancer = GlossaryContextEnhancer(_glossary(), max_prompt_chars=100)
    assert not enhancer.in_system_prompt
    user = User(id="u")

    first = await enhancer.enhance_user_messages(_messages(), user)
    again = await enhancer.enhance_user_messages(_messages(), user)

    assert [m.content for m in first] == [m.content for m in again]
    question = first[0].content
    assert question.startswith(
        "gross sales by region\n\nGlossary entries for this question:"
    )
    assert "- GMV (also: gross sales" in question and "- region [dimension]" in question
    assert first[1].content == "gross sales were 10"  # assistant untouched
    assert first[2].content == "thanks"  # nothing matched


# ---------------------------------------------------------- agent end to end


class CapturingLlm(LlmService):
    def __init__(self):
        self.requests: List[LlmRequest] = []

    async def send_request(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request)
        return LlmResponse(content="done", finish_reason="stop")

    async def stream_request(self, request: LlmRequest):  # type: ignore[override]
        self.requests.append(request)
        yield  # pragma: no cover

    async def validate_tools(self, tools: List[Any]) -> List[str]:
        return []


async def test_agent_sends_glossary_context_to_the_llm():
    from starquery import Agent, AgentConfig
    from starquery.core.registry import ToolRegistry
    from starquery.core.user import RequestContext, UserResolver
    from starquery.integrations.local.agent_memory import DemoAgentMemory

    class Resolver(UserResolver):
        async def resolve_user(self, request_context: RequestContext) -> User:
            return User(id="u")

    llm = CapturingLlm()
    memory = DemoAgentMemory()
    agent = Agent(
        llm_service=llm,
        tool_registry=ToolRegistry(),
        user_resolver=Resolver(),
        agent_memory=memory,
        llm_context_enhancer=GlossaryContextEnhancer(
            _glossary(), inner=DefaultLlmContextEnhancer(memory), max_prompt_chars=100
        ),
        config=AgentConfig(stream_responses=False),
    )
    async for _ in agent.send_message(RequestContext(), "live clients by region?"):
        pass

    (request,) = llm.requests
    user_messages = [m for m in request.messages if m.role == "user"]
    assert "Glossary entries for this question:" in user_messages[-1].content
    assert "- active customer (also: live client)" in user_messages[-1].content


# ---------------------------------------------------------- memory threshold


async def test_default_enhancer_threshold_is_backend_default_unless_set():
    from starquery.integrations.local.agent_memory import DemoAgentMemory

    calls = []

    class Memory(DemoAgentMemory):
        async def search_text_memories(self, query, context, **kwargs):  # type: ignore[override]
            calls.append(kwargs)
            return []

    user = User(id="u")
    await DefaultLlmContextEnhancer(Memory()).enhance_system_prompt("p", "q", user)
    await DefaultLlmContextEnhancer(
        Memory(), limit=3, similarity_threshold=0.5
    ).enhance_system_prompt("p", "q", user)
    assert "similarity_threshold" not in calls[0] and calls[0]["limit"] == 5
    assert calls[1]["similarity_threshold"] == 0.5 and calls[1]["limit"] == 3


# -------------------------------------------------------------------- checks


def test_offline_checks():
    glossary = Glossary.from_yaml(
        """
terms:
  - {term: GMV, definition: d, kind: metric, sql: SUM(x)}
joins:
  - condition: orders.customer_id = customers.id
examples:
  - {question: wipe it, sql: DELETE FROM shop.orders}
"""
    )
    issues = [str(i) for i in check_offline(glossary)]
    assert any("example 1 ('wipe it')" in i and "DELETE" in i for i in issues)
    assert any("term 'GMV'" in i and "'tables'" in i for i in issues)
    assert any("database.table.column" in i for i in issues)


class FakeRunner:
    def __init__(self, columns: List[tuple], failing: Sequence[str] = ()):
        self.columns = columns
        self.failing = failing
        self.sql: List[str] = []

    def execute(
        self, sql: str, params: Optional[Sequence[Any]] = None, max_rows: Any = -1
    ) -> pd.DataFrame:
        self.sql.append(sql)
        if sql.startswith("SELECT TABLE_SCHEMA"):
            assert sorted(params or []) == ["crm", "shop"]
            return pd.DataFrame(self.columns, columns=["s", "t", "c"])
        for fragment in self.failing:
            if fragment in sql:
                raise RuntimeError(f"Unknown column '{fragment}'\nmore detail")
        return pd.DataFrame({"Explain String": ["PLAN"]})


def test_database_checks_names_and_explains_sql():
    runner = FakeRunner(
        columns=[
            ("shop", "orders", "gross_amount"),
            ("shop", "orders", "status"),
            ("shop", "orders", "customer_id"),
            ("crm", "customers", "sales_region"),
        ],
        failing=["sales_region"],
    )
    issues = [str(i) for i in check_against_database(_glossary(), runner)]

    assert runner.sql[1:4] == [
        "EXPLAIN SELECT SUM(shop.orders.gross_amount) FROM `shop`.`orders`",
        "EXPLAIN SELECT 1 FROM `shop`.`orders` WHERE shop.orders.status = 'PAID'",
        "EXPLAIN SELECT crm.customers.sales_region FROM `crm`.`customers`",
    ]
    assert runner.sql[4].startswith("EXPLAIN SELECT date_trunc")
    assert issues == [
        "join 'shop.orders.customer_id = crm.customers.id': column crm.customers.id does not exist",
        "term 'region': SQL fails: Unknown column 'sales_region'",
    ]


def test_database_checks_report_missing_tables_without_explaining():
    runner = FakeRunner(columns=[("shop", "orders", "status")])
    issues = [str(i) for i in check_against_database(_glossary(), runner)]
    assert "term 'region': table crm.customers does not exist" in issues
    assert any(
        "table crm.customers does not exist" in i and "join" in i for i in issues
    )
    assert not any("crm.customers.sales_region FROM" in s for s in runner.sql)


# ----------------------------------------------------------------------- CLI


def test_cli_check(tmp_path, monkeypatch):
    monkeypatch.delenv("STARROCKS_HOST", raising=False)
    runner = CliRunner()

    ok = runner.invoke(cli, ["check", str(EXAMPLE_FILE)])
    assert ok.exit_code == 0, ok.output
    assert "OK: 6 terms, 1 joins, 1 examples (offline checks only)" in ok.output

    bad = tmp_path / "bad.yaml"
    bad.write_text("examples:\n  - {question: wipe, sql: DROP TABLE shop.orders}\n")
    failed = runner.invoke(cli, ["check", str(bad)])
    assert failed.exit_code == 1
    assert "1 problem(s)" in failed.output

    broken = tmp_path / "broken.yaml"
    broken.write_text("terms: [{term: x}]")
    result = runner.invoke(cli, ["check", str(broken)])
    assert result.exit_code == 1 and "broken.yaml" in result.output
