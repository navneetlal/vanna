"""
Tests for StarRocksAgentMemory and OpenAIEmbedder.

Unit tests drive the memory through a fake runner that records SQL and returns
scripted results. The live test runs the full round trip against a real
StarRocks when STARROCKS_HOST is set:

    STARROCKS_HOST=127.0.0.1 STARROCKS_USER=root pytest tests/test_starrocks_memory.py
"""

import hashlib
import math
import os
import re
import uuid
from datetime import datetime
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence

import pandas as pd
import pytest

pytest.importorskip("pymysql")

from starquery.capabilities.agent_memory import TextEmbedder  # noqa: E402
from starquery.core.tool import ToolContext  # noqa: E402
from starquery.core.user import User  # noqa: E402
from starquery.integrations.local.agent_memory import DemoAgentMemory  # noqa: E402
from starquery.integrations.starrocks import (  # noqa: E402
    StarRocksAgentMemory,
    StarRocksRunner,
)
from starquery.integrations.starrocks.agent_memory import _vector_literal  # noqa: E402


class FakeEmbedder:
    name = "fake-embed:3"

    def __init__(self, vector: Optional[List[float]] = None):
        self.vector = vector or [0.5, -0.25, 0.125]
        self.calls: List[List[str]] = []

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls.append(list(texts))
        return [list(self.vector) for _ in texts]


class FakeRunner:
    catalog: Optional[str] = None

    def __init__(self, results: Optional[List[pd.DataFrame]] = None):
        self.results = list(results or [])
        self.calls: List[tuple] = []

    def execute(self, sql: str, params: Any = None, max_rows: Any = -1) -> pd.DataFrame:
        self.calls.append((sql, list(params) if params is not None else None, max_rows))
        if self.results:
            return self.results.pop(0)
        return pd.DataFrame({"rows_affected": [0]})


def _context() -> ToolContext:
    return ToolContext(
        user=User(id="alice", group_memberships=["user"]),
        conversation_id="c1",
        request_id="r1",
        agent_memory=DemoAgentMemory(),
    )


def _memory(runner: FakeRunner, **kwargs: Any) -> StarRocksAgentMemory:
    return StarRocksAgentMemory(
        runner,  # type: ignore[arg-type]
        FakeEmbedder(),
        database="ops",
        create_table=False,
        **kwargs,
    )


def test_fake_embedder_matches_protocol():
    assert isinstance(FakeEmbedder(), TextEmbedder)


def test_vector_literal_is_fixed_point_and_rejects_non_finite():
    assert _vector_literal([0.5, -1e-12, 2]) == (
        "array<float>[0.500000000,-0.000000000,2.000000000]"
    )
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            _vector_literal([0.1, bad])


def test_rejects_bad_identifiers_and_external_catalog():
    with pytest.raises(ValueError, match="database"):
        StarRocksAgentMemory(FakeRunner(), FakeEmbedder(), database="ops; DROP")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="table"):
        StarRocksAgentMemory(FakeRunner(), FakeEmbedder(), database="ops", table="a-b")  # type: ignore[arg-type]
    runner = FakeRunner()
    runner.catalog = "hive_prod"
    with pytest.raises(ValueError, match="internal catalog"):
        StarRocksAgentMemory(runner, FakeEmbedder(), database="ops")  # type: ignore[arg-type]


def test_create_table_sql():
    sql = _memory(FakeRunner(), replication_num=1).create_table_sql()
    assert sql.startswith("CREATE TABLE IF NOT EXISTS `ops`.`starquery_agent_memory`")
    assert "`embedding` ARRAY<FLOAT> NOT NULL" in sql
    assert "PRIMARY KEY (`memory_id`)" in sql
    assert sql.endswith('PROPERTIES ("replication_num" = "1")')
    assert "PROPERTIES" not in _memory(FakeRunner()).create_table_sql()


async def test_table_is_created_once_before_first_use():
    runner = FakeRunner()
    memory = StarRocksAgentMemory(runner, FakeEmbedder(), database="ops")  # type: ignore[arg-type]
    await memory.save_text_memory("Revenue is net of refunds.", _context())
    await memory.save_text_memory("Fiscal year starts in April.", _context())
    statements = [sql for sql, _, _ in runner.calls]
    assert statements[0].startswith("CREATE TABLE IF NOT EXISTS")
    assert sum(s.startswith("CREATE TABLE") for s in statements) == 1
    assert sum(s.startswith("INSERT INTO") for s in statements) == 2


async def test_save_tool_usage_binds_values_and_inlines_vector():
    runner = FakeRunner()
    memory = _memory(runner)
    await memory.save_tool_usage(
        "Top customers last month?",
        "run_sql",
        {"sql": "SELECT 1 -- 100%"},
        _context(),
        metadata={"source": "test"},
    )
    ((sql, params, max_rows),) = runner.calls
    assert sql.startswith("INSERT INTO `ops`.`starquery_agent_memory`")
    assert sql.endswith("array<float>[0.500000000,-0.250000000,0.125000000])")
    assert max_rows is None
    memory_id, kind, created_at, created_by, text, tool, args, success, meta, model = (
        params
    )
    uuid.UUID(memory_id)
    assert (kind, created_by, text, tool, success, model) == (
        "tool",
        "alice",
        "Top customers last month?",
        "run_sql",
        True,
        "fake-embed:3",
    )
    datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
    # user-supplied text travels as bound parameters, never in the SQL text
    assert "100%" in args and "100%" not in sql
    assert meta == '{"source": "test"}'


async def test_save_text_memory_returns_memory():
    memory = _memory(FakeRunner())
    saved = await memory.save_text_memory("GMV excludes tax.", _context())
    assert saved.content == "GMV excludes tax." and saved.memory_id and saved.timestamp


async def test_search_similar_usage_filters_and_parses():
    created = pd.Timestamp("2026-12-01 10:00:00")
    runner = FakeRunner(
        [
            pd.DataFrame(
                [
                    {
                        "memory_id": "m1",
                        "created_at": created,
                        "created_by": "alice",
                        "text": "Top customers?",
                        "tool_name": "run_sql",
                        "args_json": '{"sql": "SELECT 1"}',
                        "success": 1,
                        "metadata_json": None,
                        "score": 0.93,
                    },
                    {
                        "memory_id": "m2",
                        "created_at": created,
                        "created_by": None,
                        "text": "Top products?",
                        "tool_name": "run_sql",
                        "args_json": '{"sql": "SELECT 2"}',
                        "success": 1,
                        "metadata_json": '{"k": 1}',
                        "score": 0.81,
                    },
                ]
            )
        ]
    )
    memory = _memory(runner)
    results = await memory.search_similar_usage(
        "best customers",
        _context(),
        limit=5,
        similarity_threshold=0.8,
        tool_name_filter="run_sql",
    )

    sql, params, _ = runner.calls[0]
    assert (
        "cosine_similarity(array<float>[0.500000000,-0.250000000,0.125000000], embedding)"
        in sql
    )
    assert re.search(
        r"WHERE kind = %s AND success = true AND tool_name = %s AND embedding_model = %s",
        sql,
    )
    assert sql.endswith("WHERE score >= %s ORDER BY score DESC LIMIT %s")
    assert params == ["tool", "run_sql", "fake-embed:3", 0.8, 5]

    assert [r.rank for r in results] == [1, 2]
    first = results[0]
    assert first.similarity_score == pytest.approx(0.93)
    assert first.memory.memory_id == "m1"
    assert first.memory.question == "Top customers?"
    assert first.memory.args == {"sql": "SELECT 1"}
    assert first.memory.metadata == {}
    assert first.memory.timestamp == "2026-12-01T10:00:00"
    assert results[1].memory.metadata == {"k": 1}


async def test_search_text_memories_and_recent():
    row = {
        "memory_id": "t1",
        "created_at": pd.Timestamp("2026-12-02 08:30:00"),
        "created_by": "alice",
        "text": "Revenue is net of refunds.",
        "tool_name": None,
        "args_json": None,
        "success": None,
        "metadata_json": None,
    }
    runner = FakeRunner([pd.DataFrame([{**row, "score": 0.75}]), pd.DataFrame([row])])
    memory = _memory(runner)

    found = await memory.search_text_memories("revenue definition", _context())
    assert found[0].memory.content == "Revenue is net of refunds."
    # question-to-note similarity is lower than question-to-question
    assert runner.calls[0][1] == ["text", "fake-embed:3", 0.35, 10]

    recent = await memory.get_recent_text_memories(_context(), limit=3)
    assert [m.memory_id for m in recent] == ["t1"]
    sql, params, _ = runner.calls[1]
    assert "ORDER BY created_at DESC LIMIT %s" in sql and "embedding" not in sql
    assert params == ["text", 3]


async def test_delete_counts_first_and_skips_delete_when_missing():
    runner = FakeRunner(
        [pd.DataFrame({"n": [1]}), pd.DataFrame({"rows_affected": [0]})]
    )
    memory = _memory(runner)
    assert await memory.delete_by_id(_context(), "m1") is True
    count_sql, count_params, _ = runner.calls[0]
    delete_sql, delete_params, _ = runner.calls[1]
    assert count_sql.startswith("SELECT COUNT(*)")
    assert (
        delete_sql
        == "DELETE FROM `ops`.`starquery_agent_memory` WHERE kind = %s AND memory_id = %s"
    )
    assert count_params == delete_params == ["tool", "m1"]

    runner = FakeRunner([pd.DataFrame({"n": [0]})])
    memory = _memory(runner)
    assert await memory.delete_text_memory(_context(), "nope") is False
    assert len(runner.calls) == 1
    assert runner.calls[0][1] == ["text", "nope"]


async def test_clear_memories_filters():
    runner = FakeRunner(
        [pd.DataFrame({"n": [4]}), pd.DataFrame({"rows_affected": [0]})]
    )
    memory = _memory(runner)
    deleted = await memory.clear_memories(
        _context(), tool_name="run_sql", before_date="2026-11-30T12:00:00+05:30"
    )
    assert deleted == 4
    sql, params, _ = runner.calls[1]
    assert sql.endswith(
        "WHERE true AND kind = %s AND tool_name = %s AND created_at < %s"
    )
    assert params == ["tool", "run_sql", "2026-11-30 06:30:00"]


async def test_embedder_failure_is_reported():
    class EmptyEmbedder(FakeEmbedder):
        async def embed(self, texts: Sequence[str]) -> List[List[float]]:
            return []

    memory = StarRocksAgentMemory(
        FakeRunner(), EmptyEmbedder(), database="ops", create_table=False
    )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no vector"):
        await memory.save_text_memory("x", _context())


async def test_openai_embedder_orders_by_index_and_passes_dimensions():
    pytest.importorskip("openai")
    from starquery.integrations.openai import OpenAIEmbedder

    calls = []

    class Embeddings:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.3, 0.4]),
                    SimpleNamespace(index=0, embedding=[0.1, 0.2]),
                ]
            )

    embedder = OpenAIEmbedder(
        dimensions=2, client=SimpleNamespace(embeddings=Embeddings())
    )
    assert embedder.name == "text-embedding-3-small:2"
    assert isinstance(embedder, TextEmbedder)
    assert await embedder.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert calls == [
        {"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 2}
    ]
    assert await embedder.embed([]) == []


# ------------------------------------------------------------------ live test


class HashEmbedder:
    """Deterministic bag-of-words embedder, so the live test needs no API."""

    name = "hash-bow:16"

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * 16
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 16] += 1.0
            vectors.append(vec)
        return vectors


@pytest.mark.starrocks
@pytest.mark.integration
async def test_live_memory_round_trip():
    runner = StarRocksRunner(
        host=os.environ["STARROCKS_HOST"],
        port=int(os.getenv("STARROCKS_PORT", "9030")),
        user=os.getenv("STARROCKS_USER", "root"),
        password=os.getenv("STARROCKS_PASSWORD", ""),
    )
    database = os.getenv("STARROCKS_MEMORY_TEST_DATABASE", "starquery_test")
    table = f"memory_{uuid.uuid4().hex[:8]}"
    runner.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
    memory = StarRocksAgentMemory(
        runner,
        HashEmbedder(),
        database=database,
        table=table,
        replication_num=int(os.getenv("STARROCKS_REPLICATION_NUM", "1")),
    )
    ctx = _context()
    try:
        await memory.save_tool_usage(
            "top customers by revenue", "run_sql", {"sql": "SELECT 1"}, ctx
        )
        await memory.save_tool_usage(
            "failed query", "run_sql", {"sql": "SELECT x"}, ctx, success=False
        )
        note = await memory.save_text_memory("revenue is net of refunds", ctx)

        hits = await memory.search_similar_usage(
            "top customers by revenue", ctx, similarity_threshold=0.9
        )
        assert [h.memory.question for h in hits] == ["top customers by revenue"]
        assert hits[0].similarity_score == pytest.approx(1.0, abs=1e-4)
        assert hits[0].memory.args == {"sql": "SELECT 1"}

        texts = await memory.search_text_memories(
            "net revenue refunds", ctx, similarity_threshold=0.5
        )
        assert [t.memory.memory_id for t in texts] == [note.memory_id]

        recent = await memory.get_recent_memories(ctx, limit=10)
        assert {m.question for m in recent} == {
            "top customers by revenue",
            "failed query",
        }

        assert await memory.delete_text_memory(ctx, note.memory_id) is True
        assert await memory.delete_text_memory(ctx, note.memory_id) is False
        assert await memory.clear_memories(ctx, tool_name="run_sql") == 2
        assert await memory.get_recent_memories(ctx) == []
    finally:
        runner.execute(f"DROP TABLE IF EXISTS `{database}`.`{table}`")
        runner.close()
