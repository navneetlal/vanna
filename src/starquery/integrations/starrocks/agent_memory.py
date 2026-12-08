"""
Agent memory stored in a StarRocks table.

Saved question → SQL pairs and free-text notes live next to the data they
describe, so there is no extra datastore to run. Each row carries an embedding;
search is an exact ``cosine_similarity`` scan, which is fast at the scale of a
memory table (thousands to low hundreds of thousands of rows) and needs no
vector index or experimental FE setting.

Give this class its own :class:`StarRocksRunner`, connected as a user that may
write to the memory table only. The runner behind ``run_sql`` should stay
SELECT-only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Sequence,
)

import pandas as pd

from starquery.capabilities.agent_memory import (
    AgentMemory,
    TextEmbedder,
    TextMemory,
    TextMemorySearchResult,
    ToolMemory,
    ToolMemorySearchResult,
)

from .sql_runner import _IDENTIFIER, StarRocksRunner, _quote_identifier

if TYPE_CHECKING:
    from starquery.core.tool import ToolContext

logger = logging.getLogger(__name__)

KIND_TOOL = "tool"
KIND_TEXT = "text"
_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_ROW_COLUMNS = (
    "memory_id, created_at, created_by, text, tool_name, args_json, success, "
    "metadata_json"
)


class StarRocksAgentMemory(AgentMemory):
    """:class:`AgentMemory` backed by a StarRocks Primary Key table.

    Args:
        runner: Runner used for memory reads and writes. Its user needs
            SELECT, INSERT and DELETE on the table (and CREATE TABLE on the
            database when ``create_table`` is true). The runner must not set
            an external catalog.
        embedder: Produces the vectors, e.g. ``OpenAIEmbedder``.
        database: Existing database that holds the memory table.
        table: Table name.
        create_table: Create the table on first use if it does not exist.
        replication_num: ``replication_num`` for the created table; ``None``
            uses the cluster default.
    """

    def __init__(
        self,
        runner: StarRocksRunner,
        embedder: TextEmbedder,
        database: str,
        table: str = "starquery_agent_memory",
        *,
        create_table: bool = True,
        replication_num: Optional[int] = None,
    ):
        for label, name in (("database", database), ("table", table)):
            if not _IDENTIFIER.match(name):
                raise ValueError(f"Invalid {label} name: {name!r}")
        if runner.catalog and runner.catalog != "default_catalog":
            raise ValueError(
                "The memory runner must use the internal catalog; "
                f"it is set to {runner.catalog!r}"
            )
        self.runner = runner
        self.embedder = embedder
        self.database = database
        self.table = table
        self.create_table = create_table
        self.replication_num = replication_num
        self._qualified = f"{_quote_identifier(database)}.{_quote_identifier(table)}"
        self._ready = not create_table
        self._ready_lock = asyncio.Lock()

    # ------------------------------------------------------------------ writes

    async def save_tool_usage(
        self,
        question: str,
        tool_name: str,
        args: Dict[str, Any],
        context: "ToolContext",
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        await self._insert(
            kind=KIND_TOOL,
            text=question,
            context=context,
            tool_name=tool_name,
            args_json=json.dumps(args, default=str),
            success=success,
            metadata_json=json.dumps(metadata or {}, default=str),
        )

    async def save_text_memory(
        self, content: str, context: "ToolContext"
    ) -> TextMemory:
        memory_id, created_at = await self._insert(
            kind=KIND_TEXT, text=content, context=context
        )
        return TextMemory(memory_id=memory_id, content=content, timestamp=created_at)

    async def delete_by_id(self, context: "ToolContext", memory_id: str) -> bool:
        return (
            await self._delete_where(
                "kind = %s AND memory_id = %s", [KIND_TOOL, memory_id]
            )
            > 0
        )

    async def delete_text_memory(self, context: "ToolContext", memory_id: str) -> bool:
        return (
            await self._delete_where(
                "kind = %s AND memory_id = %s", [KIND_TEXT, memory_id]
            )
            > 0
        )

    async def clear_memories(
        self,
        context: "ToolContext",
        tool_name: Optional[str] = None,
        before_date: Optional[str] = None,
    ) -> int:
        conditions = ["true"]
        params: List[Any] = []
        if tool_name:
            conditions.append("kind = %s AND tool_name = %s")
            params += [KIND_TOOL, tool_name]
        if before_date:
            conditions.append("created_at < %s")
            params.append(_parse_datetime(before_date))
        return await self._delete_where(" AND ".join(conditions), params)

    # ------------------------------------------------------------------- reads

    async def search_similar_usage(
        self,
        question: str,
        context: "ToolContext",
        *,
        limit: int = 10,
        similarity_threshold: float = 0.7,
        tool_name_filter: Optional[str] = None,
    ) -> List[ToolMemorySearchResult]:
        conditions = ["kind = %s", "success = true"]
        params: List[Any] = [KIND_TOOL]
        if tool_name_filter:
            conditions.append("tool_name = %s")
            params.append(tool_name_filter)
        df = await self._search(
            question, conditions, params, limit, similarity_threshold
        )
        return [
            ToolMemorySearchResult(
                memory=_tool_memory(row),
                similarity_score=float(row["score"]),
                rank=i + 1,
            )
            for i, row in enumerate(df.to_dict("records"))
        ]

    async def search_text_memories(
        self,
        query: str,
        context: "ToolContext",
        *,
        limit: int = 10,
        similarity_threshold: float = 0.35,
    ) -> List[TextMemorySearchResult]:
        # A question and the note that answers it are related, not paraphrases:
        # with OpenAI embeddings their cosine similarity is typically 0.3-0.6,
        # so the interface's 0.7 default would hide most useful notes.
        df = await self._search(
            query, ["kind = %s"], [KIND_TEXT], limit, similarity_threshold
        )
        return [
            TextMemorySearchResult(
                memory=_text_memory(row),
                similarity_score=float(row["score"]),
                rank=i + 1,
            )
            for i, row in enumerate(df.to_dict("records"))
        ]

    async def get_recent_memories(
        self, context: "ToolContext", limit: int = 10
    ) -> List[ToolMemory]:
        df = await self._recent(KIND_TOOL, limit)
        return [_tool_memory(row) for row in df.to_dict("records")]

    async def get_recent_text_memories(
        self, context: "ToolContext", limit: int = 10
    ) -> List[TextMemory]:
        df = await self._recent(KIND_TEXT, limit)
        return [_text_memory(row) for row in df.to_dict("records")]

    # ----------------------------------------------------------------- schema

    def create_table_sql(self) -> str:
        properties = ""
        if self.replication_num is not None:
            properties = (
                f'\nPROPERTIES ("replication_num" = "{int(self.replication_num)}")'
            )
        return (
            f"CREATE TABLE IF NOT EXISTS {self._qualified} (\n"
            "  `memory_id` VARCHAR(64) NOT NULL,\n"
            "  `kind` VARCHAR(16) NOT NULL,\n"
            "  `created_at` DATETIME NOT NULL,\n"
            "  `created_by` VARCHAR(256) NULL,\n"
            "  `text` STRING NOT NULL,\n"
            "  `tool_name` VARCHAR(256) NULL,\n"
            "  `args_json` STRING NULL,\n"
            "  `success` BOOLEAN NULL,\n"
            "  `metadata_json` STRING NULL,\n"
            "  `embedding_model` VARCHAR(256) NOT NULL,\n"
            "  `embedding` ARRAY<FLOAT> NOT NULL\n"
            ")\n"
            "PRIMARY KEY (`memory_id`)\n"
            "COMMENT 'StarQuery agent memory: saved question/tool-call pairs and text notes'\n"
            "DISTRIBUTED BY HASH(`memory_id`)" + properties
        )

    async def ensure_table(self) -> None:
        """Create the memory table if it does not exist (once per instance)."""
        if self._ready:
            return
        async with self._ready_lock:
            if not self._ready:
                await self._execute(self.create_table_sql())
                self._ready = True

    # ---------------------------------------------------------------- helpers

    async def _insert(
        self,
        *,
        kind: str,
        text: str,
        context: "ToolContext",
        tool_name: Optional[str] = None,
        args_json: Optional[str] = None,
        success: Optional[bool] = None,
        metadata_json: Optional[str] = None,
    ) -> "tuple[str, str]":
        await self.ensure_table()
        vector = await self._embed_one(text)
        memory_id = str(uuid.uuid4())
        created = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None)
        await self._execute(
            f"INSERT INTO {self._qualified} (memory_id, kind, created_at, created_by, "
            "text, tool_name, args_json, success, metadata_json, embedding_model, "
            f"embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, {_vector_literal(vector)})",
            [
                memory_id,
                kind,
                created.strftime(_DATETIME_FORMAT),
                getattr(getattr(context, "user", None), "id", None),
                text,
                tool_name,
                args_json,
                success,
                metadata_json,
                self.embedder.name,
            ],
        )
        return memory_id, created.isoformat()

    async def _search(
        self,
        text: str,
        conditions: List[str],
        params: List[Any],
        limit: int,
        threshold: float,
    ) -> pd.DataFrame:
        await self.ensure_table()
        vector = await self._embed_one(text)
        where = " AND ".join(conditions + ["embedding_model = %s"])
        sql = (
            f"SELECT {_ROW_COLUMNS}, score FROM ("
            f"SELECT {_ROW_COLUMNS}, "
            f"cosine_similarity({_vector_literal(vector)}, embedding) AS score "
            f"FROM {self._qualified} WHERE {where}"
            ") ranked WHERE score >= %s ORDER BY score DESC LIMIT %s"
        )
        return await self._execute(
            sql, params + [self.embedder.name, float(threshold), max(1, int(limit))]
        )

    async def _recent(self, kind: str, limit: int) -> pd.DataFrame:
        await self.ensure_table()
        return await self._execute(
            f"SELECT {_ROW_COLUMNS} FROM {self._qualified} WHERE kind = %s "
            "ORDER BY created_at DESC LIMIT %s",
            [kind, max(1, int(limit))],
        )

    async def _delete_where(self, where: str, params: List[Any]) -> int:
        """Delete matching rows and return how many there were.

        StarRocks does not report affected rows for DELETE, so count first.
        """
        await self.ensure_table()
        counted = await self._execute(
            f"SELECT COUNT(*) AS n FROM {self._qualified} WHERE {where}", params
        )
        count = int(counted["n"].iloc[0]) if len(counted) else 0
        if count:
            await self._execute(f"DELETE FROM {self._qualified} WHERE {where}", params)
        return count

    async def _embed_one(self, text: str) -> List[float]:
        vectors = await self.embedder.embed([text])
        if len(vectors) != 1 or not vectors[0]:
            raise ValueError(f"Embedder {self.embedder.name!r} returned no vector")
        return vectors[0]

    async def _execute(
        self, sql: str, params: Optional[Sequence[Any]] = None
    ) -> pd.DataFrame:
        return await asyncio.to_thread(self.runner.execute, sql, params, None)


def _vector_literal(vector: Sequence[float]) -> str:
    """Render a vector as a StarRocks ``array<float>`` literal.

    Values are formatted here rather than bound as parameters because PyMySQL
    cannot bind arrays. Only finite floats are accepted, so nothing but digits,
    signs and dots reaches the SQL text.
    """
    parts = []
    for value in vector:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Embedding contains a non-finite value")
        parts.append(format(number, ".9f"))
    return "array<float>[" + ",".join(parts) + "]"


def _parse_datetime(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed.strftime(_DATETIME_FORMAT)


def _timestamp(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    return str(value)


def _optional(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _load_json(value: Any) -> Dict[str, Any]:
    value = _optional(value)
    if not value:
        return {}
    loaded = json.loads(value)
    return loaded if isinstance(loaded, dict) else {}


def _tool_memory(row: Mapping[Hashable, Any]) -> ToolMemory:
    success = _optional(row.get("success"))
    return ToolMemory(
        memory_id=row["memory_id"],
        question=row["text"],
        tool_name=_optional(row.get("tool_name")) or "",
        args=_load_json(row.get("args_json")),
        timestamp=_timestamp(row.get("created_at")),
        success=True if success is None else bool(success),
        metadata=_load_json(row.get("metadata_json")),
    )


def _text_memory(row: Mapping[Hashable, Any]) -> TextMemory:
    return TextMemory(
        memory_id=row["memory_id"],
        content=row["text"],
        timestamp=_timestamp(row.get("created_at")),
    )
