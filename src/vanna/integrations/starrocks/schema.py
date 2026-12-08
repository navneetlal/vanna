"""Schema context and system prompt for StarRocks NL-to-SQL.

``StarRocksSchemaLoader`` reads table and column metadata from
``information_schema`` and renders a compact text description. The
``StarRocksSystemPromptBuilder`` puts that description, plus StarRocks SQL
rules, into the agent's system prompt so the model writes SQL against real
tables and columns instead of guessing.

The rendered schema is cached (``ttl_seconds``) so the system prompt stays
byte-identical between requests - that keeps the prompt cache warm and keeps
Claude's thinking blocks valid across turns.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from vanna.core.system_prompt import DefaultSystemPromptBuilder, SystemPromptBuilder

from .sql_runner import StarRocksRunner, _quote_identifier

if TYPE_CHECKING:
    from vanna.core.tool.models import ToolSchema
    from vanna.core.user.models import User


STARROCKS_SQL_RULES = """\
SQL dialect: StarRocks (MySQL-compatible protocol, StarRocks SQL).
Rules for every query you run:
- Only read data: SELECT, WITH ... SELECT, SHOW, DESCRIBE, EXPLAIN. Writes, DDL, SET and USE are rejected.
- Send exactly one statement per run_sql call, without a trailing semicolon.
- Qualify tables as database.table (catalog.database.table for external catalogs).
- Use only tables and columns listed in the schema below. If something is missing or unclear, inspect it with SHOW TABLES / DESCRIBE before querying; never invent names.
- Quote identifiers that are reserved words or contain special characters with backticks.
- Filter on partition / date columns where possible, and select only the columns you need (avoid SELECT * on wide tables).
- Add LIMIT (at most 1000) to exploratory and row-level queries. Aggregations do not need it.
- Results are capped server-side; if a result says it was truncated, aggregate or filter instead of paging through rows.
- Dates: date_trunc('day'|'week'|'month'|..., col), DATE_FORMAT(col, '%Y-%m-%d'), date_add(col, INTERVAL n DAY), days_diff(a, b), CURDATE(), NOW().
- Large distinct counts: approx_count_distinct(col) is much cheaper than COUNT(DISTINCT col) when an estimate is acceptable.
- Integer division truncates in some contexts; cast to DOUBLE or DECIMAL before dividing ratios."""


class StarRocksSchemaLoader:
    """Read table/column metadata from StarRocks and render it as text.

    Args:
        runner: Runner used to query ``information_schema``.
        databases: Databases to describe.
        catalog: Catalog whose ``information_schema`` to read; ``None`` uses
            the runner's current catalog.
        tables: Optional allow-list of table names (``table`` or
            ``database.table``). ``None`` describes every table.
        max_columns: Stop after this many columns, to bound prompt size.
    """

    def __init__(
        self,
        runner: StarRocksRunner,
        databases: Sequence[str],
        catalog: Optional[str] = None,
        tables: Optional[Sequence[str]] = None,
        max_columns: int = 3000,
    ):
        if not databases:
            raise ValueError("databases must name at least one database")
        self.runner = runner
        self.databases = list(databases)
        self.catalog = catalog
        self.tables = set(tables) if tables else None
        self.max_columns = max_columns

    async def load(self) -> str:
        return await asyncio.to_thread(self.load_sync)

    def load_sync(self) -> str:
        schema_ref = (
            f"{_quote_identifier(self.catalog)}.information_schema"
            if self.catalog
            else "information_schema"
        )
        placeholders = ", ".join(["%s"] * len(self.databases))

        tables_df = self.runner.execute(
            f"SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE, TABLE_COMMENT "
            f"FROM {schema_ref}.tables WHERE TABLE_SCHEMA IN ({placeholders}) "
            f"ORDER BY TABLE_SCHEMA, TABLE_NAME",
            params=self.databases,
            max_rows=None,
        )
        columns_df = self.runner.execute(
            f"SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, COLUMN_KEY, "
            f"COLUMN_COMMENT FROM {schema_ref}.columns "
            f"WHERE TABLE_SCHEMA IN ({placeholders}) "
            f"ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION",
            params=self.databases,
            max_rows=None,
        )
        return self.render(tables_df.values.tolist(), columns_df.values.tolist())

    def render(self, table_rows: List[list], column_rows: List[list]) -> str:
        """Render metadata rows (as returned by ``load_sync``'s queries)."""
        table_info: Dict[Tuple[str, str], Tuple[str, str]] = {
            (str(r[0]), str(r[1])): (str(r[2] or ""), str(r[3] or ""))
            for r in table_rows
        }
        grouped: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
        count = 0
        omitted = 0
        for schema, table, column, col_type, col_key, comment in column_rows:
            key = (str(schema), str(table))
            if not self._wanted(*key):
                continue
            if count >= self.max_columns:
                omitted += 1
                continue
            line = f"  {_quote_name(str(column))} {col_type}"
            if col_key:
                line += f" [{col_key}]"
            if comment:
                line += f"  -- {_one_line(comment)}"
            grouped.setdefault(key, []).append(line)
            count += 1

        catalog_label = self.catalog or self.runner.catalog or "default_catalog"
        out = [f"Database schema (catalog: {catalog_label}):"]
        for (schema, table), lines in grouped.items():
            table_type, comment = table_info.get((schema, table), ("", ""))
            header = f"{schema}.{table}"
            if table_type and table_type.upper() != "BASE TABLE":
                header += f" ({table_type.lower()})"
            if comment:
                header += f"  -- {_one_line(comment)}"
            out.append("")
            out.append(header)
            out.extend(lines)
        if not grouped:
            out.append("(no tables found)")
        if omitted:
            out.append("")
            out.append(
                f"({omitted} more columns not shown; use DESCRIBE database.table to see them)"
            )
        return "\n".join(out)

    def _wanted(self, schema: str, table: str) -> bool:
        if self.tables is None:
            return True
        return table in self.tables or f"{schema}.{table}" in self.tables


class StarRocksSystemPromptBuilder(SystemPromptBuilder):
    """System prompt = base prompt + StarRocks SQL rules + live schema.

    Args:
        schema_loader: Loader for the schema section; ``None`` omits it.
        base_builder: Builder for the general part of the prompt
            (default: ``DefaultSystemPromptBuilder``).
        extra_instructions: Domain notes appended after the rules, e.g.
            metric definitions or which tables are authoritative.
        ttl_seconds: How long the rendered schema is reused before reloading.
    """

    def __init__(
        self,
        schema_loader: Optional[StarRocksSchemaLoader] = None,
        base_builder: Optional[SystemPromptBuilder] = None,
        extra_instructions: Optional[str] = None,
        ttl_seconds: float = 3600.0,
    ):
        self.schema_loader = schema_loader
        self.base_builder = base_builder or DefaultSystemPromptBuilder()
        self.extra_instructions = extra_instructions
        self.ttl_seconds = ttl_seconds
        self._schema: Optional[str] = None
        self._loaded_at = 0.0
        self._lock = asyncio.Lock()

    async def get_schema(self) -> Optional[str]:
        if self.schema_loader is None:
            return None
        async with self._lock:
            stale = time.monotonic() - self._loaded_at > self.ttl_seconds
            if self._schema is None or stale:
                self._schema = await self.schema_loader.load()
                self._loaded_at = time.monotonic()
            return self._schema

    async def build_system_prompt(
        self, user: "User", tools: List["ToolSchema"]
    ) -> Optional[str]:
        base = await self.base_builder.build_system_prompt(user, tools)
        parts = [base, STARROCKS_SQL_RULES, self.extra_instructions]
        parts.append(await self.get_schema())
        return "\n\n".join(p for p in parts if p)


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


def _quote_name(name: str) -> str:
    return name if name.isidentifier() else _quote_identifier(name)
