"""Schema context and system prompt for StarRocks NL-to-SQL.

``StarRocksSchemaLoader`` reads table and column metadata from
``information_schema`` and renders a compact text description. It can also
annotate columns with value statistics - the values a short text column
actually holds, and the date range a date column covers - which is what the
model most often gets wrong in ``WHERE`` clauses. The
``StarRocksSystemPromptBuilder`` puts that description, plus StarRocks SQL
rules, into the agent's system prompt so the model writes SQL against real
tables and columns instead of guessing.

The rendered schema is cached (``ttl_seconds``) so the system prompt stays
byte-identical between requests - that keeps the prompt cache warm and keeps
Claude's thinking blocks valid across turns. After the first load, refreshes
run in the background and the previous schema is served meanwhile.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import re
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from starquery.core.system_prompt import DefaultSystemPromptBuilder, SystemPromptBuilder

from .sql_runner import StarRocksRunner, _quote_identifier

if TYPE_CHECKING:
    from starquery.core.tool.models import ToolSchema
    from starquery.core.user.models import User
    from starquery.glossary import Glossary

logger = logging.getLogger(__name__)

# Column-name patterns whose values are never sampled into the prompt.
DEFAULT_STATS_EXCLUDE: Tuple[str, ...] = (
    "*email*",
    "*phone*",
    "*mobile*",
    "*name*",
    "*address*",
    "*ssn*",
    "*social_security*",
    "*birth*",
    "*dob*",
    "*passport*",
    "*license*",
    "*password*",
    "*secret*",
    "*token*",
    "*card*",
    "*account_number*",
    "*iban*",
    "*ip_addr*",
)

_TEXT_TYPES = {"char", "varchar", "string"}
_TIME_TYPES = {"date", "datetime"}
_BASE_TYPE = re.compile(r"[a-z]+")

ColumnKey = Tuple[str, str, str]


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
- Compute totals, averages, counts, shares and rankings in SQL (GROUP BY, window functions), never by adding up or comparing returned rows yourself.
- Results are capped, and you may see only the first rows of a long one; if a result says rows were cut off, aggregate or filter instead of paging through rows.
- Dates: date_trunc('day'|'week'|'month'|..., col), DATE_FORMAT(col, '%Y-%m-%d'), date_add(col, INTERVAL n DAY), days_diff(a, b), CURDATE(), NOW().
- Large distinct counts: approx_count_distinct(col) is much cheaper than COUNT(DISTINCT col) when an estimate is acceptable.
- Integer division truncates in some contexts; cast to DOUBLE or DECIMAL before dividing ratios.
Business terms:
- Use the business glossary's definitions and SQL whenever a question uses one of its terms or synonyms.
- If a business term is neither in the glossary nor obvious from the schema, and different readings would give materially different answers, ask one short clarifying question before querying.
- Otherwise answer, and state any assumption you made about what a term means."""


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
        value_stats: Annotate columns with value statistics:

            - text columns: their distinct values, when a sample of
              ``stats_sample_rows`` rows holds at most ``stats_max_values``
              short ones (``values: 'ACTIVE', 'CLOSED'``);
            - date/datetime columns: ``MIN`` .. ``MAX`` over the whole table.

            Only base tables are sampled, never views.
        stats_sample_rows: Rows read per table to find text values.
        stats_max_values: Most distinct values listed for a column.
        stats_exclude: ``fnmatch`` patterns (case-insensitive) on the column
            name or ``database.table.column``; matching columns are never
            sampled. Defaults to :data:`DEFAULT_STATS_EXCLUDE` (names, emails,
            phone numbers and similar).
        stats_query_timeout: StarRocks ``query_timeout`` (seconds) for each
            statistics query; a query that runs longer is skipped.
        stats_time_budget: Stop collecting statistics after this many seconds
            in total; remaining tables are described without them.
        stats_max_tables: Collect statistics for at most this many tables.
    """

    def __init__(
        self,
        runner: StarRocksRunner,
        databases: Sequence[str],
        catalog: Optional[str] = None,
        tables: Optional[Sequence[str]] = None,
        max_columns: int = 3000,
        *,
        value_stats: bool = True,
        stats_sample_rows: int = 10_000,
        stats_max_values: int = 12,
        stats_exclude: Optional[Sequence[str]] = None,
        stats_query_timeout: int = 10,
        stats_time_budget: float = 30.0,
        stats_max_tables: int = 100,
    ):
        if not databases:
            raise ValueError("databases must name at least one database")
        self.runner = runner
        self.databases = list(databases)
        self.catalog = catalog
        self.tables = set(tables) if tables else None
        self.max_columns = max_columns
        self.value_stats = value_stats
        self.stats_sample_rows = max(1, int(stats_sample_rows))
        self.stats_max_values = max(1, int(stats_max_values))
        self.stats_exclude = [
            p.lower()
            for p in (DEFAULT_STATS_EXCLUDE if stats_exclude is None else stats_exclude)
        ]
        self.stats_query_timeout = max(1, int(stats_query_timeout))
        self.stats_time_budget = stats_time_budget
        self.stats_max_tables = stats_max_tables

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
        table_rows = tables_df.values.tolist()
        column_rows = columns_df.values.tolist()
        stats = (
            self.collect_stats(table_rows, column_rows) if self.value_stats else None
        )
        return self.render(table_rows, column_rows, stats)

    def render(
        self,
        table_rows: List[list],
        column_rows: List[list],
        stats: Optional[Dict[ColumnKey, str]] = None,
    ) -> str:
        """Render metadata rows (as returned by ``load_sync``'s queries).

        ``stats`` maps ``(database, table, column)`` to an annotation such as
        ``values: 'A', 'B'``, as returned by :meth:`collect_stats`.
        """
        table_info: Dict[Tuple[str, str], Tuple[str, str]] = {
            (str(r[0]), str(r[1])): (_clean(r[2]), _clean(r[3])) for r in table_rows
        }
        stats = stats or {}
        grouped: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
        selected, omitted = self._select_columns(column_rows)
        for schema, table, column, col_type, col_key, comment in selected:
            line = f"  {_quote_name(column)} {col_type}"
            if col_key:
                line += f" [{col_key}]"
            if comment:
                line += f"  -- {_one_line(comment)}"
            note = stats.get((schema, table, column))
            if note:
                line += f"  ({note})"
            grouped.setdefault((schema, table), []).append(line)

        catalog_label = self.catalog or self.runner.catalog or "default_catalog"
        out = [f"Database schema (catalog: {catalog_label}):"]
        if stats:
            out.append(
                "Column notes: 'values' lists the distinct values seen in a sample "
                f"of up to {self.stats_sample_rows:,} rows (other values may exist); "
                "'range' is the MIN .. MAX of the whole table when the schema was "
                "loaded. Use these exact spellings in filters."
            )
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

    def collect_stats(
        self, table_rows: List[list], column_rows: List[list]
    ) -> Dict[ColumnKey, str]:
        """Query value statistics for the columns :meth:`render` will show.

        Statistics are best-effort: a query that fails or times out only drops
        that table's annotations. At most two queries run per table: one
        sample of its text columns and one ``MIN``/``MAX`` over its date
        columns, each capped by ``stats_query_timeout``.
        """
        table_types = {(str(r[0]), str(r[1])): _clean(r[2]) for r in table_rows}
        by_table: "OrderedDict[Tuple[str, str], List[Tuple[str, str]]]" = OrderedDict()
        for schema, table, column, col_type, _key, _comment in self._select_columns(
            column_rows
        )[0]:
            by_table.setdefault((schema, table), []).append((column, col_type))

        stats: Dict[ColumnKey, str] = {}
        deadline = time.monotonic() + self.stats_time_budget
        sampled = 0
        for (schema, table), columns in by_table.items():
            if sampled >= self.stats_max_tables or time.monotonic() > deadline:
                break
            if table_types.get((schema, table), "BASE TABLE").upper() != "BASE TABLE":
                continue
            text_cols = [
                c
                for c, t in columns
                if _base_type(t) in _TEXT_TYPES and not self._excluded(schema, table, c)
            ]
            time_cols = [
                c
                for c, t in columns
                if _base_type(t) in _TIME_TYPES and not self._excluded(schema, table, c)
            ]
            if not text_cols and not time_cols:
                continue
            sampled += 1
            ref = self._table_ref(schema, table)
            if text_cols:
                stats.update(self._text_stats(schema, table, ref, text_cols))
            if time_cols and time.monotonic() <= deadline:
                stats.update(self._time_stats(schema, table, ref, time_cols))
        return stats

    def _text_stats(
        self, schema: str, table: str, ref: str, columns: List[str]
    ) -> Dict[ColumnKey, str]:
        select = ", ".join(_quote_identifier(c) for c in columns)
        df = self._stats_query(
            f"SELECT {self._hint()} {select} FROM {ref} LIMIT {self.stats_sample_rows}"
        )
        out: Dict[ColumnKey, str] = {}
        if df is None:
            return out
        for i, column in enumerate(columns):
            values = df.iloc[:, i].dropna().astype(str)
            counts = values.value_counts()
            if not 0 < len(counts) <= self.stats_max_values:
                continue
            if any(len(v) > 60 or "\n" in v for v in counts.index):
                continue
            listed = ", ".join("'" + v.replace("'", "''") + "'" for v in counts.index)
            out[(schema, table, column)] = f"values: {listed}"
        return out

    def _time_stats(
        self, schema: str, table: str, ref: str, columns: List[str]
    ) -> Dict[ColumnKey, str]:
        parts = []
        for c in columns:
            quoted = _quote_identifier(c)
            parts.append(f"MIN({quoted}), MAX({quoted})")
        df = self._stats_query(f"SELECT {self._hint()} {', '.join(parts)} FROM {ref}")
        out: Dict[ColumnKey, str] = {}
        if df is None or df.empty:
            return out
        row = df.iloc[0].tolist()
        for i, column in enumerate(columns):
            low, high = row[2 * i], row[2 * i + 1]
            if _missing(low) or _missing(high):
                continue
            out[(schema, table, column)] = (
                f"range: {_fmt_time(low)} .. {_fmt_time(high)}"
            )
        return out

    def _stats_query(self, sql: str) -> Optional[pd.DataFrame]:
        try:
            return self.runner.execute(sql, max_rows=None)
        except Exception as exc:  # statistics are optional; never fail the load
            logger.info("Skipping StarRocks value statistics: %s", exc)
            return None

    def _hint(self) -> str:
        return f"/*+ SET_VAR(query_timeout = {self.stats_query_timeout}) */"

    def _table_ref(self, schema: str, table: str) -> str:
        ref = f"{_quote_identifier(schema)}.{_quote_identifier(table)}"
        if self.catalog:
            ref = f"{_quote_identifier(self.catalog)}.{ref}"
        return ref

    def _excluded(self, schema: str, table: str, column: str) -> bool:
        name = column.lower()
        full = f"{schema}.{table}.{column}".lower()
        return any(
            fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(full, p)
            for p in self.stats_exclude
        )

    def _select_columns(
        self, column_rows: List[list]
    ) -> Tuple[List[Tuple[str, str, str, str, str, str]], int]:
        """Columns that will be shown (allow-list and column cap), and how many were cut."""
        selected: List[Tuple[str, str, str, str, str, str]] = []
        omitted = 0
        for schema, table, column, col_type, col_key, comment in column_rows:
            if not self._wanted(str(schema), str(table)):
                continue
            if len(selected) >= self.max_columns:
                omitted += 1
                continue
            selected.append(
                (
                    str(schema),
                    str(table),
                    str(column),
                    str(col_type),
                    _clean(col_key),
                    _clean(comment),
                )
            )
        return selected, omitted

    def _wanted(self, schema: str, table: str) -> bool:
        if self.tables is None:
            return True
        return table in self.tables or f"{schema}.{table}" in self.tables


class StarRocksSystemPromptBuilder(SystemPromptBuilder):
    """System prompt = base prompt + StarRocks SQL rules + glossary + live schema.

    Args:
        schema_loader: Loader for the schema section; ``None`` omits it.
        base_builder: Builder for the general part of the prompt
            (default: ``DefaultSystemPromptBuilder``).
        extra_instructions: Domain notes appended after the rules, e.g.
            metric definitions or which tables are authoritative.
        ttl_seconds: How long the rendered schema is reused before reloading.
        glossary: Business glossary. Included whole when it fits in
            ``glossary_max_chars``; otherwise only its house rules and join
            paths are, and :class:`~starquery.glossary.GlossaryContextEnhancer`
            (with the same limit) attaches matching terms to each question.
        glossary_max_chars: Size limit for including the whole glossary.
    """

    def __init__(
        self,
        schema_loader: Optional[StarRocksSchemaLoader] = None,
        base_builder: Optional[SystemPromptBuilder] = None,
        extra_instructions: Optional[str] = None,
        ttl_seconds: float = 3600.0,
        glossary: Optional["Glossary"] = None,
        glossary_max_chars: Optional[int] = None,
    ):
        from starquery.glossary import DEFAULT_MAX_PROMPT_CHARS, glossary_prompt_section

        self.schema_loader = schema_loader
        self.base_builder = base_builder or DefaultSystemPromptBuilder()
        self.extra_instructions = extra_instructions
        self.ttl_seconds = ttl_seconds
        self.glossary = glossary
        self.glossary_section = glossary_prompt_section(
            glossary, glossary_max_chars or DEFAULT_MAX_PROMPT_CHARS
        )
        self._schema: Optional[str] = None
        self._loaded_at = 0.0
        self._lock = asyncio.Lock()
        self._refresh: Optional["asyncio.Task[None]"] = None

    async def get_schema(self) -> Optional[str]:
        """The rendered schema.

        The first call loads it. Later calls return the cached copy; once it
        is older than ``ttl_seconds`` a background task reloads it, so no
        request waits on a refresh.
        """
        if self.schema_loader is None:
            return None
        if self._schema is None:
            async with self._lock:
                if self._schema is None:
                    self._schema = await self.schema_loader.load()
                    self._loaded_at = time.monotonic()
            return self._schema
        stale = time.monotonic() - self._loaded_at > self.ttl_seconds
        if stale and (self._refresh is None or self._refresh.done()):
            self._refresh = asyncio.create_task(self._reload())
        return self._schema

    async def _reload(self) -> None:
        assert self.schema_loader is not None
        try:
            schema = await self.schema_loader.load()
        except Exception:
            logger.warning("Refreshing the StarRocks schema failed", exc_info=True)
            # Keep serving the old schema; try again in a minute.
            self._loaded_at = time.monotonic() - self.ttl_seconds + 60
            return
        self._schema = schema
        self._loaded_at = time.monotonic()

    async def build_system_prompt(
        self, user: "User", tools: List["ToolSchema"]
    ) -> Optional[str]:
        base = await self.base_builder.build_system_prompt(user, tools)
        parts = [
            base,
            STARROCKS_SQL_RULES,
            self.extra_instructions,
            self.glossary_section,
        ]
        parts.append(await self.get_schema())
        return "\n\n".join(p for p in parts if p)


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean(value: Any) -> str:
    return "" if _missing(value) else str(value)


def _base_type(column_type: str) -> str:
    match = _BASE_TYPE.match(column_type.strip().lower())
    return match.group(0) if match else ""


def _fmt_time(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    text = str(value)
    return text[:-9] if text.endswith(" 00:00:00") else text


def _quote_name(name: str) -> str:
    return name if name.isidentifier() else _quote_identifier(name)
