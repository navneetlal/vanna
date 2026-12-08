"""
Glossary checks, for CI and for whoever edits the glossary.

- :func:`check_offline` needs no database: examples must be single read-only
  statements.
- :func:`check_against_database` asks StarRocks: every table a term or join
  names must exist, every join column must exist, and every term's SQL and
  every example must pass ``EXPLAIN`` (planned, not run).

Both return a list of :class:`GlossaryIssue`; empty means the glossary is good.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence, Set, Tuple

import pandas as pd

from starquery.capabilities.sql_runner import SqlNotAllowedError, check_read_only

from .models import Glossary, GlossaryTerm

_COLUMN_REF = re.compile(r"`?(\w+)`?\.`?(\w+)`?\.`?(\w+)`?")


class SqlExecutor(Protocol):
    def execute(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = ...,
        max_rows: Optional[int] = ...,
    ) -> pd.DataFrame: ...


@dataclass(frozen=True)
class GlossaryIssue:
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


def check_offline(glossary: Glossary) -> List[GlossaryIssue]:
    issues: List[GlossaryIssue] = []
    for i, example in enumerate(glossary.examples, 1):
        try:
            check_read_only(example.sql)
        except SqlNotAllowedError as exc:
            issues.append(GlossaryIssue(_example_label(i, example.question), str(exc)))
    for term in glossary.terms:
        if term.sql and not term.tables:
            issues.append(
                GlossaryIssue(
                    f"term {term.term!r}",
                    "list the tables its SQL reads under 'tables' so it can be checked",
                )
            )
    for join in glossary.joins:
        if len(_COLUMN_REF.findall(join.condition)) < 2:
            issues.append(
                GlossaryIssue(
                    f"join {join.condition!r}",
                    "write both sides as database.table.column",
                )
            )
    return issues


def check_against_database(
    glossary: Glossary, runner: SqlExecutor
) -> List[GlossaryIssue]:
    """Check table/column names and ``EXPLAIN`` every SQL snippet.

    ``runner`` needs SELECT on the referenced tables and on
    ``information_schema`` (any :class:`StarRocksRunner` works).
    """
    issues: List[GlossaryIssue] = []
    databases = sorted(_referenced_databases(glossary))
    tables, columns = _load_names(runner, databases) if databases else (set(), set())

    for term in glossary.terms:
        for table in term.tables:
            if _key(table) not in tables:
                issues.append(
                    GlossaryIssue(
                        f"term {term.term!r}", f"table {table} does not exist"
                    )
                )
    for join in glossary.joins:
        where = f"join {join.condition!r}"
        for ref in _COLUMN_REF.findall(join.condition):
            name = ".".join(ref)
            table = ".".join(ref[:2])
            if table.lower() not in tables:
                issues.append(GlossaryIssue(where, f"table {table} does not exist"))
            elif name.lower() not in columns:
                issues.append(GlossaryIssue(where, f"column {name} does not exist"))

    for term in glossary.terms:
        if term.sql and term.tables and all(_key(t) in tables for t in term.tables):
            error = _explain(runner, _term_query(term))
            if error:
                issues.append(
                    GlossaryIssue(f"term {term.term!r}", f"SQL fails: {error}")
                )
    for i, example in enumerate(glossary.examples, 1):
        try:
            check_read_only(example.sql)
        except SqlNotAllowedError:
            continue  # reported by check_offline
        error = _explain(runner, example.sql)
        if error:
            issues.append(
                GlossaryIssue(
                    _example_label(i, example.question), f"SQL fails: {error}"
                )
            )
    return issues


def _term_query(term: GlossaryTerm) -> str:
    source = ", ".join(_quote_table(t) for t in term.tables)
    if term.kind == "filter":
        return f"SELECT 1 FROM {source} WHERE {term.sql}"
    return f"SELECT {term.sql} FROM {source}"


def _explain(runner: SqlExecutor, sql: str) -> Optional[str]:
    try:
        runner.execute(f"EXPLAIN {sql.strip().rstrip(';')}", None, None)
    except Exception as exc:
        text = str(exc).strip().splitlines()
        return text[0] if text else type(exc).__name__
    return None


def _load_names(
    runner: SqlExecutor, databases: Sequence[str]
) -> Tuple[Set[str], Set[str]]:
    placeholders = ", ".join(["%s"] * len(databases))
    df = runner.execute(
        "SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME FROM information_schema.columns "
        f"WHERE TABLE_SCHEMA IN ({placeholders})",
        list(databases),
        None,
    )
    tables: Set[str] = set()
    columns: Set[str] = set()
    for schema, table, column in df.values.tolist():
        tables.add(f"{schema}.{table}".lower())
        columns.add(f"{schema}.{table}.{column}".lower())
    return tables, columns


def _referenced_databases(glossary: Glossary) -> Set[str]:
    names: Set[str] = set()
    for term in glossary.terms:
        names.update(_key(t).split(".")[0] for t in term.tables if "." in t)
    for join in glossary.joins:
        names.update(ref[0] for ref in _COLUMN_REF.findall(join.condition))
    return names


def _key(table: str) -> str:
    return table.replace("`", "").strip().lower()


def _quote_table(table: str) -> str:
    return ".".join(f"`{part}`" for part in table.replace("`", "").strip().split("."))


def _example_label(index: int, question: str) -> str:
    short = question if len(question) <= 60 else question[:57] + "..."
    return f"example {index} ({short!r})"
