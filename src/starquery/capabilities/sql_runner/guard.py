"""
Read-only SQL guard.

Rejects anything that is not a single read-only statement before it reaches the
database. This is defence in depth: the database user the runner connects as
should itself only have SELECT privileges.

Allowed:
    SELECT ..., WITH ... SELECT ..., (SELECT ...) UNION (SELECT ...),
    SHOW ..., DESC/DESCRIBE ..., EXPLAIN <read-only statement>

Rejected:
    more than one statement, DML/DDL (INSERT, UPDATE, DELETE, CREATE, DROP,
    ALTER, TRUNCATE, ...), SET/USE/GRANT/KILL, SELECT ... INTO OUTFILE, and
    EXPLAIN ANALYZE (it executes the statement).
"""

from __future__ import annotations

from typing import List, Optional

import sqlparse
from sqlparse import tokens as ttypes
from sqlparse.sql import Parenthesis, Statement, Token


class SqlNotAllowedError(ValueError):
    """Raised when SQL is rejected by the read-only guard."""


_ALWAYS_READ_ONLY = {"SHOW", "DESC", "DESCRIBE"}
_EXPLAIN_MODIFIERS = {"VERBOSE", "COSTS", "LOGICAL", "FORMAT", "PLAN"}
_FORBIDDEN_WORDS = {"OUTFILE", "DUMPFILE"}


def check_read_only(sql: str) -> None:
    """Raise SqlNotAllowedError unless ``sql`` is one read-only statement."""
    statements = [
        s
        for s in sqlparse.parse(sql)
        if _first_token(s) is not None
        and sqlparse.format(str(s), strip_comments=True).strip(" \t\r\n;")
    ]
    if not statements:
        raise SqlNotAllowedError("SQL is empty.")
    if len(statements) > 1:
        raise SqlNotAllowedError(
            f"Only one statement per call is allowed; got {len(statements)}."
        )
    _check_statement(statements[0])


def is_read_only(sql: str) -> bool:
    """Return True if ``sql`` passes :func:`check_read_only`."""
    try:
        check_read_only(sql)
    except SqlNotAllowedError:
        return False
    return True


def _first_token(stmt: Statement) -> Optional[Token]:
    first: Optional[Token] = stmt.token_first(skip_cm=True, skip_ws=True)  # type: ignore[no-untyped-call]
    return first


def _words(stmt: Statement) -> List[str]:
    """Upper-cased keyword/name tokens, ignoring comments, strings and quoting."""
    return [
        tok.value.upper()
        for tok in stmt.flatten()  # type: ignore[no-untyped-call]
        if tok.ttype in ttypes.Keyword or tok.ttype in ttypes.Name
    ]


def _check_statement(stmt: Statement) -> None:
    forbidden = _FORBIDDEN_WORDS.intersection(_words(stmt))
    if forbidden:
        raise SqlNotAllowedError(
            f"Writing query output to files is not allowed ({', '.join(sorted(forbidden))})."
        )

    first = _first_token(stmt)
    assert first is not None

    if isinstance(first, Parenthesis):
        # (SELECT ...) [UNION (SELECT ...)] -- check what is inside the first group
        inner = first.value[1:-1]
        _check_statement(sqlparse.parse(inner)[0])
        return

    keyword = first.normalized.upper()

    if keyword in _ALWAYS_READ_ONLY:
        return

    if keyword == "EXPLAIN":
        _check_explain(stmt)
        return

    # get_type() resolves WITH ... <DML> to the DML keyword
    stmt_type: str = stmt.get_type()  # type: ignore[no-untyped-call]
    if stmt_type != "SELECT":
        shown = stmt_type if stmt_type != "UNKNOWN" else keyword
        raise SqlNotAllowedError(
            f"Only read-only queries are allowed (SELECT, WITH, SHOW, DESCRIBE, "
            f"EXPLAIN); got {shown}."
        )


def _check_explain(stmt: Statement) -> None:
    tokens = [
        t for t in stmt.tokens if not t.is_whitespace and t.ttype not in ttypes.Comment
    ]
    # tokens[0] is EXPLAIN; skip modifiers to find the explained statement
    idx = 1
    while idx < len(tokens) and tokens[idx].normalized.upper() in _EXPLAIN_MODIFIERS:
        idx += 1
    if idx < len(tokens) and tokens[idx].normalized.upper() == "ANALYZE":
        raise SqlNotAllowedError(
            "EXPLAIN ANALYZE executes the statement and is not allowed."
        )
    if idx >= len(tokens):
        raise SqlNotAllowedError("EXPLAIN needs a statement to explain.")
    start = stmt.tokens.index(tokens[idx])
    check_read_only("".join(str(t) for t in stmt.tokens[start:]))
