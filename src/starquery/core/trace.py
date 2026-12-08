"""
Per-question trace: what context the model was given and what SQL it ran.

Every event is one JSON line on the ``starquery.trace`` logger at INFO, tagged
with the conversation id, request id and user id of the question being
answered. Nothing is emitted unless that logger is enabled, e.g.::

    logging.getLogger("starquery.trace").setLevel(logging.INFO)

or ``enable_trace_logging()``. Events:

``question``      the user's question
``memory_notes``  text memories added to the system prompt, with scores
``past_queries``  approved question -> SQL pairs added to the question
``glossary``      glossary terms and examples added to the question
``sql``           each query run: SQL, success, rows, rows shown, duration
``feedback``      a user's rating of an answer, and whether it was saved

The trace holds questions and SQL text, never result rows.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Set

TRACE_LOGGER_NAME = "starquery.trace"
trace_logger = logging.getLogger(TRACE_LOGGER_NAME)


@dataclass
class _Scope:
    conversation_id: str
    request_id: str
    user_id: str
    emitted: Set[str] = field(default_factory=set)


# Set by the agent at the start of each question. Each HTTP request runs in
# its own task, so a scope never leaks into another request.
_scope: ContextVar[Optional[_Scope]] = ContextVar("starquery_trace", default=None)


def begin_question(
    *, conversation_id: str, request_id: str, user_id: str, question: str
) -> None:
    """Start the trace scope for one question and emit its ``question`` event."""
    _scope.set(_Scope(conversation_id, request_id, user_id))
    emit("question", question=question)


def emit(event: str, *, once_key: Optional[str] = None, **fields: Any) -> None:
    """Emit one trace event.

    Args:
        event: Event name.
        once_key: Emit at most once per question for this key. Enhancers run
            before every LLM call in a turn, so they pass one.
        **fields: Event data. ``conversation_id``, ``request_id`` and
            ``user_id`` override the current scope's ids.
    """
    if not trace_logger.isEnabledFor(logging.INFO):
        return
    scope = _scope.get()
    if once_key is not None and scope is not None:
        if once_key in scope.emitted:
            return
        scope.emitted.add(once_key)
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        "conversation_id": scope.conversation_id if scope else None,
        "request_id": scope.request_id if scope else None,
        "user_id": scope.user_id if scope else None,
    }
    record.update(fields)
    try:
        line = json.dumps(record, default=str, ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover - default=str covers it
        line = json.dumps({"event": event, "error": "unserializable trace fields"})
    trace_logger.info(line)


class _TraceHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """The handler ``enable_trace_logging`` adds, so it can find it again."""


def enable_trace_logging(stream: Any = None) -> logging.Handler:
    """Print trace events as JSON lines to ``stream`` (default stderr).

    Calling it again reuses the handler it added. Returns the handler, so
    callers can remove it again.
    """
    for existing in trace_logger.handlers:
        if isinstance(existing, _TraceHandler):
            return existing
    handler = _TraceHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    trace_logger.addHandler(handler)
    trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False
    return handler
