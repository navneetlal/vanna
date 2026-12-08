"""
User feedback on answers: the only way a query is saved to agent memory.

The model no longer decides which of its own queries were correct. When a
user rates an answer up, the query that produced it is saved as an approved
question -> SQL pair, which :class:`~starquery.core.enhancer.PastQueriesContextEnhancer`
then shows the model for similar questions.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Iterable, List, Literal, Optional, Tuple

from pydantic import BaseModel

from . import trace
from .storage import Message
from .tool import ToolContext

if TYPE_CHECKING:
    from .agent import Agent
    from .user import User

Rating = Literal["up", "down"]

_ANSWERING_KEYWORDS = ("SELECT", "WITH")


class FeedbackOutcome(BaseModel):
    """What happened to a rating."""

    rating: Rating
    saved: bool
    question: Optional[str] = None
    sql: Optional[str] = None
    reason: str


class ConversationNotFound(LookupError):
    """The conversation does not exist or belongs to another user."""


def latest_answer_query(
    messages: List[Message], tool_name: str = "run_sql"
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(question, sql)`` for the latest question in a conversation.

    ``sql`` is the last ``SELECT``/``WITH`` query that ``tool_name`` ran
    successfully after that question, or ``None`` if there was none.
    """
    last_user = None
    for i, message in enumerate(messages):
        if message.role == "user":
            last_user = i
    if last_user is None:
        return None, None
    question = messages[last_user].content

    pending = {}
    sql: Optional[str] = None
    for message in messages[last_user + 1 :]:
        if message.role == "assistant":
            for call in message.tool_calls or []:
                candidate = call.arguments.get("sql")
                if call.name == tool_name and isinstance(candidate, str):
                    pending[call.id] = candidate
        elif message.role == "tool" and message.tool_call_id in pending:
            candidate = pending[message.tool_call_id]
            if message.metadata.get("success") is True and _answers(candidate):
                sql = candidate.strip()
    return question, sql


def _answers(sql: str) -> bool:
    words = sql.lstrip(" \t\r\n(").split(None, 1)
    return bool(words) and words[0].upper() in _ANSWERING_KEYWORDS


def _in_groups(user: "User", groups: Iterable[str]) -> bool:
    return bool(set(user.group_memberships) & set(groups))


async def record_feedback(
    agent: "Agent",
    user: "User",
    conversation_id: str,
    rating: Rating,
    *,
    comment: Optional[str] = None,
    approver_groups: Optional[Iterable[str]] = None,
    tool_name: str = "run_sql",
) -> FeedbackOutcome:
    """Record a user's rating of the latest answer in a conversation.

    An ``up`` rating saves the query that answered the latest question to
    ``agent.agent_memory``, unless ``approver_groups`` is given and the user
    is in none of them. A ``down`` rating saves nothing. Every rating is
    written to the trace.

    Raises:
        ConversationNotFound: no such conversation for this user.
    """
    conversation = await agent.conversation_store.get_conversation(
        conversation_id, user
    )
    if conversation is None:
        raise ConversationNotFound(conversation_id)
    question, sql = latest_answer_query(conversation.messages, tool_name)

    saved = False
    if question is None:
        reason = "The conversation has no question yet."
    elif rating == "down":
        reason = "Rated down; nothing saved."
    elif sql is None:
        reason = (
            "The latest answer ran no successful query, so there is nothing to save."
        )
    elif approver_groups is not None and not _in_groups(user, approver_groups):
        reason = "Recorded. Only approvers' ratings save queries for reuse."
    else:
        await agent.agent_memory.save_tool_usage(
            question=question,
            tool_name=tool_name,
            args={"sql": sql},
            context=ToolContext(
                user=user,
                conversation_id=conversation_id,
                request_id=str(uuid.uuid4()),
                agent_memory=agent.agent_memory,
            ),
            success=True,
            metadata={
                "approved_by": user.id,
                "conversation_id": conversation_id,
                "comment": comment,
            },
        )
        saved = True
        reason = "Saved; similar questions will be shown this query."

    trace.emit(
        "feedback",
        conversation_id=conversation_id,
        user_id=user.id,
        rating=rating,
        saved=saved,
        question=question,
        sql=sql,
        comment=comment,
        reason=reason,
    )
    return FeedbackOutcome(
        rating=rating, saved=saved, question=question, sql=sql, reason=reason
    )
