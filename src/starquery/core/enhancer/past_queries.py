"""
Attach approved queries for similar questions to each question.

The model used to see past question -> SQL pairs only if it chose to call
``search_saved_correct_tool_uses``. This enhancer looks them up itself for
every question, so they are always in front of the model when they exist.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .. import trace
from .base import LlmContextEnhancer, append_to_user_messages, user_message_texts

if TYPE_CHECKING:
    from ...capabilities.agent_memory import AgentMemory, ToolMemorySearchResult
    from ..llm.models import LlmMessage
    from ..tool import ToolContext
    from ..user.models import User

logger = logging.getLogger(__name__)

PAST_QUERIES_HEADING = (
    "Approved queries for similar questions (a user confirmed each answer was "
    "right; adapt them to this question rather than copying them)"
)


class PastQueriesContextEnhancer(LlmContextEnhancer):
    """Append approved question -> SQL pairs similar to each user message.

    Runs ``inner`` first (for example ``DefaultLlmContextEnhancer`` for memory
    notes, or nothing) and then appends to each user message the saved
    ``tool_name`` usages whose question is similar to it.

    Results are cached per message text, so a question's context does not
    change between the LLM calls of a turn or on later turns; that keeps the
    prompt cache warm. A newly approved query shows up for new questions, and
    for repeats of an old question after a restart.

    Args:
        agent_memory: Where approved queries are stored.
        inner: Enhancer to run first.
        limit: Most queries attached to one question.
        min_similarity: Lowest question-to-question similarity attached.
            For OpenAI embeddings, paraphrases score about 0.7-0.95 and
            related questions 0.5-0.7.
        tool_name: Saved tool whose ``sql`` argument is shown.
    """

    def __init__(
        self,
        agent_memory: "AgentMemory",
        inner: Optional[LlmContextEnhancer] = None,
        *,
        limit: int = 3,
        min_similarity: float = 0.6,
        tool_name: str = "run_sql",
        max_cache_entries: int = 2048,
    ):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.agent_memory = agent_memory
        self.inner = inner
        self.limit = limit
        self.min_similarity = min_similarity
        self.tool_name = tool_name
        self.max_cache_entries = max_cache_entries
        self._cache: Dict[str, List[Tuple[str, str, float, Optional[str]]]] = {}

    async def enhance_system_prompt(
        self, system_prompt: str, user_message: str, user: "User"
    ) -> str:
        if self.inner is None:
            return system_prompt
        return await self.inner.enhance_system_prompt(system_prompt, user_message, user)

    async def enhance_user_messages(
        self, messages: List["LlmMessage"], user: "User"
    ) -> List["LlmMessage"]:
        originals = user_message_texts(messages)
        if self.inner is not None:
            messages = await self.inner.enhance_user_messages(messages, user)
        latest = max(originals) if originals else None
        blocks: Dict[int, str] = {}
        for i, text in originals.items():
            found = await self._find(text, user)
            if i == latest:
                trace.emit(
                    "past_queries",
                    once_key="past_queries",
                    queries=[
                        {"id": mid, "score": round(score, 3), "question": q}
                        for q, _, score, mid in found
                    ],
                )
            if found:
                blocks[i] = render_past_queries([(q, sql) for q, sql, _, _ in found])
        return append_to_user_messages(messages, blocks)

    async def _find(
        self, question: str, user: "User"
    ) -> List[Tuple[str, str, float, Optional[str]]]:
        cached = self._cache.get(question)
        if cached is not None:
            return cached
        try:
            results = await self.agent_memory.search_similar_usage(
                question,
                self._context(user),
                # Ask for extra rows: duplicates and non-SQL usages are dropped.
                limit=self.limit * 3,
                similarity_threshold=self.min_similarity,
                tool_name_filter=self.tool_name,
            )
        except Exception as e:
            # Not cached: the next call retries.
            logger.warning("Searching approved queries failed: %s", e)
            return []
        found = _distinct_sql(results, self.limit)
        if len(self._cache) >= self.max_cache_entries:
            self._cache.clear()
        self._cache[question] = found
        return found

    def _context(self, user: "User") -> "ToolContext":
        from ..tool import ToolContext  # runtime import avoids a cycle

        return ToolContext(
            user=user,
            conversation_id="past-queries",
            request_id=str(uuid.uuid4()),
            agent_memory=self.agent_memory,
        )


def _distinct_sql(
    results: List["ToolMemorySearchResult"], limit: int
) -> List[Tuple[str, str, float, Optional[str]]]:
    """Best-scoring first, one entry per distinct SQL text."""
    seen = set()
    out: List[Tuple[str, str, float, Optional[str]]] = []
    for r in sorted(results, key=lambda r: -r.similarity_score):
        sql = r.memory.args.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            continue
        key = " ".join(sql.split()).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            (r.memory.question, sql.strip(), r.similarity_score, r.memory.memory_id)
        )
        if len(out) >= limit:
            break
    return out


def render_past_queries(pairs: List[Tuple[str, str]]) -> str:
    """Render question -> SQL pairs as the block attached to a question."""
    lines = [f"{PAST_QUERIES_HEADING}:"]
    for question, sql in pairs:
        lines += ["", f"Q: {question}", "SQL:", sql]
    return "\n".join(lines)
