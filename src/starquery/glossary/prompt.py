"""
Putting the glossary in front of the model.

A glossary that fits in ``max_prompt_chars`` goes into the system prompt whole
(:func:`glossary_prompt_section`); the prompt stays byte-identical between
requests, so it is cached. A larger one is matched against each question and
only the relevant entries are attached to that user message
(:class:`GlossaryContextEnhancer`). The attachment is computed from the
message text alone, so rebuilding the conversation for the next request
produces the same bytes and the prompt cache still holds.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

from starquery.core import trace
from starquery.core.enhancer import LlmContextEnhancer
from starquery.core.enhancer.base import append_to_user_messages, user_message_texts

from .models import Glossary, GlossaryExample, GlossaryTerm

if TYPE_CHECKING:
    from starquery.capabilities.agent_memory import TextEmbedder
    from starquery.core.llm import LlmMessage
    from starquery.core.user import User

logger = logging.getLogger(__name__)

DEFAULT_MAX_PROMPT_CHARS = 12_000
CONTEXT_HEADING = "Glossary entries for this question"

_GLOSSARY_HEADING = (
    "Business glossary. These definitions are authoritative: when a question uses "
    "one of these terms or synonyms, use its definition and SQL instead of guessing "
    "from column names."
)


# ------------------------------------------------------------------- render


def render_term(term: GlossaryTerm) -> str:
    head = f"- {term.term}"
    if term.synonyms:
        head += f" (also: {', '.join(term.synonyms)})"
    if term.kind:
        head += f" [{term.kind}]"
    lines = [f"{head}: {_one_line(term.definition)}"]
    if term.sql:
        lines.append(f"  SQL: {_one_line(term.sql)}")
    if term.tables:
        lines.append(f"  Tables: {', '.join(term.tables)}")
    return "\n".join(lines)


def render_example(example: GlossaryExample) -> str:
    lines = [f"Q: {_one_line(example.question)}", f"SQL: {example.sql.strip()}"]
    if example.notes:
        lines.append(f"Note: {_one_line(example.notes)}")
    return "\n".join(lines)


def render_glossary(glossary: Glossary) -> str:
    """The whole glossary as prompt text."""
    out = [_GLOSSARY_HEADING]
    if glossary.instructions:
        out += ["", "House rules:", glossary.instructions.strip()]
    if glossary.terms:
        out += ["", "Terms:"] + [render_term(t) for t in glossary.terms]
    if glossary.joins:
        out += ["", "Join paths (use these keys):"]
        for join in glossary.joins:
            line = f"- {_one_line(join.condition)}"
            if join.note:
                line += f"  -- {_one_line(join.note)}"
            out.append(line)
    if glossary.examples:
        out += ["", "Trusted examples:"]
        for example in glossary.examples:
            out += ["", render_example(example)]
    return "\n".join(out)


def fits_prompt(
    glossary: Glossary, max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS
) -> bool:
    return len(render_glossary(glossary)) <= max_prompt_chars


def glossary_prompt_section(
    glossary: Optional[Glossary], max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS
) -> Optional[str]:
    """System-prompt text for the glossary.

    The whole glossary when it fits; otherwise the house rules and join paths
    (which apply to every question) plus a note that matching terms and
    examples are attached to each question.
    """
    if glossary is None or glossary.is_empty:
        return None
    full = render_glossary(glossary)
    if len(full) <= max_prompt_chars:
        return full
    out = [
        _GLOSSARY_HEADING,
        "",
        f"The glossary defines {len(glossary.terms)} terms and "
        f"{len(glossary.examples)} trusted examples. The ones that match a question "
        f"are attached to that question under '{CONTEXT_HEADING}'.",
    ]
    if glossary.instructions:
        out += ["", "House rules:", glossary.instructions.strip()]
    if glossary.joins:
        out += ["", "Join paths (use these keys):"]
        out += [
            f"- {_one_line(j.condition)}"
            + (f"  -- {_one_line(j.note)}" if j.note else "")
            for j in glossary.joins
        ]
    return "\n".join(out)


# -------------------------------------------------------------------- match


@dataclass
class GlossaryMatch:
    terms: List[GlossaryTerm] = field(default_factory=list)
    examples: List[GlossaryExample] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.terms or self.examples)

    def render(self) -> str:
        out = [f"{CONTEXT_HEADING}:"]
        out += [render_term(t) for t in self.terms]
        for example in self.examples:
            out += ["", "Trusted example:", render_example(example)]
        return "\n".join(out)


class GlossaryMatcher:
    """Finds the glossary terms and examples relevant to a question.

    A term matches when its name or a synonym appears in the question as whole
    words (singular or plural). With an ``embedder``, terms and examples whose
    meaning is close to the question match too, which catches paraphrases the
    synonyms don't list.

    Args:
        glossary: The glossary to search.
        embedder: Optional; enables matching by meaning.
        min_similarity: Cosine similarity needed for a match by meaning.
        max_terms: Most terms returned.
        max_examples: Most examples returned.
    """

    def __init__(
        self,
        glossary: Glossary,
        embedder: Optional["TextEmbedder"] = None,
        *,
        min_similarity: float = 0.35,
        max_terms: int = 8,
        max_examples: int = 3,
    ):
        self.glossary = glossary
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.max_terms = max_terms
        self.max_examples = max_examples
        self._patterns = [
            (term, [_phrase_pattern(name) for name in term.names])
            for term in glossary.terms
        ]
        self._term_vectors: Optional[List[List[float]]] = None
        self._example_vectors: Optional[List[List[float]]] = None
        self._index_lock = asyncio.Lock()
        self._cache: Dict[str, GlossaryMatch] = {}

    async def match(self, question: str) -> GlossaryMatch:
        if question in self._cache:
            return self._cache[question]
        result = await self._match(question)
        if len(self._cache) > 2048:
            self._cache.clear()
        self._cache[question] = result
        return result

    async def _match(self, question: str) -> GlossaryMatch:
        text = _normalize(question)
        terms = [
            term
            for term, patterns in self._patterns
            if any(p.search(text) for p in patterns)
        ][: self.max_terms]
        examples = self._lexical_examples(text)

        if self.embedder is not None:
            try:
                semantic_terms, semantic_examples = await self._semantic(question)
            except Exception:
                logger.warning("Glossary matching by meaning failed", exc_info=True)
            else:
                for term in semantic_terms:
                    if len(terms) >= self.max_terms:
                        break
                    if term not in terms:
                        terms.append(term)
                examples = _merge(semantic_examples, examples, self.max_examples)
        return GlossaryMatch(terms=terms, examples=examples)

    def _lexical_examples(self, text: str) -> List[GlossaryExample]:
        words = _content_words(text)
        if not words:
            return []
        scored: List[Tuple[float, int]] = []
        for i, example in enumerate(self.glossary.examples):
            other = _content_words(_normalize(example.question))
            if not other:
                continue
            overlap = len(words & other) / len(words | other)
            if overlap >= 0.5:
                scored.append((overlap, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.glossary.examples[i] for _, i in scored[: self.max_examples]]

    async def _semantic(
        self, question: str
    ) -> Tuple[List[GlossaryTerm], List[GlossaryExample]]:
        assert self.embedder is not None
        await self._ensure_index()
        assert self._term_vectors is not None and self._example_vectors is not None
        (query,) = await self.embedder.embed([question])

        def best(vectors: List[List[float]], limit: int) -> List[int]:
            scored = [(_cosine(query, v), i) for i, v in enumerate(vectors)]
            scored = [s for s in scored if s[0] >= self.min_similarity]
            scored.sort(key=lambda s: (-s[0], s[1]))
            return [i for _, i in scored[:limit]]

        return (
            [self.glossary.terms[i] for i in best(self._term_vectors, self.max_terms)],
            [
                self.glossary.examples[i]
                for i in best(self._example_vectors, self.max_examples)
            ],
        )

    async def _ensure_index(self) -> None:
        if self._term_vectors is not None:
            return
        assert self.embedder is not None
        async with self._index_lock:
            if self._term_vectors is not None:
                return
            term_docs = [
                f"{t.term}; {', '.join(t.synonyms)}; {t.definition}"
                for t in self.glossary.terms
            ]
            example_docs = [e.question for e in self.glossary.examples]
            vectors = (
                await self.embedder.embed(term_docs + example_docs)
                if term_docs or example_docs
                else []
            )
            self._example_vectors = vectors[len(term_docs) :]
            self._term_vectors = vectors[: len(term_docs)]


# ----------------------------------------------------------------- enhancer


class GlossaryContextEnhancer(LlmContextEnhancer):
    """Attach matching glossary entries to each user message.

    Does nothing when the whole glossary fits in the system prompt (see
    :func:`glossary_prompt_section`); otherwise appends the entries that
    match each user message to that message. Wraps another enhancer (usually
    ``DefaultLlmContextEnhancer`` for agent memory) and runs it first.
    """

    def __init__(
        self,
        glossary: Glossary,
        inner: Optional[LlmContextEnhancer] = None,
        embedder: Optional["TextEmbedder"] = None,
        *,
        max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
        matcher: Optional[GlossaryMatcher] = None,
    ):
        self.glossary = glossary
        self.inner = inner
        self.in_system_prompt = fits_prompt(glossary, max_prompt_chars)
        self.matcher = matcher or GlossaryMatcher(glossary, embedder)

    async def enhance_system_prompt(
        self, system_prompt: str, user_message: str, user: "User"
    ) -> str:
        if self.inner is None:
            return system_prompt
        return await self.inner.enhance_system_prompt(system_prompt, user_message, user)

    async def enhance_user_messages(
        self, messages: List["LlmMessage"], user: "User"
    ) -> List["LlmMessage"]:
        # Match on the user's own words, not on context inner enhancers add.
        originals = user_message_texts(messages)
        if self.inner is not None:
            messages = await self.inner.enhance_user_messages(messages, user)
        latest = max(originals) if originals else None
        if self.in_system_prompt:
            trace.emit(
                "glossary",
                once_key="glossary",
                mode="system_prompt",
                terms=len(self.glossary.terms),
                examples=len(self.glossary.examples),
            )
            return messages
        blocks: Dict[int, str] = {}
        for i, text in originals.items():
            found = await self.matcher.match(text)
            if i == latest:
                trace.emit(
                    "glossary",
                    once_key="glossary",
                    mode="per_question",
                    terms=[t.term for t in found.terms],
                    examples=[e.question for e in found.examples],
                )
            if found:
                blocks[i] = found.render()
        return append_to_user_messages(messages, blocks)


# ------------------------------------------------------------------ helpers

_STOPWORDS = {
    "a", "an", "and", "are", "by", "for", "from", "how", "in", "is", "last",
    "many", "me", "much", "of", "on", "or", "per", "show", "the", "this", "to",
    "was", "were", "what", "which", "who", "with",
}  # fmt: skip


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def _phrase_pattern(phrase: str) -> "re.Pattern[str]":
    words = _normalize(phrase).split()
    if not words:
        return re.compile(r"(?!x)x")
    last = re.escape(words[-1])
    last = (
        last[:-1] + "s?" if last.endswith("s") and len(last) > 3 else last + "(?:s|es)?"
    )
    body = r"\s+".join([re.escape(w) for w in words[:-1]] + [last])
    return re.compile(rf"(?:^|\s){body}(?:$|\s)")


def _content_words(text: str) -> Set[str]:
    return {w for w in text.split() if w not in _STOPWORDS and len(w) > 1}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _merge(
    first: List[GlossaryExample], second: List[GlossaryExample], limit: int
) -> List[GlossaryExample]:
    out: List[GlossaryExample] = []
    for example in first + second:
        if example not in out:
            out.append(example)
    return out[:limit]


def _one_line(text: str) -> str:
    return " ".join(text.split())
