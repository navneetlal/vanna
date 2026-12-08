"""
Text embedding interface used by vector-backed agent memories.
"""

from __future__ import annotations

from typing import List, Protocol, Sequence, runtime_checkable


@runtime_checkable
class TextEmbedder(Protocol):
    """Turns text into fixed-length vectors.

    ``name`` identifies the embedding space (model and dimensions). Memories
    record it so vectors from different models are never compared.
    """

    @property
    def name(self) -> str: ...

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one vector per input text, in input order."""
        ...
