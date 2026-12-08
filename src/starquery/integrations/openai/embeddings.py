"""
OpenAI-compatible embeddings, for vector-backed agent memory.

Works against api.openai.com or any gateway that serves the OpenAI embeddings
API. For the Bifrost gateway, point ``base_url`` (or ``OPENAI_BASE_URL``) at
``<bifrost-url>/openai``.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class OpenAIEmbedder:
    """:class:`~starquery.capabilities.agent_memory.TextEmbedder` over the OpenAI API.

    Args:
        model: Embedding model. Defaults to ``EMBEDDING_MODEL`` or
            ``text-embedding-3-small``.
        api_key: Defaults to ``OPENAI_API_KEY`` (read by the SDK).
        base_url: Defaults to ``OPENAI_BASE_URL`` (read by the SDK).
        dimensions: Optional output size, for models that support shortening.
        client: An existing ``openai.AsyncOpenAI`` client to use instead.
        **client_kwargs: Passed to ``openai.AsyncOpenAI``.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dimensions: Optional[int] = None,
        client: Any = None,
        **client_kwargs: Any,
    ):
        self.model: str = (
            model or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        )
        self.dimensions = dimensions
        if client is None:
            import openai

            client = openai.AsyncOpenAI(
                api_key=api_key, base_url=base_url, **client_kwargs
            )
        self._client = client

    @property
    def name(self) -> str:
        return f"{self.model}:{self.dimensions}" if self.dimensions else self.model

    async def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        extra = {"dimensions": self.dimensions} if self.dimensions else {}
        response = await self._client.embeddings.create(
            model=self.model, input=list(texts), **extra
        )
        data = sorted(response.data, key=lambda item: item.index)
        return [[float(x) for x in item.embedding] for item in data]
