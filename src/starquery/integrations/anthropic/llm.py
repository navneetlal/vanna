"""
Anthropic LLM service implementation.

Implements the LlmService interface on the Anthropic Messages API using the
async client, so a slow model call never blocks the server's event loop.

Behaviour on current Claude models (Opus 5.5 / Sonnet 5.5 / Haiku 5.5 and the
other adaptive-thinking models):

* Thinking is adaptive (always on for Opus 5.5); ``effort`` controls depth.
* Raw response content blocks - including ``thinking`` blocks - are returned in
  ``LlmResponse.metadata["anthropic_content"]`` and replayed verbatim on the
  next request, as the API requires for tool-use loops. If the history changed
  in a way that invalidates a block, the request asks the API to drop it
  (``prefix_mismatch_behavior: "drop_block"``) instead of failing with a 400.
* Classifier refusals (``stop_reason == "refusal"``) are retried server-side on
  the model Anthropic recommends (``fallbacks: "default"``) where supported.
* The prompt (tools + system + history) is cached with automatic prompt caching.
* Sampling parameters (``temperature`` etc.) are not sent: current models and
  API versions reject them. ``LlmRequest.temperature`` is ignored here.
"""

from __future__ import annotations

import logging
import os
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from starquery.core.llm import (
    LlmService,
    LlmRequest,
    LlmResponse,
    LlmStreamChunk,
)
from starquery.core.tool import ToolCall, ToolSchema

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 16000  # non-streaming: stays under SDK HTTP timeouts
DEFAULT_STREAM_MAX_TOKENS = 64000

# Metadata key under which raw Anthropic content blocks travel through the agent
CONTENT_METADATA_KEY = "anthropic_content"

_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Models that take adaptive thinking + output_config.effort.
_ADAPTIVE_MODEL_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
)
# Models that accept server-side refusal fallbacks with fallbacks="default".
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}

# Block types dropped from before a mid-output fallback boundary when replaying
_PRE_FALLBACK_DROP = {"thinking", "redacted_thinking", "tool_use"}


def _base_model_id(model: str) -> str:
    """Strip platform prefixes such as ``anthropic.`` / ``us.anthropic.``."""
    return model.rsplit("anthropic.", 1)[-1]


class AnthropicLlmService(LlmService):
    """Anthropic Messages-backed LLM service.

    Args:
        model: Model ID. Defaults to ``ANTHROPIC_MODEL`` or ``claude-opus-5-5``.
        api_key: API key; falls back to the SDK's credential resolution
            (``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``, ``ant auth login``).
        base_url: Optional base URL; ``ANTHROPIC_BASE_URL`` if unset.
        effort: ``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``. Defaults to
            ``ANTHROPIC_EFFORT`` or ``medium``. Only sent to models that support it.
        max_tokens: Default output cap when the request does not set one
            (16000 non-streaming, 64000 streaming). Thinking counts toward it.
        refusal_fallback: Retry classifier refusals on Anthropic's recommended
            fallback model (server-side). Only applied to models that support it.
        prompt_caching: Enable automatic prompt caching (default True).
        extra_client_kwargs: Extra kwargs forwarded to ``anthropic.AsyncAnthropic()``.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        refusal_fallback: bool = True,
        prompt_caching: bool = True,
        **extra_client_kwargs: Any,
    ) -> None:
        try:
            import anthropic
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "anthropic package is required. Install with: pip install 'starquery[anthropic]'"
            ) from e

        self.model: str = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL
        self.effort: Optional[str] = (
            effort or os.getenv("ANTHROPIC_EFFORT") or DEFAULT_EFFORT
        )
        self.max_tokens = max_tokens
        self.refusal_fallback = refusal_fallback
        self.prompt_caching = prompt_caching

        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        base_url = base_url or os.getenv("ANTHROPIC_BASE_URL")

        client_kwargs: Dict[str, Any] = {**extra_client_kwargs}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = anthropic.AsyncAnthropic(**client_kwargs)

    @property
    def _is_adaptive_model(self) -> bool:
        return _base_model_id(self.model).startswith(_ADAPTIVE_MODEL_PREFIXES)

    @property
    def _supports_fallback(self) -> bool:
        return _base_model_id(self.model) in _FALLBACK_MODELS

    async def send_request(self, request: LlmRequest) -> LlmResponse:
        """Send a non-streaming request to Anthropic and return the response."""
        payload = self._build_payload(request, stream=False)
        resp = await self._client.beta.messages.create(**payload)
        logger.debug("Anthropic response id=%s stop=%s", resp.id, resp.stop_reason)
        return self._to_llm_response(resp)

    async def stream_request(
        self, request: LlmRequest
    ) -> AsyncGenerator[LlmStreamChunk, None]:
        """Stream a request to Anthropic.

        Yields text chunks as they arrive, then one final chunk carrying the
        tool calls, finish reason and raw content blocks.
        """
        payload = self._build_payload(request, stream=True)

        async with self._client.beta.messages.stream(**payload) as stream:
            async for text in stream.text_stream:
                if text:
                    yield LlmStreamChunk(content=text)
            final = await stream.get_final_message()

        logger.debug("Anthropic stream id=%s stop=%s", final.id, final.stop_reason)
        response = self._to_llm_response(final)
        # A refusal with no streamed text gets a short explanation as content
        refusal_text = (
            response.content
            if response.finish_reason == "refusal" and not self._has_text(final)
            else None
        )
        yield LlmStreamChunk(
            content=refusal_text,
            tool_calls=response.tool_calls,
            finish_reason=response.finish_reason or "stop",
            metadata=response.metadata,
        )

    async def validate_tools(self, tools: List[ToolSchema]) -> List[str]:
        """Basic validation of tool schemas for Anthropic."""
        errors: List[str] = []
        for t in tools:
            if not t.name:
                errors.append("Tool name is required")
        return errors

    # ------------------------------------------------------------------ helpers

    def _build_payload(self, request: LlmRequest, stream: bool) -> Dict[str, Any]:
        messages = self._build_messages(request)

        default_max = DEFAULT_STREAM_MAX_TOKENS if stream else DEFAULT_MAX_TOKENS
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens or self.max_tokens or default_max,
        }
        betas: List[str] = []

        if request.system_prompt:
            payload["system"] = request.system_prompt

        if request.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in request.tools
            ]

        if self.prompt_caching:
            payload["cache_control"] = {"type": "ephemeral"}

        if self._is_adaptive_model:
            payload["thinking"] = {
                "type": "adaptive",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            betas.append(_THINKING_BINDING_BETA)
            if self.effort:
                payload["output_config"] = {"effort": self.effort}

        if self.refusal_fallback and self._supports_fallback:
            payload["fallbacks"] = "default"
            betas.append(_FALLBACK_BETA)

        if betas:
            payload["betas"] = betas

        return payload

    def _build_messages(self, request: LlmRequest) -> List[Dict[str, Any]]:
        # Anthropic requires content as a list of blocks per message, and
        # consecutive tool results grouped into a single user message.
        messages: List[Dict[str, Any]] = []
        i = 0

        while i < len(request.messages):
            m = request.messages[i]

            if m.role == "tool":
                tool_content_blocks = []
                while i < len(request.messages) and request.messages[i].role == "tool":
                    tool_msg = request.messages[i]
                    if tool_msg.tool_call_id:
                        tool_content_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_msg.tool_call_id,
                                "content": tool_msg.content,
                            }
                        )
                    i += 1

                if tool_content_blocks:
                    messages.append({"role": "user", "content": tool_content_blocks})
                continue

            raw_blocks = m.metadata.get(CONTENT_METADATA_KEY) if m.metadata else None
            if m.role == "assistant" and raw_blocks:
                # Replay the model's own blocks verbatim (thinking included)
                messages.append({"role": "assistant", "content": list(raw_blocks)})
                i += 1
                continue

            content_blocks: List[Dict[str, Any]] = []
            if m.content and m.content.strip():
                content_blocks.append({"type": "text", "text": m.content})

            if m.role == "assistant" and m.tool_calls:
                for tc in m.tool_calls:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )

            if not content_blocks and m.role in {"user", "assistant"}:
                content_blocks.append({"type": "text", "text": m.content or ""})

            if content_blocks:
                role = m.role if m.role in {"user", "assistant"} else "user"
                messages.append({"role": role, "content": content_blocks})

            i += 1

        return messages

    @staticmethod
    def _block_type(block: Any) -> Optional[str]:
        if isinstance(block, dict):
            return block.get("type")
        return getattr(block, "type", None)

    @classmethod
    def _effective_blocks(cls, content: List[Any]) -> List[Any]:
        """Drop pre-fallback thinking/tool_use blocks after a mid-output fallback.

        After a mid-output refusal fallback, only text (and the ``fallback``
        marker itself) from before the last ``fallback`` block may be echoed.
        """
        last_fallback = -1
        for idx, block in enumerate(content):
            if cls._block_type(block) == "fallback":
                last_fallback = idx
        if last_fallback < 0:
            return list(content)
        kept = [
            b
            for b in content[:last_fallback]
            if cls._block_type(b) not in _PRE_FALLBACK_DROP
        ]
        return kept + list(content[last_fallback:])

    def _has_text(self, msg: Any) -> bool:
        return any(
            self._block_type(b) == "text" and getattr(b, "text", "")
            for b in (getattr(msg, "content", None) or [])
        )

    def _to_llm_response(self, msg: Any) -> LlmResponse:
        blocks = self._effective_blocks(list(getattr(msg, "content", None) or []))
        text_content, tool_calls = self._parse_blocks(blocks)
        stop_reason = getattr(msg, "stop_reason", None)

        metadata: Dict[str, Any] = {
            CONTENT_METADATA_KEY: [
                b.model_dump(mode="json", exclude_none=True)
                if hasattr(b, "model_dump")
                else b
                for b in blocks
            ],
            "model": getattr(msg, "model", self.model),
        }

        if stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            metadata["refusal_category"] = category
            logger.warning("Anthropic refusal (category=%s)", category)
            if not text_content:
                text_content = (
                    "I can't help with that request. Please rephrase the question."
                )
        elif stop_reason == "max_tokens":
            logger.warning("Anthropic response hit max_tokens; output may be truncated")

        usage: Dict[str, int] = {}
        raw_usage = getattr(msg, "usage", None)
        if raw_usage is not None:
            for field in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ):
                value = getattr(raw_usage, field, None)
                if isinstance(value, int):
                    usage[field] = value

        return LlmResponse(
            content=text_content or None,
            tool_calls=tool_calls or None,
            finish_reason=stop_reason,
            usage=usage or None,
            metadata=metadata,
        )

    def _parse_blocks(self, blocks: List[Any]) -> Tuple[str, List[ToolCall]]:
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        for block in blocks:
            btype = self._block_type(block)
            get = (
                block.get
                if isinstance(block, dict)
                else lambda k, b=block: getattr(b, k, None)
            )
            if btype == "text":
                text = get("text")
                if text:
                    text_parts.append(str(text))
            elif btype == "tool_use":
                name = get("name")
                if not name:
                    continue
                input_data = get("input")
                args = (
                    input_data if isinstance(input_data, dict) else {"_raw": input_data}
                )
                tool_calls.append(
                    ToolCall(
                        id=str(get("id") or "tool_call"), name=str(name), arguments=args
                    )
                )

        return "".join(text_parts), tool_calls
