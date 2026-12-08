"""
Server implementations for the StarQuery Agents framework.

This module provides a FastAPI server factory for serving StarQuery agents
over HTTP with SSE, WebSocket, and polling endpoints. There is no bundled
chat UI: clients consume the JSON/SSE API directly.
"""

from .base import ChatHandler, ChatRequest, ChatStreamChunk
from .cli.server_runner import ExampleAgentLoader

__all__ = [
    "ChatHandler",
    "ChatRequest",
    "ChatStreamChunk",
    "ExampleAgentLoader",
]
