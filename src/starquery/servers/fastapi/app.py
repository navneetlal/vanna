"""
FastAPI server factory for StarQuery Agents.

The server exposes only the chat API (SSE, WebSocket and polling) plus a
health check. There is no bundled UI; clients call the API directly.
"""

from typing import Any, Dict, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ...core import Agent
from ..base import ChatHandler
from .routes import register_chat_routes


class StarQueryFastAPIServer:
    """FastAPI server factory for StarQuery Agents."""

    def __init__(self, agent: Agent, config: Optional[Dict[str, Any]] = None):
        """Initialize FastAPI server.

        Args:
            agent: The agent to serve (must have user_resolver configured)
            config: Optional server configuration. Recognised keys:
                - ``fastapi``: kwargs forwarded to ``FastAPI(...)``
                - ``cors``: CORS settings. CORS is disabled unless
                  ``{"enabled": true, "allow_origins": [...]}`` is given;
                  there is no wildcard default because user identity is
                  resolved from cookies/headers.
                - ``feedback``: ``{"approver_groups": [...]}`` limits whose
                  "up" ratings save queries for reuse; default: everyone's.
        """
        self.agent = agent
        self.config = config or {}
        self.chat_handler = ChatHandler(
            agent,
            approver_groups=self.config.get("feedback", {}).get("approver_groups"),
        )

    def create_app(self) -> FastAPI:
        """Create configured FastAPI app."""
        app_config = self.config.get("fastapi", {})
        app = FastAPI(
            title="StarQuery Agents API",
            description="API server for StarQuery Agents framework",
            **app_config,
        )

        cors_config = dict(self.config.get("cors", {}))
        if cors_config.pop("enabled", False):
            if "allow_origins" not in cors_config:
                raise ValueError(
                    "cors.enabled is true but cors.allow_origins is not set; "
                    "list the origins explicitly."
                )
            cors_config.setdefault("allow_credentials", True)
            cors_config.setdefault("allow_methods", ["*"])
            cors_config.setdefault("allow_headers", ["*"])
            app.add_middleware(CORSMiddleware, **cors_config)

        register_chat_routes(app, self.chat_handler, self.config)

        @app.get("/health")
        async def health_check() -> Dict[str, str]:
            return {"status": "healthy", "service": "starquery"}

        return app

    def run(self, **kwargs: Any) -> None:
        """Run the server with uvicorn.

        Args:
            **kwargs: Arguments passed to ``uvicorn.run``
        """
        import uvicorn

        run_kwargs = {"host": "0.0.0.0", "port": 8000, "log_level": "info", **kwargs}
        uvicorn.run(self.create_app(), **run_kwargs)
