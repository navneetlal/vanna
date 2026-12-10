"""
Serve the StarRocks agent over HTTP for other people.

Unlike ``starquery --example starrocks_agent``, which treats every caller as
one local user, this server requires a shared token and takes the user from a
header on each request:

    Authorization: Bearer <STARQUERY_API_TOKEN>
    X-StarQuery-User: ana
    X-StarQuery-Groups: analysts          (optional)

Settings, on top of the agent's own (see starquery.examples.starrocks_agent):

    STARQUERY_API_TOKEN          required, at least 32 characters
                                 (e.g. openssl rand -hex 32)
    STARQUERY_CONVERSATIONS_DIR  optional; keeps conversations on disk there.
                                 Default: process memory, lost on restart.
    STARQUERY_APPROVER_GROUPS    optional, comma-separated: only these groups'
                                 up-ratings save queries. Default: everyone's.
    STARQUERY_ALLOWED_GROUPS     optional, comma-separated: the only groups a
                                 caller may name in X-StarQuery-Groups.
    STARQUERY_CORS_ORIGINS       optional, comma-separated browser origins.

Run:
    starquery-serve --port 8000
    uvicorn starquery.serve:create_app --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, TextIO, cast

import click
from fastapi import FastAPI

from starquery.core.storage import ConversationStore
from starquery.core.user import SharedTokenUserResolver
from starquery.examples.starrocks_agent import USER_GROUP, create_demo_agent
from starquery.servers.fastapi.app import StarQueryFastAPIServer


def _list(name: str) -> Optional[List[str]]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def server_config(base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Server config: ``base`` (e.g. a --config file), then the environment."""
    config: Dict[str, Any] = dict(base or {})
    approvers = _list("STARQUERY_APPROVER_GROUPS")
    if approvers is not None:
        config["feedback"] = {
            **config.get("feedback", {}),
            "approver_groups": approvers,
        }
    origins = _list("STARQUERY_CORS_ORIGINS")
    if origins is not None:
        config["cors"] = {
            **config.get("cors", {}),
            "enabled": True,
            "allow_origins": origins,
        }
    return config


def create_server(config: Optional[Dict[str, Any]] = None) -> StarQueryFastAPIServer:
    token = os.getenv("STARQUERY_API_TOKEN")
    if not token:
        raise RuntimeError("STARQUERY_API_TOKEN is not set")

    resolver = SharedTokenUserResolver(
        token,
        base_groups=[USER_GROUP],
        allowed_groups=_list("STARQUERY_ALLOWED_GROUPS"),
    )

    store: Optional[ConversationStore] = None
    conversations_dir = os.getenv("STARQUERY_CONVERSATIONS_DIR")
    if conversations_dir:
        from starquery.integrations.local import FileSystemConversationStore

        store = FileSystemConversationStore(conversations_dir)

    agent = create_demo_agent(user_resolver=resolver, conversation_store=store)
    return StarQueryFastAPIServer(agent, config=server_config(config))


def create_app() -> FastAPI:
    """App factory for ``uvicorn starquery.serve:create_app --factory``."""
    return create_server().create_app()


@click.command()
@click.option("--host", default="0.0.0.0", show_default=True, help="Address to bind")
@click.option("--port", default=8000, show_default=True, help="Port to listen on")
@click.option(
    "--config", type=click.File("r"), help="JSON server config (cors, feedback)"
)
def main(host: str, port: int, config: Optional[click.File]) -> None:
    """Serve the StarRocks agent with shared-token auth."""
    base = json.load(cast(TextIO, config)) if config else None
    try:
        server = create_server(base)
    except (RuntimeError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(f"Serving StarQuery on http://{host}:{port} (docs at /docs)")
    server.run(host=host, port=port)


if __name__ == "__main__":
    main()
