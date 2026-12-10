"""
Natural language to SQL over StarRocks, answered by Claude.

Configuration comes from the environment:

    ANTHROPIC_API_KEY        required
    ANTHROPIC_MODEL          optional, defaults to the service default
    STARROCKS_HOST           required (FE host)
    STARROCKS_PORT           optional, default 9030
    STARROCKS_USER           required; give it SELECT-only privileges
    STARROCKS_PASSWORD       optional
    STARROCKS_DATABASES      required, comma-separated databases to describe
                             to the model, e.g. "analytics,marts"
    STARROCKS_CATALOG        optional external catalog (SET CATALOG)
    STARROCKS_QUERY_TIMEOUT  optional, seconds, default 60
    STARROCKS_MAX_ROWS       optional, rows returned per query, default 10000
    STARROCKS_VALUE_STATS    optional, "0" turns off column value statistics
                             in the schema prompt (default on)

Agent memory (approved question → SQL pairs and notes) is kept in StarRocks
when STARROCKS_MEMORY_DATABASE is set, and in process (lost on restart)
otherwise. Only people add queries to it: rating an answer "up" through
POST /api/starquery/v2/feedback saves the query behind it, and approved queries
for similar questions are then attached to each new question automatically.

    STARROCKS_MEMORY_DATABASE  existing database for the memory table
    STARROCKS_MEMORY_TABLE     optional, default starquery_agent_memory
    STARROCKS_MEMORY_USER      user that may write that table; defaults to
    STARROCKS_MEMORY_PASSWORD  STARROCKS_USER / STARROCKS_PASSWORD
    OPENAI_API_KEY             for embeddings
    OPENAI_BASE_URL            optional, e.g. the Bifrost gateway's /openai URL
    EMBEDDING_MODEL            optional, default text-embedding-3-small

Business vocabulary comes from a glossary (see docs/glossary.example.yaml):

    STARQUERY_GLOSSARY             optional, comma-separated glossary files or
                               directories. With StarRocks memory on, terms
                               are also matched by meaning, not just by name.

    STARQUERY_TRACE            optional, "1" prints one JSON line per trace
                               event (question, context added, SQL run,
                               feedback) to stderr

Run:
    python -m starquery.examples.starrocks_agent "Top 10 customers by revenue last month"
    python -m starquery.servers --example starrocks_agent

The user resolver below treats every caller as the same user, so this server
is for localhost only. To serve other people, run ``starquery-serve``
(starquery.serve), which requires a shared token and takes the user from a
header.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Optional

from starquery import Agent, AgentConfig
from starquery.capabilities.agent_memory import AgentMemory
from starquery.core.enhancer import (
    DefaultLlmContextEnhancer,
    LlmContextEnhancer,
    PastQueriesContextEnhancer,
)
from starquery.core.registry import ToolRegistry
from starquery.core.storage import ConversationStore
from starquery.core.trace import enable_trace_logging
from starquery.core.user import RequestContext, User, UserResolver
from starquery.glossary import Glossary, GlossaryContextEnhancer
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.tools import RunSqlTool

USER_GROUP = "user"


class SingleUserResolver(UserResolver):
    """Every request is the same user. Demo only: replace with real auth."""

    async def resolve_user(self, request_context: RequestContext) -> User:
        return User(id="analyst", group_memberships=[USER_GROUP])


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def _create_memory() -> AgentMemory:
    database = os.getenv("STARROCKS_MEMORY_DATABASE")
    if not database:
        return DemoAgentMemory()

    from starquery.integrations.openai import OpenAIEmbedder
    from starquery.integrations.starrocks import StarRocksAgentMemory, StarRocksRunner

    # A separate connection: this user writes the memory table, while the
    # run_sql runner stays read-only.
    runner = StarRocksRunner(
        host=_require("STARROCKS_HOST"),
        port=int(os.getenv("STARROCKS_PORT", "9030")),
        user=os.getenv("STARROCKS_MEMORY_USER") or _require("STARROCKS_USER"),
        password=os.getenv(
            "STARROCKS_MEMORY_PASSWORD", os.getenv("STARROCKS_PASSWORD", "")
        ),
        pool_size=2,
    )
    return StarRocksAgentMemory(
        runner,
        OpenAIEmbedder(),
        database=database,
        table=os.getenv("STARROCKS_MEMORY_TABLE", "starquery_agent_memory"),
    )


def create_demo_agent(
    *,
    user_resolver: Optional[UserResolver] = None,
    conversation_store: Optional[ConversationStore] = None,
) -> Agent:
    """Build the StarRocks agent from the environment.

    Args:
        user_resolver: Who is asking; defaults to one fixed local user.
        conversation_store: Where history lives; defaults to process memory.
    """
    from starquery.integrations.anthropic import AnthropicLlmService
    from starquery.integrations.starrocks import (
        StarRocksRunner,
        StarRocksSchemaLoader,
        StarRocksSystemPromptBuilder,
    )

    databases = [
        d.strip() for d in _require("STARROCKS_DATABASES").split(",") if d.strip()
    ]
    catalog = os.getenv("STARROCKS_CATALOG") or None

    runner = StarRocksRunner(
        host=_require("STARROCKS_HOST"),
        port=int(os.getenv("STARROCKS_PORT", "9030")),
        user=_require("STARROCKS_USER"),
        password=os.getenv("STARROCKS_PASSWORD", ""),
        catalog=catalog,
        query_timeout=int(os.getenv("STARROCKS_QUERY_TIMEOUT", "60")),
        max_rows=int(os.getenv("STARROCKS_MAX_ROWS", "10000")),
    )

    if _flag("STARQUERY_TRACE", default=False):
        enable_trace_logging()

    # Only run_sql. Past queries are attached to each question by the enhancer
    # below, and saving is left to people (the feedback endpoint), so the
    # model gets no memory search or save tools.
    tools = ToolRegistry()
    tools.register_local_tool(RunSqlTool(sql_runner=runner), access_groups=[USER_GROUP])

    memory = _create_memory()
    glossary = _load_glossary()
    # Memory notes (system prompt) -> approved past queries -> glossary entries.
    enhancer: LlmContextEnhancer = PastQueriesContextEnhancer(
        memory, inner=DefaultLlmContextEnhancer(memory)
    )
    if glossary is not None:
        # Reuse the memory's embedder, when there is one, to match terms by meaning.
        enhancer = GlossaryContextEnhancer(
            glossary, inner=enhancer, embedder=getattr(memory, "embedder", None)
        )

    return Agent(
        llm_service=AnthropicLlmService(),
        tool_registry=tools,
        user_resolver=user_resolver or SingleUserResolver(),
        conversation_store=conversation_store,
        agent_memory=memory,
        llm_context_enhancer=enhancer,
        system_prompt_builder=StarRocksSystemPromptBuilder(
            schema_loader=StarRocksSchemaLoader(
                runner,
                databases=databases,
                catalog=catalog,
                value_stats=_flag("STARROCKS_VALUE_STATS", default=True),
            ),
            glossary=glossary,
        ),
        config=AgentConfig(stream_responses=True),
    )


def _flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _load_glossary() -> Optional[Glossary]:
    paths = [
        p.strip() for p in os.getenv("STARQUERY_GLOSSARY", "").split(",") if p.strip()
    ]
    return Glossary.load(paths) if paths else None


async def main(question: str) -> None:
    agent = create_demo_agent()
    async for component in agent.send_message(RequestContext(), question):
        simple = getattr(component, "simple_component", None)
        if simple is not None and getattr(simple, "text", None):
            print(simple.text)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(f"usage: python -m {__spec__.name if __spec__ else __name__} QUESTION")
    asyncio.run(main(" ".join(sys.argv[1:])))
