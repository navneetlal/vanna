"""
Offline example: an agent backed by a mock LLM.

Needs no API keys or database, so it is the CLI's default and a quick way to
check that the server starts.

Run:
    python -m starquery.examples.mock_quickstart
    python -m starquery.servers --example mock_quickstart
"""

from __future__ import annotations

import asyncio

from starquery import Agent, AgentConfig
from starquery.core.registry import ToolRegistry
from starquery.core.user import RequestContext, User, UserResolver
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.integrations.mock import MockLlmService


class AnonymousUserResolver(UserResolver):
    """Treats every request as the same anonymous user. Demo only."""

    async def resolve_user(self, request_context: RequestContext) -> User:
        return User(id="anonymous", group_memberships=["user"])


def create_demo_agent() -> Agent:
    return Agent(
        llm_service=MockLlmService(
            response_content="Hello! I'm a mock agent; configure a real LLM to answer questions."
        ),
        tool_registry=ToolRegistry(),
        user_resolver=AnonymousUserResolver(),
        agent_memory=DemoAgentMemory(),
        config=AgentConfig(stream_responses=True),
    )


async def main() -> None:
    agent = create_demo_agent()
    async for component in agent.send_message(RequestContext(), "Hello!"):
        simple = getattr(component, "simple_component", None)
        if simple is not None and getattr(simple, "text", None):
            print(simple.text)


if __name__ == "__main__":
    asyncio.run(main())
