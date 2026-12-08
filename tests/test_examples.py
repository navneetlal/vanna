"""The bundled examples must build an agent, and the CLI must list exactly them."""

from pathlib import Path

import pytest

import starquery.examples
from starquery import Agent
from starquery.core.enhancer import (
    DefaultLlmContextEnhancer,
    PastQueriesContextEnhancer,
)
from starquery.core.user import RequestContext
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.servers.cli.server_runner import ExampleAgentLoader


def test_cli_lists_every_example_module():
    package_dir = Path(starquery.examples.__file__).parent
    modules = {p.stem for p in package_dir.glob("*.py") if not p.stem.startswith("_")}
    assert set(ExampleAgentLoader.list_available_examples()) == modules


async def test_mock_quickstart_answers():
    agent = ExampleAgentLoader.load_example_agent("mock_quickstart")
    assert isinstance(agent, Agent)
    texts = []
    async for component in agent.send_message(RequestContext(), "hi"):
        simple = getattr(component, "simple_component", None)
        if simple is not None and getattr(simple, "text", None):
            texts.append(simple.text)
    assert any("mock agent" in t for t in texts)


def test_starrocks_agent_builds_from_env(monkeypatch):
    pytest.importorskip("anthropic")
    pytest.importorskip("pymysql")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("STARROCKS_HOST", "starrocks.invalid")
    monkeypatch.setenv("STARROCKS_USER", "reader")
    monkeypatch.setenv("STARROCKS_DATABASES", "analytics, marts")
    monkeypatch.delenv("STARROCKS_MEMORY_DATABASE", raising=False)

    # Building the agent must not connect to StarRocks.
    agent = ExampleAgentLoader.load_example_agent("starrocks_agent")

    assert isinstance(agent, Agent)
    assert agent.system_prompt_builder.schema_loader.databases == [
        "analytics",
        "marts",
    ]
    assert isinstance(agent.agent_memory, DemoAgentMemory)
    assert agent.system_prompt_builder.schema_loader.value_stats is True
    # The model gets run_sql only: past queries are attached for it, and only
    # people save queries (through the feedback endpoint).
    assert sorted(agent.tool_registry._tools) == ["run_sql"]
    assert isinstance(agent.llm_context_enhancer, PastQueriesContextEnhancer)
    assert isinstance(agent.llm_context_enhancer.inner, DefaultLlmContextEnhancer)

    monkeypatch.setenv("STARROCKS_VALUE_STATS", "0")
    agent = ExampleAgentLoader.load_example_agent("starrocks_agent")
    assert agent.system_prompt_builder.schema_loader.value_stats is False
    assert agent.system_prompt_builder.glossary_section is None


def test_starrocks_agent_loads_glossary(monkeypatch):
    pytest.importorskip("anthropic")
    pytest.importorskip("pymysql")
    from starquery.glossary import GlossaryContextEnhancer

    example = Path(__file__).parent.parent / "docs" / "glossary.example.yaml"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("STARROCKS_HOST", "starrocks.invalid")
    monkeypatch.setenv("STARROCKS_USER", "reader")
    monkeypatch.setenv("STARROCKS_DATABASES", "shop")
    monkeypatch.delenv("STARROCKS_MEMORY_DATABASE", raising=False)
    monkeypatch.setenv("STARQUERY_GLOSSARY", f" {example} ,")

    agent = ExampleAgentLoader.load_example_agent("starrocks_agent")

    enhancer = agent.llm_context_enhancer
    assert isinstance(enhancer, GlossaryContextEnhancer)
    assert isinstance(enhancer.inner, PastQueriesContextEnhancer)
    assert enhancer.matcher.embedder is None  # in-process memory has no embedder
    assert "- GMV (also:" in agent.system_prompt_builder.glossary_section


def test_starrocks_agent_keeps_memory_in_starrocks(monkeypatch):
    pytest.importorskip("anthropic")
    pytest.importorskip("openai")
    pytest.importorskip("pymysql")
    from starquery.integrations.starrocks import StarRocksAgentMemory

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("STARROCKS_HOST", "starrocks.invalid")
    monkeypatch.setenv("STARROCKS_USER", "reader")
    monkeypatch.setenv("STARROCKS_DATABASES", "analytics")
    monkeypatch.setenv("STARROCKS_MEMORY_DATABASE", "starquery_ops")
    monkeypatch.setenv("STARROCKS_MEMORY_USER", "starquery_memory_writer")

    agent = ExampleAgentLoader.load_example_agent("starrocks_agent")

    memory = agent.agent_memory
    assert isinstance(memory, StarRocksAgentMemory)
    assert memory.database == "starquery_ops"
    assert memory.runner.user == "starquery_memory_writer"
    assert memory.embedder.name == "text-embedding-3-small"


def test_starrocks_agent_reports_missing_config(monkeypatch):
    pytest.importorskip("anthropic")
    pytest.importorskip("pymysql")
    for name in ("STARROCKS_HOST", "STARROCKS_USER", "STARROCKS_DATABASES"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="STARROCKS_"):
        ExampleAgentLoader.load_example_agent("starrocks_agent")
