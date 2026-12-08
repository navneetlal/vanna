"""
Sanity tests for AgentMemory implementations.

These tests verify that:
1. Each AgentMemory implementation correctly implements the AgentMemory interface
2. Imports are working correctly for all vector store modules
3. Basic class instantiation works (without requiring actual service connections)

Note: These tests do NOT execute actual vector operations against services.
They are lightweight sanity checks for the implementation structure.
"""

from abc import ABC
from inspect import iscoroutinefunction

import pytest

REQUIRED_METHODS = [
    "save_tool_usage",
    "save_text_memory",
    "search_similar_usage",
    "search_text_memories",
    "get_recent_memories",
    "get_recent_text_memories",
    "delete_by_id",
    "delete_text_memory",
    "clear_memories",
]


class TestAgentMemoryInterface:
    """Test that the AgentMemory interface is properly defined."""

    def test_agent_memory_is_abstract(self):
        from starquery.capabilities.agent_memory import AgentMemory

        assert issubclass(AgentMemory, ABC)

    def test_agent_memory_has_required_abstract_async_methods(self):
        from starquery.capabilities.agent_memory import AgentMemory

        for method_name in REQUIRED_METHODS:
            method = getattr(AgentMemory, method_name)
            assert getattr(method, "__isabstractmethod__", False), (
                f"{method_name} should be abstract"
            )
            assert iscoroutinefunction(method), f"{method_name} should be async"


class TestMemoryModels:
    """Test the memory Pydantic models."""

    def test_tool_memory(self):
        from pydantic import BaseModel

        from starquery.capabilities.agent_memory import ToolMemory

        assert issubclass(ToolMemory, BaseModel)
        fields = ToolMemory.model_fields.keys()
        for field in [
            "question",
            "tool_name",
            "args",
            "memory_id",
            "timestamp",
            "success",
            "metadata",
        ]:
            assert field in fields, f"Field '{field}' missing"

        memory = ToolMemory(
            memory_id="test-123",
            question="What is the total sales?",
            tool_name="run_sql",
            args={"sql": "SELECT SUM(amount) FROM sales"},
        )
        assert memory.tool_name == "run_sql"
        assert memory.success is True  # Default value

    def test_tool_memory_search_result(self):
        from starquery.capabilities.agent_memory import (
            ToolMemory,
            ToolMemorySearchResult,
        )

        memory = ToolMemory(question="test", tool_name="test_tool", args={})
        result = ToolMemorySearchResult(memory=memory, similarity_score=0.95, rank=1)
        assert result.memory == memory
        assert result.similarity_score == 0.95
        assert result.rank == 1

    def test_text_memory(self):
        from pydantic import BaseModel

        from starquery.capabilities.agent_memory import TextMemory

        assert issubclass(TextMemory, BaseModel)
        fields = TextMemory.model_fields.keys()
        for field in ["content", "memory_id", "timestamp"]:
            assert field in fields, f"Field '{field}' missing"

        memory = TextMemory(memory_id="text-123", content="Remember edge cases")
        assert memory.content == "Remember edge cases"

    def test_text_memory_search_result(self):
        from starquery.capabilities.agent_memory import (
            TextMemory,
            TextMemorySearchResult,
        )

        memory = TextMemory(content="Example memory")
        result = TextMemorySearchResult(memory=memory, similarity_score=0.88, rank=2)
        assert result.memory == memory
        assert result.rank == 2


class TestChromaDBAgentMemory:
    """Sanity tests for ChromaDB AgentMemory implementation."""

    def test_chromadb_implements_agent_memory(self):
        pytest.importorskip("chromadb")
        from starquery.capabilities.agent_memory import AgentMemory
        from starquery.integrations.chromadb import ChromaAgentMemory

        assert issubclass(ChromaAgentMemory, AgentMemory)
        for method_name in REQUIRED_METHODS:
            method = getattr(ChromaAgentMemory, method_name)
            assert not getattr(method, "__isabstractmethod__", False), (
                f"{method_name} should be implemented (not abstract)"
            )

    def test_chromadb_instantiation(self, tmp_path):
        pytest.importorskip("chromadb")
        from starquery.integrations.chromadb import ChromaAgentMemory

        memory = ChromaAgentMemory(
            persist_directory=str(tmp_path), collection_name="test"
        )
        assert memory.persist_directory == str(tmp_path)
        assert memory.collection_name == "test"


class TestDemoAgentMemory:
    """Sanity tests for DemoAgentMemory (in-memory) implementation."""

    def test_demo_implements_agent_memory(self):
        from starquery.capabilities.agent_memory import AgentMemory
        from starquery.integrations.local.agent_memory import DemoAgentMemory

        assert issubclass(DemoAgentMemory, AgentMemory)
        for method_name in REQUIRED_METHODS:
            assert hasattr(DemoAgentMemory, method_name)

    def test_demo_instantiation(self):
        from starquery.integrations.local.agent_memory import DemoAgentMemory

        memory = DemoAgentMemory(max_items=100)
        assert memory._max_items == 100
