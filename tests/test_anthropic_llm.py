"""
Offline tests for AnthropicLlmService.

A fake async client stands in for the Anthropic API: responses are real SDK
``BetaMessage`` objects, and every request payload is recorded so the tests can
check exactly what would be sent. No network or API key is needed.
"""

import sqlite3
from typing import Any, Dict, List

import pytest

pytest.importorskip("anthropic")

from anthropic.types.beta import BetaMessage  # noqa: E402

from starquery.core.llm import LlmMessage, LlmRequest  # noqa: E402
from starquery.core.user import User  # noqa: E402
from starquery.integrations.anthropic import AnthropicLlmService  # noqa: E402
from starquery.integrations.anthropic.llm import CONTENT_METADATA_KEY  # noqa: E402


def make_message(
    content: List[Dict[str, Any]], stop_reason: str, **extra
) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 80,
            },
            **extra,
        }
    )


class FakeMessages:
    def __init__(self, responses: List[BetaMessage]):
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def create(self, **payload):
        self.calls.append(payload)
        return self._responses.pop(0)


class FakeClient:
    def __init__(self, responses: List[BetaMessage]):
        self.beta = type("Beta", (), {})()
        self.beta.messages = FakeMessages(responses)


def make_service(responses, **kwargs) -> AnthropicLlmService:
    svc = AnthropicLlmService(api_key="test-key", **kwargs)
    svc._client = FakeClient(responses)  # type: ignore[assignment]
    return svc


USER = User(id="u1", email="u1@example.com", group_memberships=["user"])


class TestPayload:
    def test_defaults_for_current_model(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
        monkeypatch.delenv("ANTHROPIC_EFFORT", raising=False)
        svc = AnthropicLlmService(api_key="test-key")
        req = LlmRequest(
            messages=[LlmMessage(role="user", content="hi")],
            user=USER,
            system_prompt="sys",
            temperature=0.2,
        )
        payload = svc._build_payload(req, stream=False)

        assert payload["model"] == "claude-opus-5-5"
        assert payload["max_tokens"] == 16000
        assert "temperature" not in payload
        assert payload["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert payload["output_config"] == {"effort": "medium"}
        assert payload["fallbacks"] == "default"
        assert payload["cache_control"] == {"type": "ephemeral"}
        assert set(payload["betas"]) == {
            "thinking-binding-controls-2026-08-01",
            "server-side-fallback-2026-07-01",
        }

    def test_streaming_max_tokens_and_overrides(self):
        svc = AnthropicLlmService(
            api_key="test-key",
            effort="high",
            refusal_fallback=False,
            prompt_caching=False,
        )
        req = LlmRequest(messages=[LlmMessage(role="user", content="hi")], user=USER)
        payload = svc._build_payload(req, stream=True)
        assert payload["max_tokens"] == 64000
        assert payload["output_config"] == {"effort": "high"}
        assert "fallbacks" not in payload
        assert "cache_control" not in payload

    def test_older_model_gets_no_adaptive_features(self):
        svc = AnthropicLlmService(api_key="test-key", model="claude-haiku-4-5")
        req = LlmRequest(messages=[LlmMessage(role="user", content="hi")], user=USER)
        payload = svc._build_payload(req, stream=False)
        for key in ("thinking", "output_config", "fallbacks", "betas"):
            assert key not in payload

    def test_bedrock_model_id_is_recognised(self):
        svc = AnthropicLlmService(api_key="test-key", model="anthropic.claude-opus-5-5")
        assert svc._is_adaptive_model and svc._supports_fallback

    def test_raw_blocks_replayed_verbatim(self):
        raw = [
            {"type": "thinking", "thinking": "", "signature": "sig-abc"},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "run_sql",
                "input": {"sql": "SELECT 1"},
            },
        ]
        svc = AnthropicLlmService(api_key="test-key")
        req = LlmRequest(
            messages=[
                LlmMessage(role="user", content="q"),
                LlmMessage(
                    role="assistant",
                    content="",
                    metadata={CONTENT_METADATA_KEY: raw},
                ),
                LlmMessage(role="tool", content="1", tool_call_id="toolu_1"),
            ],
            user=USER,
        )
        messages = svc._build_payload(req, stream=False)["messages"]
        assert messages[1] == {"role": "assistant", "content": raw}
        assert messages[2]["content"][0]["type"] == "tool_result"


class TestResponseParsing:
    async def test_tool_call_and_raw_content(self):
        svc = make_service(
            [
                make_message(
                    [
                        {"type": "thinking", "thinking": "", "signature": "sig1"},
                        {"type": "text", "text": "Checking."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "run_sql",
                            "input": {"sql": "SELECT 1"},
                        },
                    ],
                    "tool_use",
                )
            ]
        )
        resp = await svc.send_request(
            LlmRequest(messages=[LlmMessage(role="user", content="q")], user=USER)
        )
        assert resp.content == "Checking."
        assert resp.tool_calls[0].arguments == {"sql": "SELECT 1"}
        assert resp.metadata[CONTENT_METADATA_KEY][0] == {
            "type": "thinking",
            "thinking": "",
            "signature": "sig1",
        }
        assert resp.usage["cache_read_input_tokens"] == 80

    async def test_refusal_gets_explanation(self):
        svc = make_service(
            [
                make_message(
                    [],
                    "refusal",
                    stop_details={
                        "type": "refusal",
                        "category": "cyber",
                        "explanation": "x",
                    },
                )
            ]
        )
        resp = await svc.send_request(
            LlmRequest(messages=[LlmMessage(role="user", content="q")], user=USER)
        )
        assert resp.finish_reason == "refusal"
        assert resp.content
        assert resp.metadata["refusal_category"] == "cyber"

    def test_pre_fallback_blocks_dropped(self):
        blocks = [
            {"type": "thinking", "thinking": "", "signature": "a"},
            {"type": "text", "text": "partial "},
            {"type": "tool_use", "id": "t0", "name": "x", "input": {}},
            {
                "type": "fallback",
                "from": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-5"},
            },
            {"type": "thinking", "thinking": "", "signature": "b"},
            {"type": "text", "text": "rest"},
        ]
        kept = AnthropicLlmService._effective_blocks(blocks)
        assert [b["type"] for b in kept] == ["text", "fallback", "thinking", "text"]


class TestAgentLoop:
    async def test_thinking_blocks_survive_the_tool_loop(self, tmp_path):
        """The agent must hand the model's thinking block back on the next call."""
        from starquery import Agent, AgentConfig
        from starquery.core.registry import ToolRegistry
        from starquery.core.user.request_context import RequestContext
        from starquery.core.user.resolver import UserResolver
        from starquery.integrations.local import LocalFileSystem
        from starquery.integrations.local.agent_memory import DemoAgentMemory
        from starquery.integrations.sqlite import SqliteRunner
        from starquery.tools import RunSqlTool

        db = tmp_path / "t.db"
        conn = sqlite3.connect(db)
        conn.executescript("CREATE TABLE t (x INT); INSERT INTO t VALUES (1), (2);")
        conn.commit()
        conn.close()

        class Resolver(UserResolver):
            async def resolve_user(self, request_context):
                return USER

        first = make_message(
            [
                {"type": "thinking", "thinking": "", "signature": "sig-turn-1"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "run_sql",
                    "input": {
                        "sql": "WITH c AS (SELECT COUNT(*) n FROM t) SELECT n FROM c"
                    },
                },
            ],
            "tool_use",
        )
        second = make_message(
            [{"type": "text", "text": "There are 2 rows."}], "end_turn"
        )
        svc = make_service([first, second])

        tools = ToolRegistry()
        tools.register_local_tool(
            RunSqlTool(
                sql_runner=SqliteRunner(str(db)),
                file_system=LocalFileSystem(str(tmp_path / "files")),
            ),
            access_groups=["user"],
        )
        agent = Agent(
            llm_service=svc,
            tool_registry=tools,
            user_resolver=Resolver(),
            agent_memory=DemoAgentMemory(),
            config=AgentConfig(stream_responses=False),
        )

        components = [
            c async for c in agent.send_message(RequestContext(), "How many rows?")
        ]
        assert components

        calls = svc._client.beta.messages.calls
        assert len(calls) == 2
        replayed = calls[1]["messages"][1]
        assert replayed["role"] == "assistant"
        assert replayed["content"][0] == {
            "type": "thinking",
            "thinking": "",
            "signature": "sig-turn-1",
        }
        tool_result = calls[1]["messages"][2]["content"][0]
        assert tool_result["type"] == "tool_result"
        assert "2" in tool_result["content"]  # CTE result reached the model
        # Request prefix stays byte-identical between iterations
        assert calls[0]["system"] == calls[1]["system"]
        assert calls[0]["tools"] == calls[1]["tools"]
        assert calls[1]["messages"][0] == calls[0]["messages"][0]
