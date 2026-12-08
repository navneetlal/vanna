# Vanna (StarRocks fork)

Natural language → SQL → answers, for StarRocks analytics.

This is a maintained fork of [vanna-ai/vanna](https://github.com/vanna-ai/vanna)
2.0.2, which upstream has archived. It is trimmed to the pieces needed to answer
analytics questions over StarRocks:

| Area | Kept |
|---|---|
| Databases | StarRocks (MySQL protocol), MySQL, SQLite (tests and local work) |
| LLMs | Anthropic Claude (default), OpenAI |
| Agent memory | StarRocks table (embeddings via any OpenAI-compatible API), in-process `DemoAgentMemory`, ChromaDB |
| Serving | FastAPI: SSE, WebSocket and polling chat endpoints. No bundled UI. |

The legacy 0.x API, the web component, the Flask server and the other database,
LLM and vector-store integrations were removed.

## How it answers a question

1. The system prompt carries StarRocks SQL rules plus the schema of the
   databases you list (tables, views, columns, types, keys, comments), read from
   `information_schema` and cached for an hour.
2. Claude writes a query and calls the `run_sql` tool.
3. `run_sql` rejects anything that is not one read-only statement (`SELECT`,
   `WITH`, `SHOW`, `DESCRIBE`, `EXPLAIN` without `ANALYZE`; no `INTO OUTFILE`),
   then runs it with a per-query timeout and a row cap. Results reach the model,
   and a truncated result is labelled as truncated.
4. Claude reads the result, fixes its query if it errored, and answers.

The guard is defence in depth. Connect as a StarRocks user that only has
`SELECT` on the databases you expose.

## Install

Python 3.10–3.13.

```bash
pip install -e ".[starrocks,anthropic,fastapi]"
```

Extras: `starrocks` / `mysql` (PyMySQL), `anthropic`, `openai`, `chromadb`,
`fastapi`, `all`, `test`, `dev`.

## Quick start

```bash
export ANTHROPIC_API_KEY=...
export STARROCKS_HOST=starrocks-fe.example.internal
export STARROCKS_USER=nl2sql_reader
export STARROCKS_PASSWORD=...
export STARROCKS_DATABASES=analytics,marts
```

Ask one question from the terminal:

```bash
python -m vanna.examples.starrocks_agent "Top 10 customers by revenue last month"
```

Or serve it on `127.0.0.1:8000`:

```bash
vanna --example starrocks_agent
```

See [`src/vanna/examples/starrocks_agent.py`](src/vanna/examples/starrocks_agent.py)
for every setting it reads (`STARROCKS_CATALOG`, `STARROCKS_QUERY_TIMEOUT`,
`STARROCKS_MAX_ROWS`, `ANTHROPIC_MODEL`, ...). `vanna --example mock_quickstart`
starts an offline agent with no keys or database.

## Building your own agent

```python
from vanna import Agent, AgentConfig
from vanna.core.registry import ToolRegistry
from vanna.integrations.anthropic import AnthropicLlmService
from vanna.integrations.local.agent_memory import DemoAgentMemory
from vanna.integrations.starrocks import (
    StarRocksRunner,
    StarRocksSchemaLoader,
    StarRocksSystemPromptBuilder,
)
from vanna.servers.fastapi import VannaFastAPIServer
from vanna.tools import RunSqlTool

runner = StarRocksRunner(
    host="starrocks-fe.example.internal",
    user="nl2sql_reader",
    password="...",
    catalog=None,          # or an external catalog name
    query_timeout=60,      # seconds, enforced by StarRocks
    max_rows=10_000,       # rows returned to the agent per query
)

tools = ToolRegistry()
tools.register_local_tool(RunSqlTool(sql_runner=runner), access_groups=["analyst"])

agent = Agent(
    llm_service=AnthropicLlmService(),            # claude-opus-5-5 by default
    tool_registry=tools,
    user_resolver=MyJwtUserResolver(),            # your auth; see below
    agent_memory=DemoAgentMemory(),               # or StarRocksAgentMemory, below
    system_prompt_builder=StarRocksSystemPromptBuilder(
        schema_loader=StarRocksSchemaLoader(runner, databases=["analytics"]),
        extra_instructions="Revenue means SUM(net_amount) in analytics.orders.",
    ),
    config=AgentConfig(),
)

VannaFastAPIServer(agent).run(host="127.0.0.1", port=8000)
```

### Agent memory in StarRocks

Memory holds question → SQL pairs that worked (the model saves and searches
them through the `save_question_tool_args` and `search_saved_correct_tool_uses`
tools) and free-text notes such as metric definitions, which are added to the
system prompt when relevant. `StarRocksAgentMemory` keeps it in a Primary Key
table with an `ARRAY<FLOAT>` embedding column and ranks by
`cosine_similarity`. That's an exact scan, with no vector index or
experimental FE setting needed.

```python
from vanna.integrations.openai import OpenAIEmbedder
from vanna.integrations.starrocks import StarRocksAgentMemory, StarRocksRunner

memory = StarRocksAgentMemory(
    StarRocksRunner(host="starrocks-fe.example.internal",
                    user="vanna_memory_writer", password="..."),
    OpenAIEmbedder(base_url="http://bifrost.internal.ushur.dev/openai"),
    database="vanna_ops",               # must exist
    table="vanna_agent_memory",         # created on first use
)
```

Use a different StarRocks user from the `run_sql` runner. It needs SELECT,
INSERT and DELETE on the memory table (and CREATE TABLE on its database for the
first run). Leave the memory database out of the schema you describe to the
model. Each row records its embedding model, so changing `EMBEDDING_MODEL` never
compares vectors from different models; rows from the old model just stop
matching. With the example agent, set `STARROCKS_MEMORY_DATABASE` (and
optionally `STARROCKS_MEMORY_USER`, `OPENAI_BASE_URL`) to turn this on. It needs
the `openai` extra.

### Users and access

`user_resolver` turns each HTTP request into a `User`: subclass
`vanna.core.user.UserResolver` and validate your own token or session there.
Tools are only offered to users in their `access_groups`.

### Claude settings

`AnthropicLlmService` sends adaptive thinking, an explicit `effort` (default
`medium`, or `ANTHROPIC_EFFORT`), prompt caching and, on supported models, the
server-side refusal fallback. Thinking blocks are replayed unchanged across tool
calls. The model comes from `model=`, `ANTHROPIC_MODEL`, or the default
`claude-opus-5-5`.

## HTTP API

| Method | Path | |
|---|---|---|
| POST | `/api/vanna/v2/chat_sse` | Server-sent events stream of UI components |
| WS | `/api/vanna/v2/chat_websocket` | Same, over a WebSocket |
| POST | `/api/vanna/v2/chat_poll` | Whole response in one JSON body |
| GET | `/health` | Liveness |

Request body: `{"message": "...", "conversation_id": "optional"}`. CORS is off
unless you pass `config={"cors": {"enabled": True, "allow_origins": [...]}}`.

## Development

```bash
uv venv && uv pip install -e ".[dev,all]"
pytest -m "not integration and not anthropic and not openai"
ruff format src/vanna tests && ruff check src/vanna tests
mypy --strict src/vanna/tools src/vanna/core src/vanna/capabilities src/vanna/agents src/vanna/utils src/vanna/components
```

Live tests: `pytest -m starrocks` needs `STARROCKS_HOST` (and
`STARROCKS_USER` / `STARROCKS_PASSWORD`); `pytest -m anthropic` needs
`ANTHROPIC_API_KEY`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, as upstream. See [LICENSE](LICENSE).
