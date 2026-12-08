# Vanna (StarRocks fork)

Ask analytics questions in plain English; get SQL run against StarRocks and an
answer back.

This is a maintained fork of [vanna-ai/vanna](https://github.com/vanna-ai/vanna)
2.0.2, which upstream has archived. It keeps only what answering questions over
StarRocks needs:

| Area | Included |
|---|---|
| Databases | StarRocks (MySQL protocol), MySQL, SQLite (tests and local work) |
| LLMs | Anthropic Claude (default), OpenAI |
| Agent memory | StarRocks table (embeddings from any OpenAI-compatible API, such as the Bifrost gateway), in-process `DemoAgentMemory`, ChromaDB |
| Serving | FastAPI with SSE, WebSocket and polling chat endpoints. No bundled UI. |

What changed from upstream is listed under
[Differences from upstream](#differences-from-upstream-202).

## How it answers a question

1. The system prompt carries StarRocks SQL rules plus the schema of the
   databases you list (tables, views, columns, types, keys, comments), read from
   `information_schema` and cached for an hour.
2. Notes saved in agent memory that match the question are added to the prompt.
3. Claude writes a query and calls the `run_sql` tool.
4. `run_sql` rejects anything that is not one read-only statement (`SELECT`,
   `WITH`, `SHOW`, `DESCRIBE`, `EXPLAIN` without `ANALYZE`; no `INTO OUTFILE`).
   It then runs the query with a per-query timeout and a row cap.
5. The model gets the first 1,000 characters of the result as CSV, plus a note
   when the row cap cut the result off. The full result is written to a CSV
   file (see [Files on disk](#files-on-disk)), and API clients receive every
   row as a table component.
6. Claude reads the result, fixes its query if it errored, and answers.

The read-only check is defence in depth. Connect `run_sql` as a StarRocks user
that only has `SELECT` on the databases you expose.

## Install

Python 3.10–3.13. Not published to a package index; install from a checkout:

```bash
pip install -e ".[starrocks,anthropic,fastapi]"
```

| Extra | Adds |
|---|---|
| `starrocks`, `mysql` | PyMySQL |
| `anthropic` | Claude |
| `openai` | OpenAI LLM, and the embeddings used by StarRocks memory |
| `chromadb` | ChromaDB memory |
| `fastapi` | HTTP server |
| `all` | All of the above |
| `test`, `dev` | Test and lint tooling |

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

`vanna --example mock_quickstart` starts an offline agent that needs no keys or
database. `vanna --list-examples` lists both. Other options are `--host`,
`--port` and `--config` (a JSON file passed to the server as its config).

### Example agent settings

`starrocks_agent` reads its settings from the environment:

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | |
| `ANTHROPIC_EFFORT` | `medium` | |
| `STARROCKS_HOST` | required | FE host |
| `STARROCKS_PORT` | `9030` | |
| `STARROCKS_USER`, `STARROCKS_PASSWORD` | user required | Give this user SELECT only |
| `STARROCKS_DATABASES` | required | Comma-separated databases described to the model |
| `STARROCKS_CATALOG` | internal | External catalog, set with `SET CATALOG` |
| `STARROCKS_QUERY_TIMEOUT` | `60` | Seconds |
| `STARROCKS_MAX_ROWS` | `10000` | Rows returned per query |
| `STARROCKS_MEMORY_DATABASE` | unset | Turns on [StarRocks memory](#agent-memory-in-starrocks); unset keeps memory in process |
| `STARROCKS_MEMORY_TABLE` | `vanna_agent_memory` | |
| `STARROCKS_MEMORY_USER`, `STARROCKS_MEMORY_PASSWORD` | the `STARROCKS_USER` values | User that may write the memory table |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | Embeddings for memory; for Bifrost use `http://bifrost.internal.ushur.dev/openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | |

The example treats every caller as one user. Replace its `SingleUserResolver`
before exposing the server beyond localhost; see
[Users and access](#users-and-access).

## Building your own agent

```python
from vanna import Agent, AgentConfig
from vanna.core.registry import ToolRegistry
from vanna.integrations.anthropic import AnthropicLlmService
from vanna.integrations.local import LocalFileSystem
from vanna.integrations.local.agent_memory import DemoAgentMemory
from vanna.integrations.starrocks import (
    StarRocksRunner,
    StarRocksSchemaLoader,
    StarRocksSystemPromptBuilder,
)
from vanna.servers.fastapi import VannaFastAPIServer
from vanna.tools import RunSqlTool
from vanna.tools.agent_memory import (
    SaveQuestionToolArgsTool,
    SearchSavedCorrectToolUsesTool,
)

runner = StarRocksRunner(
    host="starrocks-fe.example.internal",
    user="nl2sql_reader",
    password="...",
    catalog=None,          # or an external catalog name
    query_timeout=60,      # seconds, enforced by StarRocks
    max_rows=10_000,       # rows returned to the agent per query
)

tools = ToolRegistry()
tools.register_local_tool(
    RunSqlTool(sql_runner=runner, file_system=LocalFileSystem("/tmp/vanna")),
    access_groups=["analyst"],
)
# Let the model reuse and save question -> SQL pairs that worked.
tools.register_local_tool(SearchSavedCorrectToolUsesTool(), access_groups=["analyst"])
tools.register_local_tool(SaveQuestionToolArgsTool(), access_groups=["analyst"])

agent = Agent(
    llm_service=AnthropicLlmService(),            # claude-opus-5-5 by default
    tool_registry=tools,
    user_resolver=MyJwtUserResolver(),            # your auth; see "Users and access"
    agent_memory=DemoAgentMemory(),               # or StarRocksAgentMemory, below
    system_prompt_builder=StarRocksSystemPromptBuilder(
        schema_loader=StarRocksSchemaLoader(runner, databases=["analytics"]),
        extra_instructions="Revenue means SUM(net_amount) in analytics.orders.",
    ),
    config=AgentConfig(),
)

VannaFastAPIServer(agent).run(host="127.0.0.1", port=8000)
```

`StarRocksSchemaLoader` also takes `catalog=`, `tables=` (an allow-list of
`table` or `database.table` names) and `max_columns=` (default 3000, to bound
the prompt size), and `StarRocksRunner` takes `session_variables=` for extra
StarRocks session settings.

### Agent memory in StarRocks

Memory holds question → SQL pairs that worked, which the model searches and
saves through the `search_saved_correct_tool_uses` and
`save_question_tool_args` tools. It also holds free-text notes, such as metric
definitions, which are added to the system prompt when they match the question.
`StarRocksAgentMemory` keeps both in a Primary Key table with an `ARRAY<FLOAT>`
embedding column and ranks rows with `cosine_similarity`. That is an exact scan,
with no vector index or experimental FE setting needed.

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

- Use a different StarRocks user from the `run_sql` runner. It needs SELECT,
  INSERT and DELETE on the memory table, and CREATE TABLE on its database for
  the first run (or pass `create_table=False` and create it yourself from
  `memory.create_table_sql()`).
- Leave the memory database out of the schema you describe to the model.
- Each row records the embedding model that produced it, so changing
  `EMBEDDING_MODEL` never compares vectors from different models. Rows from the
  old model simply stop matching.
- Every question costs one embedding call and one small StarRocks query, to find
  matching notes.

### Users and access

`user_resolver` turns each HTTP request into a `User`. Subclass
`vanna.core.user.UserResolver` and validate your own token or session in
`resolve_user`; the request's headers, cookies and query parameters are on its
`RequestContext`. A tool registered with `access_groups` is only offered to
users whose `group_memberships` include one of those groups; a tool registered
with an empty list is offered to everyone.

### Claude settings

`AnthropicLlmService` sends adaptive thinking, an explicit `effort` (`medium`
unless set with `effort=` or `ANTHROPIC_EFFORT`), prompt caching and, on models
that support it, the server-side refusal fallback. Thinking blocks are replayed
unchanged across tool calls. The model comes from `model=`, `ANTHROPIC_MODEL`,
or the default `claude-opus-5-5`.

## HTTP API

| Method | Path | Returns |
|---|---|---|
| POST | `/api/vanna/v2/chat_sse` | Server-sent events: one `data: <chunk>` per UI component, then `data: [DONE]` |
| WS | `/api/vanna/v2/chat_websocket` | The same chunks over a WebSocket |
| POST | `/api/vanna/v2/chat_poll` | `{"chunks": [...], "conversation_id", "request_id", "total_chunks"}` |
| GET | `/health` | Liveness |

Request body: `{"message": "...", "conversation_id": "optional", "metadata": {}}`.
Each chunk has `rich` (full component data), `simple` (a plain-text rendering,
when there is one), `conversation_id`, `request_id` and `timestamp`.

CORS is off unless you pass
`config={"cors": {"enabled": True, "allow_origins": [...]}}` to
`VannaFastAPIServer`. `VannaFastAPIServer.run()` binds `0.0.0.0:8000` unless
you pass `host`/`port`; the `vanna` CLI binds `127.0.0.1`.

## Running it

### Conversations

Conversation history lives in process memory by default, so it is lost on
restart and not shared between replicas. Pass
`conversation_store=FileSystemConversationStore("conversations")` (from
`vanna.integrations.local`) or your own `ConversationStore` to keep it.

### Files on disk

`run_sql` writes every successful result to `query_results_<id>.csv` under a
per-user folder of its `file_system` (the current directory unless you pass
`LocalFileSystem("/some/dir")`). Nothing removes these files, so point it at a
scratch volume and clean it up.

## Differences from upstream 2.0.2

If you are porting code written against upstream:

- **Removed:** the legacy 0.x API (`vanna.legacy`), the `<vanna-chat>` web
  component and other bundled UI, the Flask server, premium integrations, and
  every integration not in the table at the top.
- **`RunSqlTool` is read-only by default.** Pass `read_only=False` to allow
  writes.
- **`run_sql` results** now include CTE (`WITH`) and `SHOW` output, keep column
  names on empty results, report affected rows correctly, and say when the row
  cap truncated them.
- **`AnthropicLlmService`** defaults to `claude-opus-5-5`, no longer sends
  `temperature`, and takes new `effort`, `max_tokens`, `refusal_fallback` and
  `prompt_caching` arguments; see [Claude settings](#claude-settings).
- **The FastAPI server** has no `/` page and no CORS unless configured.
- **Examples:** only `mock_quickstart` and `starrocks_agent` remain.
- **The SQLite and MySQL runners** no longer block the event loop.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the checks CI runs, and the
live StarRocks and Claude tests.

## License

MIT. Copyright Vanna.AI for the upstream code; see [LICENSE](LICENSE).
