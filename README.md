# StarQuery

Ask analytics questions in plain English; get SQL run against StarRocks and an
answer back.

StarQuery started as a fork of [vanna-ai/vanna](https://github.com/vanna-ai/vanna)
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
   `information_schema`. Columns are annotated with
   [value statistics](#column-value-statistics): the values a short text column
   holds and the date range a date column covers. The schema is reloaded in the
   background every hour.
2. The [business glossary](#business-glossary), if you have one, maps the words
   people use ("revenue", "active customer") to SQL. A small glossary sits in
   the system prompt; a large one adds the entries matching each question.
   Queries that users approved for similar questions are attached to the
   question, and notes in agent memory that match it go into the system prompt
   (see [Agent memory](#agent-memory-and-feedback)).
3. Claude writes a query and calls the `run_sql` tool. The SQL rules tell it to
   compute totals, averages and rankings in StarRocks, never from returned
   rows.
4. `run_sql` rejects anything that is not one read-only statement (`SELECT`,
   `WITH`, `SHOW`, `DESCRIBE`, `EXPLAIN` without `ANALYZE`; no `INTO OUTFILE`).
   It then runs the query with a per-query timeout and a row cap.
5. The model reads the result as CSV, up to 20,000 characters (a few hundred
   rows of a typical aggregate). A longer result is cut at a whole row, and
   the model is told how many rows it saw out of how many, and to re-query with
   aggregation rather than work from a partial result. It gets the same warning
   when the row cap cut the result off. Set the limit with
   `RunSqlTool(..., max_result_chars=...)`. API clients receive every row as a
   table component, and the full result is written to a CSV file (see
   [Files on disk](#files-on-disk)).
6. Claude reads the result, fixes its query if it errored, and answers.
7. If the user rates the answer up, its query is saved for similar questions.
   Every step above can be [traced](#tracing-what-the-model-was-given).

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
python -m starquery.examples.starrocks_agent "Top 10 customers by revenue last month"
```

Or serve it on `127.0.0.1:8000` for yourself (to serve other people, see
[Serving it to other people](#serving-it-to-other-people)):

```bash
starquery --example starrocks_agent
```

`starquery --example mock_quickstart` starts an offline agent that needs no keys or
database. `starquery --list-examples` lists both. Other options are `--host`,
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
| `STARROCKS_VALUE_STATS` | on | `0` turns off [column value statistics](#column-value-statistics) |
| `STARQUERY_GLOSSARY` | unset | Comma-separated YAML files or directories for the [business glossary](#business-glossary) |
| `STARQUERY_TRACE` | off | `1` prints [trace events](#tracing-what-the-model-was-given) as JSON lines to stderr |
| `STARROCKS_MEMORY_DATABASE` | unset | Turns on [StarRocks memory](#agent-memory-in-starrocks); unset keeps memory in process |
| `STARROCKS_MEMORY_TABLE` | `starquery_agent_memory` | |
| `STARROCKS_MEMORY_USER`, `STARROCKS_MEMORY_PASSWORD` | the `STARROCKS_USER` values | User that may write the memory table |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | Embeddings for memory; for Bifrost use `http://bifrost.internal.ushur.dev/openai` |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | |

The example treats every caller as one user. Replace its `SingleUserResolver`
before exposing the server beyond localhost; see
[Users and access](#users-and-access).

## Building your own agent

```python
from starquery import Agent, AgentConfig
from starquery.core.enhancer import (
    DefaultLlmContextEnhancer,
    PastQueriesContextEnhancer,
)
from starquery.core.registry import ToolRegistry
from starquery.integrations.anthropic import AnthropicLlmService
from starquery.integrations.local import LocalFileSystem
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.integrations.starrocks import (
    StarRocksRunner,
    StarRocksSchemaLoader,
    StarRocksSystemPromptBuilder,
)
from starquery.servers.fastapi import StarQueryFastAPIServer
from starquery.tools import RunSqlTool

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
    RunSqlTool(sql_runner=runner, file_system=LocalFileSystem("/tmp/starquery")),
    access_groups=["analyst"],
)

memory = DemoAgentMemory()                        # or StarRocksAgentMemory, below

agent = Agent(
    llm_service=AnthropicLlmService(),            # claude-opus-5-5 by default
    tool_registry=tools,
    user_resolver=MyJwtUserResolver(),            # your auth; see "Users and access"
    agent_memory=memory,
    # Attach approved queries for similar questions, and matching memory notes.
    llm_context_enhancer=PastQueriesContextEnhancer(
        memory, inner=DefaultLlmContextEnhancer(memory)
    ),
    system_prompt_builder=StarRocksSystemPromptBuilder(
        schema_loader=StarRocksSchemaLoader(runner, databases=["analytics"]),
        extra_instructions="Revenue means SUM(net_amount) in analytics.orders.",
    ),
    config=AgentConfig(),
)

StarQueryFastAPIServer(agent).run(host="127.0.0.1", port=8000)
```

`StarRocksSchemaLoader` also takes `catalog=`, `tables=` (an allow-list of
`table` or `database.table` names) and `max_columns=` (default 3000, to bound
the prompt size), and `StarRocksRunner` takes `session_variables=` for extra
StarRocks session settings.

### Column value statistics

Models get `WHERE` clauses wrong most often on values: `'active'` instead of
`'ACTIVE'`, or a date filter outside the period the table covers. So the schema
prompt annotates columns with what they actually hold:

```
shop.orders
  id bigint(20) [PRI]
  status varchar(32)  (values: 'PAID', 'SHIPPED', 'REFUNDED')
  created_at datetime  (range: 2024-01-02 03:04:05 .. 2026-12-07 23:00:00)
```

- **Text columns** (`CHAR`, `VARCHAR`, `STRING`): the distinct values found in
  the first 10,000 rows, listed only when there are at most 12 short ones.
  Values outside the sample may exist, and the prompt says so.
- **`DATE` and `DATETIME` columns:** `MIN .. MAX` over the whole table.
- **Cost is bounded:** at most two queries per table, each limited to 10
  seconds by a StarRocks `query_timeout` hint. Collection stops after 30
  seconds in total or 100 tables. A query that fails or times out only loses
  that table's notes. Views are never queried.
- **Privacy:** sampled values are sent to the LLM in every prompt. Columns whose
  names look personal (`*name*`, `*email*`, `*phone*`, `*address*`, `*birth*`,
  `*ssn*` and similar; see `DEFAULT_STATS_EXCLUDE`) are never sampled. Patterns
  match the column name or `database.table.column`, ignoring case. Your own
  `stats_exclude=[...]` replaces the defaults, so add to them with
  `stats_exclude=[*DEFAULT_STATS_EXCLUDE, "crm.*"]` (both importable from
  `starquery.integrations.starrocks`). Or turn the feature off with
  `value_stats=False`.

The other settings are `stats_sample_rows`, `stats_max_values`,
`stats_query_timeout`, `stats_time_budget` and `stats_max_tables`. The `run_sql`
runner's user needs SELECT on the described tables anyway, so no extra
privileges are required.

### Business glossary

Column names rarely match the words people use. Someone asks for "revenue" or
"active customers"; the table has `net_amount_cents` and no `is_active` column.
The glossary is where your team writes down what those words mean, once, in a
YAML file kept in git:

```yaml
instructions: |
  Fiscal years start on April 1. Amounts are stored in USD cents.

terms:
  - term: net revenue
    synonyms: [revenue, net sales]
    definition: GMV minus refunds and discounts, excluding tax.
    kind: metric            # metric (aggregate), dimension (per row) or filter (WHERE)
    sql: SUM(shop.orders.net_amount_cents) / 100.0
    tables: [shop.orders]   # every table the SQL reads; used to check it

joins:
  - condition: shop.orders.customer_id = crm.customers.id
    note: many orders per customer; aggregate before joining

examples:                   # trusted question -> SQL pairs
  - question: Net revenue by month this fiscal year
    sql: SELECT ...
```

[`docs/glossary.example.yaml`](docs/glossary.example.yaml) is a complete sample.
A term may be a definition only, with no `sql`. Term names and synonyms must be
unique across the whole glossary, ignoring case.

How the model sees it:

- **A small glossary** (up to 12,000 characters rendered) goes into the system
  prompt whole, marked as authoritative. It is the same on every turn, so it
  stays in Claude's prompt cache.
- **A larger one** keeps only its house rules and join paths in the system
  prompt. The terms and examples that match each question are appended to that
  question: by whole word (plurals included) on the term and its synonyms, and,
  when an embedder is given, by meaning (cosine similarity ≥ 0.35, at most 8
  terms and 3 examples). The same question always gets the same entries, so
  earlier turns keep their cache.
- **Undefined terms:** the SQL rules tell the model to use glossary definitions
  whenever a term appears, and, if a term is neither in the glossary nor obvious
  from the schema and the readings would give materially different answers, to
  ask one short clarifying question instead of guessing. Otherwise it states its
  assumption.

```python
from starquery.core.enhancer import (
    DefaultLlmContextEnhancer,
    PastQueriesContextEnhancer,
)
from starquery.glossary import Glossary, GlossaryContextEnhancer

glossary = Glossary.load(["glossary/"])        # files or directories of *.yaml

agent = Agent(
    ...,
    system_prompt_builder=StarRocksSystemPromptBuilder(
        schema_loader=loader, glossary=glossary
    ),
    llm_context_enhancer=GlossaryContextEnhancer(
        glossary,
        # Keeps approved past queries and memory notes working.
        inner=PastQueriesContextEnhancer(
            memory, inner=DefaultLlmContextEnhancer(memory)
        ),
        embedder=memory.embedder,                  # optional; lexical match without it
    ),
)
```

Glossary entries are matched against the user's own words, never against
context another enhancer attached.

The example agent does this when `STARQUERY_GLOSSARY` names one or more
comma-separated files or directories.

Check a glossary before merging it:

```bash
python -m starquery.glossary check glossary/
```

Offline, this checks the YAML, that examples are single read-only statements,
that terms with `sql` list their `tables`, and that joins name two
`database.table.column` references. When `STARROCKS_HOST` is set (or with
`--database`), it also confirms every referenced table and join column exists
and runs `EXPLAIN` on every term's SQL and every example, using the
`STARROCKS_*` settings. It exits 1 on any problem, so it can gate CI.

The glossary is for definitions the team agrees on and reviews. Agent memory,
below, is for answers users have confirmed at run time.

### Agent memory and feedback

Memory holds question → SQL pairs that users approved, and free-text notes.
The model does not decide what goes in, and does not have to remember to look:

- **Only people save queries.** Rating an answer up saves the query behind
  it:

  ```bash
  curl -X POST localhost:8000/api/starquery/v2/feedback \
    -H 'content-type: application/json' \
    -d '{"conversation_id": "3f8a6c1e-2b4d-4e7f-9a10-5c2d8e6b7f41", "rating": "up", "comment": "matches finance"}'
  ```

  The saved query is the last successful `SELECT`/`WITH` that `run_sql` ran
  for the conversation's latest question. A `down` rating saves nothing, and
  both are written to the trace. To let only some users approve, start the
  server with `config={"feedback": {"approver_groups": ["data-team"]}}`;
  other users' ratings are still recorded. The response says whether the
  query was saved and why.
- **Approved queries are attached automatically.**
  `PastQueriesContextEnhancer` looks up approved queries for questions similar
  to each new one (up to 3, question similarity ≥ 0.6) and appends them to the
  question, with an instruction to adapt rather than copy them. Each
  question's lookup is cached, so its context never changes between calls and
  the prompt cache holds.
- **Notes** that match a question go into the system prompt through
  `DefaultLlmContextEnhancer`.

The example agent gives the model only `run_sql`. The upstream
`search_saved_correct_tool_uses` and `save_question_tool_args` tools still
exist, but registering the save tool lets the model mark its own queries as
correct, and registering the search tool makes the default prompt require a
search call before every query.

### Agent memory in StarRocks

`StarRocksAgentMemory` keeps approved queries and notes in a Primary Key table
with an `ARRAY<FLOAT>` embedding column and ranks rows with
`cosine_similarity`. That is an exact scan, with no vector index or
experimental FE setting needed.

```python
from starquery.integrations.openai import OpenAIEmbedder
from starquery.integrations.starrocks import StarRocksAgentMemory, StarRocksRunner

memory = StarRocksAgentMemory(
    StarRocksRunner(host="starrocks-fe.example.internal",
                    user="starquery_memory_writer", password="..."),
    OpenAIEmbedder(base_url="http://bifrost.internal.ushur.dev/openai"),
    database="starquery_ops",               # must exist
    table="starquery_agent_memory",         # created on first use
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
- Every question costs one embedding call per lookup and two small StarRocks
  queries, to find matching notes and approved queries.
- Notes match at cosine similarity 0.35 or more, not the interface's usual 0.7:
  OpenAI embeddings of a question and a relevant note typically score 0.3–0.6.
  Tune it with `DefaultLlmContextEnhancer(memory, similarity_threshold=...)`.

### Users and access

`user_resolver` turns each HTTP request into a `User`. Subclass
`starquery.core.user.UserResolver` and validate your own token or session in
`resolve_user`; the request's headers, cookies and query parameters are on its
`RequestContext`. Raise `starquery.core.user.AuthenticationError` to refuse a
request; the HTTP API turns it into a 401. `SharedTokenUserResolver` is the
built-in one: one shared token, with the user named in a header (see
[Serving it to other people](#serving-it-to-other-people)). A tool registered with `access_groups` is only offered to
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
| POST | `/api/starquery/v2/chat_sse` | Server-sent events: one `data: <chunk>` per UI component, then `data: [DONE]` |
| WS | `/api/starquery/v2/chat_websocket` | The same chunks over a WebSocket |
| POST | `/api/starquery/v2/chat_poll` | `{"chunks": [...], "conversation_id", "request_id", "total_chunks"}` |
| POST | `/api/starquery/v2/feedback` | Rates the latest answer: `{"rating", "saved", "question", "sql", "reason"}`; 404 for an unknown conversation. See [Agent memory and feedback](#agent-memory-and-feedback). |
| GET | `/health` | Liveness |

Chat request body: `{"message": "...", "conversation_id": "optional", "request_id": "optional", "metadata": {}}`.
A `request_id` you send is used in the [trace](#tracing-what-the-model-was-given).
Each chunk has `rich` (full component data), `simple` (a plain-text rendering,
when there is one), `conversation_id`, `request_id` and `timestamp`.

CORS is off unless you pass
`config={"cors": {"enabled": True, "allow_origins": [...]}}` to
`StarQueryFastAPIServer`. `StarQueryFastAPIServer.run()` binds `0.0.0.0:8000` unless
you pass `host`/`port`; the `starquery` CLI binds `127.0.0.1`.

## Running it

### Serving it to other people

`starquery --example starrocks_agent` treats every caller as the same user, so
keep it on localhost. `starquery-serve` runs the same agent behind one shared
token. The caller names the user on each request, so there is one secret to
manage, not one per user:

```bash
export STARQUERY_API_TOKEN=$(openssl rand -hex 32)
export STARQUERY_CONVERSATIONS_DIR=/var/lib/starquery/conversations
starquery-serve --port 8000
```

```bash
curl -s localhost:8000/api/starquery/v2/chat_poll \
  -H "Authorization: Bearer $STARQUERY_API_TOKEN" \
  -H "X-StarQuery-User: ana" \
  -H 'content-type: application/json' \
  -d '{"message": "Top 10 customers by revenue last month"}'
```

| Setting | Meaning |
|---|---|
| `STARQUERY_API_TOKEN` | Required, at least 32 characters |
| `STARQUERY_CONVERSATIONS_DIR` | Keeps conversations on disk there; default is process memory |
| `STARQUERY_APPROVER_GROUPS` | Comma-separated: only these groups' up-ratings save queries; default is everyone's |
| `STARQUERY_ALLOWED_GROUPS` | Comma-separated: the only groups a caller may name in `X-StarQuery-Groups` |
| `STARQUERY_CORS_ORIGINS` | Comma-separated browser origins to allow |

Plus the agent's own settings from [Example agent settings](#example-agent-settings).
`--config` takes the same JSON as `starquery --config`; the settings above
override it. `X-StarQuery-User` is 1–128 letters, digits and `. _ @ + -`.
`X-StarQuery-Groups` adds groups on top of `user`, which every caller gets.
Without the token, or with a bad one, every endpoint answers 401 (a WebSocket
gets an error message and is closed).

Anyone holding the token can act as any user, and name any group unless
`STARQUERY_ALLOWED_GROUPS` is set. So call StarQuery from your own backend,
after it has signed the user in, and never put the token in a browser. If only
some people may approve queries, set both `STARQUERY_APPROVER_GROUPS` and
`STARQUERY_ALLOWED_GROUPS`, and have your backend send the approver group only
for those people.

`starquery.serve:create_app` is an app factory for running uvicorn yourself:
`uvicorn starquery.serve:create_app --factory --host 0.0.0.0 --port 8000`.
Conversations and the default in-process agent memory are per process, so run
one worker unless conversations are on shared disk and memory is in StarRocks.

The same resolver is available for your own agent as
`starquery.core.user.SharedTokenUserResolver`.

### Conversations

Conversation history lives in process memory by default, so it is lost on
restart and not shared between replicas. Pass
`conversation_store=FileSystemConversationStore("conversations")` (from
`starquery.integrations.local`) or your own `ConversationStore` to keep it.

When a chat request has no `conversation_id`, the server starts a new
conversation with a random UUID and returns it on every chunk; send it back
to continue. Conversations belong to the user who started them. Another user who sends the
same `conversation_id` cannot read or rate it, and their message fails
without changing it. Ids are 1–128 letters, digits, `_` or `-`; the HTTP API
answers 422 for anything else.

### Tracing what the model was given

Each question writes JSON lines to the `starquery.trace` logger, all tagged
with `conversation_id`, `request_id` and `user_id`:

| Event | Fields |
|---|---|
| `question` | `question` |
| `glossary` | `mode` (`system_prompt` or `per_question`), matched `terms` and `examples` |
| `past_queries` | approved queries attached: `id`, `score`, `question` |
| `memory_notes` | notes added: `id`, `score`, `content` (first 200 characters) |
| `sql` | `sql`, `success`, `error`, `row_count`, `rows_shown`, `row_cap_hit`, `duration_ms` |
| `feedback` | `rating`, `saved`, `question`, `sql`, `comment`, `reason` |

```json
{"ts": "2026-12-08T10:15:02.114+00:00", "event": "past_queries", "conversation_id": "3f8a6c1e-2b4d-4e7f-9a10-5c2d8e6b7f41", "request_id": "5f0c...", "user_id": "ana", "queries": [{"id": "9b1e...", "score": 0.83, "question": "revenue by day last month"}]}
```

The logger is silent until enabled: set `STARQUERY_TRACE=1` for the example
agent, call `starquery.core.trace.enable_trace_logging()`, or attach your own
handler to `logging.getLogger("starquery.trace")` at INFO. The trace holds
questions and SQL text but never result rows. Questions can still contain
personal data, so keep the logs where your query logs live.

### Files on disk

`run_sql` writes every successful result to `query_results_<id>.csv` under a
per-user folder of its `file_system` (the current directory unless you pass
`LocalFileSystem("/some/dir")`). Nothing removes these files, so point it at a
scratch volume and clean it up.

## Differences from upstream 2.0.2

If you are porting code written against upstream:

- **Renamed:** the package is `starquery` (`from vanna...` becomes
  `from starquery...`), the CLI is `starquery`, `VannaFastAPIServer` is
  `StarQueryFastAPIServer`, and the chat endpoints moved from `/api/vanna/v2/`
  to `/api/starquery/v2/`.

- **Removed:** the legacy 0.x API (`vanna.legacy`), the `<vanna-chat>` web
  component and other bundled UI, the Flask server, premium integrations, and
  every integration not in the table at the top.
- **`RunSqlTool` is read-only by default.** Pass `read_only=False` to allow
  writes.
- **`run_sql` results** now include CTE (`WITH`) and `SHOW` output, keep column
  names on empty results, report affected rows correctly, and say when the row
  cap truncated them. The model reads up to 20,000 characters of a result
  (was 1,000), cut at a whole row, and is no longer pointed at a
  `visualize_data` tool.
- **`AnthropicLlmService`** defaults to `claude-opus-5-5`, no longer sends
  `temperature`, and takes new `effort`, `max_tokens`, `refusal_fallback` and
  `prompt_caching` arguments; see [Claude settings](#claude-settings).
- **The FastAPI server** has no `/` page and no CORS unless configured.
- **Added:** the [business glossary](#business-glossary)
  (`starquery.glossary`) and [column value statistics](#column-value-statistics).
- **`DefaultLlmContextEnhancer`** takes `limit=` and `similarity_threshold=`
  for the memory notes it adds to the prompt.
- **Memory is human-approved.** Queries are saved through the feedback
  endpoint rather than by the model, and `PastQueriesContextEnhancer` attaches
  them to similar questions. See
  [Agent memory and feedback](#agent-memory-and-feedback).
- **Tracing:** the `starquery.trace` logger records the context and SQL for
  each question. `Agent.send_message` takes an optional `request_id`.
- **Examples:** only `mock_quickstart` and `starrocks_agent` remain.
- **The SQLite and MySQL runners** no longer block the event loop.
- **Added:** `starquery-serve` and `SharedTokenUserResolver`; see
  [Serving it to other people](#serving-it-to-other-people).
- **Conversation ids are checked.** Both bundled conversation stores refuse
  an id that belongs to another user. The file store also refuses ids that
  are not plain names, so an id can no longer point outside its directory.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the checks CI runs, and the
live StarRocks and Claude tests.

## License

MIT. Copyright (c) 2026 Navneet Lal Gupta. StarQuery is derived from Vanna,
copyright (c) 2024 Vanna.AI, whose notice the MIT license requires us to keep;
see [LICENSE](LICENSE).
