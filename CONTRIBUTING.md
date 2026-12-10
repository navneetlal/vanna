# Contributing

This fork exists to answer analytics questions over StarRocks. Keep changes
pointed at that: new integrations belong here only when we run them.

## Setup

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install -e ".[dev,all]"
pre-commit install   # optional: ruff on every commit
```

## Checks

CI (`.github/workflows/tests.yml`) runs these on every pull request. Run them
before you push:

```bash
ruff format src/starquery tests
ruff check src/starquery tests
mypy --strict src/starquery/tools src/starquery/core src/starquery/capabilities src/starquery/agents src/starquery/utils src/starquery/components src/starquery/glossary
python -m starquery.glossary check docs/glossary.example.yaml --no-database
mypy src/starquery/servers src/starquery/integrations/anthropic src/starquery/integrations/starrocks src/starquery/integrations/mysql src/starquery/integrations/sqlite src/starquery/integrations/openai/embeddings.py src/starquery/examples
pytest -m "not integration and not anthropic and not openai"
```

## Tests

Unit tests need no network, keys or database. StarRocks is faked at the PyMySQL
layer (`tests/test_starrocks.py`) and Claude at the SDK client
(`tests/test_anthropic_llm.py`), using the SDK's own response types.

Live tests are opt-in by marker and skip themselves when their settings are
missing:

| Marker | Needs |
|---|---|
| `starrocks` | `STARROCKS_HOST`, optionally `STARROCKS_PORT`, `STARROCKS_USER`, `STARROCKS_PASSWORD`. The memory test creates and drops a table in `STARROCKS_MEMORY_TEST_DATABASE` (default `starquery_test`). |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `chromadb` | the `chromadb` extra |

A local StarRocks for the live tests:

```bash
docker run -d --name starrocks -p 9030:9030 starrocks/allin1-ubuntu
STARROCKS_HOST=127.0.0.1 STARROCKS_USER=root pytest -m starrocks
```

## Where things live

| Path | What |
|---|---|
| `src/starquery/core/agent/agent.py` | The agent loop: prompt, LLM call, tool calls, components |
| `src/starquery/tools/run_sql.py` | The `run_sql` tool the model calls |
| `src/starquery/capabilities/sql_runner/guard.py` | Read-only SQL guard |
| `src/starquery/integrations/starrocks/` | Connection pool and runner, schema loader, system prompt, agent memory |
| `src/starquery/glossary/` | Business glossary: YAML model, prompt rendering, per-question matching, `python -m starquery.glossary check` |
| `docs/glossary.example.yaml` | Sample glossary; CI checks that it still loads |
| `src/starquery/core/enhancer/past_queries.py` | Attaches approved queries for similar questions |
| `src/starquery/core/feedback.py` | Ratings: the only path that saves a query to memory |
| `src/starquery/core/trace.py` | Per-question trace events (`starquery.trace` logger) |
| `src/starquery/integrations/openai/embeddings.py` | Embeddings for agent memory (OpenAI or the Bifrost gateway) |
| `src/starquery/integrations/anthropic/llm.py` | Claude Messages API client |
| `src/starquery/servers/fastapi/` | HTTP API |
| `src/starquery/core/user/token.py` | Shared-token auth: one secret, user named in a header |
| `src/starquery/serve.py` | `starquery-serve`: the StarRocks agent with shared-token auth |
| `src/starquery/examples/` | Runnable agents, also served by `starquery --example NAME` |

Every example module must build its agent without network access;
`tests/test_examples.py` checks this and that the CLI lists each one.

## Releases

Nothing is published to a package index; install from a checkout or a git
tag. The version lives in `pyproject.toml` and `starquery.__version__` reads it
from the installed package.

## Changes to the SQL path

Anything that changes what SQL can reach the database (the guard, `RunSqlTool`,
a runner) needs a test that shows a write statement is still rejected. The
guard is a second line of defence; production connections must use a
SELECT-only StarRocks user.
