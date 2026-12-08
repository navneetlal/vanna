"""
Tests for the StarRocks integration.

Unit tests swap PyMySQL for a small fake so pooling, session setup, row caps
and error handling can be checked without a server. The live test at the end
runs only when STARROCKS_HOST is set (see conftest.py):

    STARROCKS_HOST=127.0.0.1 STARROCKS_USER=root pytest tests/test_starrocks.py
"""

import os
from typing import Any, List, Optional

import pytest

pytest.importorskip("pymysql")

from vanna.capabilities.sql_runner import RunSqlToolArgs  # noqa: E402
from vanna.integrations.starrocks import (  # noqa: E402
    STARROCKS_SQL_RULES,
    StarRocksRunner,
    StarRocksSchemaLoader,
    StarRocksSystemPromptBuilder,
)


# --------------------------------------------------------------------- fakes


class FakeOperationalError(Exception):
    pass


class FakeInterfaceError(Exception):
    pass


class FakeProgrammingError(Exception):
    pass


class FakeCursor:
    def __init__(self, conn: "FakeConnection"):
        self.conn = conn
        self.description = None
        self.rowcount = -1
        self._rows: List[tuple] = []

    def execute(self, sql: str, params: Optional[Any] = None):
        self.conn.executed.append((sql, params))
        result = self.conn.server.respond(sql)
        if isinstance(result, Exception):
            raise result
        columns, rows = result
        self.description = [(c,) for c in columns] if columns is not None else None
        self._rows = list(rows)
        self.rowcount = len(rows)

    def fetchmany(self, n: int):
        out, self._rows = self._rows[:n], self._rows[n:]
        return out

    def fetchall(self):
        out, self._rows = self._rows, []
        return out

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConnection:
    def __init__(self, server: "FakeServer", kwargs):
        self.server = server
        self.kwargs = kwargs
        self.executed: List[tuple] = []
        self.closed = False

    def cursor(self, cursor_class=None):
        return FakeCursor(self)

    def ping(self, reconnect=False):
        if self.closed:
            raise FakeInterfaceError("closed")

    def close(self):
        self.closed = True


class FakeServer:
    """Maps SQL prefixes to (columns, rows) or an exception."""

    def __init__(self):
        self.responses: dict = {}
        self.connections: List[FakeConnection] = []

    def respond(self, sql: str):
        for prefix, result in self.responses.items():
            if sql.startswith(prefix):
                return result
        if sql.startswith(("SET", "USE")):
            return (None, [])
        raise AssertionError(f"unexpected SQL: {sql}")


class FakePyMySQL:
    class cursors:
        SSCursor = object()

    class err:
        OperationalError = FakeOperationalError
        InterfaceError = FakeInterfaceError
        ProgrammingError = FakeProgrammingError

    def __init__(self, server: FakeServer):
        self.server = server

    def connect(self, **kwargs):
        conn = FakeConnection(self.server, kwargs)
        self.server.connections.append(conn)
        return conn


def make_runner(**kwargs):
    server = FakeServer()
    runner = StarRocksRunner(host="fe", user="reader", password="pw", **kwargs)
    runner._pymysql = FakePyMySQL(server)
    return runner, server


# ---------------------------------------------------------------- runner tests


class TestStarRocksRunner:
    def test_session_setup(self):
        runner, server = make_runner(
            database="analytics",
            query_timeout=45,
            session_variables={"pipeline_dop": 0},
        )
        server.responses["SELECT 1"] = (["x"], [(1,)])
        runner.execute("SELECT 1")

        conn = server.connections[0]
        assert conn.kwargs["port"] == 9030
        assert conn.kwargs["database"] == "analytics"
        assert conn.kwargs["read_timeout"] == 75
        assert ("SET query_timeout = %s", (45,)) in conn.executed
        assert ("SET pipeline_dop = %s", (0,)) in conn.executed

    def test_external_catalog(self):
        runner, server = make_runner(catalog="hive_lake", database="sales")
        server.responses["SELECT 1"] = (["x"], [(1,)])
        runner.execute("SELECT 1")

        conn = server.connections[0]
        assert conn.kwargs["database"] is None
        statements = [sql for sql, _ in conn.executed]
        assert statements[:2] == ["SET CATALOG `hive_lake`", "USE `sales`"]

    async def test_rows_and_empty_result_keep_columns(self):
        runner, server = make_runner()
        server.responses["SELECT a, b FROM t WHERE 1"] = (["a", "b"], [(1, "x")])
        server.responses["SELECT a, b FROM t WHERE 0"] = (["a", "b"], [])

        df = await runner.run_sql(
            RunSqlToolArgs(sql="SELECT a, b FROM t WHERE 1"), None
        )
        assert df.to_dict("records") == [{"a": 1, "b": "x"}]
        assert df.attrs["truncated"] is False

        empty = await runner.run_sql(
            RunSqlToolArgs(sql="SELECT a, b FROM t WHERE 0"), None
        )
        assert list(empty.columns) == ["a", "b"] and empty.empty

    def test_connection_reused(self):
        runner, server = make_runner()
        server.responses["SELECT"] = (["x"], [(1,)])
        runner.execute("SELECT 1")
        runner.execute("SELECT 2")
        assert len(server.connections) == 1

    def test_row_cap_truncates_and_discards_connection(self):
        runner, server = make_runner(max_rows=3)
        server.responses["SELECT"] = (["n"], [(i,) for i in range(10)])

        df = runner.execute("SELECT n FROM big")
        assert len(df) == 3
        assert df.attrs["truncated"] is True
        assert server.connections[0].closed  # not drained, not reused

        runner.execute("SELECT n FROM big")
        assert len(server.connections) == 2

    def test_row_cap_override(self):
        runner, server = make_runner(max_rows=3)
        server.responses["SELECT"] = (["n"], [(i,) for i in range(10)])
        assert len(runner.execute("SELECT n", max_rows=None)) == 10

    def test_operational_error_discards_connection(self):
        runner, server = make_runner()
        server.responses["SELECT boom"] = FakeOperationalError("lost connection")
        server.responses["SELECT 1"] = (["x"], [(1,)])

        with pytest.raises(FakeOperationalError):
            runner.execute("SELECT boom")
        assert server.connections[0].closed

        runner.execute("SELECT 1")
        assert len(server.connections) == 2

    def test_sql_error_keeps_connection(self):
        runner, server = make_runner()
        server.responses["SELECT bad"] = FakeProgrammingError("unknown column")
        server.responses["SELECT 1"] = (["x"], [(1,)])

        with pytest.raises(FakeProgrammingError):
            runner.execute("SELECT bad")
        runner.execute("SELECT 1")
        assert len(server.connections) == 1

    def test_dead_idle_connection_replaced(self):
        runner, server = make_runner()
        server.responses["SELECT"] = (["x"], [(1,)])
        runner.execute("SELECT 1")
        server.connections[0].closed = True  # server dropped it while idle
        runner.execute("SELECT 1")
        assert len(server.connections) == 2

    def test_invalid_session_variable_rejected(self):
        with pytest.raises(ValueError):
            StarRocksRunner(
                host="fe",
                user="u",
                password="p",
                session_variables={"x = 1; DROP": 1},
            )


# ---------------------------------------------------------- schema + prompt


TABLE_ROWS = [
    ["analytics", "orders", "BASE TABLE", "Customer orders"],
    ["analytics", "orders_v", "VIEW", ""],
]
COLUMN_ROWS = [
    ["analytics", "orders", "order_id", "bigint", "PRI", "order key"],
    ["analytics", "orders", "order date", "date", "", ""],
    ["analytics", "orders", "amount", "decimal(18,2)", "", "gross\namount"],
    ["analytics", "orders_v", "order_id", "bigint", "", ""],
]


class TestSchemaLoader:
    def test_render(self):
        runner, _ = make_runner()
        loader = StarRocksSchemaLoader(runner, databases=["analytics"])
        text = loader.render(TABLE_ROWS, COLUMN_ROWS)
        assert text == (
            "Database schema (catalog: default_catalog):\n"
            "\n"
            "analytics.orders  -- Customer orders\n"
            "  order_id bigint [PRI]  -- order key\n"
            "  `order date` date\n"
            "  amount decimal(18,2)  -- gross amount\n"
            "\n"
            "analytics.orders_v (view)\n"
            "  order_id bigint"
        )

    def test_allow_list_and_column_cap(self):
        runner, _ = make_runner()
        loader = StarRocksSchemaLoader(
            runner, databases=["analytics"], tables=["analytics.orders"], max_columns=2
        )
        text = loader.render(TABLE_ROWS, COLUMN_ROWS)
        assert "orders_v" not in text
        assert "amount" not in text
        assert "1 more columns not shown" in text

    def test_load_queries_information_schema(self):
        runner, server = make_runner(max_rows=1)
        server.responses["SELECT TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE"] = (
            ["s", "t", "ty", "c"],
            [tuple(r) for r in TABLE_ROWS],
        )
        server.responses["SELECT TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME"] = (
            ["s", "t", "c", "ty", "k", "cm"],
            [tuple(r) for r in COLUMN_ROWS],
        )
        loader = StarRocksSchemaLoader(runner, databases=["analytics"], catalog="lake")
        text = loader.load_sync()
        # metadata queries are not subject to the runner's row cap
        assert "orders_v" in text
        sql, params = server.connections[0].executed[-1]
        assert "`lake`.information_schema.columns" in sql
        assert params == ["analytics"]


class TestPromptBuilder:
    async def test_prompt_includes_rules_and_cached_schema(self):
        calls = []

        class Loader:
            async def load(self):
                calls.append(1)
                return "Database schema (catalog: default_catalog):\n\nanalytics.orders"

        builder = StarRocksSystemPromptBuilder(
            schema_loader=Loader(),  # type: ignore[arg-type]
            extra_instructions="Revenue means SUM(amount) of completed orders.",
        )
        from vanna.core.user import User

        user = User(id="u", email="u@example.com")
        first = await builder.build_system_prompt(user, [])
        second = await builder.build_system_prompt(user, [])

        assert first == second  # byte-stable for prompt caching
        assert len(calls) == 1
        assert STARROCKS_SQL_RULES in first
        assert "Revenue means" in first
        assert first.rstrip().endswith("analytics.orders")


# ------------------------------------------------------------------ live test


@pytest.mark.starrocks
@pytest.mark.integration
async def test_live_starrocks():
    runner = StarRocksRunner(
        host=os.environ["STARROCKS_HOST"],
        port=int(os.getenv("STARROCKS_PORT", "9030")),
        user=os.getenv("STARROCKS_USER", "root"),
        password=os.getenv("STARROCKS_PASSWORD", ""),
        max_rows=5,
    )
    try:
        df = await runner.run_sql(
            RunSqlToolArgs(sql="WITH x AS (SELECT 1 AS one) SELECT one FROM x"), None
        )
        assert df.to_dict("records") == [{"one": 1}]

        dbs = runner.execute("SHOW DATABASES")
        assert "information_schema" in set(dbs.iloc[:, 0])

        many = runner.execute("SELECT * FROM TABLE(generate_series(1, 100))")
        assert len(many) == 5 and many.attrs["truncated"]

        schema = StarRocksSchemaLoader(
            runner, databases=["information_schema"], tables=["tables"]
        ).load_sync()
        assert "information_schema.tables" in schema
    finally:
        runner.close()
