"""
Tests for RunSqlTool result handling and the read-only SQL guard.

Uses a throwaway SQLite database; no network or external services needed.
"""

import sqlite3
import uuid

import pytest

from starquery.capabilities.sql_runner import SqlNotAllowedError, check_read_only
from starquery.core.tool import ToolContext
from starquery.core.user import User
from starquery.integrations.local import LocalFileSystem
from starquery.integrations.local.agent_memory import DemoAgentMemory
from starquery.integrations.sqlite import SqliteRunner
from starquery.tools import RunSqlTool
from starquery.capabilities.sql_runner import RunSqlToolArgs


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL);
        INSERT INTO orders (region, amount) VALUES
            ('west', 10.0), ('west', 5.0), ('east', 7.5);
        """
    )
    conn.commit()
    conn.close()
    return str(path)


@pytest.fixture
def context():
    return ToolContext(
        user=User(id="u1", email="u1@example.com", group_memberships=["user"]),
        conversation_id=str(uuid.uuid4()),
        request_id=str(uuid.uuid4()),
        agent_memory=DemoAgentMemory(),
    )


def make_tool(db_path, tmp_path, **kwargs):
    return RunSqlTool(
        sql_runner=SqliteRunner(database_path=db_path),
        file_system=LocalFileSystem(working_directory=str(tmp_path / "files")),
        **kwargs,
    )


class TestRunSqlToolResults:
    async def test_select_returns_rows(self, db_path, tmp_path, context):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(
            context, RunSqlToolArgs(sql="SELECT region FROM orders ORDER BY id")
        )
        assert result.success
        assert result.metadata["row_count"] == 3
        assert result.metadata["columns"] == ["region"]

    async def test_cte_returns_rows(self, db_path, tmp_path, context):
        """WITH ... SELECT used to be misclassified as a write and lose its rows."""
        tool = make_tool(db_path, tmp_path)
        sql = (
            "WITH t AS (SELECT region, SUM(amount) AS total FROM orders GROUP BY region) "
            "SELECT * FROM t ORDER BY total DESC"
        )
        result = await tool.execute(context, RunSqlToolArgs(sql=sql))
        assert result.success
        assert result.metadata["row_count"] == 2
        assert result.metadata["results"][0] == {"region": "west", "total": 15.0}

    async def test_lowercase_and_leading_whitespace(self, db_path, tmp_path, context):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(
            context, RunSqlToolArgs(sql="\n  select count(*) as n from orders")
        )
        assert result.metadata["results"] == [{"n": 3}]

    async def test_empty_result_keeps_columns(self, db_path, tmp_path, context):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(
            context,
            RunSqlToolArgs(sql="SELECT id, region FROM orders WHERE region = 'none'"),
        )
        assert result.success
        assert result.metadata["row_count"] == 0
        assert result.metadata["columns"] == ["id", "region"]
        assert "No rows returned" in result.result_for_llm

    async def test_row_cap_is_reported_to_model(self, tmp_path, context):
        import pandas as pd

        from starquery.capabilities.sql_runner import SqlRunner

        class CappedRunner(SqlRunner):
            async def run_sql(self, args, context):
                df = pd.DataFrame({"n": [1, 2]})
                df.attrs["truncated"] = True
                return df

        tool = RunSqlTool(
            sql_runner=CappedRunner(),
            file_system=LocalFileSystem(working_directory=str(tmp_path / "files")),
        )
        result = await tool.execute(context, RunSqlToolArgs(sql="SELECT n FROM t"))
        assert result.metadata["truncated"] is True
        assert result.result_for_llm.startswith(
            "NOTE: the result was cut off at 2 rows"
        )

    async def test_sql_error_is_reported(self, db_path, tmp_path, context):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(
            context, RunSqlToolArgs(sql="SELECT nope FROM orders")
        )
        assert not result.success
        assert result.metadata["error_type"] == "sql_error"


class TestRunSqlToolReadOnly:
    @pytest.mark.parametrize(
        "sql",
        [
            "DELETE FROM orders",
            "DROP TABLE orders",
            "SELECT 1; DELETE FROM orders",
            "UPDATE orders SET amount = 0",
        ],
    )
    async def test_writes_rejected_and_not_executed(
        self, db_path, tmp_path, context, sql
    ):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(context, RunSqlToolArgs(sql=sql))
        assert not result.success
        assert result.metadata["error_type"] == "sql_not_allowed"

        conn = sqlite3.connect(db_path)
        assert conn.execute("SELECT COUNT(*), SUM(amount) FROM orders").fetchone() == (
            3,
            22.5,
        )
        conn.close()

    async def test_writes_allowed_when_read_only_disabled(
        self, db_path, tmp_path, context
    ):
        tool = make_tool(db_path, tmp_path, read_only=False)
        result = await tool.execute(
            context, RunSqlToolArgs(sql="DELETE FROM orders WHERE region = 'west'")
        )
        assert result.success
        assert result.metadata["rows_affected"] == 2


class TestReadOnlyGuard:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1",
            "select * from t where x = 'drop table y'",
            "WITH a AS (SELECT 1 x) SELECT * FROM a",
            "(SELECT 1) UNION ALL (SELECT 2)",
            "SHOW TABLES",
            "SHOW CREATE TABLE db.t",
            "DESC t",
            "DESCRIBE default_catalog.db.t",
            "EXPLAIN SELECT 1",
            "EXPLAIN VERBOSE SELECT * FROM t",
            "/* c */ SELECT /*+ SET_VAR(query_timeout=10) */ replace(a,'x','y') FROM t;",
            "-- comment\nSELECT `delete` FROM t",
            "SELECT * FROM hive_catalog.db.t LIMIT 10",
        ],
    )
    def test_allowed(self, sql):
        check_read_only(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "",
            " ; ",
            "DELETE FROM t",
            "INSERT INTO t SELECT 1",
            "INSERT OVERWRITE t SELECT 1",
            "WITH a AS (SELECT 1) INSERT INTO t SELECT * FROM a",
            "SELECT 1; DROP TABLE t",
            "CREATE TABLE t AS SELECT 1",
            "TRUNCATE TABLE t",
            "ALTER TABLE t ADD COLUMN c INT",
            "SET GLOBAL query_timeout = 1",
            "USE db",
            "GRANT SELECT ON *.* TO u",
            "KILL 123",
            "SELECT * FROM t INTO OUTFILE 's3://bucket/x'",
            "EXPLAIN ANALYZE SELECT 1",
            "EXPLAIN INSERT INTO t VALUES (1)",
            "SUBMIT TASK AS INSERT INTO t SELECT 1",
            "EXPORT TABLE t TO 's3://x'",
            "ADMIN SET FRONTEND CONFIG ('a' = 'b')",
            "(DELETE FROM t)",
        ],
    )
    def test_rejected(self, sql):
        with pytest.raises(SqlNotAllowedError):
            check_read_only(sql)
