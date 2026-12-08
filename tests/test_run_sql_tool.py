"""
Tests for RunSqlTool result handling and the read-only SQL guard.

Uses a throwaway SQLite database; no network or external services needed.
"""

import sqlite3
import uuid

import pandas as pd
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


def _frame_tool(tmp_path, df, **kwargs):
    """A RunSqlTool whose runner returns ``df`` for any query."""
    from starquery.capabilities.sql_runner import SqlRunner

    class FrameRunner(SqlRunner):
        async def run_sql(self, args, context):
            return df.copy()

    return RunSqlTool(
        sql_runner=FrameRunner(),
        file_system=LocalFileSystem(working_directory=str(tmp_path / "files")),
        **kwargs,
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
            "NOTE: the database result was cut off at 2 rows"
        )
        assert "Do not compute totals" in result.result_for_llm

    async def test_small_result_is_shown_whole(self, db_path, tmp_path, context):
        tool = make_tool(db_path, tmp_path)
        result = await tool.execute(
            context, RunSqlToolArgs(sql="SELECT id, region FROM orders ORDER BY id")
        )
        text = result.result_for_llm
        assert (
            text
            == "3 row(s). The user sees them as a table.\n\nid,region\n1,west\n2,west\n3,east\n"
        )
        assert result.metadata["rows_shown_to_llm"] == 3
        assert "visualize" not in text.lower()
        assert "NOTE" not in text

    async def test_month_of_daily_totals_fits_by_default(self, tmp_path, context):
        days = pd.date_range("2026-11-01", periods=30).strftime("%Y-%m-%d")
        tool = _frame_tool(
            tmp_path, pd.DataFrame({"day": days, "revenue": [123456.78] * 30})
        )
        result = await tool.execute(context, RunSqlToolArgs(sql="SELECT 1"))
        assert result.metadata["rows_shown_to_llm"] == 30
        assert "NOTE" not in result.result_for_llm

    async def test_long_result_is_cut_at_a_whole_row(self, tmp_path, context):
        df = pd.DataFrame(
            {"id": range(1000), "label": [f"row-{i}" for i in range(1000)]}
        )
        tool = _frame_tool(tmp_path, df, max_result_chars=500)
        result = await tool.execute(context, RunSqlToolArgs(sql="SELECT 1"))

        shown = result.metadata["rows_shown_to_llm"]
        notes, preview = result.result_for_llm.split("\n\n", 1)
        assert 0 < shown < 1000
        assert len(preview) <= 500
        assert preview.endswith(f"{shown - 1},row-{shown - 1}\n")
        # One more row would not have fitted.
        assert len(df.head(shown + 1).to_csv(index=False)) > 500
        assert f"showing the first {shown} of 1000 rows" in notes
        assert "The user sees every row as a table." in notes
        assert "Do not compute totals" in notes
        # The user still gets everything.
        assert result.metadata["row_count"] == 1000
        assert len(result.metadata["results"]) == 1000

    async def test_quoted_values_are_not_split(self, tmp_path, context):
        df = pd.DataFrame({"note": ["a, b\nc"] * 50})
        tool = _frame_tool(tmp_path, df, max_result_chars=60)
        result = await tool.execute(context, RunSqlToolArgs(sql="SELECT 1"))
        preview = result.result_for_llm.split("\n\n", 1)[1]
        assert preview.count('"a, b\nc"') == result.metadata["rows_shown_to_llm"]

    async def test_single_oversized_row_is_cut_short(self, tmp_path, context):
        tool = _frame_tool(
            tmp_path, pd.DataFrame({"blob": ["x" * 500]}), max_result_chars=50
        )
        result = await tool.execute(context, RunSqlToolArgs(sql="SELECT 1"))
        assert result.metadata["rows_shown_to_llm"] == 1
        assert result.result_for_llm.endswith(" [cut off]\n")

    def test_max_result_chars_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError):
            _frame_tool(tmp_path, pd.DataFrame(), max_result_chars=0)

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
