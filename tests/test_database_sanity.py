"""
Sanity tests for database implementations.

These tests verify that:
1. Each database implementation correctly implements the SqlRunner interface
2. Imports are working correctly for all database modules
3. Basic class instantiation works (without requiring actual database connections)

Note: These tests do NOT execute actual queries against databases.
They are lightweight sanity checks for the implementation structure.
"""

from inspect import iscoroutinefunction, signature


class TestSqlRunnerInterface:
    """Test that the SqlRunner interface is properly defined."""

    def test_sql_runner_is_abstract(self):
        from abc import ABC

        from starquery.capabilities.sql_runner import SqlRunner

        assert issubclass(SqlRunner, ABC)
        assert getattr(SqlRunner.run_sql, "__isabstractmethod__", False)

    def test_run_sql_method_signature(self):
        from starquery.capabilities.sql_runner import SqlRunner

        params = list(signature(SqlRunner.run_sql).parameters.keys())
        assert params == ["self", "args", "context"]

    def test_run_sql_is_async(self):
        from starquery.capabilities.sql_runner import SqlRunner

        assert iscoroutinefunction(SqlRunner.run_sql)


class TestRunSqlToolArgsModel:
    """Test the RunSqlToolArgs model."""

    def test_run_sql_tool_args(self):
        from pydantic import BaseModel

        from starquery.capabilities.sql_runner import RunSqlToolArgs

        assert issubclass(RunSqlToolArgs, BaseModel)
        assert RunSqlToolArgs(sql="SELECT 1").sql == "SELECT 1"


class TestSqliteRunner:
    """Sanity tests for SqliteRunner implementation."""

    def test_sqlite_runner_implements_sql_runner(self):
        from starquery.capabilities.sql_runner import SqlRunner
        from starquery.integrations.sqlite import SqliteRunner

        assert issubclass(SqliteRunner, SqlRunner)
        assert not getattr(SqliteRunner.run_sql, "__isabstractmethod__", False)

    def test_sqlite_runner_instantiation(self):
        from starquery.integrations.sqlite import SqliteRunner

        runner = SqliteRunner(database_path="/tmp/test.db")
        assert runner.database_path == "/tmp/test.db"


class TestMySQLRunner:
    """Sanity tests for MySQLRunner implementation."""

    def test_mysql_runner_implements_sql_runner(self):
        from starquery.capabilities.sql_runner import SqlRunner
        from starquery.integrations.mysql import MySQLRunner

        assert issubclass(MySQLRunner, SqlRunner)
        assert not getattr(MySQLRunner.run_sql, "__isabstractmethod__", False)

    def test_mysql_runner_instantiation(self):
        from starquery.integrations.mysql import MySQLRunner

        runner = MySQLRunner(
            host="localhost", database="test-db", user="test-user", password="test-pass"
        )
        assert runner.host == "localhost"
