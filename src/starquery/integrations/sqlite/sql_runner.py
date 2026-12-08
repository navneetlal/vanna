"""SQLite implementation of SqlRunner interface."""

import asyncio
import sqlite3

import pandas as pd

from starquery.capabilities.sql_runner import SqlRunner, RunSqlToolArgs
from starquery.core.tool import ToolContext


class SqliteRunner(SqlRunner):
    """SQLite implementation of the SqlRunner interface."""

    def __init__(self, database_path: str):
        """Initialize with a SQLite database path.

        Args:
            database_path: Path to the SQLite database file
        """
        self.database_path = database_path

    async def run_sql(self, args: RunSqlToolArgs, context: ToolContext) -> pd.DataFrame:
        """Execute SQL query against SQLite database and return results as DataFrame.

        Args:
            args: SQL query arguments
            context: Tool execution context

        Returns:
            DataFrame with query results

        Raises:
            sqlite3.Error: If query execution fails
        """
        return await asyncio.to_thread(self._run_sql_sync, args.sql)

    def _run_sql_sync(self, sql: str) -> pd.DataFrame:
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        try:
            cursor.execute(sql)

            if cursor.description is not None:
                # Statement produced a result set (SELECT, WITH, PRAGMA, ...)
                columns = [desc[0] for desc in cursor.description]
                return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)

            # Write statement (INSERT, UPDATE, DELETE, ...)
            conn.commit()
            return pd.DataFrame({"rows_affected": [cursor.rowcount]})

        finally:
            cursor.close()
            conn.close()
