"""MySQL implementation of SqlRunner interface."""

import asyncio
from typing import Optional

import pandas as pd

from starquery.capabilities.sql_runner import SqlRunner, RunSqlToolArgs
from starquery.core.tool import ToolContext


class MySQLRunner(SqlRunner):
    """MySQL implementation of the SqlRunner interface."""

    def __init__(
        self,
        host: str,
        database: str,
        user: str,
        password: str,
        port: int = 3306,
        **kwargs,
    ):
        """Initialize with MySQL connection parameters.

        Args:
            host: Database host address
            database: Database name
            user: Database user
            password: Database password
            port: Database port (default: 3306)
            **kwargs: Additional PyMySQL connection parameters
        """
        try:
            import pymysql.cursors

            self.pymysql = pymysql
        except ImportError as e:
            raise ImportError(
                "PyMySQL package is required. Install with: pip install 'starquery[mysql]'"
            ) from e

        self.host = host
        self.database = database
        self.user = user
        self.password = password
        self.port = port
        self.kwargs = kwargs

    async def run_sql(self, args: RunSqlToolArgs, context: ToolContext) -> pd.DataFrame:
        """Execute SQL query against MySQL database and return results as DataFrame.

        Args:
            args: SQL query arguments
            context: Tool execution context

        Returns:
            DataFrame with query results

        Raises:
            pymysql.Error: If query execution fails
        """
        return await asyncio.to_thread(self._run_sql_sync, args.sql)

    def _run_sql_sync(self, sql: str) -> pd.DataFrame:
        conn = self.pymysql.connect(
            host=self.host,
            user=self.user,
            password=self.password,
            database=self.database,
            port=self.port,
            **self.kwargs,
        )

        try:
            with conn.cursor() as cursor:
                cursor.execute(sql)
                if cursor.description is None:
                    conn.commit()
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})
                columns = [desc[0] for desc in cursor.description]
                return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)
        finally:
            conn.close()
