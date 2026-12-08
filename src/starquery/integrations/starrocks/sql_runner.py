"""StarRocks implementation of the SqlRunner interface.

StarRocks speaks the MySQL wire protocol (FE query port, 9030 by default), so
this runner uses PyMySQL. Compared to the plain MySQL runner it adds:

* a small connection pool (StarRocks FE connections are not free),
* a per-session ``query_timeout`` plus a client read timeout,
* a row cap that streams results and stops reading at ``max_rows`` instead of
  buffering the full result set in memory,
* optional external-catalog support (``SET CATALOG``),
* blocking I/O off the event loop (``asyncio.to_thread``).

Connect it as a database user that only has SELECT privileges. The RunSqlTool's
read-only guard is defence in depth, not a substitute for database permissions.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from starquery.capabilities.sql_runner import RunSqlToolArgs, SqlRunner
from starquery.core.tool import ToolContext

logger = logging.getLogger(__name__)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_identifier(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


class StarRocksRunner(SqlRunner):
    """Run SQL against StarRocks and return results as a DataFrame.

    Args:
        host: FE host.
        user: Database user (should be read-only).
        password: Password for ``user``.
        port: FE MySQL-protocol port (default 9030).
        database: Default database, so unqualified table names resolve.
        catalog: Catalog to switch to (``SET CATALOG``); ``None`` keeps
            ``default_catalog``. Use for Hive/Iceberg/... external catalogs.
        query_timeout: Server-side ``query_timeout`` session variable, seconds.
        max_rows: Maximum rows returned per query; extra rows are not read.
            ``None`` disables the cap (not recommended for LLM-generated SQL).
        pool_size: Maximum concurrent connections held by this runner.
        pool_timeout: Seconds to wait for a free connection before failing.
        connect_timeout: TCP connect timeout, seconds.
        session_variables: Extra session variables to ``SET`` on each new
            connection, e.g. ``{"pipeline_dop": 0}``.
        **connect_kwargs: Extra ``pymysql.connect`` arguments (``ssl``, ...).
    """

    def __init__(
        self,
        host: str,
        user: str,
        password: str,
        port: int = 9030,
        database: Optional[str] = None,
        catalog: Optional[str] = None,
        query_timeout: int = 60,
        max_rows: Optional[int] = 10_000,
        pool_size: int = 5,
        pool_timeout: float = 30.0,
        connect_timeout: int = 10,
        session_variables: Optional[Dict[str, Any]] = None,
        **connect_kwargs: Any,
    ):
        try:
            import pymysql
            import pymysql.cursors
        except ImportError as e:
            raise ImportError(
                "PyMySQL is required. Install with: pip install 'starquery[starrocks]'"
            ) from e

        for name in session_variables or {}:
            if not _IDENTIFIER.match(name):
                raise ValueError(f"Invalid session variable name: {name!r}")
        if pool_size < 1:
            raise ValueError("pool_size must be at least 1")

        self._pymysql = pymysql
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.catalog = catalog
        self.query_timeout = int(query_timeout)
        self.max_rows = max_rows
        self.pool_size = pool_size
        self.pool_timeout = pool_timeout
        self.connect_timeout = connect_timeout
        self.session_variables = dict(session_variables or {})
        self.connect_kwargs = connect_kwargs

        self._slots = threading.BoundedSemaphore(pool_size)
        self._idle: List[Any] = []
        self._lock = threading.Lock()
        self._closed = False

    # ------------------------------------------------------------------ public

    async def run_sql(self, args: RunSqlToolArgs, context: ToolContext) -> pd.DataFrame:
        """Execute ``args.sql`` and return the result.

        For queries returning rows, ``df.attrs["truncated"]`` is True when the
        result was cut at ``max_rows``.
        """
        return await asyncio.to_thread(self.execute, args.sql)

    def execute(
        self,
        sql: str,
        params: Optional[Sequence[Any]] = None,
        max_rows: Optional[int] = -1,
    ) -> pd.DataFrame:
        """Run one statement synchronously.

        Args:
            sql: SQL text. With ``params``, uses PyMySQL ``%s`` placeholders.
            params: Optional query parameters.
            max_rows: Row cap for this call; ``-1`` means the runner default,
                ``None`` means no cap.
        """
        limit = self.max_rows if max_rows == -1 else max_rows

        with self._connection() as handle:
            conn = handle["conn"]
            cursor = conn.cursor(self._pymysql.cursors.SSCursor)
            try:
                cursor.execute(sql, params)

                if cursor.description is None:
                    return pd.DataFrame({"rows_affected": [cursor.rowcount]})

                columns = [desc[0] for desc in cursor.description]
                if limit is None:
                    rows = list(cursor.fetchall())
                    truncated = False
                else:
                    rows = list(cursor.fetchmany(limit + 1))
                    truncated = len(rows) > limit
                    rows = rows[:limit]

                if truncated:
                    # Unread rows are still streaming; closing the connection
                    # (instead of draining it) makes StarRocks cancel the query.
                    handle["discard"] = True
                    logger.info("StarRocks result truncated at %s rows", limit)

                df = pd.DataFrame.from_records(rows, columns=columns)
                df.attrs["truncated"] = truncated
                df.attrs["max_rows"] = limit
                return df
            finally:
                if not handle["discard"]:
                    try:
                        cursor.close()
                    except Exception:
                        handle["discard"] = True

    def close(self) -> None:
        """Close all idle connections. In-flight queries finish normally."""
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for conn in idle:
            self._close_quietly(conn)

    # ----------------------------------------------------------------- pooling

    @contextmanager
    def _connection(self) -> Iterator[Dict[str, Any]]:
        if self._closed:
            raise RuntimeError("StarRocksRunner is closed")
        if not self._slots.acquire(timeout=self.pool_timeout):
            raise TimeoutError(
                f"No free StarRocks connection after {self.pool_timeout}s "
                f"(pool_size={self.pool_size})"
            )
        handle: Dict[str, Any] = {"conn": None, "discard": False}
        try:
            handle["conn"] = self._checkout()
            try:
                yield handle
            except (
                self._pymysql.err.OperationalError,
                self._pymysql.err.InterfaceError,
            ):
                # Connection-level failure (lost connection, timeout, ...)
                handle["discard"] = True
                raise
        finally:
            conn = handle["conn"]
            if conn is not None:
                if handle["discard"] or self._closed:
                    self._close_quietly(conn)
                else:
                    with self._lock:
                        self._idle.append(conn)
            self._slots.release()

    def _checkout(self) -> Any:
        while True:
            with self._lock:
                conn = self._idle.pop() if self._idle else None
            if conn is None:
                return self._connect()
            try:
                # No reconnect: a silent reconnect would drop session variables
                conn.ping(reconnect=False)
                return conn
            except Exception:
                self._close_quietly(conn)

    def _connect(self) -> Any:
        conn = self._pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=None if self.catalog else self.database,
            connect_timeout=self.connect_timeout,
            read_timeout=self.query_timeout + 30,
            write_timeout=self.query_timeout + 30,
            autocommit=True,
            charset="utf8mb4",
            **self.connect_kwargs,
        )
        try:
            with conn.cursor() as cur:
                if self.catalog:
                    cur.execute(f"SET CATALOG {_quote_identifier(self.catalog)}")
                    if self.database:
                        cur.execute(f"USE {_quote_identifier(self.database)}")
                cur.execute("SET query_timeout = %s", (self.query_timeout,))
                for name, value in self.session_variables.items():
                    cur.execute(f"SET {name} = %s", (value,))
        except Exception:
            self._close_quietly(conn)
            raise
        return conn

    @staticmethod
    def _close_quietly(conn: Any) -> None:
        try:
            conn.close()
        except Exception:
            pass
