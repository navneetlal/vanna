"""Generic SQL query execution tool with dependency injection."""

from typing import Any, Dict, List, Optional, Tuple, Type, cast
import time
import uuid

import pandas as pd

from starquery.core import trace
from starquery.core.tool import Tool, ToolContext, ToolResult
from starquery.components import (
    UiComponent,
    DataFrameComponent,
    NotificationComponent,
    ComponentType,
    SimpleTextComponent,
)
from starquery.capabilities.sql_runner import (
    RunSqlToolArgs,
    SqlNotAllowedError,
    SqlRunner,
    check_read_only,
)
from starquery.capabilities.file_system import FileSystem
from starquery.integrations.local import LocalFileSystem

_RESULT_SET_KEYWORDS = {"SELECT", "WITH", "SHOW", "DESC", "DESCRIBE", "EXPLAIN"}

# About 5,000 tokens: a few hundred rows of a typical aggregate result.
DEFAULT_MAX_RESULT_CHARS = 20_000


def _csv_preview(df: pd.DataFrame, csv_content: str, max_chars: int) -> Tuple[str, int]:
    """Return the longest CSV prefix of whole rows within ``max_chars``.

    Rows are rendered by pandas exactly as in the saved file, so values that
    contain commas or newlines stay intact. Returns ``(text, rows_shown)``.
    """
    if len(csv_content) <= max_chars:
        return csv_content, len(df)
    lo, hi = 0, len(df) - 1  # the full result is known not to fit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(df.head(mid).to_csv(index=False)) <= max_chars:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        # Not even the first row fits: show it cut short rather than nothing.
        return df.head(1).to_csv(index=False)[:max_chars] + " [cut off]\n", 1
    return df.head(lo).to_csv(index=False), lo


class RunSqlTool(Tool[RunSqlToolArgs]):
    """Tool that executes SQL queries using an injected SqlRunner implementation."""

    def __init__(
        self,
        sql_runner: SqlRunner,
        file_system: Optional[FileSystem] = None,
        custom_tool_name: Optional[str] = None,
        custom_tool_description: Optional[str] = None,
        read_only: bool = True,
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    ):
        """Initialize the tool with a SqlRunner implementation.

        Args:
            sql_runner: SqlRunner implementation that handles actual query execution
            file_system: FileSystem implementation for saving results (defaults to LocalFileSystem)
            custom_tool_name: Optional custom name for the tool (overrides default "run_sql")
            custom_tool_description: Optional custom description for the tool (overrides default description)
            read_only: Reject anything but a single SELECT/WITH/SHOW/DESCRIBE/EXPLAIN
                statement before it reaches the database (default True). Keep the
                database user read-only as well; this check is defence in depth.
            max_result_chars: Most characters of a result the model reads, as
                CSV. Longer results are cut at a whole row and the model is told
                how many rows it saw. API clients always get every row.
        """
        if max_result_chars < 1:
            raise ValueError("max_result_chars must be at least 1")
        self.sql_runner = sql_runner
        self.max_result_chars = max_result_chars
        self.file_system = file_system or LocalFileSystem()
        self._custom_name = custom_tool_name
        self._custom_description = custom_tool_description
        self.read_only = read_only

    @property
    def name(self) -> str:
        return self._custom_name if self._custom_name else "run_sql"

    @property
    def description(self) -> str:
        return (
            self._custom_description
            if self._custom_description
            else "Execute SQL queries against the configured database"
        )

    def get_args_schema(self) -> Type[RunSqlToolArgs]:
        return RunSqlToolArgs

    async def execute(self, context: ToolContext, args: RunSqlToolArgs) -> ToolResult:
        """Execute a SQL query using the injected SqlRunner."""
        started = time.perf_counter()
        result = await self._execute(context, args)
        meta = result.metadata or {}
        trace.emit(
            "sql",
            conversation_id=context.conversation_id,
            request_id=context.request_id,
            user_id=context.user.id,
            tool=self.name,
            sql=args.sql,
            success=result.success,
            error=result.error,
            error_type=meta.get("error_type"),
            row_count=meta.get("row_count"),
            rows_shown=meta.get("rows_shown_to_llm"),
            row_cap_hit=meta.get("truncated"),
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return result

    async def _execute(self, context: ToolContext, args: RunSqlToolArgs) -> ToolResult:
        if self.read_only:
            try:
                check_read_only(args.sql)
            except SqlNotAllowedError as e:
                return self._error_result(
                    f"Query rejected: {e}", error_type="sql_not_allowed"
                )

        try:
            # Use the injected SqlRunner to execute the query
            df = await self.sql_runner.run_sql(args, context)

            first_word = args.sql.strip().split(None, 1)
            query_type = first_word[0].upper().lstrip("(") if first_word else ""

            # A result set has columns (SELECT, WITH, SHOW, DESCRIBE, EXPLAIN,
            # ...); a write returns at most a ``rows_affected`` count.
            columns_list = [str(c) for c in df.columns]
            returns_rows = (
                bool(columns_list) and columns_list != ["rows_affected"]
            ) or (
                # Some runners return a bare DataFrame() for an empty result set
                not columns_list and query_type in _RESULT_SET_KEYWORDS
            )

            if returns_rows:
                # Handle queries that return a result set
                if df.empty:
                    result = "Query executed successfully. No rows returned."
                    if columns_list:
                        result += f" Columns: {', '.join(columns_list)}"
                    ui_component = UiComponent(
                        rich_component=DataFrameComponent(
                            rows=[],
                            columns=columns_list,
                            title="Query Results",
                            description="No rows returned",
                        ),
                        simple_component=SimpleTextComponent(text=result),
                    )
                    metadata = {
                        "row_count": 0,
                        "columns": columns_list,
                        "query_type": query_type,
                        "results": [],
                    }
                else:
                    # Convert DataFrame to records
                    results_data = df.to_dict("records")
                    columns = df.columns.tolist()
                    row_count = len(df)

                    # Write DataFrame to CSV file for downstream tools
                    file_id = str(uuid.uuid4())[:8]
                    filename = f"query_results_{file_id}.csv"
                    csv_content = df.to_csv(index=False)
                    await self.file_system.write_file(
                        filename, csv_content, context, overwrite=True
                    )

                    # The model reads as much of the result as fits; the user
                    # gets every row through the table component.
                    preview, rows_shown = _csv_preview(
                        df, csv_content, self.max_result_chars
                    )
                    notes: List[str] = []
                    row_cap_hit = bool(df.attrs.get("truncated"))
                    if row_cap_hit:
                        notes.append(
                            f"NOTE: the database result was cut off at {row_count} "
                            "rows (row cap), so it is incomplete."
                        )
                    if rows_shown < row_count:
                        notes.append(
                            f"NOTE: showing the first {rows_shown} of {row_count} rows "
                            f"(limit {self.max_result_chars:,} characters). The user "
                            "sees every row as a table."
                        )
                    if notes:
                        notes.append(
                            "Do not compute totals, averages or rankings from the "
                            "rows below; run an aggregating or filtered query instead."
                        )
                        result = "\n".join(notes) + "\n\n" + preview
                    else:
                        result = (
                            f"{row_count} row(s). The user sees them as a table.\n\n"
                            + preview
                        )

                    # Create DataFrame component for UI
                    dataframe_component = DataFrameComponent.from_records(
                        records=cast(List[Dict[str, Any]], results_data),
                        title="Query Results",
                        description=f"SQL query returned {row_count} rows with {len(columns)} columns",
                    )

                    ui_component = UiComponent(
                        rich_component=dataframe_component,
                        simple_component=SimpleTextComponent(text=result),
                    )

                    metadata = {
                        "row_count": row_count,
                        "columns": columns,
                        "query_type": query_type,
                        "results": results_data,
                        "output_file": filename,
                        "truncated": row_cap_hit,
                        "rows_shown_to_llm": rows_shown,
                    }
            else:
                # Writes (only reachable with read_only=False). Runners report
                # the count as a single-row DataFrame with a rows_affected column.
                if "rows_affected" in df.columns and not df.empty:
                    rows_affected = int(df["rows_affected"].iloc[0])
                else:
                    rows_affected = 0
                result = (
                    f"Query executed successfully. {rows_affected} row(s) affected."
                )

                metadata = {"rows_affected": rows_affected, "query_type": query_type}
                ui_component = UiComponent(
                    rich_component=NotificationComponent(
                        type=ComponentType.NOTIFICATION, level="success", message=result
                    ),
                    simple_component=SimpleTextComponent(text=result),
                )

            return ToolResult(
                success=True,
                result_for_llm=result,
                ui_component=ui_component,
                metadata=metadata,
            )

        except Exception as e:
            return self._error_result(
                f"Error executing query: {str(e)}", error_type="sql_error"
            )

    @staticmethod
    def _error_result(error_message: str, error_type: str) -> ToolResult:
        return ToolResult(
            success=False,
            result_for_llm=error_message,
            ui_component=UiComponent(
                rich_component=NotificationComponent(
                    type=ComponentType.NOTIFICATION,
                    level="error",
                    message=error_message,
                ),
                simple_component=SimpleTextComponent(text=error_message),
            ),
            error=error_message,
            metadata={"error_type": error_type},
        )
