"""Generic SQL query execution tool with dependency injection."""

from typing import Any, Dict, List, Optional, Type, cast
import uuid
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


class RunSqlTool(Tool[RunSqlToolArgs]):
    """Tool that executes SQL queries using an injected SqlRunner implementation."""

    def __init__(
        self,
        sql_runner: SqlRunner,
        file_system: Optional[FileSystem] = None,
        custom_tool_name: Optional[str] = None,
        custom_tool_description: Optional[str] = None,
        read_only: bool = True,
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
        """
        self.sql_runner = sql_runner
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

                    # Create result text for LLM with truncated results
                    results_preview = csv_content
                    if len(results_preview) > 1000:
                        results_preview = (
                            results_preview[:1000]
                            + "\n(Results truncated to 1000 characters. FOR LARGE RESULTS YOU DO NOT NEED TO SUMMARIZE THESE RESULTS OR PROVIDE OBSERVATIONS. THE NEXT STEP SHOULD BE A VISUALIZE_DATA CALL)"
                        )

                    result = f"{results_preview}\n\nResults saved to file: {filename}\n\n**IMPORTANT: FOR VISUALIZE_DATA USE FILENAME: {filename}**"

                    row_cap_hit = bool(df.attrs.get("truncated"))
                    if row_cap_hit:
                        result = (
                            f"NOTE: the result was cut off at {row_count} rows (row cap). "
                            "Totals computed from these rows are incomplete; aggregate "
                            "or filter in SQL instead.\n\n" + result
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
