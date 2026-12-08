"""
CLI for running StarQuery Agents servers with example agents.
"""

import importlib
import json
from typing import Dict, Optional, Any, cast, TextIO

import click

from ...core import Agent


class ExampleAgentLoader:
    """Loads example agents for the CLI."""

    @staticmethod
    def list_available_examples() -> Dict[str, str]:
        """Return available examples with descriptions."""
        return {
            "mock_quickstart": "Offline agent with a mock LLM (no keys needed)",
            "starrocks_agent": "Claude answering questions over StarRocks (configured from env)",
        }

    @staticmethod
    def load_example_agent(example_name: str) -> Agent:
        """Load an example agent by name.

        Args:
            example_name: Name of the example to load

        Returns:
            Configured agent instance

        Raises:
            ValueError: If example not found or failed to load
        """
        try:
            # Import the example module
            module = importlib.import_module(f"starquery.examples.{example_name}")

            # Look for standard factory functions
            factory_functions = [
                "create_demo_agent",
                "create_agent",
                "create_basic_demo",
            ]

            for func_name in factory_functions:
                if hasattr(module, func_name):
                    factory = getattr(module, func_name)
                    return cast(Agent, factory())

            # Look for module-level agent instances
            if hasattr(module, "main_agent"):
                return cast(Agent, module.main_agent)

            raise AttributeError(f"No agent factory found in {example_name}")

        except ImportError as e:
            raise ValueError(f"Example '{example_name}' not found: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load example '{example_name}': {e}")


DEFAULT_EXAMPLE = "mock_quickstart"


@click.command()
@click.option("--port", default=8000, help="Port to run server on")
@click.option("--host", default="127.0.0.1", help="Host to bind server to")
@click.option(
    "--example",
    default=DEFAULT_EXAMPLE,
    show_default=True,
    help="Example agent to use (use --list-examples to see options)",
)
@click.option("--list-examples", is_flag=True, help="List available example agents")
@click.option(
    "--config", type=click.File("r"), help="JSON config file for server settings"
)
def main(
    port: int,
    host: str,
    example: str,
    list_examples: bool,
    config: Optional[click.File],
) -> None:
    """Run the StarQuery FastAPI server with an example agent."""

    if list_examples:
        click.echo("Available example agents:")
        examples = ExampleAgentLoader.list_available_examples()
        for name, description in examples.items():
            click.echo(f"  {name:20} - {description}")
        return

    server_config: Dict[str, Any] = {}
    if config:
        server_config = json.load(cast(TextIO, config))

    try:
        agent = ExampleAgentLoader.load_example_agent(example)
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(f"✓ Loaded example agent: {example}")

    from ..fastapi.app import StarQueryFastAPIServer

    server = StarQueryFastAPIServer(agent, config=server_config)
    click.echo(f"🚀 Starting FastAPI server on http://{host}:{port}")
    click.echo(f"📖 API docs available at http://{host}:{port}/docs")
    try:
        server.run(host=host, port=port)
    except KeyboardInterrupt:
        click.echo("\n👋 Server stopped")


if __name__ == "__main__":
    main()
