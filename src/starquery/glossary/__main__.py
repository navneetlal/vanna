"""
Check a glossary: ``python -m starquery.glossary check PATH [PATH ...]``.

Always runs the offline checks. With ``STARROCKS_HOST`` set (and
``STARROCKS_PORT``, ``STARROCKS_USER``, ``STARROCKS_PASSWORD``,
``STARROCKS_CATALOG`` as needed) it also checks table and column names and
runs ``EXPLAIN`` on every SQL snippet. Exits 1 when there are problems.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import click

from .models import Glossary
from .validate import GlossaryIssue, check_against_database, check_offline


@click.group()
def cli() -> None:
    """Business glossary tools."""


@cli.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    "--database/--no-database",
    "use_database",
    default=None,
    help="Check against StarRocks (default: when STARROCKS_HOST is set).",
)
def check(paths: Tuple[str, ...], use_database: Optional[bool]) -> None:
    """Validate glossary files or directories."""
    try:
        glossary = Glossary.load(list(paths))
    except ValueError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(1)

    issues = check_offline(glossary)
    if use_database is None:
        use_database = bool(os.getenv("STARROCKS_HOST"))
    if use_database:
        issues += _check_database(glossary)

    for issue in issues:
        click.echo(f"- {issue}", err=True)
    summary = (
        f"{len(glossary.terms)} terms, {len(glossary.joins)} joins, "
        f"{len(glossary.examples)} examples"
        + ("" if use_database else " (offline checks only)")
    )
    if issues:
        click.echo(f"{len(issues)} problem(s) in {summary}", err=True)
        sys.exit(1)
    click.echo(f"OK: {summary}")


def _check_database(glossary: Glossary) -> list[GlossaryIssue]:
    from starquery.integrations.starrocks import StarRocksRunner

    host = os.getenv("STARROCKS_HOST")
    user = os.getenv("STARROCKS_USER")
    if not host or not user:
        raise click.UsageError("STARROCKS_HOST and STARROCKS_USER must be set")
    runner = StarRocksRunner(
        host=host,
        port=int(os.getenv("STARROCKS_PORT", "9030")),
        user=user,
        password=os.getenv("STARROCKS_PASSWORD", ""),
        catalog=os.getenv("STARROCKS_CATALOG") or None,
        pool_size=1,
    )
    try:
        return check_against_database(glossary, runner)
    finally:
        runner.close()


if __name__ == "__main__":
    cli()
