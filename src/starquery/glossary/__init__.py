"""
Business glossary: map the team's vocabulary onto the warehouse.

See :mod:`starquery.glossary.models` for the YAML format. Check a glossary with::

    python -m starquery.glossary check glossary/
"""

from .models import Glossary, GlossaryExample, GlossaryJoin, GlossaryTerm
from .prompt import (
    CONTEXT_HEADING,
    DEFAULT_MAX_PROMPT_CHARS,
    GlossaryContextEnhancer,
    GlossaryMatch,
    GlossaryMatcher,
    fits_prompt,
    glossary_prompt_section,
    render_glossary,
)
from .validate import GlossaryIssue, check_against_database, check_offline

__all__ = [
    "CONTEXT_HEADING",
    "DEFAULT_MAX_PROMPT_CHARS",
    "Glossary",
    "GlossaryContextEnhancer",
    "GlossaryExample",
    "GlossaryIssue",
    "GlossaryJoin",
    "GlossaryMatch",
    "GlossaryMatcher",
    "GlossaryTerm",
    "check_against_database",
    "check_offline",
    "fits_prompt",
    "glossary_prompt_section",
    "render_glossary",
]
