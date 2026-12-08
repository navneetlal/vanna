"""
Business glossary: the team's shared vocabulary, mapped to the warehouse.

A glossary is one or more YAML files kept in git and owned by the people who
own the definitions. It holds:

- ``terms``: business words and their synonyms, what they mean, and
  optionally the SQL that implements them;
- ``joins``: how tables relate, so the model joins on the right keys;
- ``examples``: trusted question -> SQL pairs;
- ``instructions``: house rules that apply everywhere (fiscal calendar,
  currency, which tables are authoritative).

Example::

    instructions: Fiscal years start on April 1.
    terms:
      - term: active customer
        synonyms: [live client]
        definition: Customer with a paid order in the last 90 days.
        kind: filter
        sql: shop.orders.status = 'PAID' AND shop.orders.created_at >= CURDATE() - INTERVAL 90 DAY
        tables: [shop.orders]
    joins:
      - condition: shop.orders.customer_id = crm.customers.id
        note: many orders per customer
    examples:
      - question: GMV by month this year
        sql: SELECT ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TermKind = Literal["metric", "filter", "dimension"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GlossaryTerm(_Strict):
    """A business term.

    ``kind`` says how ``sql`` is used: ``metric`` is an aggregate expression
    (``SUM(...)``), ``dimension`` a per-row expression, ``filter`` a
    condition for ``WHERE``. ``tables`` lists the ``database.table`` names
    ``sql`` reads, so it can be validated with ``EXPLAIN``.
    """

    term: str = Field(min_length=1)
    synonyms: List[str] = Field(default_factory=list)
    definition: str = Field(min_length=1)
    kind: Optional[TermKind] = None
    sql: Optional[str] = None
    tables: List[str] = Field(default_factory=list)

    @field_validator("synonyms", "tables")
    @classmethod
    def _no_blank_items(cls, values: List[str]) -> List[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("must not contain empty entries")
        return cleaned

    @model_validator(mode="after")
    def _sql_needs_kind(self) -> "GlossaryTerm":
        if self.sql is not None and not self.sql:
            self.sql = None
        if self.sql and self.kind is None:
            raise ValueError(
                f"term {self.term!r}: 'kind' (metric, filter or dimension) is "
                "required when 'sql' is given"
            )
        if self.sql and ";" in self.sql:
            raise ValueError(f"term {self.term!r}: 'sql' must not contain ';'")
        return self

    @property
    def names(self) -> List[str]:
        return [self.term, *self.synonyms]


class GlossaryJoin(_Strict):
    """A join path, e.g. ``shop.orders.customer_id = crm.customers.id``."""

    # Not "on": YAML 1.1 reads a bare `on:` key as the boolean True.
    condition: str = Field(min_length=3)
    note: Optional[str] = None


class GlossaryExample(_Strict):
    """A trusted question and the SQL that answers it."""

    question: str = Field(min_length=1)
    sql: str = Field(min_length=1)
    notes: Optional[str] = None


class Glossary(_Strict):
    instructions: Optional[str] = None
    terms: List[GlossaryTerm] = Field(default_factory=list)
    joins: List[GlossaryJoin] = Field(default_factory=list)
    examples: List[GlossaryExample] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> "Glossary":
        seen: Dict[str, str] = {}
        for term in self.terms:
            for name in term.names:
                key = " ".join(name.lower().split())
                if key in seen:
                    raise ValueError(
                        f"{name!r} is defined by both {seen[key]!r} and {term.term!r}"
                    )
                seen[key] = term.term
        return self

    @property
    def is_empty(self) -> bool:
        return not (self.instructions or self.terms or self.joins or self.examples)

    @classmethod
    def from_yaml(cls, text: str) -> "Glossary":
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError("a glossary file must be a YAML mapping")
        return cls.model_validate(data)

    @classmethod
    def load(cls, paths: Union[str, Path, Sequence[Union[str, Path]]]) -> "Glossary":
        """Load and merge glossary files.

        ``paths`` may name files or directories (every ``*.yaml`` / ``*.yml``
        inside, in name order), so separate teams can own separate files.
        Term names and synonyms must be unique across all of them.
        """
        if isinstance(paths, (str, Path)):
            paths = [paths]
        parts = []
        for file in _expand(Path(p) for p in paths):
            try:
                parts.append(cls.from_yaml(file.read_text(encoding="utf-8")))
            except Exception as exc:
                raise ValueError(f"{file}: {exc}") from exc
        return cls.merge(parts)

    @classmethod
    def merge(cls, parts: Iterable["Glossary"]) -> "Glossary":
        instructions: List[str] = []
        data: Dict[str, List[Any]] = {"terms": [], "joins": [], "examples": []}
        for part in parts:
            if part.instructions:
                instructions.append(part.instructions)
            data["terms"].extend(part.terms)
            data["joins"].extend(part.joins)
            data["examples"].extend(part.examples)
        return cls(instructions="\n\n".join(instructions) or None, **data)


def _expand(paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(
                p
                for p in path.iterdir()
                if p.suffix in (".yaml", ".yml") and p.is_file()
            )
            if not found:
                raise ValueError(f"{path}: no .yaml or .yml files")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"{path}: no such file or directory")
    return files
