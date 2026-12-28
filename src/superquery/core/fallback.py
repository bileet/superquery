"""Structured-output LLM helpers for full-plan fallback and unresolved-field extraction."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, create_model

from superquery.providers import LLMProvider

from .compiler import FieldFilter, SearchPlan, UnresolvedFilter
from .dates import CalendarDate, ExactDate
from .filters import (
    ExactNumber,
    IdentifierMatch,
    NumberComparison,
    NumberRange,
    TextMatch,
)


class _RangeValue(BaseModel):
    min_value: float | None = None
    max_value: float | None = None


class _DateRangeValue(BaseModel):
    start: date
    end: date


def _field_type_for(item: UnresolvedFilter) -> tuple[Any, str]:
    if item.kind == "number_range":
        return _RangeValue | None, f"Numeric range (min_value, max_value) for '{item.field}'."
    if item.kind in ("number_exact", "number_comparison"):
        return float | None, f"Numeric value for '{item.field}' ({item.operator or 'exact'})."
    if item.kind == "exact":
        return date | None, f"Exact ISO date (YYYY-MM-DD) for '{item.field}'."
    if item.kind == "calendar":
        return _DateRangeValue | None, f"Inclusive date range (start, end) for '{item.field}'."
    return str | None, f"String value for '{item.field}'."


def _normalize_extracted(item: UnresolvedFilter, raw: Any) -> Any:
    if raw is None:
        return None
    if item.kind == "number_exact" and isinstance(raw, (int, float)):
        return ExactNumber(value=float(raw))
    if item.kind == "number_comparison" and isinstance(raw, (int, float)) and item.operator:
        return NumberComparison(operator=item.operator, value=float(raw))  # type: ignore[arg-type]
    if item.kind == "number_range" and isinstance(raw, _RangeValue):
        if raw.min_value is not None or raw.max_value is not None:
            return NumberRange(min_value=raw.min_value, max_value=raw.max_value)
    if item.kind == "exact" and isinstance(raw, date):
        return ExactDate(value=raw)
    if item.kind == "calendar" and isinstance(raw, _DateRangeValue):
        return CalendarDate(
            granularity=item.granularity or "custom",  # type: ignore[arg-type]
            start=raw.start,
            end=raw.end,
        )
    if item.kind == "identifier" and isinstance(raw, str):
        return IdentifierMatch(value=raw)
    if item.kind == "text" and isinstance(raw, str):
        return TextMatch(value=raw, mode="contains")
    return None


def _format_resolved_filter(item: FieldFilter) -> str:
    value = item.value
    if hasattr(value, "model_dump"):
        rendered = json.dumps(value.model_dump(mode="json", exclude_none=True))
    else:
        rendered = repr(value)
    return f"- {item.field}: {rendered}"


def _format_unresolved_option(item: UnresolvedFilter) -> str:
    details = [item.kind]
    if item.operator:
        details.append(f"operator={item.operator}")
    if item.granularity:
        details.append(f"granularity={item.granularity}")
    return f"- {item.field} ({', '.join(details)})"


async def extract_unresolved(
    llm: LLMProvider,
    query: str,
    unresolved: Sequence[UnresolvedFilter],
    *,
    resolved: Sequence[FieldFilter] = (),
    db_type: str | None = None,
) -> dict[str, Any]:
    """Extract concrete values for unresolved filters in a single structured call."""
    if not unresolved:
        return {}
    fields: dict[str, Any] = {}
    for item in unresolved:
        py_type, desc = _field_type_for(item)
        fields[item.field] = (py_type, Field(default=None, description=desc))
    output_model = create_model("ExtractedValues", **fields)
    db_label = f"{db_type} SQL" if db_type and db_type.upper() != "SQL" else "SQL"
    instruction_lines = [
        f"You are extracting filter values for a {db_label} database.",
        (
            "Choose and extract concrete values only for the unresolved filter options "
            "listed below and in the output schema. Convert spelled numbers and shorthands "
            "(e.g. 'five hundred' -> 500, '1.5k' -> 1500)."
        ),
    ]
    if resolved:
        instruction_lines.append("Already resolved filters (do not repeat or contradict these):")
        instruction_lines.extend(_format_resolved_filter(f) for f in resolved)
    instruction_lines.append("Unresolved options to extract:")
    instruction_lines.extend(_format_unresolved_option(item) for item in unresolved)
    output = await llm.generate(
        query,
        output_type=output_model,
        instructions="\n".join(instruction_lines),
    )
    extracted: dict[str, Any] = {}
    for item in unresolved:
        raw = getattr(output, item.field, None)
        normalized = _normalize_extracted(item, raw)
        if normalized is not None:
            extracted[item.field] = normalized
    return extracted


async def plan_fallback(
    llm: LLMProvider,
    query: str,
    *,
    fields_by_table: Mapping[str, str],
    limit: int = 50,
) -> SearchPlan:
    """Build a complete structured `SearchPlan` via `llm.generate()`."""
    schema_lines = "\n".join(
        f"- {table}: {desc}" for table, desc in fields_by_table.items()
    )
    plan = await llm.generate(
        query,
        output_type=SearchPlan,
        instructions=(
            "Convert the user search query into a structured SearchPlan. "
            f"Set limit={limit}. Only use tables and fields listed below:\n{schema_lines}"
        ),
    )
    plan.limit = limit
    return plan
