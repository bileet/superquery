"""Deterministic validation and safety checks for a `SearchPlan` before compilation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from .compiler import SearchPlan
from .dates import CalendarDate, ExactDate
from .filters import (
    EnumMatch,
    ExactNumber,
    IdentifierMatch,
    NullCheck,
    NumberComparison,
    NumberRange,
    SetMatch,
    TextMatch,
)

FieldKind = Literal["enum", "date", "number", "text"]

_ALLOWED_FILTERS_BY_KIND: dict[FieldKind, tuple[type, ...]] = {
    "date": (ExactDate, CalendarDate, NullCheck),
    "number": (ExactNumber, NumberComparison, NumberRange, SetMatch, NullCheck),
    "enum": (EnumMatch, SetMatch, NullCheck),
    "text": (IdentifierMatch, TextMatch, SetMatch, NullCheck),
}


class PlanValidationError(ValueError):
    """Raised when a `SearchPlan` fails deterministic safety/schema validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(f"Invalid SearchPlan: {'; '.join(errors)}")


def validate_plan(
    plan: SearchPlan,
    fields_by_table: Mapping[str, Mapping[str, FieldKind]],
) -> list[str]:
    """Return deterministic validation errors for `plan` (empty list means valid)."""
    errors: list[str] = []

    fields = fields_by_table.get(plan.table)
    if fields is None:
        errors.append(f"Unknown table {plan.table!r}.")
        return errors

    for col in plan.select:
        if col not in fields:
            errors.append(f"Unknown select field {col!r} on table {plan.table!r}.")

    for item in plan.filters:
        kind = fields.get(item.field)
        if kind is None:
            errors.append(f"Unknown filter field {item.field!r} on table {plan.table!r}.")
            continue
        allowed_types = _ALLOWED_FILTERS_BY_KIND[kind]
        if not isinstance(item.value, allowed_types):
            errors.append(
                f"Filter type {type(item.value).__name__} is incompatible with "
                f"{kind} field {item.field!r}."
            )

    agg_aliases: set[str] = set()
    for agg in plan.aggregations:
        if not agg.alias:
            errors.append(f"Aggregate '{agg.func}' must have a non-empty alias.")
        agg_aliases.add(agg.alias)
        if agg.field is None:
            if agg.func != "count":
                errors.append(f"Aggregate '{agg.func}' requires a field.")
            continue
        kind = fields.get(agg.field)
        if kind is None:
            errors.append(f"Unknown aggregation field {agg.field!r} on table {plan.table!r}.")
            continue
        if agg.func in ("sum", "avg") and kind != "number":
            errors.append(
                f"Aggregate '{agg.func}' requires a numeric field, got {kind} field {agg.field!r}."
            )

    group_fields: set[str] = set()
    group_outputs: set[str] = set()
    for g in plan.group_by:
        kind = fields.get(g.field)
        if kind is None:
            errors.append(f"Unknown group_by field {g.field!r} on table {plan.table!r}.")
            continue
        if g.bucket is not None and kind != "date":
            errors.append(
                f"Date bucket {g.bucket!r} requires a date field, got {kind} field {g.field!r}."
            )
        group_fields.add(g.field)
        group_outputs.add(g.output_name)

    is_aggregate = bool(plan.aggregations or plan.group_by)
    if is_aggregate and plan.select:
        for col in plan.select:
            if col not in group_fields and col not in group_outputs:
                errors.append(
                    f"Select field {col!r} must be in group_by when using aggregations."
                )

    for order in plan.order_by:
        if is_aggregate:
            valid_targets = group_fields | group_outputs | agg_aliases
            if order.field not in valid_targets:
                errors.append(
                    f"Order by target {order.field!r} must match a group_by field/alias "
                    f"or aggregation alias."
                )
        elif order.field not in fields:
            errors.append(f"Unknown order_by field {order.field!r} on table {plan.table!r}.")

    return errors
