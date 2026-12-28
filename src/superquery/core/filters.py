"""Typed filter value models distinguishing numeric, text/entity, set, and null semantics."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from .dates import CalendarDate, ExactDate

NumberUnit = Literal["currency", "percentage", "months", "score", "count", "plain"]
ComparisonOp = Literal["gt", "gte", "lt", "lte"]
TextMatchMode = Literal["contains", "starts_with", "ends_with", "exact"]


class ExactNumber(BaseModel):
    """Exact numeric match (e.g. amount = 500)."""

    kind: Literal["number_exact"] = "number_exact"
    value: float = Field(title="value", description="Exact numeric value.")
    unit: NumberUnit = Field(
        default="plain",
        title="unit",
        description="Unit/scale semantic for the number.",
    )
    currency: str | None = Field(
        default=None,
        title="currency",
        description="Optional ISO currency code when unit is 'currency'.",
    )


class NumberComparison(BaseModel):
    """One-sided numeric comparison (e.g. > 1000, <= 650)."""

    kind: Literal["number_comparison"] = "number_comparison"
    operator: ComparisonOp = Field(
        title="operator",
        description="Comparison operator: gt, gte, lt, or lte.",
    )
    value: float = Field(title="value", description="Threshold numeric value.")
    unit: NumberUnit = Field(
        default="plain",
        title="unit",
        description="Unit/scale semantic for the number.",
    )
    currency: str | None = Field(
        default=None,
        title="currency",
        description="Optional ISO currency code when unit is 'currency'.",
    )


class NumberRange(BaseModel):
    """Bounded or half-bounded numeric range (e.g. between 100 and 500)."""

    kind: Literal["number_range"] = "number_range"
    min_value: float | None = Field(
        default=None,
        title="min_value",
        description="Optional lower bound.",
    )
    max_value: float | None = Field(
        default=None,
        title="max_value",
        description="Optional upper bound.",
    )
    inclusive_min: bool = Field(
        default=True,
        title="inclusive_min",
        description="Whether min_value is included in the range.",
    )
    inclusive_max: bool = Field(
        default=True,
        title="inclusive_max",
        description="Whether max_value is included in the range.",
    )
    unit: NumberUnit = Field(
        default="plain",
        title="unit",
        description="Unit/scale semantic for the bounds.",
    )
    currency: str | None = Field(
        default=None,
        title="currency",
        description="Optional ISO currency code when unit is 'currency'.",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> NumberRange:
        if self.min_value is None and self.max_value is None:
            raise ValueError("NumberRange requires at least one of min_value or max_value.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.max_value < self.min_value
        ):
            raise ValueError(
                f"NumberRange max_value ({self.max_value}) must be >= min_value ({self.min_value})."
            )
        return self


class EnumMatch(BaseModel):
    """Closed-set categorical match (e.g. status='active', asset_class='equity')."""

    kind: Literal["enum"] = "enum"
    value: str = Field(title="value", description="Canonical enum option value.")
    allowed_values: list[str] | None = Field(
        default=None,
        title="allowed_values",
        description="Optional list of valid enum options to validate against.",
    )

    @model_validator(mode="after")
    def _validate_allowed(self) -> EnumMatch:
        if self.allowed_values is not None and self.value not in self.allowed_values:
            raise ValueError(
                f"EnumMatch value {self.value!r} is not in allowed_values {self.allowed_values!r}."
            )
        return self


class IdentifierMatch(BaseModel):
    """Strict identifier lookup (e.g. ticker='AAPL', account_number='FIN-0001-00001')."""

    kind: Literal["identifier"] = "identifier"
    value: str = Field(title="value", description="Exact identifier value.")
    case_sensitive: bool = Field(
        default=False,
        title="case_sensitive",
        description="Whether identifier matching should be case-sensitive.",
    )


class TextMatch(BaseModel):
    """Free-text or entity-name match (e.g. description contains 'AWS')."""

    kind: Literal["text"] = "text"
    value: str = Field(title="value", description="Search text pattern.")
    mode: TextMatchMode = Field(
        default="contains",
        title="mode",
        description="Matching strategy: contains, starts_with, ends_with, or exact.",
    )
    case_sensitive: bool = Field(
        default=False,
        title="case_sensitive",
        description="Whether text matching should be case-sensitive.",
    )


class SetMatch(BaseModel):
    """Multi-value inclusion or exclusion filter (SQL IN / NOT IN)."""

    kind: Literal["set"] = "set"
    values: list[str | int | float] = Field(
        min_length=1,
        title="values",
        description="Non-empty list of candidate values.",
    )
    negated: bool = Field(
        default=False,
        title="negated",
        description="When True, exclude matching values (NOT IN).",
    )


class NullCheck(BaseModel):
    """Presence or absence check (SQL IS NULL / IS NOT NULL)."""

    kind: Literal["null"] = "null"
    is_null: bool = Field(
        default=True,
        title="is_null",
        description="When True match NULL; when False match NOT NULL.",
    )


NumericFilter = Annotated[
    ExactNumber | NumberComparison | NumberRange,
    Field(discriminator="kind"),
]

TextFilter = Annotated[
    EnumMatch | IdentifierMatch | TextMatch,
    Field(discriminator="kind"),
]

FilterValue = Annotated[
    ExactDate
    | CalendarDate
    | ExactNumber
    | NumberComparison
    | NumberRange
    | EnumMatch
    | IdentifierMatch
    | TextMatch
    | SetMatch
    | NullCheck,
    Field(discriminator="kind"),
]
