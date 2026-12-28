"""Date field types distinguishing calendar date ranges from exact dates."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

CalendarGranularity = Literal["day", "week", "month", "quarter", "year", "custom"]


class ExactDate(BaseModel):
    """A single exact calendar date (e.g. 2026-12-27)."""

    kind: Literal["exact"] = "exact"
    value: date = Field(title="value", description="Exact ISO calendar date (YYYY-MM-DD).")
    label: str | None = Field(
        default=None,
        title="label",
        description="Optional natural-language label for the date.",
    )


class CalendarDate(BaseModel):
    """A calendar period represented as an inclusive date range."""

    kind: Literal["calendar"] = "calendar"
    granularity: CalendarGranularity = Field(
        title="granularity",
        description="Calendar unit: day, week, month, quarter, year, or custom.",
    )
    start: date = Field(
        title="start",
        description="Inclusive start date of the calendar range (YYYY-MM-DD).",
    )
    end: date = Field(
        title="end",
        description="Inclusive end date of the calendar range (YYYY-MM-DD).",
    )
    label: str | None = Field(
        default=None,
        title="label",
        description="Optional natural-language label for the period (e.g. 'Q3 2026').",
    )

    @model_validator(mode="after")
    def _validate_range(self) -> CalendarDate:
        if self.end < self.start:
            raise ValueError(
                f"CalendarDate end ({self.end}) must be on or after start ({self.start})."
            )
        return self


DateValue = Annotated[ExactDate | CalendarDate, Field(discriminator="kind")]
