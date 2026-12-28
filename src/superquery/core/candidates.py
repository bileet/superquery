"""Candidate option generators for known bounded types (used with `ChoiceQuestion`)."""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from superquery.db import ReaderAdapter
from superquery.helpers import quote_ident

from .dates import CalendarDate, ExactDate

NULL_VALUE_OPTION = "Null Value"


def distinct_values(
    reader: ReaderAdapter,
    table: str,
    column: str,
    *,
    limit: int = 100,
) -> list[str]:
    """Fetch distinct non-null values for `(table, column)` as string candidates."""
    sql = (
        f"SELECT DISTINCT {quote_ident(column)} "
        f"FROM {quote_ident(table)} "
        f"WHERE {quote_ident(column)} IS NOT NULL "
        f"ORDER BY {quote_ident(column)} "
        f"LIMIT ?"
    )
    result = reader.query(sql, (limit,), limit=limit)
    return [str(row[column]) for row in result.rows if row.get(column) is not None]


def exact_date_candidates(reference_date: date) -> dict[str, ExactDate]:
    """Generate common relative exact dates around `reference_date`."""
    yesterday = reference_date - timedelta(days=1)
    tomorrow = reference_date + timedelta(days=1)
    return {
        "yesterday": ExactDate(value=yesterday, label=f"yesterday ({yesterday.isoformat()})"),
        "today": ExactDate(value=reference_date, label=f"today ({reference_date.isoformat()})"),
        "tomorrow": ExactDate(value=tomorrow, label=f"tomorrow ({tomorrow.isoformat()})"),
    }


def week_candidates(reference_date: date) -> dict[str, CalendarDate]:
    """Generate previous, current, and next calendar week ranges."""
    this_start = reference_date - timedelta(days=reference_date.weekday())
    return {
        "last_week": CalendarDate(
            granularity="week",
            start=this_start - timedelta(days=7),
            end=this_start - timedelta(days=1),
            label="Last week",
        ),
        "this_week": CalendarDate(
            granularity="week",
            start=this_start,
            end=this_start + timedelta(days=6),
            label="This week",
        ),
        "next_week": CalendarDate(
            granularity="week",
            start=this_start + timedelta(days=7),
            end=this_start + timedelta(days=13),
            label="Next week",
        ),
    }


def month_candidates(
    year: int,
) -> dict[str, CalendarDate]:
    """Generate all 12 calendar months for `year`."""
    out: dict[str, CalendarDate] = {}
    for month in range(1, 13):
        name = calendar.month_name[month]
        end_day = calendar.monthrange(year, month)[1]
        key = f"{year}-{month:02d}"
        out[key] = CalendarDate(
            granularity="month",
            start=date(year, month, 1),
            end=date(year, month, end_day),
            label=f"{name} {year}",
        )
    return out


def quarter_candidates(
    year: int,
) -> dict[str, CalendarDate]:
    """Generate Q1-Q4 calendar quarters for `year`."""
    out: dict[str, CalendarDate] = {}
    for q in range(1, 5):
        start_month = (q - 1) * 3 + 1
        end_month = start_month + 2
        end_day = calendar.monthrange(year, end_month)[1]
        key = f"Q{q}_{year}"
        out[key] = CalendarDate(
            granularity="quarter",
            start=date(year, start_month, 1),
            end=date(year, end_month, end_day),
            label=f"Q{q} {year}",
        )
    return out


def year_candidates(
    reference_date: date,
    *,
    years_back: int = 3,
    years_forward: int = 1,
) -> dict[str, CalendarDate]:
    """Generate calendar year ranges centered around `reference_date.year`."""
    out: dict[str, CalendarDate] = {}
    for year in range(reference_date.year - years_back, reference_date.year + years_forward + 1):
        key = str(year)
        out[key] = CalendarDate(
            granularity="year",
            start=date(year, 1, 1),
            end=date(year, 12, 31),
            label=key,
        )
    return out
