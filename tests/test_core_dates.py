from __future__ import annotations

import unittest
from datetime import date

from pydantic import BaseModel, ValidationError

from superquery.core.dates import CalendarDate, DateValue, ExactDate


class _DateQuery(BaseModel):
    when: DateValue


class CoreDatesTests(unittest.TestCase):
    def test_exact_date(self) -> None:
        exact = ExactDate(value="2026-12-27", label="today")  # type: ignore[arg-type]
        self.assertEqual(exact.kind, "exact")
        self.assertEqual(exact.value, date(2026, 12, 27))
        self.assertEqual(exact.label, "today")

    def test_calendar_date_range(self) -> None:
        period = CalendarDate(
            granularity="quarter",
            start="2026-07-01",  # type: ignore[arg-type]
            end="2026-09-30",  # type: ignore[arg-type]
            label="Q3 2026",
        )
        self.assertEqual(period.kind, "calendar")
        self.assertEqual(period.start, date(2026, 7, 1))
        self.assertEqual(period.end, date(2026, 9, 30))

    def test_calendar_date_rejects_inverted_range(self) -> None:
        with self.assertRaises(ValidationError):
            CalendarDate(
                granularity="custom",
                start="2026-10-01",  # type: ignore[arg-type]
                end="2026-09-01",  # type: ignore[arg-type]
            )

    def test_discriminated_union_validation(self) -> None:
        exact_q = _DateQuery.model_validate({"when": {"kind": "exact", "value": "2026-01-15"}})
        self.assertIsInstance(exact_q.when, ExactDate)

        cal_q = _DateQuery.model_validate(
            {
                "when": {
                    "kind": "calendar",
                    "granularity": "month",
                    "start": "2026-01-01",
                    "end": "2026-01-31",
                }
            }
        )
        self.assertIsInstance(cal_q.when, CalendarDate)


if __name__ == "__main__":
    unittest.main()
