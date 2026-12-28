from __future__ import annotations

import unittest

from pydantic import BaseModel, ValidationError

from superquery.core.dates import CalendarDate, ExactDate
from superquery.core.filters import (
    EnumMatch,
    ExactNumber,
    FilterValue,
    IdentifierMatch,
    NullCheck,
    NumberComparison,
    NumberRange,
    SetMatch,
    TextMatch,
)


class _AnyFilter(BaseModel):
    value: FilterValue


class CoreFiltersTests(unittest.TestCase):
    def test_numeric_variants_and_validation(self) -> None:
        exact = ExactNumber(value=500, unit="currency", currency="USD")
        self.assertEqual(exact.kind, "number_exact")

        comp = NumberComparison(operator="gt", value=1000, unit="currency", currency="USD")
        self.assertEqual(comp.operator, "gt")

        rng = NumberRange(min_value=100, max_value=500, unit="currency")
        self.assertEqual(rng.min_value, 100)
        self.assertEqual(rng.max_value, 500)

        with self.assertRaises(ValidationError):
            NumberRange()
        with self.assertRaises(ValidationError):
            NumberRange(min_value=500, max_value=100)

    def test_text_entity_variants_and_validation(self) -> None:
        enum_val = EnumMatch(value="equity", allowed_values=["equity", "etf", "bond", "cash"])
        self.assertEqual(enum_val.value, "equity")
        with self.assertRaises(ValidationError):
            EnumMatch(value="stock", allowed_values=["equity", "etf", "bond", "cash"])

        ident = IdentifierMatch(value="AAPL")
        self.assertFalse(ident.case_sensitive)

        txt = TextMatch(value="AWS", mode="contains")
        self.assertEqual(txt.mode, "contains")

    def test_set_and_null_variants(self) -> None:
        include = SetMatch(values=["checking", "savings"])
        self.assertFalse(include.negated)

        exclude = SetMatch(values=["US"], negated=True)
        self.assertTrue(exclude.negated)

        with self.assertRaises(ValidationError):
            SetMatch(values=[])

        null_check = NullCheck(is_null=True)
        self.assertTrue(null_check.is_null)

    def test_unified_filter_value_union(self) -> None:
        cases = [
            ({"kind": "exact", "value": "2026-12-27"}, ExactDate),
            (
                {
                    "kind": "calendar",
                    "granularity": "month",
                    "start": "2026-12-01",
                    "end": "2026-12-31",
                },
                CalendarDate,
            ),
            ({"kind": "number_exact", "value": 42}, ExactNumber),
            ({"kind": "number_comparison", "operator": "gte", "value": 700}, NumberComparison),
            ({"kind": "number_range", "min_value": 10}, NumberRange),
            ({"kind": "enum", "value": "active"}, EnumMatch),
            ({"kind": "identifier", "value": "MSFT"}, IdentifierMatch),
            ({"kind": "text", "value": "Whole Foods"}, TextMatch),
            ({"kind": "set", "values": ["debit", "credit"]}, SetMatch),
            ({"kind": "null", "is_null": False}, NullCheck),
        ]
        for payload, expected_type in cases:
            parsed = _AnyFilter.model_validate({"value": payload})
            self.assertIsInstance(parsed.value, expected_type)


if __name__ == "__main__":
    unittest.main()
