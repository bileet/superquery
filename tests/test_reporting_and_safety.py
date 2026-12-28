from __future__ import annotations

import unittest
from datetime import date
from typing import Any

from examples.finance import Account, Customer, DEFAULT_DB_PATH, Security, Transaction
from superquery.core import (
    AggregateSpec,
    CalendarDate,
    EnumMatch,
    FieldFilter,
    GroupBySpec,
    IdentifierMatch,
    NumberRange,
    OrderBySpec,
    PlanValidationError,
    SearchConfig,
    SearchPlan,
    SQLiteQueryCompiler,
    SuperQuery,
    validate_plan,
)
from superquery.providers import BooleanAnswer, ChoiceAnswer, DecisionRequest, DecisionResponse


class ScriptedProvider:
    def __init__(self, answers: dict[str, BooleanAnswer | ChoiceAnswer]) -> None:
        self._answers = answers
        self.calls: list[list[str]] = []

    @property
    def name(self) -> str:
        return "scripted"

    async def decide(self, request: DecisionRequest, **options: Any) -> DecisionResponse:
        self.calls.append(list(request.questions))
        out = {}
        for key in request.questions:
            if key in self._answers:
                out[key] = self._answers[key]
            else:
                out[key] = BooleanAnswer(probability=0.05)
        return DecisionResponse(answers=out, provider=self.name, model_name="scripted-v1")


class ReportingCompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = SQLiteQueryCompiler()

    def test_rows_with_select_and_order_by(self) -> None:
        plan = SearchPlan(
            table="transactions",
            select=["id", "amount", "direction"],
            filters=[FieldFilter(field="direction", value=EnumMatch(value="debit"))],
            order_by=[OrderBySpec(field="amount", direction="desc")],
            limit=5,
        )
        compiled = self.compiler.compile(plan)
        self.assertEqual(
            compiled.statement,
            'SELECT "id", "amount", "direction" FROM "transactions" '
            'WHERE "direction" = ? ORDER BY "amount" DESC LIMIT ?',
        )
        self.assertEqual(compiled.params, ["debit", 5])

    def test_aggregate_with_group_by_date_bucket_and_order_by_alias(self) -> None:
        plan = SearchPlan(
            table="transactions",
            aggregations=[
                AggregateSpec(func="sum", field="amount", alias="sum_amount"),
                AggregateSpec(func="count", field=None, alias="row_count"),
            ],
            group_by=[
                GroupBySpec(field="direction"),
                GroupBySpec(field="occurred_at", bucket="month"),
            ],
            filters=[
                FieldFilter(
                    field="occurred_at",
                    value=CalendarDate(
                        granularity="quarter",
                        start=date(2026, 1, 1),
                        end=date(2026, 3, 31),
                    ),
                )
            ],
            order_by=[OrderBySpec(field="sum_amount", direction="desc")],
            limit=10,
        )
        compiled = self.compiler.compile(plan)
        self.assertIn(
            'SELECT "direction", strftime(\'%Y-%m\', "occurred_at") AS "occurred_at_month", '
            'SUM("amount") AS "sum_amount", COUNT(*) AS "row_count"',
            compiled.statement,
        )
        self.assertIn(
            'GROUP BY "direction", strftime(\'%Y-%m\', "occurred_at")',
            compiled.statement,
        )
        self.assertIn('ORDER BY "sum_amount" DESC LIMIT ?', compiled.statement)
        self.assertEqual(compiled.params, ["2026-01-01", "2026-03-31", 10])


class PlanValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = {
            "transactions": {
                "direction": "enum",
                "amount": "number",
                "occurred_at": "date",
                "description": "text",
            }
        }

    def test_valid_aggregate_plan(self) -> None:
        plan = SearchPlan(
            table="transactions",
            aggregations=[AggregateSpec(func="sum", field="amount", alias="sum_amount")],
            group_by=[GroupBySpec(field="direction")],
            order_by=[OrderBySpec(field="sum_amount", direction="desc")],
        )
        self.assertEqual(validate_plan(plan, self.schema), [])

    def test_catches_invalid_table_and_fields(self) -> None:
        plan = SearchPlan(
            table="missing_table",
            select=["amount"],
        )
        self.assertTrue(validate_plan(plan, self.schema))

        bad_plan = SearchPlan(
            table="transactions",
            select=["description"],
            aggregations=[AggregateSpec(func="sum", field="description", alias="sum_desc")],
            group_by=[GroupBySpec(field="direction", bucket="month")],
            filters=[FieldFilter(field="description", value=NumberRange(min_value=1, max_value=5))],
            order_by=[OrderBySpec(field="unknown_alias", direction="asc")],
        )
        errors = validate_plan(bad_plan, self.schema)
        self.assertGreaterEqual(len(errors), 5)


class GatedReportingAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_clauses_can_be_disabled(self) -> None:
        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="securities", confidence=0.99),
            }
        )
        search = SuperQuery(DEFAULT_DB_PATH, [Security], provider=provider, clauses=False)
        res = await search.query("show securities", limit=2)
        all_questions = [q for batch in provider.calls for q in batch]
        self.assertFalse(any(q.startswith("report.") for q in all_questions))
        self.assertEqual(res.select, [])
        self.assertEqual(res.aggregations, [])
        self.assertEqual(res.group_by, [])
        self.assertEqual(res.order_by, [])

    async def test_reporting_enabled_executes_grouped_aggregate_query(self) -> None:
        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="transactions", confidence=0.99),
                "report.mode": ChoiceAnswer(choice="aggregate", confidence=0.98),
                "report.order": BooleanAnswer(probability=0.95),
                "report.limit": ChoiceAnswer(choice="5", confidence=0.96),
                "agg.count_rows": BooleanAnswer(probability=0.92),
                "agg.amount.sum": BooleanAnswer(probability=0.97),
                "group.direction": BooleanAnswer(probability=0.96),
                "group.occurred_at": BooleanAnswer(probability=0.93),
                "group.occurred_at.bucket": ChoiceAnswer(choice="month", confidence=0.95),
                "report.order_field": ChoiceAnswer(choice="sum_amount", confidence=0.97),
                "report.order_dir": ChoiceAnswer(choice="desc", confidence=0.98),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Transaction],
            provider=provider,
            clauses=True,
        )
        res = await search.query("total amount and count by direction and month, top 5")
        self.assertEqual(res.table, "transactions")
        self.assertIn('SUM("amount") AS "sum_amount"', res.sql)
        self.assertIn('COUNT(*) AS "row_count"', res.sql)
        self.assertIn('GROUP BY "direction", strftime(\'%Y-%m\', "occurred_at")', res.sql)
        self.assertIn('ORDER BY "sum_amount" DESC', res.sql)
        self.assertEqual(res.params[-1], 5)
        self.assertGreater(res.result.row_count, 0)
        self.assertIn("sum_amount", res.result.rows[0])
        self.assertIn("occurred_at_month", res.result.rows[0])

    async def test_explicit_limit_skips_limit_decision(self) -> None:
        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="transactions", confidence=0.99),
                "report.mode": ChoiceAnswer(choice="rows", confidence=0.98),
                "report.order": BooleanAnswer(probability=0.05),
                "agg.count_rows": BooleanAnswer(probability=0.05),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Transaction],
            provider=provider,
            clauses=True,
        )
        res = await search.query("recent transactions", limit=3)
        all_questions = [q for batch in provider.calls for q in batch]
        self.assertNotIn("report.limit", all_questions)
        self.assertEqual(res.params[-1], 3)
        self.assertEqual(res.rowcount, 3)

    async def test_low_confidence_triggers_fallback_planner(self) -> None:
        class FakeFallback:
            def __init__(self) -> None:
                self.called = False

            @property
            def name(self) -> str:
                return "fake-fallback"

            async def generate(
                self,
                prompt: str,
                *,
                output_type: type[Any],
                instructions: str | None = None,
                **options: Any,
            ) -> Any:
                self.called = True
                return SearchPlan(
                    table="securities",
                    filters=[FieldFilter(field="ticker", value=IdentifierMatch(value="AAPL"))],
                    limit=5,
                )

        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(
                    choice="securities",
                    confidence=0.45,
                    probabilities={"securities": 0.45, "accounts": 0.40, "customers": 0.15},
                ),
            }
        )
        fallback = FakeFallback()
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Security, Account, Customer],
            provider=provider,
            fallback=fallback,
            config=SearchConfig(min_confidence=0.6),
        )
        res = await search.query("AAPL", limit=5)
        self.assertTrue(fallback.called)
        self.assertTrue(res.used_fallback)
        self.assertIn("below threshold", res.fallback_reason or "")
        self.assertEqual(res.result.row_count, 1)

    async def test_near_tie_records_clarification_prompt_without_fallback(self) -> None:
        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(
                    choice="accounts",
                    confidence=0.52,
                    probabilities={"accounts": 0.52, "customers": 0.48},
                ),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Account, Customer],
            provider=provider,
            clauses=False,
            config=SearchConfig(min_confidence=0.5, clarification_margin=0.15),
        )
        res = await search.query("show records", limit=3)
        self.assertFalse(res.used_fallback)
        self.assertEqual(len(res.clarifications), 1)
        self.assertEqual(res.clarifications[0].reason, "near_tie")
        self.assertEqual(res.clarifications[0].step, "select_table")

    async def test_invalid_fallback_plan_raises_validation_error(self) -> None:
        class BadFallback:
            @property
            def name(self) -> str:
                return "bad-fallback"

            async def generate(
                self,
                prompt: str,
                *,
                output_type: type[Any],
                instructions: str | None = None,
                **options: Any,
            ) -> Any:
                return SearchPlan(table="nonexistent", limit=3)

        provider = ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="accounts", confidence=0.2),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Account, Customer],
            provider=provider,
            fallback=BadFallback(),
            config=SearchConfig(min_confidence=0.6),
        )
        with self.assertRaises(PlanValidationError):
            await search.query("show records", limit=3)


if __name__ == "__main__":
    unittest.main()
