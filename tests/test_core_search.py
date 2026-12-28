from __future__ import annotations

import unittest
from datetime import date
from typing import Any

from examples.finance import (
    Account,
    Customer,
    DEFAULT_DB_PATH,
    Loan,
    Security,
    Transaction,
)
from superquery.core import (
    CalendarDate,
    CompiledQuery,
    EnumMatch,
    FieldFilter,
    IdentifierMatch,
    NumberComparison,
    QueryCompiler,
    SearchPlan,
    SetMatch,
    SuperQuery,
)
from superquery.providers import (
    BooleanAnswer,
    ChoiceAnswer,
    DecisionRequest,
    DecisionResponse,
    LLMProvider,
)


class ScriptedDecisionProvider:
    """Offline DecisionProvider returning scripted answers for each question key."""

    def __init__(self, answers: dict[str, BooleanAnswer | ChoiceAnswer]) -> None:
        self._answers = answers
        self.calls: list[list[str]] = []
        self.requests: list[DecisionRequest] = []

    @property
    def name(self) -> str:
        return "scripted"

    async def decide(
        self,
        request: DecisionRequest,
        **options: Any,
    ) -> DecisionResponse:
        self.calls.append(list(request.questions))
        self.requests.append(request)
        out = {}
        for key in request.questions:
            if key in self._answers:
                out[key] = self._answers[key]
            else:
                out[key] = BooleanAnswer(probability=0.05)
        return DecisionResponse(
            answers=out,
            provider=self.name,
            model_name="scripted-v1",
        )


class SuperQueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_transaction_query_distinguishes_enum_number_and_calendar_date(self) -> None:
        provider = ScriptedDecisionProvider(
            {
                "dataset": ChoiceAnswer(choice="transactions", confidence=0.98),
                "direction": BooleanAnswer(probability=0.95),
                "amount": BooleanAnswer(probability=0.92),
                "occurred_at": BooleanAnswer(probability=0.90),
                "direction.value": ChoiceAnswer(choice="debit", confidence=0.97),
                "direction.negated": BooleanAnswer(probability=0.02),
                "amount.kind": ChoiceAnswer(choice="number_comparison", confidence=0.93),
                "amount.operator": ChoiceAnswer(choice="gt", confidence=0.96),
                "occurred_at.kind": ChoiceAnswer(choice="calendar", confidence=0.94),
                "occurred_at.granularity": ChoiceAnswer(choice="quarter", confidence=0.91),
                "occurred_at.year": ChoiceAnswer(choice="2026", confidence=0.97),
                "occurred_at.value": ChoiceAnswer(choice="Q1_2026", confidence=0.98),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Customer, Account, Transaction, Loan, Security],
            provider=provider,
            clauses=False,
        )
        self.assertEqual(
            search.tables,
            ("customers", "accounts", "transactions", "loans", "securities"),
        )
        self.assertIn("amount", search.fields["transactions"])
        self.assertIn("occurred_at", search.fields["transactions"])

        # Enum and generated calendar date candidates resolve directly via ChoiceQuestion;
        # unbounded numeric fields remain unresolved unless a concrete value is supplied.
        plan, _ = await search.plan(
            "debit transactions over $500 in Q1 2026",
            limit=10,
            reference_date=date(2026, 12, 28),
        )
        # Per-field parallel calls:
        # table (1) + select_fields (1 per declared field) +
        # direction (1 enum call) + amount (2 calls: kind, operator) +
        # occurred_at (4 calls: kind, granularity, year, value)
        num_tx_fields = len(search.fields["transactions"])
        self.assertEqual(len(provider.calls), 1 + num_tx_fields + 1 + 2 + 4)
        self.assertEqual(provider.calls[0], ["dataset"])
        field_selection_calls = provider.calls[1 : 1 + num_tx_fields]
        self.assertTrue(all(len(keys) == 1 for keys in field_selection_calls))
        self.assertCountEqual(
            [keys[0] for keys in field_selection_calls],
            list(search.fields["transactions"]),
        )
        distinguish_calls = provider.calls[1 + num_tx_fields :]
        self.assertIn(["direction.value", "direction.negated"], distinguish_calls)
        self.assertIn(["amount.kind"], distinguish_calls)
        self.assertIn(["amount.operator"], distinguish_calls)
        self.assertIn(["occurred_at.kind"], distinguish_calls)
        self.assertIn(["occurred_at.granularity"], distinguish_calls)
        self.assertIn(["occurred_at.year"], distinguish_calls)
        self.assertIn(["occurred_at.value"], distinguish_calls)
        # Natural descriptions are sent directly to the decision model
        amount_req = next(req for req in provider.requests if "amount" in req.questions)
        self.assertIn(
            "Transaction amount in the specified currency",
            str(amount_req.questions["amount"].instructions),
        )
        # Dataset criteria list field names without verbose descriptions
        tx_criteria = str(provider.requests[0].questions["dataset"].criteria["transactions"])
        self.assertIn("Fields:", tx_criteria)
        self.assertIn("amount", tx_criteria)
        self.assertNotIn("Transaction amount in the specified currency", tx_criteria)
        # Formatted state carries query, stage, dataset, and field metadata
        self.assertIn("Stage: filter field selection", str(amount_req.state))
        self.assertIn("Dataset: transactions", str(amount_req.state))
        self.assertIn("Field: amount (number)", str(amount_req.state))
        self.assertEqual(plan.table, "transactions")
        plan_by_field = {f.field: f.value for f in plan.filters}
        self.assertIsInstance(plan_by_field["direction"], EnumMatch)
        self.assertIsInstance(plan_by_field["occurred_at"], CalendarDate)
        self.assertEqual(plan_by_field["occurred_at"].start, date(2026, 1, 1))
        self.assertEqual(plan_by_field["occurred_at"].end, date(2026, 3, 31))
        unresolved_by_field = {u.field: u for u in plan.unresolved}
        self.assertEqual(unresolved_by_field["amount"].kind, "number_comparison")
        self.assertEqual(unresolved_by_field["amount"].operator, "gt")

        # With supplied numeric value, all filters compile to parameterized SQL
        res = await search.query(
            "debit transactions over $500 in Q1 2026",
            limit=10,
            values={"amount": 500.0},
            reference_date=date(2026, 12, 28),
        )
        by_field = {f.field: f.value for f in res.filters}
        self.assertIsInstance(by_field["direction"], EnumMatch)
        self.assertIsInstance(by_field["amount"], NumberComparison)
        self.assertIsInstance(by_field["occurred_at"], CalendarDate)
        self.assertEqual(res.unresolved, [])
        self.assertIn("WHERE", res.sql)
        self.assertIn('DATE("occurred_at") BETWEEN ? AND ?', res.sql)
        self.assertGreater(res.result.row_count, 0)
        for row in res.result.rows:
            self.assertEqual(row["direction"], "debit")
            self.assertGreater(row["amount"], 500.0)
            self.assertTrue("2026-01-01" <= row["occurred_at"][:10] <= "2026-03-31")

    async def test_negated_enum_query_returns_excluded_rows(self) -> None:
        provider = ScriptedDecisionProvider(
            {
                "dataset": ChoiceAnswer(choice="accounts", confidence=0.99),
                "status": BooleanAnswer(probability=0.94),
                "status.value": ChoiceAnswer(choice="closed", confidence=0.96),
                "status.negated": BooleanAnswer(probability=0.91),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Account, Customer],
            provider=provider,
            clauses=False,
        )
        res = await search.query("accounts excluding closed", limit=20)
        self.assertEqual(res.table, "accounts")
        self.assertIsInstance(res.filters[0].value, SetMatch)
        assert isinstance(res.filters[0].value, SetMatch)
        self.assertTrue(res.filters[0].value.negated)
        self.assertIn("NOT IN (?)", res.sql)
        self.assertGreater(res.result.row_count, 0)
        for row in res.result.rows:
            self.assertNotEqual(row["status"], "closed")

    def test_rejects_empty_fields(self) -> None:
        with self.assertRaises(ValueError):
            SuperQuery(
                DEFAULT_DB_PATH,
                [],
                provider=ScriptedDecisionProvider({}),
            )

    def test_string_provider_wrapping(self) -> None:
        import os
        from unittest.mock import patch

        from superquery import (
            DEFAULT_DECISION_MODEL,
            PydanticAIDecisionProvider,
            PydanticAILLMProvider,
        )

        self.assertEqual(DEFAULT_DECISION_MODEL, "openrouter-decisions:typesafe/jev-1.14")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            search = SuperQuery(
                DEFAULT_DB_PATH,
                [Security],
                provider=DEFAULT_DECISION_MODEL,
                fallback="openrouter:google/gemini-3.5-flash-lite",
            )
        self.assertIsInstance(search._provider, PydanticAIDecisionProvider)
        self.assertIsInstance(search._fallback, PydanticAILLMProvider)

    async def test_identifier_and_text_select_from_db_distinct_values(self) -> None:
        provider = ScriptedDecisionProvider(
            {
                "dataset": ChoiceAnswer(choice="securities", confidence=0.99),
                "ticker": BooleanAnswer(probability=0.96),
                "ticker.kind": ChoiceAnswer(choice="identifier", confidence=0.97),
                "ticker.value": ChoiceAnswer(choice="AAPL", confidence=0.99),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Security],
            provider=provider,
            clauses=False,
        )
        res = await search.query("show AAPL", limit=5)
        self.assertEqual(res.table, "securities")
        self.assertEqual(res.unresolved, [])
        self.assertEqual(res.result.row_count, 1)
        self.assertEqual(res.result.rows[0]["ticker"], "AAPL")
        self.assertIn('LOWER("ticker") = LOWER(?)', res.sql)

    async def test_distinct_value_choice_supports_null_value_option(self) -> None:
        provider = ScriptedDecisionProvider(
            {
                "dataset": ChoiceAnswer(choice="securities", confidence=0.99),
                "ticker": BooleanAnswer(probability=0.96),
                "ticker.kind": ChoiceAnswer(choice="identifier", confidence=0.95),
                "ticker.value": ChoiceAnswer(choice="Null Value", confidence=0.97),
            }
        )
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Security],
            provider=provider,
            clauses=False,
        )
        res = await search.query("securities without a ticker", limit=5)
        self.assertEqual(res.unresolved, [])
        self.assertIn('"ticker" IS NULL', res.sql)

    async def test_fallback_extracts_unresolved_in_one_call(self) -> None:
        generate_calls: list[str] = []
        captured: list[tuple[str, str | None]] = []

        class FakeLLMProvider:
            @property
            def name(self) -> str:
                return "fake-llm"

            async def generate(
                self,
                prompt: str,
                *,
                output_type: type[Any],
                instructions: str | None = None,
                **options: Any,
            ) -> Any:
                generate_calls.append(output_type.__name__)
                captured.append((prompt, instructions))
                return output_type(amount=500.0)

        provider = ScriptedDecisionProvider(
            {
                "dataset": ChoiceAnswer(choice="transactions", confidence=0.99),
                "direction": BooleanAnswer(probability=0.96),
                "amount": BooleanAnswer(probability=0.95),
                "direction.value": ChoiceAnswer(choice="debit", confidence=0.98),
                "direction.negated": BooleanAnswer(probability=0.05),
                "amount.kind": ChoiceAnswer(choice="number_comparison", confidence=0.97),
                "amount.operator": ChoiceAnswer(choice="gt", confidence=0.99),
            }
        )
        fallback = FakeLLMProvider()
        self.assertIsInstance(fallback, LLMProvider)
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Transaction],
            provider=provider,
            fallback=fallback,
            clauses=False,
        )
        res = await search.query("debit transactions over five hundred dollars", limit=5)
        self.assertEqual(generate_calls, ["ExtractedValues"])
        self.assertEqual(captured[0][0], "debit transactions over five hundred dollars")
        instructions = captured[0][1] or ""
        self.assertIn("sqlite SQL database", instructions)
        self.assertIn("Already resolved filters", instructions)
        self.assertIn("direction", instructions)
        self.assertIn("debit", instructions)
        self.assertIn("Unresolved options to extract", instructions)
        self.assertIn("amount (number_comparison, operator=gt)", instructions)
        self.assertFalse(res.used_fallback)
        self.assertEqual(res.unresolved, [])
        self.assertIn('"amount" > ?', res.sql)
        self.assertIn(500.0, res.params)
        for row in res.result.rows:
            self.assertEqual(row["direction"], "debit")
            self.assertGreater(row["amount"], 500.0)

    async def test_fallback_llm_planner_used_when_decision_provider_fails(self) -> None:
        class FailingProvider:
            @property
            def name(self) -> str:
                return "failing"

            async def decide(self, request: DecisionRequest, **options: Any) -> DecisionResponse:
                raise RuntimeError("primary provider down")

        class FakeFallbackLLM:
            def __init__(self) -> None:
                self.calls: list[str] = []

            @property
            def name(self) -> str:
                return "fake-fallback-llm"

            async def generate(
                self,
                prompt: str,
                *,
                output_type: type[Any],
                instructions: str | None = None,
                **options: Any,
            ) -> Any:
                self.calls.append(prompt)
                return SearchPlan(
                    table="securities",
                    filters=[FieldFilter(field="ticker", value=IdentifierMatch(value="AAPL"))],
                    limit=5,
                )

        fallback = FakeFallbackLLM()
        self.assertIsInstance(fallback, LLMProvider)
        search = SuperQuery(
            DEFAULT_DB_PATH,
            [Security],
            provider=FailingProvider(),
            fallback=fallback,
        )
        res = await search.query("show AAPL", limit=5)
        self.assertEqual(fallback.calls, ["show AAPL"])
        self.assertEqual(res.result.row_count, 1)
        self.assertEqual(res.result.rows[0]["ticker"], "AAPL")
        self.assertEqual(res.decisions[-1].step, "fallback")

        search_no_fallback = SuperQuery(
            DEFAULT_DB_PATH,
            [Security],
            provider=FailingProvider(),
        )
        with self.assertRaises(RuntimeError):
            await search_no_fallback.query("show AAPL", limit=5)

    def test_top_level_package_exports(self) -> None:
        import superquery

        for name in (
            "SuperQuery",
            "DecisionProvider",
            "PydanticAIDecisionProvider",
            "SchemaAdapter",
            "ReaderAdapter",
            "QueryCompiler",
            "SQLiteSchemaAdapter",
            "SQLiteReaderAdapter",
            "SQLiteQueryCompiler",
        ):
            self.assertTrue(hasattr(superquery, name), f"Missing export: {name}")


if __name__ == "__main__":
    unittest.main()
