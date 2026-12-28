from __future__ import annotations

import importlib.util
import unittest
from datetime import date
from typing import Any

from examples.finance import Account, DEFAULT_DB_PATH, Transaction
from superquery import (
    QueryCompiler,
    ReaderAdapter,
    ReadOnlyViolationError,
    SchemaAdapter,
    SQLAlchemyQueryCompiler,
    SQLAlchemyReaderAdapter,
    SQLAlchemySchemaAdapter,
    SuperQuery,
)
from superquery.core import (
    AggregateSpec,
    CalendarDate,
    EnumMatch,
    FieldFilter,
    GroupBySpec,
    OrderBySpec,
    SearchPlan,
)
from superquery.providers import BooleanAnswer, ChoiceAnswer, DecisionRequest, DecisionResponse

HAS_SQLALCHEMY = importlib.util.find_spec("sqlalchemy") is not None


class _ScriptedProvider:
    def __init__(self, answers: dict[str, BooleanAnswer | ChoiceAnswer]) -> None:
        self._answers = answers

    @property
    def name(self) -> str:
        return "scripted"

    async def decide(self, request: DecisionRequest, **options: Any) -> DecisionResponse:
        out = {
            key: self._answers.get(key, BooleanAnswer(probability=0.05))
            for key in request.questions
        }
        return DecisionResponse(answers=out, provider=self.name, model_name="scripted-v1")


@unittest.skipUnless(HAS_SQLALCHEMY, "sqlalchemy extra not installed")
class SQLAlchemyIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import sqlalchemy

        self.engine = sqlalchemy.create_engine(f"sqlite:///{DEFAULT_DB_PATH}")
        self.schema_adapter = SQLAlchemySchemaAdapter(self.engine)
        self.reader_adapter = SQLAlchemyReaderAdapter(self.engine)
        self.compiler = SQLAlchemyQueryCompiler(dialect=self.engine.dialect)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_protocol_conformance(self) -> None:
        self.assertIsInstance(self.schema_adapter, SchemaAdapter)
        self.assertIsInstance(self.reader_adapter, ReaderAdapter)
        self.assertIsInstance(self.compiler, QueryCompiler)

    def test_schema_inspection(self) -> None:
        schema = self.schema_adapter.get_schema(include_row_counts=True)
        self.assertEqual(schema.dialect, "sqlite")
        table_names = {t.name for t in schema.tables}
        self.assertIn("transactions", table_names)
        self.assertIn("accounts", table_names)
        tx = self.schema_adapter.get_table_schema("transactions", include_row_counts=True)
        self.assertGreater(tx.row_count or 0, 0)
        self.assertIn("amount", {c.name for c in tx.columns})

    def test_read_only_enforcement(self) -> None:
        with self.assertRaises(ReadOnlyViolationError):
            self.reader_adapter.query("DELETE FROM transactions")

    def test_query_compiler_and_reader_round_trip(self) -> None:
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
                FieldFilter(field="direction", value=EnumMatch(value="debit")),
                FieldFilter(
                    field="occurred_at",
                    value=CalendarDate(
                        granularity="quarter",
                        start=date(2026, 1, 1),
                        end=date(2026, 3, 31),
                    ),
                ),
            ],
            order_by=[OrderBySpec(field="sum_amount", direction="desc")],
            limit=5,
        )
        compiled = self.compiler.compile(plan)
        result = self.reader_adapter.query(compiled.statement, compiled.params, limit=plan.limit)
        self.assertGreater(result.row_count, 0)
        self.assertIn("sum_amount", result.columns)
        self.assertIn("occurred_at_month", result.columns)
        for row in result.rows:
            self.assertEqual(row["direction"], "debit")

    async def test_superquery_with_sqlalchemy_adapters(self) -> None:
        provider = _ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="accounts", confidence=0.99),
                "status": BooleanAnswer(probability=0.95),
                "status.value": ChoiceAnswer(choice="active", confidence=0.97),
                "status.negated": BooleanAnswer(probability=0.05),
            }
        )
        search = SuperQuery(
            (self.schema_adapter, self.reader_adapter),
            [Account, Transaction],
            provider=provider,
            clauses=False,
        )
        res = await search.query("active accounts", limit=5)
        self.assertEqual(res.table, "accounts")
        self.assertGreater(res.result.row_count, 0)
        for row in res.result.rows:
            self.assertEqual(row["status"], "active")

    async def test_superquery_manages_sqlalchemy_engine_from_url(self) -> None:
        provider = _ScriptedProvider(
            {
                "dataset": ChoiceAnswer(choice="accounts", confidence=0.99),
                "status": BooleanAnswer(probability=0.95),
                "status.value": ChoiceAnswer(choice="active", confidence=0.97),
                "status.negated": BooleanAnswer(probability=0.05),
            }
        )
        search = SuperQuery(
            f"sqlite:///{DEFAULT_DB_PATH}",
            [Account, Transaction],
            provider=provider,
            clauses=False,
        )
        try:
            self.assertIsInstance(search._schema_adapter, SQLAlchemySchemaAdapter)
            self.assertIsInstance(search._reader_adapter, SQLAlchemyReaderAdapter)
            self.assertIsInstance(search._compiler, SQLAlchemyQueryCompiler)
            res = await search.query("active accounts", limit=5)
            self.assertEqual(res.table, "accounts")
            self.assertGreater(res.result.row_count, 0)
            for row in res.result.rows:
                self.assertEqual(row["status"], "active")
        finally:
            search.close()


if __name__ == "__main__":
    unittest.main()
