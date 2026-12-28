from __future__ import annotations

import unittest

from examples.finance import DEFAULT_DB_PATH, build_finance_db
from superquery.db import (
    ReaderAdapter,
    ReadOnlyViolationError,
    SchemaAdapter,
    SQLiteReaderAdapter,
    SQLiteSchemaAdapter,
)


class DatabaseAdaptersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.exists():
            build_finance_db(DEFAULT_DB_PATH)
        cls.schema_adapter = SQLiteSchemaAdapter(DEFAULT_DB_PATH)
        cls.reader_adapter = SQLiteReaderAdapter(DEFAULT_DB_PATH)

    def test_protocol_conformance(self) -> None:
        self.assertIsInstance(self.schema_adapter, SchemaAdapter)
        self.assertIsInstance(self.reader_adapter, ReaderAdapter)

    def test_get_schema_includes_tables_views_fks_and_counts(self) -> None:
        schema = self.schema_adapter.get_schema()
        self.assertEqual(schema.dialect, "sqlite")
        names = {t.name for t in schema.tables}
        for expected in (
            "customers",
            "accounts",
            "categories",
            "merchants",
            "transactions",
            "loans",
            "loan_payments",
            "securities",
            "holdings",
            "budgets",
            "v_account_summary",
            "v_customer_net_worth",
        ):
            self.assertIn(expected, names)

        tx_schema = self.schema_adapter.get_table_schema("transactions")
        self.assertEqual(tx_schema.row_count, 6000)
        fk_targets = {fk.references_table for fk in tx_schema.foreign_keys}
        self.assertEqual(fk_targets, {"accounts", "merchants", "categories"})

        text = schema.to_text()
        self.assertIn("[table] transactions (6000 rows)", text)
        self.assertIn("-> FK account_id REFERENCES accounts(id)", text)

    def test_get_schema_can_exclude_views_and_counts(self) -> None:
        schema = self.schema_adapter.get_schema(
            include_row_counts=False,
            include_views=False,
        )
        self.assertTrue(all(t.kind == "table" for t in schema.tables))
        self.assertTrue(all(t.row_count is None for t in schema.tables))

    def test_unknown_table_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.schema_adapter.get_table_schema("does_not_exist")
        with self.assertRaises(KeyError):
            self.reader_adapter.read_table("does_not_exist")

    def test_read_table_and_truncation(self) -> None:
        result = self.reader_adapter.read_table("customers", limit=5, offset=10)
        self.assertEqual(result.row_count, 5)
        self.assertTrue(result.truncated)
        self.assertIn("full_name", result.columns)
        self.assertEqual(result.rows[0]["id"], 11)

    def test_query_with_parameters(self) -> None:
        result = self.reader_adapter.query(
            """
            SELECT c.name AS category, COUNT(*) AS tx_count, ROUND(SUM(t.amount), 2) AS total
            FROM transactions t
            JOIN categories c ON c.id = t.category_id
            WHERE t.direction = :direction
            GROUP BY c.name
            ORDER BY total DESC
            """,
            {"direction": "debit"},
            limit=5,
        )
        self.assertEqual(result.row_count, 5)
        self.assertTrue(result.truncated)
        self.assertEqual(result.columns, ["category", "tx_count", "total"])

    def test_rejects_write_and_multi_statement_queries(self) -> None:
        for bad_sql in (
            "DELETE FROM customers",
            "DROP TABLE accounts",
            "INSERT INTO categories (name, kind) VALUES ('X', 'expense')",
            "SELECT 1; DROP TABLE customers",
            "   -- comment only",
        ):
            with self.assertRaises(ReadOnlyViolationError):
                self.reader_adapter.query(bad_sql)

    def test_sqlalchemy_style_result_methods(self) -> None:
        from superquery.db import MultipleResultsFound, NoResultFound

        many = self.reader_adapter.query(
            "SELECT id, ticker FROM securities ORDER BY id",
            limit=3,
        )
        self.assertEqual(many.keys(), ["id", "ticker"])
        self.assertEqual(many.rowcount, 3)
        self.assertEqual(len(many), 3)
        self.assertEqual(len(many.all()), 3)
        self.assertEqual(many.fetchall(), many.all())
        self.assertEqual(len(many.fetchmany(2)), 2)
        self.assertEqual(many.first(), many.rows[0])
        self.assertEqual(many.fetchone(), many.rows[0])
        self.assertEqual(many.mappings().all(), many.rows)
        self.assertEqual(many.mappings().first(), many.rows[0])
        self.assertEqual(many.scalars().all(), [r["id"] for r in many.rows])
        self.assertEqual(many.scalars("ticker").first(), many.rows[0]["ticker"])
        self.assertEqual(many.scalar(), many.rows[0]["id"])
        self.assertEqual(many.scalar("ticker"), many.rows[0]["ticker"])
        with self.assertRaises(MultipleResultsFound):
            many.one()
        with self.assertRaises(MultipleResultsFound):
            many.one_or_none()
        with self.assertRaises(MultipleResultsFound):
            many.scalar_one()
        with self.assertRaises(MultipleResultsFound):
            many.scalar_one_or_none()

        single = self.reader_adapter.query(
            "SELECT ticker FROM securities WHERE ticker = :ticker",
            {"ticker": "AAPL"},
        )
        self.assertEqual(single.one(), {"ticker": "AAPL"})
        self.assertEqual(single.one_or_none(), {"ticker": "AAPL"})
        self.assertEqual(single.scalar_one(), "AAPL")
        self.assertEqual(single.scalar_one_or_none(), "AAPL")

        empty = self.reader_adapter.query(
            "SELECT ticker FROM securities WHERE ticker = :ticker",
            {"ticker": "DOES_NOT_EXIST"},
        )
        self.assertIsNone(empty.first())
        self.assertIsNone(empty.one_or_none())
        self.assertIsNone(empty.scalar())
        self.assertIsNone(empty.scalar_one_or_none())
        with self.assertRaises(NoResultFound):
            empty.one()
        with self.assertRaises(NoResultFound):
            empty.scalar_one()


if __name__ == "__main__":
    unittest.main()
