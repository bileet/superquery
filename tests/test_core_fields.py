from __future__ import annotations

import unittest

from examples.finance import Account, Customer, DEFAULT_DB_PATH, Loan, Security, Transaction
from superquery.db import SQLiteReaderAdapter

_MODEL_TABLES = [
    (Customer, "customers"),
    (Account, "accounts"),
    (Transaction, "transactions"),
    (Loan, "loans"),
    (Security, "securities"),
]


class CoreFieldsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = SQLiteReaderAdapter(DEFAULT_DB_PATH)

    def test_models_validate_real_db_rows(self) -> None:
        for model, table in _MODEL_TABLES:
            result = self.reader.read_table(table, limit=5)
            self.assertGreater(result.row_count, 0)
            for row in result.rows:
                instance = model.model_validate(row)
                self.assertEqual(instance.id, row["id"])

    def test_every_field_has_name_and_description(self) -> None:
        for model, _ in _MODEL_TABLES:
            schema = model.model_json_schema()
            for field_name, props in schema["properties"].items():
                self.assertEqual(
                    props.get("title"),
                    field_name,
                    f"{model.__name__}.{field_name} missing title/name",
                )
                self.assertTrue(
                    props.get("description"),
                    f"{model.__name__}.{field_name} missing description",
                )


if __name__ == "__main__":
    unittest.main()
