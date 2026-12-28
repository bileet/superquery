"""SQLite example running several end-to-end SuperQuery searches and reports."""

from __future__ import annotations

import asyncio
import json

from dotenv import load_dotenv

from examples.finance import (
    Account,
    Customer,
    DEFAULT_DB_PATH,
    Loan,
    Security,
    Transaction,
    build_finance_db,
)
from superquery import SuperQuery

MODEL = "openrouter-decisions:typesafe/jev-1.14"
FALLBACK_MODEL = "openrouter:google/gemini-3.5-flash-lite"

SAMPLE_QUERIES = [
    "show me Apple stock",
    "debit charges over $500 from AWS",
    "active auto loans between 10k and 25k",
    "how much did I spend on debits each month?",
]


async def main() -> None:
    load_dotenv()
    if not DEFAULT_DB_PATH.exists():
        build_finance_db(DEFAULT_DB_PATH)

    search = SuperQuery(
        DEFAULT_DB_PATH,
        [Customer, Account, Transaction, Loan, Security],
        provider=MODEL,
        fallback=FALLBACK_MODEL,
        clauses=True,
    )

    for query in SAMPLE_QUERIES:
        print(f"\n=== {query} ===")
        res = await search.query(query, limit=5)
        print(f"Table:  {res.table}")
        print(f"SQL:    {res.sql}")
        print(f"Params: {res.params}")
        if res.used_fallback:
            print(f"Fallback: {res.fallback_reason}")
        if res.clarifications:
            print(f"Clarifications: {[c.model_dump() for c in res.clarifications]}")
        print(f"Rows ({res.result.row_count}):")
        for row in res.result.rows:
            print(" ", json.dumps(row))


if __name__ == "__main__":
    asyncio.run(main())
