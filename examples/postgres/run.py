"""PostgreSQL example letting SuperQuery manage the SQLAlchemy engine internally."""

from __future__ import annotations

import asyncio
import json
import os

from dotenv import load_dotenv

from examples.finance import Account, Customer, Loan, Security, Transaction
from superquery import SuperQuery

MODEL = "openrouter-decisions:typesafe/jev-1.14"
FALLBACK_MODEL = "openrouter:google/gemini-3.5-flash-lite"
DEFAULT_POSTGRES_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/finance"
SAMPLE_QUERY = "total debit amount by month in Q1 2026, highest first, top 5"


async def main() -> None:
    load_dotenv()
    db_url = os.getenv("DATABASE_URL", DEFAULT_POSTGRES_URL)

    search = SuperQuery(
        db_url,
        [Customer, Account, Transaction, Loan, Security],
        provider=MODEL,
        fallback=FALLBACK_MODEL,
        clauses=True,
    )
    try:
        res = await search.query(SAMPLE_QUERY, limit=5)
        print(f"Table:  {res.table}")
        print(f"SQL:    {res.sql}")
        print(f"Params: {res.params}")
        if res.used_fallback:
            print(f"Fallback: {res.fallback_reason}")
        if res.clarifications:
            print(f"Clarifications: {[c.model_dump() for c in res.clarifications]}")
        print(f"\nRows ({res.result.row_count}):")
        for row in res.result.rows:
            print(" ", json.dumps(row, default=str))
    finally:
        search.close()


if __name__ == "__main__":
    asyncio.run(main())
