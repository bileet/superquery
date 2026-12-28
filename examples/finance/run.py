"""Runnable example querying the sample finance DB with OpenRouter's decision model."""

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
SAMPLE_QUERY = "debit transactions over five hundred dollars in Q1 2026"


async def main() -> None:
    load_dotenv()
    if not DEFAULT_DB_PATH.exists():
        build_finance_db(DEFAULT_DB_PATH)

    search = SuperQuery(
        DEFAULT_DB_PATH,
        [Customer, Account, Transaction, Loan, Security],
        provider=MODEL,
        fallback=FALLBACK_MODEL,
    )

    res = await search.query(SAMPLE_QUERY, limit=5)

    print(f"Query:   {res.query}")
    print(f"Model:   {MODEL}")
    print(f"Table:   {res.table}")
    print(f"SQL:     {res.sql}")
    print(f"Params:  {res.params}")
    if res.used_fallback:
        print(f"Fallback: yes ({res.fallback_reason})")
    if res.select:
        print(f"Select:  {', '.join(res.select)}")
    if res.aggregations:
        print("\nAggregations:")
        for agg in res.aggregations:
            print(f"  - {agg.func}({agg.field or '*'}) AS {agg.alias}")
    if res.group_by:
        print("\nGroup by:")
        for grp in res.group_by:
            suffix = f" ({grp.bucket})" if grp.bucket else ""
            print(f"  - {grp.field}{suffix}")
    if res.order_by:
        print("\nOrder by:")
        for order in res.order_by:
            print(f"  - {order.field} {order.direction.upper()}")
    print("\nFilters:")
    for item in res.filters:
        print(f"  - {item.field}: {item.value.model_dump()}")
    if res.unresolved:
        print("\nUnresolved (classified, awaiting concrete value):")
        for item in res.unresolved:
            print(f"  - {item.field}: {item.model_dump(exclude_none=True)}")
    if res.clarifications:
        print("\nClarifications:")
        for c in res.clarifications:
            print(f"  - [{c.step}] {c.question} ({c.reason}): {c.options}")
    print("\nDecisions:")
    for trace in res.decisions:
        detail = (
            f"choice={trace.choice} (conf={trace.confidence:.3f})"
            if trace.choice is not None
            else f"prob={trace.probability:.3f}"
        )
        print(f"  - [{trace.step}] {trace.question}: {detail}")
    print(f"\nRows ({res.result.row_count}, truncated={res.result.truncated}):")
    for row in res.result.rows:
        print(" ", json.dumps(row))


if __name__ == "__main__":
    asyncio.run(main())
