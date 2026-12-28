# SuperQuery

System One decision-model search over databases. Natural-language query → structured decisions → validated plan → read-only parameterized SQL.

## Approach

Uses **System One** style decision models (e.g., TypeSafe's Jev on OpenRouter's Decisions API) instead of one-shot LLM SQL generation. Each query is decomposed into parallel yes/no and multiple-choice judgments with probabilities and confidence scores.

| Step | Action |
| --- | --- |
| 1. Table | Pick target table from declared Pydantic models; track confidence |
| 2. Fields | Select active filter columns in parallel |
| 3. Filters | Pick constraint type and value (candidates for literals, distinct values, calendar periods) |
| 4. Clauses | Default on (`clauses=True`): `SELECT`, `sum`/`avg`/`min`/`max`/`count`, `GROUP BY`, `ORDER BY`, `LIMIT` |
| 5. Fallback | Optional `fallback` LLM extracts remaining free-form values or recovers from errors / low confidence |
| 6. Execute | Validate plan against schema → compile parameterized SQL → execute read-only |

## Supported Databases

| Backend | How to connect | Extra |
| --- | --- | --- |
| SQLite | File path (`"path/to/db.sqlite"`) | Built-in |
| PostgreSQL, MySQL, DuckDB, other SQLAlchemy dialects | Connection URL containing `"://"` | `[sqlalchemy]` + DB driver (e.g., `psycopg`, `pymysql`) |
| Custom | `(schema_adapter, reader_adapter)` tuple | None |

## Install

Python 3.12+ required. Install directly from the repo:

```bash
uv add git+https://github.com/bileet/superquery.git
# or
pip install git+https://github.com/bileet/superquery.git
```

With SQLAlchemy backends (PostgreSQL, MySQL, DuckDB, etc.):

```bash
uv add "superquery[sqlalchemy] @ git+https://github.com/bileet/superquery.git"
# or
pip install "superquery[sqlalchemy] @ git+https://github.com/bileet/superquery.git"
```

Install the DB driver separately (e.g., `psycopg`, `pymysql`).

## Quickstart

### SQLite

```python
import asyncio
from typing import Literal

from pydantic import BaseModel, Field
from superquery import SuperQuery


class Transaction(BaseModel):
    __table__ = "transactions"  # optional; defaults to lowercase class name or plural

    account_id: str = Field(description="Account identifier")
    kind: Literal["debit", "credit"] = Field(description="Transaction direction")
    amount: float = Field(description="Transaction amount")
    posted_date: str = Field(description="Posting date (YYYY-MM-DD)")


async def main() -> None:
    search = SuperQuery(
        "path/to/finance.db",
        [Transaction],
        provider="openrouter-decisions:typesafe/jev-1.14",  # default
        fallback="openrouter:google/gemini-3.5-flash-lite",
        clauses=True,  # default: True
    )
    res = await search.query(
        "total debit amount by month in Q1 2026, highest first, top 5",
        limit=5,
    )
    print(res.sql, res.params)
    for row in res.all():
        print(row)


asyncio.run(main())
```

### SQLAlchemy URL

Pass any URL containing `"://"`. Call `close()` when done.

```python
search = SuperQuery(
    "postgresql+psycopg://postgres:postgres@localhost:5432/finance",
    [Transaction],
    provider="openrouter-decisions:typesafe/jev-1.14",
)
try:
    res = await search.query("largest debit transactions in 2026", limit=10)
    rows = res.all()
finally:
    search.close()
```

Custom adapters: pass `(schema_adapter, reader_adapter)` as `db`.

## Quick Reference

### `SuperQuery(db, fields, ...)`

| Option | Default | Purpose |
| --- | --- | --- |
| `provider` | `openrouter-decisions:typesafe/jev-1.14` | Decision model name or provider instance |
| `fallback` | `None` | LLM name or provider for free-form extraction and error/low-confidence fallback |
| `clauses` | `True` | Enable `SELECT`, aggregations, `GROUP BY` (with date buckets), `ORDER BY`, preset `LIMIT` |
| `config` | `SearchConfig()` | Thresholds: `field_threshold`, `min_confidence`, `clarification_margin`, `max_distinct_values` |

## Development

```bash
uv run python -m unittest discover -s tests
```

Examples: `examples/sqlite/`, `examples/postgres/`, `examples/mysql/` (shared models and seed in `examples/finance/`).
