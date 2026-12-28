"""Interface adapter for safely reading data from a database."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from superquery.helpers import ReadOnlyViolationError, ensure_read_only_sql, quote_ident


class NoResultFound(LookupError):
    """Raised when `one()` or `scalar_one()` finds zero rows."""


class MultipleResultsFound(LookupError):
    """Raised when `one()`, `one_or_none()`, `scalar_one()`, or `scalar_one_or_none()` finds more than one row."""


class MappingResult:
    """In-memory mapping view matching SQLAlchemy's `MappingResult` API."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self._rows = list(rows)

    def __iter__(self):
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def all(self) -> list[dict[str, Any]]:
        """Return all rows as dictionaries."""
        return list(self._rows)

    def fetchall(self) -> list[dict[str, Any]]:
        """Alias for `all()`."""
        return self.all()

    def fetchmany(self, size: int | None = None) -> list[dict[str, Any]]:
        """Return up to `size` rows (all rows when `size` is `None`)."""
        if size is None:
            return self.all()
        if size < 0:
            raise ValueError("size must be non-negative")
        return list(self._rows[:size])

    def first(self) -> dict[str, Any] | None:
        """Return the first row, or `None` if there are no rows."""
        return self._rows[0] if self._rows else None

    def fetchone(self) -> dict[str, Any] | None:
        """Alias for `first()`."""
        return self.first()

    def one(self) -> dict[str, Any]:
        """Return exactly one row, raising `NoResultFound` or `MultipleResultsFound` otherwise."""
        if not self._rows:
            raise NoResultFound("No row was found when one was required.")
        if len(self._rows) > 1:
            raise MultipleResultsFound("Multiple rows were found when exactly one was required.")
        return self._rows[0]

    def one_or_none(self) -> dict[str, Any] | None:
        """Return zero or one row, raising `MultipleResultsFound` if more than one exists."""
        if not self._rows:
            return None
        if len(self._rows) > 1:
            raise MultipleResultsFound("Multiple rows were found when one or none was required.")
        return self._rows[0]


class ScalarResult:
    """In-memory scalar view matching SQLAlchemy's `ScalarResult` API."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._values = list(values)

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def all(self) -> list[Any]:
        """Return all scalar values."""
        return list(self._values)

    def fetchall(self) -> list[Any]:
        """Alias for `all()`."""
        return self.all()

    def fetchmany(self, size: int | None = None) -> list[Any]:
        """Return up to `size` scalar values (all values when `size` is `None`)."""
        if size is None:
            return self.all()
        if size < 0:
            raise ValueError("size must be non-negative")
        return list(self._values[:size])

    def first(self) -> Any:
        """Return the first scalar value, or `None` if there are no rows."""
        return self._values[0] if self._values else None

    def fetchone(self) -> Any:
        """Alias for `first()`."""
        return self.first()

    def one(self) -> Any:
        """Return exactly one scalar value, raising `NoResultFound` or `MultipleResultsFound` otherwise."""
        if not self._values:
            raise NoResultFound("No row was found when one was required.")
        if len(self._values) > 1:
            raise MultipleResultsFound("Multiple rows were found when exactly one was required.")
        return self._values[0]

    def one_or_none(self) -> Any:
        """Return zero or one scalar value, raising `MultipleResultsFound` if more than one exists."""
        if not self._values:
            return None
        if len(self._values) > 1:
            raise MultipleResultsFound("Multiple rows were found when one or none was required.")
        return self._values[0]


class QueryResult(BaseModel):
    """Normalized tabular result returned by a `ReaderAdapter`.

    Exposes SQLAlchemy `Result`-compatible accessors (`all`, `first`, `one`,
    `one_or_none`, `mappings`, `scalars`, `scalar`, `scalar_one`,
    `scalar_one_or_none`, `keys`, `fetchmany`, `fetchone`, `fetchall`,
    `rowcount`) while remaining a standalone Pydantic model.
    """

    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def rowcount(self) -> int:
        """Alias for `row_count`, matching SQLAlchemy's `CursorResult.rowcount`."""
        return self.row_count

    def keys(self) -> list[str]:
        """Return the result column names."""
        return list(self.columns)

    def _column_key(self, index: int | str) -> str:
        if isinstance(index, str):
            if index not in self.columns:
                raise KeyError(f"Unknown column: {index!r}")
            return index
        if not self.columns:
            raise IndexError("Result has no columns.")
        return self.columns[index]

    def mappings(self) -> MappingResult:
        """Return a `MappingResult` view over the rows."""
        return MappingResult(self.rows)

    def scalars(self, index: int | str = 0) -> ScalarResult:
        """Return a `ScalarResult` view for a single column (first column by default)."""
        if not self.rows:
            return ScalarResult([])
        col = self._column_key(index)
        return ScalarResult([row.get(col) for row in self.rows])

    def all(self) -> list[dict[str, Any]]:
        """Return all rows."""
        return list(self.rows)

    def fetchall(self) -> list[dict[str, Any]]:
        """Alias for `all()`."""
        return self.all()

    def fetchmany(self, size: int | None = None) -> list[dict[str, Any]]:
        """Return up to `size` rows (all rows when `size` is `None`)."""
        return self.mappings().fetchmany(size)

    def first(self) -> dict[str, Any] | None:
        """Return the first row, or `None` if empty."""
        return self.rows[0] if self.rows else None

    def fetchone(self) -> dict[str, Any] | None:
        """Alias for `first()`."""
        return self.first()

    def one(self) -> dict[str, Any]:
        """Return exactly one row, raising `NoResultFound` or `MultipleResultsFound` otherwise."""
        return self.mappings().one()

    def one_or_none(self) -> dict[str, Any] | None:
        """Return zero or one row, raising `MultipleResultsFound` if more than one exists."""
        return self.mappings().one_or_none()

    def scalar(self, index: int | str = 0) -> Any:
        """Return the scalar value of the first row, or `None` if empty."""
        return self.scalars(index).first()

    def scalar_one(self, index: int | str = 0) -> Any:
        """Return the scalar value of the single row."""
        return self.scalars(index).one()

    def scalar_one_or_none(self, index: int | str = 0) -> Any:
        """Return the scalar value of zero or one row."""
        return self.scalars(index).one_or_none()


@runtime_checkable
class ReaderAdapter(Protocol):
    """Contract for adapters that execute read-only queries against a database."""

    def query(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
        *,
        limit: int = 100,
    ) -> QueryResult:
        """Execute a read-only SQL query and return up to `limit` rows."""
        ...

    def read_table(
        self,
        table: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Read rows from a named table or view."""
        ...


class SQLiteReaderAdapter:
    """`ReaderAdapter` implementation backed by a read-only SQLite connection."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path).resolve()
        if not self._path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self._path}")

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        uri = f"{self._path.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def query(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
        *,
        limit: int = 100,
    ) -> QueryResult:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        safe_sql = ensure_read_only_sql(sql)
        with self._connect() as conn:
            cursor = conn.execute(safe_sql, params)
            columns = [desc[0] for desc in (cursor.description or ())]
            fetched = cursor.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [dict(zip(columns, row, strict=False)) for row in fetched[:limit]]
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
        )

    def read_table(
        self,
        table: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        with self._connect() as conn:
            exists = conn.execute(
                """
                SELECT 1
                FROM sqlite_master
                WHERE type IN ('table', 'view')
                  AND name = ?
                  AND name NOT LIKE 'sqlite_%'
                """,
                (table,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown table or view: {table!r}")
        return self.query(
            f"SELECT * FROM {quote_ident(table)} LIMIT ? OFFSET ?",
            (limit + 1, offset),
            limit=limit,
        )
