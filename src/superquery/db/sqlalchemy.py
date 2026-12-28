"""Optional SQLAlchemy Core adapters supporting PostgreSQL, MySQL, SQLite, DuckDB, and more."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from superquery.helpers import ensure_read_only_sql, require_sqlalchemy

from .reader import QueryResult
from .schema import (
    ColumnSchema,
    DatabaseSchema,
    ForeignKeySchema,
    IndexSchema,
    TableSchema,
)


def _resolve_engine(engine_or_url: Any) -> Any:
    sa = require_sqlalchemy()
    if isinstance(engine_or_url, str):
        return sa.create_engine(engine_or_url)
    return engine_or_url


class SQLAlchemySchemaAdapter:
    """`SchemaAdapter` backed by SQLAlchemy Core `inspect(engine)`."""

    def __init__(self, engine_or_url: Any) -> None:
        self._engine = _resolve_engine(engine_or_url)

    @property
    def engine(self) -> Any:
        return self._engine

    def _build_table_schema(
        self,
        inspector: Any,
        name: str,
        kind: str,
        *,
        include_row_counts: bool,
    ) -> TableSchema:
        sa = require_sqlalchemy()
        pk_cols = set(inspector.get_pk_constraint(name).get("constrained_columns") or [])
        columns = [
            ColumnSchema(
                name=col["name"],
                data_type=str(col["type"]),
                nullable=bool(col.get("nullable", True)),
                primary_key=col["name"] in pk_cols,
                default=str(col["default"]) if col.get("default") is not None else None,
            )
            for col in inspector.get_columns(name)
        ]
        foreign_keys: list[ForeignKeySchema] = []
        if kind == "table":
            for fk in inspector.get_foreign_keys(name):
                ref_table = fk.get("referred_table")
                ref_cols = fk.get("referred_columns") or []
                for col, ref_col in zip(fk.get("constrained_columns") or [], ref_cols, strict=False):
                    foreign_keys.append(
                        ForeignKeySchema(
                            column=col,
                            references_table=ref_table,
                            references_column=ref_col,
                        )
                    )
        indexes: list[IndexSchema] = []
        if kind == "table":
            for idx in inspector.get_indexes(name):
                indexes.append(
                    IndexSchema(
                        name=idx.get("name") or "",
                        unique=bool(idx.get("unique", False)),
                        columns=[c for c in (idx.get("column_names") or []) if c is not None],
                    )
                )
        row_count: int | None = None
        if include_row_counts:
            tbl = sa.table(name)
            with self._engine.connect() as conn:
                row_count = int(conn.execute(sa.select(sa.func.count()).select_from(tbl)).scalar_one())
        return TableSchema(
            name=name,
            kind="view" if kind == "view" else "table",
            columns=columns,
            foreign_keys=foreign_keys,
            indexes=indexes,
            row_count=row_count,
        )

    def get_schema(
        self,
        *,
        include_row_counts: bool = True,
        include_views: bool = True,
    ) -> DatabaseSchema:
        sa = require_sqlalchemy()
        inspector = sa.inspect(self._engine)
        tables = [
            self._build_table_schema(inspector, name, "table", include_row_counts=include_row_counts)
            for name in sorted(inspector.get_table_names())
        ]
        if include_views:
            tables.extend(
                self._build_table_schema(inspector, name, "view", include_row_counts=include_row_counts)
                for name in sorted(inspector.get_view_names())
            )
        return DatabaseSchema(
            dialect=self._engine.dialect.name,
            source=str(self._engine.url.render_as_string(hide_password=True)),
            tables=tables,
        )

    def get_table_schema(
        self,
        table: str,
        *,
        include_row_counts: bool = True,
    ) -> TableSchema:
        sa = require_sqlalchemy()
        inspector = sa.inspect(self._engine)
        if table in inspector.get_table_names():
            kind = "table"
        elif table in inspector.get_view_names():
            kind = "view"
        else:
            raise KeyError(f"Unknown table or view: {table!r}")
        return self._build_table_schema(
            inspector,
            table,
            kind,
            include_row_counts=include_row_counts,
        )


class SQLAlchemyReaderAdapter:
    """`ReaderAdapter` backed by SQLAlchemy Core `engine.connect()`."""

    def __init__(self, engine_or_url: Any) -> None:
        self._engine = _resolve_engine(engine_or_url)

    @property
    def engine(self) -> Any:
        return self._engine

    @staticmethod
    def _prepare_statement(
        sql: str,
        params: Sequence[Any] | Mapping[str, Any],
    ) -> tuple[str, Mapping[str, Any]]:
        if isinstance(params, Mapping):
            return sql, dict(params)
        if not params:
            return sql, {}
        # Convert qmark (?) placeholders into SQLAlchemy named (:_p0, :_p1, ...) params.
        named: dict[str, Any] = {}
        parts = sql.split("?")
        if len(parts) - 1 != len(params):
            raise ValueError(
                f"Expected {len(parts) - 1} positional parameters, got {len(params)}."
            )
        rebuilt: list[str] = [parts[0]]
        for idx, value in enumerate(params):
            key = f"_p{idx}"
            named[key] = value
            rebuilt.append(f":{key}")
            rebuilt.append(parts[idx + 1])
        return "".join(rebuilt), named

    def query(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
        *,
        limit: int = 100,
    ) -> QueryResult:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        sa = require_sqlalchemy()
        safe_sql = ensure_read_only_sql(sql)
        prepared_sql, bound = self._prepare_statement(safe_sql, params)
        with self._engine.connect() as conn:
            result = conn.execute(sa.text(prepared_sql), bound)
            columns = list(result.keys())
            fetched = result.fetchmany(limit + 1)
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
        sa = require_sqlalchemy()
        inspector = sa.inspect(self._engine)
        if table not in inspector.get_table_names() and table not in inspector.get_view_names():
            raise KeyError(f"Unknown table or view: {table!r}")
        stmt = (
            sa.select(sa.text("*"))
            .select_from(sa.table(table))
            .limit(limit + 1)
            .offset(offset)
        )
        with self._engine.connect() as conn:
            result = conn.execute(stmt)
            columns = list(result.keys())
            fetched = result.fetchmany(limit + 1)
        truncated = len(fetched) > limit
        rows = [dict(zip(columns, row, strict=False)) for row in fetched[:limit]]
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
        )
