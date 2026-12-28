"""Interface adapter for inspecting database schemas."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from superquery.helpers import quote_ident


class ColumnSchema(BaseModel):
    """Metadata for a single table or view column."""

    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    default: str | None = None


class ForeignKeySchema(BaseModel):
    """Foreign key relationship originating from a table column."""

    column: str
    references_table: str
    references_column: str


class IndexSchema(BaseModel):
    """Metadata for a table index."""

    name: str
    unique: bool = False
    columns: list[str] = Field(default_factory=list)


class TableSchema(BaseModel):
    """Full schema description for a single table or view."""

    name: str
    kind: Literal["table", "view"] = "table"
    columns: list[ColumnSchema] = Field(default_factory=list)
    foreign_keys: list[ForeignKeySchema] = Field(default_factory=list)
    indexes: list[IndexSchema] = Field(default_factory=list)
    row_count: int | None = None
    ddl: str | None = None


class DatabaseSchema(BaseModel):
    """Full schema description for a database."""

    dialect: str
    source: str
    tables: list[TableSchema] = Field(default_factory=list)

    def to_text(self) -> str:
        """Render a compact, readable summary suitable for humans or LLMs."""
        lines: list[str] = [f"Database ({self.dialect}): {self.source}"]
        for table in self.tables:
            count_suffix = f" ({table.row_count} rows)" if table.row_count is not None else ""
            lines.append(f"\n[{table.kind}] {table.name}{count_suffix}")
            for col in table.columns:
                flags: list[str] = []
                if col.primary_key:
                    flags.append("PK")
                if not col.nullable:
                    flags.append("NOT NULL")
                if col.default is not None:
                    flags.append(f"DEFAULT {col.default}")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                lines.append(f"  - {col.name}: {col.data_type}{flag_str}")
            for fk in table.foreign_keys:
                lines.append(
                    f"  -> FK {fk.column} REFERENCES {fk.references_table}({fk.references_column})"
                )
        return "\n".join(lines)


@runtime_checkable
class SchemaAdapter(Protocol):
    """Contract for adapters that output a database's schema."""

    def get_schema(
        self,
        *,
        include_row_counts: bool = True,
        include_views: bool = True,
    ) -> DatabaseSchema:
        """Return the full schema for the connected database."""
        ...

    def get_table_schema(
        self,
        table: str,
        *,
        include_row_counts: bool = True,
    ) -> TableSchema:
        """Return the schema for a single table or view."""
        ...


class SQLiteSchemaAdapter:
    """`SchemaAdapter` implementation backed by a read-only SQLite connection."""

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
        return conn

    def _build_table_schema(
        self,
        conn: sqlite3.Connection,
        name: str,
        kind: Literal["table", "view"],
        ddl: str | None,
        *,
        include_row_counts: bool,
    ) -> TableSchema:
        quoted = quote_ident(name)
        columns = [
            ColumnSchema(
                name=row["name"],
                data_type=row["type"] or "ANY",
                nullable=not bool(row["notnull"]),
                primary_key=bool(row["pk"]),
                default=row["dflt_value"],
            )
            for row in conn.execute(f"PRAGMA table_info({quoted})").fetchall()
        ]
        foreign_keys = [
            ForeignKeySchema(
                column=row["from"],
                references_table=row["table"],
                references_column=row["to"],
            )
            for row in conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
        ]
        indexes: list[IndexSchema] = []
        if kind == "table":
            for idx_row in conn.execute(f"PRAGMA index_list({quoted})").fetchall():
                idx_name = idx_row["name"]
                idx_cols = [
                    col_row["name"]
                    for col_row in conn.execute(
                        f"PRAGMA index_info({quote_ident(idx_name)})"
                    ).fetchall()
                    if col_row["name"] is not None
                ]
                indexes.append(
                    IndexSchema(
                        name=idx_name,
                        unique=bool(idx_row["unique"]),
                        columns=idx_cols,
                    )
                )
        row_count: int | None = None
        if include_row_counts:
            row_count = int(
                conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            )
        return TableSchema(
            name=name,
            kind=kind,
            columns=columns,
            foreign_keys=foreign_keys,
            indexes=indexes,
            row_count=row_count,
            ddl=ddl,
        )

    def get_schema(
        self,
        *,
        include_row_counts: bool = True,
        include_views: bool = True,
    ) -> DatabaseSchema:
        types = ("table", "view") if include_views else ("table",)
        placeholders = ", ".join("?" for _ in types)
        with self._connect() as conn:
            objects = conn.execute(
                f"""
                SELECT name, type, sql
                FROM sqlite_master
                WHERE type IN ({placeholders})
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY type, name
                """,
                types,
            ).fetchall()
            tables = [
                self._build_table_schema(
                    conn,
                    row["name"],
                    row["type"],
                    row["sql"],
                    include_row_counts=include_row_counts,
                )
                for row in objects
            ]
        return DatabaseSchema(
            dialect="sqlite",
            source=str(self._path),
            tables=tables,
        )

    def get_table_schema(
        self,
        table: str,
        *,
        include_row_counts: bool = True,
    ) -> TableSchema:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT name, type, sql
                FROM sqlite_master
                WHERE type IN ('table', 'view')
                  AND name = ?
                  AND name NOT LIKE 'sqlite_%'
                """,
                (table,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown table or view: {table!r}")
            return self._build_table_schema(
                conn,
                row["name"],
                row["type"],
                row["sql"],
                include_row_counts=include_row_counts,
            )
