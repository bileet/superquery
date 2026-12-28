"""Database schema and read-only reader adapters for superquery."""

from .reader import (
    MappingResult,
    MultipleResultsFound,
    NoResultFound,
    QueryResult,
    ReaderAdapter,
    ReadOnlyViolationError,
    SQLiteReaderAdapter,
    ScalarResult,
)
from .schema import (
    ColumnSchema,
    DatabaseSchema,
    ForeignKeySchema,
    IndexSchema,
    SchemaAdapter,
    SQLiteSchemaAdapter,
    TableSchema,
)
from .sqlalchemy import SQLAlchemyReaderAdapter, SQLAlchemySchemaAdapter

__all__ = [
    "ColumnSchema",
    "DatabaseSchema",
    "ForeignKeySchema",
    "IndexSchema",
    "MappingResult",
    "MultipleResultsFound",
    "NoResultFound",
    "QueryResult",
    "ReadOnlyViolationError",
    "ReaderAdapter",
    "SQLAlchemyReaderAdapter",
    "SQLAlchemySchemaAdapter",
    "SQLiteReaderAdapter",
    "SQLiteSchemaAdapter",
    "ScalarResult",
    "SchemaAdapter",
    "TableSchema",
]
