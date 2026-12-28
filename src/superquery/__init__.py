"""superquery — pluggable decision-model search over any database."""

from __future__ import annotations

from typing import Any

from .core import (
    ClarificationPrompt,
    DecisionTrace,
    PlanValidationError,
    QueryCompiler,
    SQLiteQueryCompiler,
    SearchConfig,
    SearchResult,
    SuperQuery,
)
from .db import (
    MultipleResultsFound,
    NoResultFound,
    QueryResult,
    ReaderAdapter,
    ReadOnlyViolationError,
    SQLiteReaderAdapter,
    SQLiteSchemaAdapter,
    SchemaAdapter,
)
from .providers import (
    DEFAULT_DECISION_MODEL,
    DecisionProvider,
    LLMProvider,
    PydanticAIDecisionProvider,
    PydanticAILLMProvider,
)

__all__ = [
    "ClarificationPrompt",
    "DEFAULT_DECISION_MODEL",
    "DecisionProvider",
    "DecisionTrace",
    "LLMProvider",
    "MultipleResultsFound",
    "NoResultFound",
    "PlanValidationError",
    "PydanticAIDecisionProvider",
    "PydanticAILLMProvider",
    "QueryCompiler",
    "QueryResult",
    "ReadOnlyViolationError",
    "ReaderAdapter",
    "SQLiteQueryCompiler",
    "SQLiteReaderAdapter",
    "SQLiteSchemaAdapter",
    "SchemaAdapter",
    "SearchConfig",
    "SearchResult",
    "SuperQuery",
]

# Optional SQLAlchemy classes stay importable from the top-level package without
# cluttering `__all__` or importing SQLAlchemy modules eagerly.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SQLAlchemyQueryCompiler": ("superquery.core.sqlalchemy_compiler", "SQLAlchemyQueryCompiler"),
    "SQLAlchemyReaderAdapter": ("superquery.db.sqlalchemy", "SQLAlchemyReaderAdapter"),
    "SQLAlchemySchemaAdapter": ("superquery.db.sqlalchemy", "SQLAlchemySchemaAdapter"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
