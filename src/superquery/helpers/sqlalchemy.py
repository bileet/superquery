"""Optional SQLAlchemy import helper."""

from __future__ import annotations

from typing import Any


def require_sqlalchemy() -> Any:
    """Import and return the `sqlalchemy` module, raising a helpful error if missing."""
    try:
        import sqlalchemy
    except ImportError as exc:
        raise ImportError(
            "SQLAlchemy support requires the optional extra: "
            "pip install 'superquery[sqlalchemy]' (or uv add sqlalchemy)"
        ) from exc
    return sqlalchemy
