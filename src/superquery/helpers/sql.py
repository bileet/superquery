"""Shared SQL identifier and read-only safety helpers."""

from __future__ import annotations

import re

_READ_ONLY_PREFIXES = ("select", "with", "explain", "values", "pragma")
_LEADING_COMMENTS = re.compile(r"^(?:\s+|--[^\n]*\n|/\*.*?\*/)*", re.DOTALL)


class ReadOnlyViolationError(ValueError):
    """Raised when a non-read-only SQL statement is passed to a `ReaderAdapter`."""


def quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def ensure_read_only_sql(sql: str) -> str:
    """Verify `sql` is a single read-only statement and strip trailing semicolons."""
    stripped = _LEADING_COMMENTS.sub("", sql).strip()
    if not stripped:
        raise ReadOnlyViolationError("SQL query must not be empty.")
    first_word = stripped.split(None, 1)[0].rstrip(";").lower()
    if first_word not in _READ_ONLY_PREFIXES:
        raise ReadOnlyViolationError(
            f"Only read-only queries are allowed ({', '.join(_READ_ONLY_PREFIXES)}). Got {first_word!r}."
        )
    without_trailing = stripped.rstrip(";").strip()
    if ";" in without_trailing:
        raise ReadOnlyViolationError("Multiple SQL statements are not allowed.")
    return without_trailing
