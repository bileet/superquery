"""Pluggable query compiler interface turning a `SearchPlan` into backend queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from superquery.helpers import quote_ident

from .dates import CalendarDate, ExactDate
from .filters import (
    ComparisonOp,
    EnumMatch,
    ExactNumber,
    FilterValue,
    IdentifierMatch,
    NullCheck,
    NumberComparison,
    NumberRange,
    SetMatch,
    TextMatch,
)

AggregateFunc = Literal["count", "sum", "avg", "min", "max"]
DateBucket = Literal["day", "week", "month", "quarter", "year"]
SortDirection = Literal["asc", "desc"]


class AggregateSpec(BaseModel):
    """Aggregate expression for reporting queries (e.g. SUM(amount) AS sum_amount)."""

    func: AggregateFunc
    field: str | None = None
    alias: str

    @model_validator(mode="after")
    def _validate_field(self) -> AggregateSpec:
        if self.func != "count" and not self.field:
            raise ValueError(f"Aggregate '{self.func}' requires a field name.")
        return self


class GroupBySpec(BaseModel):
    """GROUP BY column, optionally bucketed by a calendar unit for date fields."""

    field: str
    bucket: DateBucket | None = None
    alias: str | None = None

    @property
    def output_name(self) -> str:
        return self.alias or (f"{self.field}_{self.bucket}" if self.bucket else self.field)


class OrderBySpec(BaseModel):
    """ORDER BY target (declared field, group alias, or aggregate alias) and direction."""

    field: str
    direction: SortDirection = "desc"


class FieldFilter(BaseModel):
    """A single resolved filter targeting a named column/field."""

    field: str
    value: FilterValue


class UnresolvedFilter(BaseModel):
    """A field filter classified by decision steps but awaiting a concrete value."""

    field: str
    kind: str
    operator: str | None = None
    granularity: str | None = None


class SearchPlan(BaseModel):
    """Backend-agnostic structured search intent produced by decision steps."""

    table: str
    select: list[str] = Field(default_factory=list)
    aggregations: list[AggregateSpec] = Field(default_factory=list)
    group_by: list[GroupBySpec] = Field(default_factory=list)
    filters: list[FieldFilter] = Field(default_factory=list)
    order_by: list[OrderBySpec] = Field(default_factory=list)
    unresolved: list[UnresolvedFilter] = Field(default_factory=list)
    limit: int = Field(default=50, ge=1)


class CompiledQuery(BaseModel):
    """Parameterized query produced by a `QueryCompiler`."""

    statement: str
    params: list[Any] = Field(default_factory=list)


@runtime_checkable
class QueryCompiler(Protocol):
    """Contract for compiling a `SearchPlan` into a backend-specific query."""

    def compile(self, plan: SearchPlan) -> CompiledQuery:
        """Compile `plan` into a safe, parameterized query."""
        ...


def _sqlite_bucket_expr(col: str, bucket: DateBucket) -> str:
    if bucket == "day":
        return f"DATE({col})"
    if bucket == "week":
        return f"strftime('%Y-W%W', {col})"
    if bucket == "month":
        return f"strftime('%Y-%m', {col})"
    if bucket == "quarter":
        return (
            f"strftime('%Y', {col}) || '-Q' || "
            f"((CAST(strftime('%m', {col}) AS INTEGER) - 1) / 3 + 1)"
        )
    if bucket == "year":
        return f"strftime('%Y', {col})"
    raise ValueError(f"Unsupported date bucket: {bucket!r}")


class SQLiteQueryCompiler:
    """Default `QueryCompiler` targeting SQLite with `?` positional parameters."""

    def compile(self, plan: SearchPlan) -> CompiledQuery:
        clauses: list[str] = []
        params: list[Any] = []
        self._append_filters(plan.filters, clauses, params)

        select_clause = self._build_select(plan)
        sql = f"SELECT {select_clause} FROM {quote_ident(plan.table)}"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        if plan.group_by:
            group_exprs = [
                _sqlite_bucket_expr(quote_ident(g.field), g.bucket)
                if g.bucket
                else quote_ident(g.field)
                for g in plan.group_by
            ]
            sql += " GROUP BY " + ", ".join(group_exprs)
        if plan.order_by:
            order_exprs = [
                f"{quote_ident(o.field)} {o.direction.upper()}"
                for o in plan.order_by
            ]
            sql += " ORDER BY " + ", ".join(order_exprs)
        sql += " LIMIT ?"
        params.append(plan.limit)
        return CompiledQuery(statement=sql, params=params)

    @staticmethod
    def _build_select(plan: SearchPlan) -> str:
        if plan.aggregations or plan.group_by:
            exprs: list[str] = []
            for g in plan.group_by:
                col = quote_ident(g.field)
                if g.bucket:
                    exprs.append(f"{_sqlite_bucket_expr(col, g.bucket)} AS {quote_ident(g.output_name)}")
                elif g.alias:
                    exprs.append(f"{col} AS {quote_ident(g.alias)}")
                else:
                    exprs.append(col)
            for agg in plan.aggregations:
                target = "*" if agg.func == "count" and agg.field is None else quote_ident(agg.field or "")
                exprs.append(f"{agg.func.upper()}({target}) AS {quote_ident(agg.alias)}")
            return ", ".join(exprs)
        if plan.select:
            return ", ".join(quote_ident(col) for col in plan.select)
        return "*"

    @staticmethod
    def _append_filters(
        filters: Sequence[FieldFilter],
        clauses: list[str],
        params: list[Any],
    ) -> None:
        op_map: dict[ComparisonOp, str] = {
            "gt": ">",
            "gte": ">=",
            "lt": "<",
            "lte": "<=",
        }
        for item in filters:
            col = quote_ident(item.field)
            val = item.value

            if isinstance(val, ExactDate):
                clauses.append(f"DATE({col}) = ?")
                params.append(val.value.isoformat())
            elif isinstance(val, CalendarDate):
                clauses.append(f"DATE({col}) BETWEEN ? AND ?")
                params.extend([val.start.isoformat(), val.end.isoformat()])
            elif isinstance(val, ExactNumber):
                clauses.append(f"{col} = ?")
                params.append(val.value)
            elif isinstance(val, NumberComparison):
                clauses.append(f"{col} {op_map[val.operator]} ?")
                params.append(val.value)
            elif isinstance(val, NumberRange):
                if val.min_value is not None:
                    op = ">=" if val.inclusive_min else ">"
                    clauses.append(f"{col} {op} ?")
                    params.append(val.min_value)
                if val.max_value is not None:
                    op = "<=" if val.inclusive_max else "<"
                    clauses.append(f"{col} {op} ?")
                    params.append(val.max_value)
            elif isinstance(val, EnumMatch):
                clauses.append(f"{col} = ?")
                params.append(val.value)
            elif isinstance(val, IdentifierMatch):
                clauses.append(
                    f"{col} = ?" if val.case_sensitive else f"LOWER({col}) = LOWER(?)"
                )
                params.append(val.value)
            elif isinstance(val, TextMatch):
                if val.mode == "exact":
                    clauses.append(
                        f"{col} = ?" if val.case_sensitive else f"LOWER({col}) = LOWER(?)"
                    )
                    params.append(val.value)
                else:
                    pattern = (
                        f"%{val.value}%"
                        if val.mode == "contains"
                        else f"{val.value}%"
                        if val.mode == "starts_with"
                        else f"%{val.value}"
                    )
                    clauses.append(f"{col} LIKE ?")
                    params.append(pattern)
            elif isinstance(val, SetMatch):
                placeholders = ", ".join("?" for _ in val.values)
                keyword = "NOT IN" if val.negated else "IN"
                clauses.append(f"{col} {keyword} ({placeholders})")
                params.extend(val.values)
            elif isinstance(val, NullCheck):
                clauses.append(f"{col} IS {'NULL' if val.is_null else 'NOT NULL'}")
