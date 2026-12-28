"""Optional SQLAlchemy Core query compiler supporting multiple SQL dialects."""

from __future__ import annotations

from typing import Any

from superquery.helpers import require_sqlalchemy

from .compiler import CompiledQuery, DateBucket, SearchPlan
from .dates import CalendarDate, ExactDate
from .filters import (
    EnumMatch,
    ExactNumber,
    IdentifierMatch,
    NullCheck,
    NumberComparison,
    NumberRange,
    SetMatch,
    TextMatch,
)


def _bucket_expr(sa: Any, col: Any, bucket: DateBucket, dialect_name: str) -> Any:
    if dialect_name == "sqlite":
        if bucket == "day":
            return sa.func.date(col)
        if bucket == "week":
            return sa.func.strftime("%Y-W%W", col)
        if bucket == "month":
            return sa.func.strftime("%Y-%m", col)
        if bucket == "quarter":
            month_num = sa.cast(sa.func.strftime("%m", col), sa.Integer)
            q_num = (month_num - 1) / 3 + 1
            return sa.func.strftime("%Y", col).concat("-Q").concat(sa.cast(q_num, sa.String))
        if bucket == "year":
            return sa.func.strftime("%Y", col)
    # Generic SQL fallback for PostgreSQL / MySQL / Snowflake / DuckDB etc.
    if bucket == "day":
        return sa.func.date(col)
    return sa.func.date_trunc(bucket, col)


class SQLAlchemyQueryCompiler:
    """`QueryCompiler` using SQLAlchemy Core expressions for dialect-safe SQL."""

    def __init__(self, dialect: Any | None = None) -> None:
        self._dialect = dialect

    def _dialect_name(self) -> str:
        if self._dialect is None:
            return "default"
        return getattr(self._dialect, "name", str(self._dialect))

    def compile(self, plan: SearchPlan) -> CompiledQuery:
        sa = require_sqlalchemy()
        tbl = sa.table(plan.table)
        dname = self._dialect_name()

        is_aggregate = bool(plan.aggregations or plan.group_by)
        select_cols: list[Any] = []
        group_exprs: list[Any] = []

        if is_aggregate:
            for g in plan.group_by:
                col = sa.column(g.field)
                if g.bucket:
                    expr = _bucket_expr(sa, col, g.bucket, dname)
                    group_exprs.append(expr)
                    select_cols.append(expr.label(g.output_name))
                else:
                    group_exprs.append(col)
                    select_cols.append(col.label(g.alias) if g.alias else col)
            for agg in plan.aggregations:
                if agg.func == "count" and agg.field is None:
                    expr = sa.func.count()
                else:
                    fn = getattr(sa.func, agg.func)
                    expr = fn(sa.column(agg.field))
                select_cols.append(expr.label(agg.alias))
        elif plan.select:
            select_cols = [sa.column(name) for name in plan.select]
        else:
            select_cols = [sa.text("*")]

        stmt = sa.select(*select_cols).select_from(tbl)

        for item in plan.filters:
            col = sa.column(item.field)
            val = item.value
            if isinstance(val, ExactDate):
                stmt = stmt.where(sa.func.date(col) == val.value.isoformat())
            elif isinstance(val, CalendarDate):
                stmt = stmt.where(sa.func.date(col).between(val.start.isoformat(), val.end.isoformat()))
            elif isinstance(val, ExactNumber):
                stmt = stmt.where(col == val.value)
            elif isinstance(val, NumberComparison):
                if val.operator == "gt":
                    stmt = stmt.where(col > val.value)
                elif val.operator == "gte":
                    stmt = stmt.where(col >= val.value)
                elif val.operator == "lt":
                    stmt = stmt.where(col < val.value)
                elif val.operator == "lte":
                    stmt = stmt.where(col <= val.value)
            elif isinstance(val, NumberRange):
                if val.min_value is not None:
                    stmt = stmt.where(col >= val.min_value if val.inclusive_min else col > val.min_value)
                if val.max_value is not None:
                    stmt = stmt.where(col <= val.max_value if val.inclusive_max else col < val.max_value)
            elif isinstance(val, EnumMatch):
                stmt = stmt.where(col == val.value)
            elif isinstance(val, IdentifierMatch):
                stmt = stmt.where(col == val.value if val.case_sensitive else sa.func.lower(col) == sa.func.lower(val.value))
            elif isinstance(val, TextMatch):
                if val.mode == "exact":
                    stmt = stmt.where(col == val.value if val.case_sensitive else sa.func.lower(col) == sa.func.lower(val.value))
                else:
                    pattern = (
                        f"%{val.value}%"
                        if val.mode == "contains"
                        else f"{val.value}%"
                        if val.mode == "starts_with"
                        else f"%{val.value}"
                    )
                    stmt = stmt.where(col.like(pattern))
            elif isinstance(val, SetMatch):
                stmt = stmt.where(col.not_in(val.values) if val.negated else col.in_(val.values))
            elif isinstance(val, NullCheck):
                stmt = stmt.where(col.is_(None) if val.is_null else col.is_not(None))

        if group_exprs:
            stmt = stmt.group_by(*group_exprs)

        for order in plan.order_by:
            target = sa.column(order.field)
            stmt = stmt.order_by(target.asc() if order.direction == "asc" else target.desc())

        stmt = stmt.limit(plan.limit)

        compiled = stmt.compile(dialect=self._dialect)
        raw_params = compiled.params or {}
        if compiled.positiontup:
            params = [raw_params[name] for name in compiled.positiontup]
        else:
            params = list(raw_params.values())
        return CompiledQuery(
            statement=str(compiled),
            params=params,
        )
