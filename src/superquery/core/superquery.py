"""Decision-model-driven search engine compiling natural-language queries to safe SQL."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, Field

from superquery.db import (
    QueryResult,
    ReaderAdapter,
    SchemaAdapter,
    SQLiteReaderAdapter,
    SQLiteSchemaAdapter,
)
from superquery.providers import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionProvider,
    DecisionQuestion,
    DecisionRequest,
    DEFAULT_DECISION_MODEL,
    LLMProvider,
    PydanticAIDecisionProvider,
    PydanticAILLMProvider,
)

from .candidates import (
    NULL_VALUE_OPTION,
    distinct_values,
    exact_date_candidates,
    month_candidates,
    quarter_candidates,
    week_candidates,
    year_candidates,
)
from .compiler import (
    AggregateSpec,
    CompiledQuery,
    DateBucket,
    FieldFilter,
    GroupBySpec,
    OrderBySpec,
    QueryCompiler,
    SearchPlan,
    SortDirection,
    SQLiteQueryCompiler,
    UnresolvedFilter,
)
from .dates import CalendarDate, ExactDate
from .fallback import extract_unresolved, plan_fallback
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
from .validator import FieldKind, PlanValidationError, validate_plan


class SearchConfig(BaseModel):
    """Optional tuning thresholds for `SuperQuery` decision steps."""

    field_threshold: float = 0.8
    min_confidence: float = 0.6
    clarification_margin: float = 0.15
    max_distinct_values: int = 100


class ClarificationPrompt(BaseModel):
    """Ambiguous or low-confidence decision surfaced for user clarification."""

    step: str
    question: str
    options: dict[str, float] = Field(default_factory=dict)
    reason: Literal["near_tie", "low_confidence"] = "near_tie"


class DecisionTrace(BaseModel):
    """Recorded decision step produced while resolving a search query."""

    step: str
    question: str
    choice: str | None = None
    probability: float | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)


class SearchResult(BaseModel):
    """Final compiled query, decision trace, and rows read from the database.

    Forwards SQLAlchemy `Result`-compatible accessors (`all`, `first`, `one`,
    `one_or_none`, `mappings`, `scalars`, `scalar`, `scalar_one`,
    `scalar_one_or_none`, `keys`, `fetchmany`, `fetchone`, `fetchall`,
    `rowcount`) to `self.result`.
    """

    query: str
    table: str
    sql: str
    params: list[Any] = Field(default_factory=list)
    select: list[str] = Field(default_factory=list)
    aggregations: list[AggregateSpec] = Field(default_factory=list)
    group_by: list[GroupBySpec] = Field(default_factory=list)
    order_by: list[OrderBySpec] = Field(default_factory=list)
    filters: list[FieldFilter] = Field(default_factory=list)
    unresolved: list[UnresolvedFilter] = Field(default_factory=list)
    clarifications: list[ClarificationPrompt] = Field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: str | None = None
    decisions: list[DecisionTrace] = Field(default_factory=list)
    result: QueryResult

    def __iter__(self):
        return iter(self.result)

    def __len__(self) -> int:
        return len(self.result)

    @property
    def rowcount(self) -> int:
        return self.result.rowcount

    def keys(self) -> list[str]:
        return self.result.keys()

    def mappings(self):
        return self.result.mappings()

    def scalars(self, index: int | str = 0):
        return self.result.scalars(index)

    def all(self) -> list[dict[str, Any]]:
        return self.result.all()

    def fetchall(self) -> list[dict[str, Any]]:
        return self.result.fetchall()

    def fetchmany(self, size: int | None = None) -> list[dict[str, Any]]:
        return self.result.fetchmany(size)

    def first(self) -> dict[str, Any] | None:
        return self.result.first()

    def fetchone(self) -> dict[str, Any] | None:
        return self.result.fetchone()

    def one(self) -> dict[str, Any]:
        return self.result.one()

    def one_or_none(self) -> dict[str, Any] | None:
        return self.result.one_or_none()

    def scalar(self, index: int | str = 0) -> Any:
        return self.result.scalar(index)

    def scalar_one(self, index: int | str = 0) -> Any:
        return self.result.scalar_one(index)

    def scalar_one_or_none(self, index: int | str = 0) -> Any:
        return self.result.scalar_one_or_none()


class _LowConfidenceError(Exception):
    """Internal signal to route a low-confidence decision to the fallback planner."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is None:
        return annotation
    args = [a for a in get_args(annotation) if a is not type(None)]
    if len(args) == 1:
        return args[0]
    return annotation


def _literal_values(annotation: Any) -> list[str] | None:
    inner = _unwrap_optional(annotation)
    if get_origin(inner) is Literal:
        return [str(v) for v in get_args(inner)]
    return None


def _is_numeric_field(annotation: Any) -> bool:
    inner = _unwrap_optional(annotation)
    return inner in (int, float)


def _is_date_field(name: str, annotation: Any) -> bool:
    inner = _unwrap_optional(annotation)
    if inner is date:
        return True
    return name.endswith(("_at", "_date")) or name == "date"


def _record_choice(
    traces: list[DecisionTrace],
    step: str,
    question: str,
    answer: ChoiceAnswer,
    *,
    clarifications: list[ClarificationPrompt] | None = None,
    clarification_margin: float = 0.15,
    min_confidence: float = 0.6,
) -> str:
    traces.append(
        DecisionTrace(
            step=step,
            question=question,
            choice=answer.choice,
            confidence=answer.confidence,
            probabilities=dict(answer.probabilities),
        )
    )
    if clarifications is not None:
        if answer.probabilities and len(answer.probabilities) >= 2:
            ranked = sorted(answer.probabilities.items(), key=lambda kv: kv[1], reverse=True)
            if ranked[0][1] - ranked[1][1] < clarification_margin:
                clarifications.append(
                    ClarificationPrompt(
                        step=step,
                        question=question,
                        options=dict(ranked[:3]),
                        reason="near_tie",
                    )
                )
        elif answer.confidence < min_confidence:
            clarifications.append(
                ClarificationPrompt(
                    step=step,
                    question=question,
                    options={answer.choice: answer.confidence},
                    reason="low_confidence",
                )
            )
    return answer.choice


def _record_bool(
    traces: list[DecisionTrace],
    step: str,
    question: str,
    answer: BooleanAnswer,
) -> float:
    traces.append(
        DecisionTrace(
            step=step,
            question=question,
            probability=answer.probability,
        )
    )
    return answer.probability


@dataclass(frozen=True)
class _DeclaredField:
    name: str
    description: str
    annotation: Any
    enum_options: tuple[str, ...] | None
    kind: Literal["enum", "date", "number", "text"]
    select_question: BooleanQuestion


def _declare_field(name: str, info: Any) -> _DeclaredField:
    description = info.description or name
    annotation = info.annotation
    enum_options = _literal_values(annotation)
    if enum_options is not None:
        kind: Literal["enum", "date", "number", "text"] = "enum"
    elif _is_date_field(name, annotation):
        kind = "date"
    elif _is_numeric_field(annotation):
        kind = "number"
    else:
        kind = "text"
    desc_clean = description.strip().rstrip(".")
    if kind == "date":
        select_question = BooleanQuestion(
            instructions=f"Does the user query filter by '{name}' ({desc_clean})?",
            true_criteria=(
                "The query specifies a date, time, period, range, quarter, month, week, year, "
                "or relative date condition to restrict results."
            ),
            false_criteria="The query does not restrict results to a specific date or time period.",
        )
    else:
        select_question = BooleanQuestion(
            instructions=f"Does the user query filter by '{name}' ({desc_clean})?"
        )
    return _DeclaredField(
        name=name,
        description=description,
        annotation=annotation,
        enum_options=tuple(enum_options) if enum_options is not None else None,
        kind=kind,
        select_question=select_question,
    )


def _format_state(
    query: str,
    *,
    stage: str,
    table: str | None = None,
    field: _DeclaredField | None = None,
    reference_date: date | None = None,
    extra: Mapping[str, str] | None = None,
) -> str:
    lines = [
        f"Query: {query}",
        f"Stage: {stage}",
    ]
    if table is not None:
        lines.append(f"Dataset: {table}")
    if field is not None:
        desc = field.description.strip().rstrip(".")
        if field.enum_options:
            lines.append(
                f"Field: {field.name} ({field.kind}: {', '.join(field.enum_options)}) — {desc}"
            )
        elif field.kind == "date":
            lines.append(
                f"Field: {field.name} (type: date, supports grouping by day/week/month/quarter/year) — {desc}"
            )
        else:
            lines.append(f"Field: {field.name} ({field.kind}) — {desc}")
    if reference_date is not None:
        lines.append(f"Reference date: {reference_date.isoformat()}")
    if extra:
        for key, value in extra.items():
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


class SuperQuery:
    """Reusable search orchestrator plugging together DB adapters, fields, decision provider, and compiler."""

    def __init__(
        self,
        db: str | Path | tuple[SchemaAdapter, ReaderAdapter],
        fields: Sequence[type[BaseModel]],
        *,
        provider: DecisionProvider | str = DEFAULT_DECISION_MODEL,
        fallback: LLMProvider | str | None = None,
        clauses: bool = True,
        config: SearchConfig | None = None,
    ) -> None:
        """Create a `SuperQuery` instance.

        Args:
            db: Database source to query. Pass a SQLite file path (`str` or `Path`),
                a SQLAlchemy database URL containing `"://"` (creates and manages the
                engine internally via the optional `sqlalchemy` extra), or a custom
                `(schema_adapter, reader_adapter)` tuple.
            fields: Non-empty sequence of Pydantic `BaseModel` classes describing the
                searchable tables and their columns. Use `Field(description=...)` for
                clearer decision prompts and set `__table__` if the table name differs
                from the default lowercase plural class name.
            provider: Decision-model backend (`DecisionProvider`) or model name string
                (wrapped in `PydanticAIDecisionProvider`).
            fallback: Optional `LLMProvider` or model name string (wrapped in
                `PydanticAILLMProvider`) used for both unresolved filter value
                extraction and full-plan fallback when the decision provider raises
                an error, returns dataset confidence below `config.min_confidence`,
                or produces a plan that fails `validate_plan()`.
            clauses: When `True` (default), runs additional parallel decision
                steps for SQL query clauses (`SELECT` columns, aggregations, `GROUP BY`
                with date bucketing, `ORDER BY`, and preset `LIMIT`). Set to `False`
                to restrict queries to `WHERE` filters only.
            config: Optional `SearchConfig` holding tuning thresholds
                (`field_threshold`, `min_confidence`, `clarification_margin`,
                `max_distinct_values`).
        """
        if not fields:
            raise ValueError("SuperQuery requires at least one Pydantic field model.")
        cfg = config or SearchConfig()
        self._config = cfg
        self._engine: Any = None
        if isinstance(db, tuple):
            self._schema_adapter, self._reader_adapter = db
            engine = getattr(self._reader_adapter, "engine", None)
            if engine is not None:
                from .sqlalchemy_compiler import SQLAlchemyQueryCompiler

                self._compiler: QueryCompiler = SQLAlchemyQueryCompiler(dialect=engine.dialect)
            else:
                self._compiler = SQLiteQueryCompiler()
        elif isinstance(db, str) and "://" in db:
            from superquery.db.sqlalchemy import (
                SQLAlchemyReaderAdapter,
                SQLAlchemySchemaAdapter,
                _resolve_engine,
            )
            from .sqlalchemy_compiler import SQLAlchemyQueryCompiler

            self._engine = _resolve_engine(db)
            self._schema_adapter = SQLAlchemySchemaAdapter(self._engine)
            self._reader_adapter = SQLAlchemyReaderAdapter(self._engine)
            self._compiler = SQLAlchemyQueryCompiler(dialect=self._engine.dialect)
        else:
            self._schema_adapter = SQLiteSchemaAdapter(db)
            self._reader_adapter = SQLiteReaderAdapter(db)
            self._compiler = SQLiteQueryCompiler()

        resolved_provider: DecisionProvider = (
            PydanticAIDecisionProvider(provider) if isinstance(provider, str) else provider
        )
        self._provider = resolved_provider
        self._fallback: LLMProvider | None = (
            PydanticAILLMProvider(fallback) if isinstance(fallback, str) else fallback
        )
        self._field_threshold = cfg.field_threshold
        self._max_distinct_values = cfg.max_distinct_values
        self._clauses = clauses
        self._min_confidence = cfg.min_confidence
        self._clarification_margin = cfg.clarification_margin

        db_tables = {
            t.name for t in self._schema_adapter.get_schema(include_row_counts=False).tables
        }
        self._models: dict[str, type[BaseModel]] = {}
        self._fields: dict[str, tuple[_DeclaredField, ...]] = {}
        for model in fields:
            table_name = self._resolve_table_name(model, db_tables, {})
            self._models[table_name] = model
            self._fields[table_name] = tuple(
                _declare_field(name, info)
                for name, info in model.model_fields.items()
            )

    @staticmethod
    def _resolve_table_name(
        model: type[BaseModel],
        db_tables: set[str],
        table_map: Mapping[str, str],
    ) -> str:
        explicit = table_map.get(model.__name__) or getattr(model, "__table__", None)
        if isinstance(explicit, str):
            target = explicit
        else:
            lower = model.__name__.lower()
            target = lower if lower in db_tables else f"{lower}s"
        if target not in db_tables:
            raise ValueError(
                f"Could not find table {target!r} for model {model.__name__}. "
                f"Set `__table__` on the model or pass `table_map`. "
                f"Available tables: {', '.join(sorted(db_tables))}"
            )
        return target

    @property
    def tables(self) -> tuple[str, ...]:
        """Tables registered with this `SuperQuery` instance."""
        return tuple(self._models)

    def close(self) -> None:
        """Dispose the internal SQLAlchemy engine, if one was created from a URL."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    @property
    def fields(self) -> dict[str, tuple[str, ...]]:
        """Declared field names per table, resolved at initialization."""
        return {
            table: tuple(f.name for f in declared)
            for table, declared in self._fields.items()
        }

    def _field_kinds_by_table(self) -> dict[str, dict[str, FieldKind]]:
        return {
            table: {f.name: f.kind for f in declared}
            for table, declared in self._fields.items()
        }

    async def _pick_table(
        self,
        query: str,
        traces: list[DecisionTrace],
        clarifications: list[ClarificationPrompt],
    ) -> str:
        if len(self._models) == 1:
            only_table = next(iter(self._models))
            traces.append(
                DecisionTrace(step="select_table", question="dataset", choice=only_table, confidence=1.0)
            )
            return only_table

        criteria = {
            table: (
                f"{(model.__doc__ or table).strip()} "
                f"Fields: {', '.join(f.name for f in self._fields[table])}."
            ).strip()
            for table, model in self._models.items()
        }
        state = _format_state(
            query,
            stage="dataset selection",
            extra={"Available datasets": ", ".join(self._models)},
        )
        response = await self._provider.decide(
            DecisionRequest(
                state=state,
                questions={
                    "dataset": ChoiceQuestion(
                        instructions="Which dataset best answers this search query?",
                        criteria=criteria,
                    )
                },
            )
        )
        answer = response.answers["dataset"]
        if not isinstance(answer, ChoiceAnswer):
            raise TypeError(f"Expected ChoiceAnswer for dataset selection, got {type(answer).__name__}.")
        if answer.confidence < self._min_confidence and self._fallback is not None:
            _record_choice(traces, "select_table", "dataset", answer)
            raise _LowConfidenceError(
                f"dataset confidence {answer.confidence:.3f} below threshold {self._min_confidence:.3f}"
            )
        return _record_choice(
            traces,
            "select_table",
            "dataset",
            answer,
            clarifications=clarifications,
            clarification_margin=self._clarification_margin,
            min_confidence=self._min_confidence,
        )

    async def _pick_active_fields(
        self,
        query: str,
        table: str,
        declared_fields: Sequence[_DeclaredField],
        traces: list[DecisionTrace],
        *,
        reference_date: date | None = None,
    ) -> list[_DeclaredField]:
        if not declared_fields:
            return []
        responses = await asyncio.gather(
            *(
                self._provider.decide(
                    DecisionRequest(
                        state=_format_state(
                            query,
                            stage="filter field selection",
                            table=table,
                            field=f,
                            reference_date=reference_date if f.kind == "date" else None,
                        ),
                        questions={f.name: f.select_question},
                    )
                )
                for f in declared_fields
            )
        )
        active: list[_DeclaredField] = []
        for field_def, response in zip(declared_fields, responses, strict=True):
            answer = response.answers.get(field_def.name)
            if isinstance(answer, BooleanAnswer):
                prob = _record_bool(traces, "select_fields", field_def.name, answer)
                if prob >= self._field_threshold:
                    active.append(field_def)
        return active

    async def _distinguish_field(
        self,
        query: str,
        table: str,
        field_def: _DeclaredField,
        *,
        provided: Any,
        reference_date: date,
        track_clarifications: bool,
    ) -> tuple[FieldFilter | None, UnresolvedFilter | None, list[DecisionTrace], list[ClarificationPrompt]]:
        name = field_def.name
        field_traces: list[DecisionTrace] = []
        field_clarifications: list[ClarificationPrompt] = []
        clar_target = field_clarifications if track_clarifications else None
        state = _format_state(
            query,
            stage="filter disambiguation",
            table=table,
            field=field_def,
            reference_date=reference_date if field_def.kind == "date" else None,
        )

        if field_def.kind == "enum" and field_def.enum_options is not None:
            r1_res = await self._provider.decide(
                DecisionRequest(
                    state=state,
                    questions={
                        f"{name}.value": ChoiceQuestion(
                            instructions=(
                                f"Which value of '{name}' is named or referenced by the query filter "
                                "(even if excluded/negated, e.g. for 'excluding X' choose X)?"
                            ),
                            criteria={opt: opt for opt in field_def.enum_options},
                        ),
                        f"{name}.negated": BooleanQuestion(
                            instructions=f"Does the query exclude this named '{name}' value?",
                            true_criteria=(
                                "The query uses negation/exclusion for this field value "
                                "(e.g. 'not', 'excluding', 'except', 'without', 'other than')."
                            ),
                            false_criteria=(
                                "The query includes/matches this field value positively."
                            ),
                        ),
                    },
                )
            )
            val_ans = r1_res.answers[f"{name}.value"]
            neg_ans = r1_res.answers[f"{name}.negated"]
            assert isinstance(val_ans, ChoiceAnswer)
            choice = _record_choice(
                field_traces,
                "distinguish_enum",
                f"{name}.value",
                val_ans,
                clarifications=clar_target,
                clarification_margin=self._clarification_margin,
                min_confidence=self._min_confidence,
            )
            negated = False
            if isinstance(neg_ans, BooleanAnswer):
                negated = (
                    _record_bool(field_traces, "distinguish_enum", f"{name}.negated", neg_ans)
                    >= self._field_threshold
                )
            if negated:
                return (
                    FieldFilter(field=name, value=SetMatch(values=[choice], negated=True)),
                    None,
                    field_traces,
                    field_clarifications,
                )
            return (
                FieldFilter(
                    field=name,
                    value=EnumMatch(value=choice, allowed_values=list(field_def.enum_options)),
                ),
                None,
                field_traces,
                field_clarifications,
            )

        if field_def.kind == "date":
            r1_res = await self._provider.decide(
                DecisionRequest(
                    state=state,
                    questions={
                        f"{name}.kind": ChoiceQuestion(
                            instructions=f"For '{name}', is the query an exact date or a calendar range?",
                            criteria={
                                "exact": "A specific single calendar date",
                                "calendar": "A calendar period or range (day, week, month, quarter, year)",
                            },
                        )
                    },
                )
            )
            kind_ans = r1_res.answers[f"{name}.kind"]
            assert isinstance(kind_ans, ChoiceAnswer)
            date_kind = _record_choice(field_traces, "distinguish_date", f"{name}.kind", kind_ans)
            if isinstance(provided, (ExactDate, CalendarDate)):
                return FieldFilter(field=name, value=provided), None, field_traces, field_clarifications
            if date_kind == "exact":
                opts = exact_date_candidates(reference_date)
                r2_res = await self._provider.decide(
                    DecisionRequest(
                        state=state,
                        questions={
                            f"{name}.value": ChoiceQuestion(
                                instructions=f"Which exact date for '{name}' matches the query?",
                                criteria={k: v.label or k for k, v in opts.items()},
                            )
                        },
                    )
                )
                opt_ans = r2_res.answers[f"{name}.value"]
                assert isinstance(opt_ans, ChoiceAnswer)
                chosen = _record_choice(field_traces, "select_date_candidate", f"{name}.value", opt_ans)
                if chosen in opts:
                    return FieldFilter(field=name, value=opts[chosen]), None, field_traces, field_clarifications
                return None, UnresolvedFilter(field=name, kind="exact"), field_traces, field_clarifications
            if date_kind == "calendar":
                r2_res = await self._provider.decide(
                    DecisionRequest(
                        state=state,
                        questions={
                            f"{name}.granularity": ChoiceQuestion(
                                instructions=(
                                    f"What calendar granularity does the date filter on '{name}' restrict results to? "
                                    "Ignore grouping/bucketing phrases like 'by month' or 'per day'."
                                ),
                                criteria={
                                    "week": "Filtered to a specific calendar week",
                                    "month": "Filtered to a specific calendar month",
                                    "quarter": "Filtered to a specific calendar quarter (Q1-Q4)",
                                    "year": "Filtered to a specific full calendar year",
                                    "custom": "Filtered to an explicit start-to-end date range",
                                },
                            )
                        },
                    )
                )
                gran_ans = r2_res.answers[f"{name}.granularity"]
                assert isinstance(gran_ans, ChoiceAnswer)
                gran = _record_choice(
                    field_traces, "distinguish_date_granularity", f"{name}.granularity", gran_ans
                )
                year_opts = year_candidates(reference_date)
                if gran == "year":
                    r3_res = await self._provider.decide(
                        DecisionRequest(
                            state=state,
                            questions={
                                f"{name}.value": ChoiceQuestion(
                                    instructions=f"Which year for '{name}' matches the query?",
                                    criteria={k: v.label or k for k, v in year_opts.items()},
                                )
                            },
                        )
                    )
                    opt_ans = r3_res.answers[f"{name}.value"]
                    assert isinstance(opt_ans, ChoiceAnswer)
                    chosen = _record_choice(
                        field_traces, "select_date_candidate", f"{name}.value", opt_ans
                    )
                    if chosen in year_opts:
                        return (
                            FieldFilter(field=name, value=year_opts[chosen]),
                            None,
                            field_traces,
                            field_clarifications,
                        )
                    return (
                        None,
                        UnresolvedFilter(field=name, kind="calendar", granularity=gran),
                        field_traces,
                        field_clarifications,
                    )
                if gran == "week":
                    w_opts = week_candidates(reference_date)
                    r3_res = await self._provider.decide(
                        DecisionRequest(
                            state=state,
                            questions={
                                f"{name}.value": ChoiceQuestion(
                                    instructions=f"Which week for '{name}' matches the query?",
                                    criteria={k: v.label or k for k, v in w_opts.items()},
                                )
                            },
                        )
                    )
                    opt_ans = r3_res.answers[f"{name}.value"]
                    assert isinstance(opt_ans, ChoiceAnswer)
                    chosen = _record_choice(
                        field_traces, "select_date_candidate", f"{name}.value", opt_ans
                    )
                    if chosen in w_opts:
                        return (
                            FieldFilter(field=name, value=w_opts[chosen]),
                            None,
                            field_traces,
                            field_clarifications,
                        )
                    return (
                        None,
                        UnresolvedFilter(field=name, kind="calendar", granularity=gran),
                        field_traces,
                        field_clarifications,
                    )
                if gran in ("quarter", "month"):
                    r3_res = await self._provider.decide(
                        DecisionRequest(
                            state=state,
                            questions={
                                f"{name}.year": ChoiceQuestion(
                                    instructions=f"Which calendar year does '{name}' refer to?",
                                    criteria={k: v.label or k for k, v in year_opts.items()},
                                )
                            },
                        )
                    )
                    yr_ans = r3_res.answers[f"{name}.year"]
                    assert isinstance(yr_ans, ChoiceAnswer)
                    chosen_yr = _record_choice(
                        field_traces, "select_date_year", f"{name}.year", yr_ans
                    )
                    year = int(chosen_yr) if chosen_yr.isdigit() else reference_date.year
                    c_opts = quarter_candidates(year) if gran == "quarter" else month_candidates(year)
                    r4_res = await self._provider.decide(
                        DecisionRequest(
                            state=state,
                            questions={
                                f"{name}.value": ChoiceQuestion(
                                    instructions=f"Which {gran} for '{name}' matches the query?",
                                    criteria={k: v.label or k for k, v in c_opts.items()},
                                )
                            },
                        )
                    )
                    opt_ans = r4_res.answers[f"{name}.value"]
                    assert isinstance(opt_ans, ChoiceAnswer)
                    chosen = _record_choice(
                        field_traces, "select_date_candidate", f"{name}.value", opt_ans
                    )
                    if chosen in c_opts:
                        return (
                            FieldFilter(field=name, value=c_opts[chosen]),
                            None,
                            field_traces,
                            field_clarifications,
                        )
                    return (
                        None,
                        UnresolvedFilter(field=name, kind="calendar", granularity=gran),
                        field_traces,
                        field_clarifications,
                    )
                return (
                    None,
                    UnresolvedFilter(field=name, kind="calendar", granularity=gran),
                    field_traces,
                    field_clarifications,
                )
            return None, UnresolvedFilter(field=name, kind=date_kind), field_traces, field_clarifications

        if field_def.kind == "number":
            r1_res = await self._provider.decide(
                DecisionRequest(
                    state=state,
                    questions={
                        f"{name}.kind": ChoiceQuestion(
                            instructions=f"How does the query constrain numeric field '{name}'?",
                            criteria={
                                "number_exact": "Exact equality match",
                                "number_comparison": "One-sided comparison (gt, gte, lt, lte)",
                                "number_range": "Between two bounds",
                                "null": "Missing / NULL check",
                            },
                        )
                    },
                )
            )
            kind_ans = r1_res.answers[f"{name}.kind"]
            assert isinstance(kind_ans, ChoiceAnswer)
            num_kind = _record_choice(field_traces, "distinguish_number", f"{name}.kind", kind_ans)
            if num_kind == "null":
                return (
                    FieldFilter(field=name, value=NullCheck(is_null=True)),
                    None,
                    field_traces,
                    field_clarifications,
                )
            if num_kind == "number_comparison":
                r2_res = await self._provider.decide(
                    DecisionRequest(
                        state=state,
                        questions={
                            f"{name}.operator": ChoiceQuestion(
                                instructions=f"Which comparison operator applies to '{name}'?",
                                criteria={
                                    "gt": "Strictly greater than",
                                    "gte": "Greater than or equal to",
                                    "lt": "Strictly less than",
                                    "lte": "Less than or equal to",
                                },
                            )
                        },
                    )
                )
                op_ans = r2_res.answers[f"{name}.operator"]
                assert isinstance(op_ans, ChoiceAnswer)
                operator = _record_choice(
                    field_traces,
                    "distinguish_number_op",
                    f"{name}.operator",
                    op_ans,
                )
                if isinstance(provided, (ExactNumber, NumberComparison, NumberRange)):
                    return FieldFilter(field=name, value=provided), None, field_traces, field_clarifications
                if isinstance(provided, (int, float)):
                    return (
                        FieldFilter(
                            field=name,
                            value=NumberComparison(operator=operator, value=float(provided)),  # type: ignore[arg-type]
                        ),
                        None,
                        field_traces,
                        field_clarifications,
                    )
                return (
                    None,
                    UnresolvedFilter(field=name, kind="number_comparison", operator=operator),
                    field_traces,
                    field_clarifications,
                )
            if isinstance(provided, (ExactNumber, NumberComparison, NumberRange)):
                return FieldFilter(field=name, value=provided), None, field_traces, field_clarifications
            if isinstance(provided, (int, float)) and num_kind == "number_exact":
                return (
                    FieldFilter(field=name, value=ExactNumber(value=float(provided))),
                    None,
                    field_traces,
                    field_clarifications,
                )
            return None, UnresolvedFilter(field=name, kind=num_kind), field_traces, field_clarifications

        # Text / identifier field
        r1_res = await self._provider.decide(
            DecisionRequest(
                state=state,
                questions={
                    f"{name}.kind": ChoiceQuestion(
                        instructions=f"How should '{name}' be matched?",
                        criteria={
                            "identifier": "Exact identifier match (e.g. ticker, email, account number)",
                            "text": "Partial or free-text search",
                            "null": "Missing / NULL check",
                        },
                    )
                },
            )
        )
        kind_ans = r1_res.answers[f"{name}.kind"]
        assert isinstance(kind_ans, ChoiceAnswer)
        txt_kind = _record_choice(field_traces, "distinguish_text", f"{name}.kind", kind_ans)
        if txt_kind == "null":
            return FieldFilter(field=name, value=NullCheck(is_null=True)), None, field_traces, field_clarifications
        if isinstance(provided, (IdentifierMatch, TextMatch)):
            return FieldFilter(field=name, value=provided), None, field_traces, field_clarifications
        if isinstance(provided, str):
            if txt_kind == "identifier":
                return (
                    FieldFilter(field=name, value=IdentifierMatch(value=provided)),
                    None,
                    field_traces,
                    field_clarifications,
                )
            return (
                FieldFilter(field=name, value=TextMatch(value=provided, mode="contains")),
                None,
                field_traces,
                field_clarifications,
            )
        options_text = distinct_values(
            self._reader_adapter,
            table,
            name,
            limit=self._max_distinct_values,
        )
        if options_text:
            criteria = {opt: opt for opt in options_text}
            criteria[NULL_VALUE_OPTION] = "No value / NULL / none of the listed values"
            r2_res = await self._provider.decide(
                DecisionRequest(
                    state=state,
                    questions={
                        f"{name}.value": ChoiceQuestion(
                            instructions=f"Which value of '{name}' matches the query?",
                            criteria=criteria,
                        )
                    },
                )
            )
            opt_ans = r2_res.answers[f"{name}.value"]
            assert isinstance(opt_ans, ChoiceAnswer)
            chosen = _record_choice(
                field_traces,
                "select_distinct_value",
                f"{name}.value",
                opt_ans,
                clarifications=clar_target,
                clarification_margin=self._clarification_margin,
                min_confidence=self._min_confidence,
            )
            if chosen == NULL_VALUE_OPTION:
                return (
                    FieldFilter(field=name, value=NullCheck(is_null=True)),
                    None,
                    field_traces,
                    field_clarifications,
                )
            if chosen in options_text:
                if txt_kind == "identifier":
                    return (
                        FieldFilter(field=name, value=IdentifierMatch(value=chosen)),
                        None,
                        field_traces,
                        field_clarifications,
                    )
                return (
                    FieldFilter(field=name, value=TextMatch(value=chosen, mode="exact")),
                    None,
                    field_traces,
                    field_clarifications,
                )
        return None, UnresolvedFilter(field=name, kind=txt_kind), field_traces, field_clarifications

    async def _distinguish_filters(
        self,
        query: str,
        table: str,
        active_fields: Sequence[_DeclaredField],
        traces: list[DecisionTrace],
        *,
        supplied_values: Mapping[str, Any],
        reference_date: date,
        clarifications: list[ClarificationPrompt] | None = None,
    ) -> tuple[list[FieldFilter], list[UnresolvedFilter]]:
        if not active_fields:
            return [], []

        results = await asyncio.gather(
            *(
                self._distinguish_field(
                    query,
                    table,
                    f,
                    provided=supplied_values.get(f.name),
                    reference_date=reference_date,
                    track_clarifications=clarifications is not None,
                )
                for f in active_fields
            )
        )

        ordered_filters: list[FieldFilter] = []
        ordered_unresolved: list[UnresolvedFilter] = []
        for field_filter, unresolved, field_traces, field_clarifications in results:
            traces.extend(field_traces)
            if clarifications is not None:
                clarifications.extend(field_clarifications)
            if field_filter is not None:
                ordered_filters.append(field_filter)
            if unresolved is not None:
                ordered_unresolved.append(unresolved)
        return ordered_filters, ordered_unresolved

    async def _plan_reporting(
        self,
        query: str,
        table: str,
        declared_fields: Sequence[_DeclaredField],
        traces: list[DecisionTrace],
        clarifications: list[ClarificationPrompt],
        *,
        limit: int | None = None,
    ) -> tuple[list[str], list[AggregateSpec], list[GroupBySpec], list[OrderBySpec], int]:
        # Round A: run report-level questions and each field's reporting questions in parallel.
        report_questions: dict[str, DecisionQuestion] = {
            "report.mode": ChoiceQuestion(
                instructions="Does this query return individual matching rows or aggregated summary metrics?",
                criteria={
                    "rows": "List individual matching records/rows",
                    "aggregate": "Compute totals, counts, averages, min/max, or grouped breakdowns",
                },
            ),
            "report.order": BooleanQuestion(
                instructions="Does the query ask for results to be sorted in a specific order?"
            ),
            "agg.count_rows": BooleanQuestion(
                instructions="Does the query ask to count the number of matching rows?"
            ),
        }
        if limit is None:
            report_questions["report.limit"] = ChoiceQuestion(
                instructions="Does the query ask for a specific number of results?",
                criteria={
                    "default": "No specific limit mentioned",
                    "1": "Top 1 / single result",
                    "5": "Top 5 results",
                    "10": "Top 10 results",
                    "25": "Top 25 results",
                    "50": "Top 50 results",
                },
            )
        field_question_sets: list[dict[str, DecisionQuestion]] = []
        for f in declared_fields:
            desc = f.description.strip().rstrip(".")
            group_question = (
                BooleanQuestion(
                    instructions=f"Should aggregated results be grouped by '{f.name}'?",
                    true_criteria=(
                        "The query asks to break down or group results by this field, "
                        "including by a time bucket of this date "
                        "(e.g. by day, by week, by month, by quarter, by year)."
                    ),
                    false_criteria=(
                        "The query does not group or break down results by this field "
                        "(filtering alone to a date period does not count)."
                    ),
                )
                if f.kind == "date"
                else BooleanQuestion(
                    instructions=f"Should aggregated results be grouped by '{f.name}' ({desc})?",
                    true_criteria="The query asks to break down or group results by this field.",
                    false_criteria=(
                        "The query does not group or break down results by this field "
                        "(filtering alone does not count)."
                    ),
                )
            )
            fq: dict[str, DecisionQuestion] = {
                f"select.{f.name}": BooleanQuestion(
                    instructions=f"Should '{f.name}' ({desc}) be explicitly included as an output column?"
                ),
                f"group.{f.name}": group_question,
            }
            if f.kind == "number":
                for agg_func, agg_label in (
                    ("sum", "sum / total"),
                    ("avg", "average / mean"),
                    ("min", "minimum value"),
                    ("max", "maximum value"),
                ):
                    fq[f"agg.{f.name}.{agg_func}"] = BooleanQuestion(
                        instructions=f"Should {agg_label.upper()} ({agg_func}) be computed on '{f.name}' ({desc})?"
                    )
            field_question_sets.append(fq)

        r1_responses = await asyncio.gather(
            self._provider.decide(
                DecisionRequest(
                    state=_format_state(
                        query,
                        stage="reporting configuration",
                        table=table,
                        extra={"Fields": ", ".join(f.name for f in declared_fields)},
                    ),
                    questions=report_questions,
                )
            ),
            *(
                self._provider.decide(
                    DecisionRequest(
                        state=_format_state(
                            query,
                            stage="reporting field selection",
                            table=table,
                            field=f,
                        ),
                        questions=fq,
                    )
                )
                for f, fq in zip(declared_fields, field_question_sets, strict=True)
            ),
        )
        r1_answers: dict[str, Any] = {}
        for resp in r1_responses:
            r1_answers.update(resp.answers)

        mode_ans = r1_answers["report.mode"]
        assert isinstance(mode_ans, ChoiceAnswer)
        mode = _record_choice(
            traces,
            "report_mode",
            "report.mode",
            mode_ans,
            clarifications=clarifications,
            clarification_margin=self._clarification_margin,
            min_confidence=self._min_confidence,
        )

        order_ans = r1_answers.get("report.order")
        wants_order = False
        if isinstance(order_ans, BooleanAnswer):
            wants_order = (
                _record_bool(traces, "report_order", "report.order", order_ans)
                >= self._field_threshold
            )

        resolved_limit = limit if limit is not None else 50
        if limit is None:
            limit_ans = r1_answers.get("report.limit")
            if isinstance(limit_ans, ChoiceAnswer):
                limit_choice = _record_choice(traces, "report_limit", "report.limit", limit_ans)
                if limit_choice.isdigit():
                    resolved_limit = int(limit_choice)

        select_cols: list[str] = []
        aggregations: list[AggregateSpec] = []
        group_fields: list[_DeclaredField] = []

        if mode == "aggregate":
            count_ans = r1_answers.get("agg.count_rows")
            if isinstance(count_ans, BooleanAnswer):
                if (
                    _record_bool(traces, "report_agg", "agg.count_rows", count_ans)
                    >= self._field_threshold
                ):
                    aggregations.append(AggregateSpec(func="count", field=None, alias="row_count"))
            for f in declared_fields:
                if f.kind == "number":
                    for agg_func in ("sum", "avg", "min", "max"):
                        agg_key = f"agg.{f.name}.{agg_func}"
                        agg_ans = r1_answers.get(agg_key)
                        if isinstance(agg_ans, BooleanAnswer):
                            if (
                                _record_bool(traces, "report_agg", agg_key, agg_ans)
                                >= self._field_threshold
                            ):
                                aggregations.append(
                                    AggregateSpec(
                                        func=agg_func,  # type: ignore[arg-type]
                                        field=f.name,
                                        alias=f"{agg_func}_{f.name}",
                                    )
                                )
                grp_ans = r1_answers.get(f"group.{f.name}")
                if isinstance(grp_ans, BooleanAnswer):
                    if (
                        _record_bool(traces, "report_group", f"group.{f.name}", grp_ans)
                        >= self._field_threshold
                    ):
                        group_fields.append(f)
        else:
            for f in declared_fields:
                sel_ans = r1_answers.get(f"select.{f.name}")
                if isinstance(sel_ans, BooleanAnswer):
                    if (
                        _record_bool(traces, "report_select", f"select.{f.name}", sel_ans)
                        >= self._field_threshold
                    ):
                        select_cols.append(f.name)

        # Round B: date bucketing per grouped date field in parallel (so aliases are known before ORDER BY).
        group_by: list[GroupBySpec] = []
        date_group_fields = [f for f in group_fields if f.kind == "date"]
        bucket_choices: dict[str, DateBucket | None] = {}
        if date_group_fields:
            b_responses = await asyncio.gather(
                *(
                    self._provider.decide(
                        DecisionRequest(
                            state=_format_state(
                                query,
                                stage="date group bucketing",
                                table=table,
                                field=f,
                            ),
                            questions={
                                f"group.{f.name}.bucket": ChoiceQuestion(
                                    instructions=f"Should grouped date field '{f.name}' be bucketed by a calendar unit?",
                                    criteria={
                                        "none": "No bucketing (exact timestamp/value)",
                                        "day": "By day",
                                        "week": "By week",
                                        "month": "By month",
                                        "quarter": "By quarter",
                                        "year": "By year",
                                    },
                                )
                            },
                        )
                    )
                    for f in date_group_fields
                )
            )
            for f, b_res in zip(date_group_fields, b_responses, strict=True):
                b_ans = b_res.answers.get(f"group.{f.name}.bucket")
                if isinstance(b_ans, ChoiceAnswer):
                    chosen = _record_choice(
                        traces, "report_group_bucket", f"group.{f.name}.bucket", b_ans
                    )
                    if chosen in ("day", "week", "month", "quarter", "year"):
                        bucket_choices[f.name] = chosen  # type: ignore[assignment]
                    else:
                        bucket_choices[f.name] = None
        for f in group_fields:
            group_by.append(GroupBySpec(field=f.name, bucket=bucket_choices.get(f.name)))

        # Round C: ORDER BY target and direction (if requested).
        order_by: list[OrderBySpec] = []
        if wants_order:
            if mode == "aggregate" and (aggregations or group_by):
                valid_targets = {g.output_name: g.field for g in group_by}
                for agg in aggregations:
                    valid_targets[agg.alias] = f"{agg.func.upper()}({agg.field or '*'})"
            else:
                valid_targets = {f.name: f.description for f in declared_fields}
            if valid_targets:
                o_questions: dict[str, DecisionQuestion] = {
                    "report.order_field": ChoiceQuestion(
                        instructions="Which column or metric should results be sorted by?",
                        criteria=valid_targets,
                    ),
                    "report.order_dir": ChoiceQuestion(
                        instructions="Should results be sorted descending (highest first) or ascending (lowest first)?",
                        criteria={
                            "desc": "Descending (highest / newest first)",
                            "asc": "Ascending (lowest / oldest first)",
                        },
                    ),
                }
                o_res = await self._provider.decide(
                    DecisionRequest(
                        state=_format_state(
                            query,
                            stage="sort order selection",
                            table=table,
                            extra={
                                "Mode": mode,
                                "Sortable targets": ", ".join(valid_targets),
                            },
                        ),
                        questions=o_questions,
                    )
                )
                of_ans = o_res.answers.get("report.order_field")
                od_ans = o_res.answers.get("report.order_dir")
                if isinstance(of_ans, ChoiceAnswer):
                    target = _record_choice(
                        traces,
                        "report_order_field",
                        "report.order_field",
                        of_ans,
                        clarifications=clarifications,
                        clarification_margin=self._clarification_margin,
                        min_confidence=self._min_confidence,
                    )
                    direction: SortDirection = "desc"
                    if isinstance(od_ans, ChoiceAnswer):
                        dir_choice = _record_choice(
                            traces, "report_order_dir", "report.order_dir", od_ans
                        )
                        if dir_choice in ("asc", "desc"):
                            direction = dir_choice  # type: ignore[assignment]
                    if target in valid_targets:
                        order_by.append(OrderBySpec(field=target, direction=direction))

        return select_cols, aggregations, group_by, order_by, resolved_limit

    def _db_type(self) -> str:
        engine = getattr(self._reader_adapter, "engine", None)
        if engine is not None:
            dialect = getattr(engine, "dialect", None)
            name = getattr(dialect, "name", None)
            if isinstance(name, str) and name:
                return name
        if isinstance(self._compiler, SQLiteQueryCompiler):
            return "sqlite"
        return "SQL"

    async def _run_fallback(
        self,
        text: str,
        *,
        limit: int,
        reason: str,
        traces: list[DecisionTrace],
    ) -> SearchPlan:
        assert self._fallback is not None
        fields_by_table = {
            tbl: ", ".join(f"{f.name} ({f.kind}: {f.description})" for f in decl)
            for tbl, decl in self._fields.items()
        }
        fallback_plan = await plan_fallback(
            self._fallback,
            text,
            fields_by_table=fields_by_table,
            limit=limit,
        )
        traces.append(
            DecisionTrace(step="fallback", question=reason, choice=fallback_plan.table)
        )
        errors = validate_plan(fallback_plan, self._field_kinds_by_table())
        if errors:
            raise PlanValidationError(errors)
        return fallback_plan

    async def _plan_with_meta(
        self,
        text: str,
        *,
        limit: int | None = None,
        values: Mapping[str, Any] | None = None,
        reference_date: date | None = None,
    ) -> tuple[SearchPlan, list[DecisionTrace], list[ClarificationPrompt], bool, str | None]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        effective_limit = limit if limit is not None else 50
        traces: list[DecisionTrace] = []
        clarifications: list[ClarificationPrompt] = []
        supplied = values or {}
        ref_date = reference_date or date.today()

        try:
            table = await self._pick_table(text, traces, clarifications)
            active_fields = await self._pick_active_fields(
                text,
                table,
                self._fields[table],
                traces,
                reference_date=ref_date,
            )
            filters, unresolved = await self._distinguish_filters(
                text,
                table,
                active_fields,
                traces,
                supplied_values=supplied,
                reference_date=ref_date,
                clarifications=clarifications,
            )
            select_cols: list[str] = []
            aggregations: list[AggregateSpec] = []
            group_by: list[GroupBySpec] = []
            order_by: list[OrderBySpec] = []
            resolved_limit = effective_limit
            if self._clauses:
                (
                    select_cols,
                    aggregations,
                    group_by,
                    order_by,
                    resolved_limit,
                ) = await self._plan_reporting(
                    text,
                    table,
                    self._fields[table],
                    traces,
                    clarifications,
                    limit=limit,
                )
        except Exception as exc:
            if self._fallback is None:
                raise
            reason = exc.reason if isinstance(exc, _LowConfidenceError) else f"error: {exc}"
            fallback_plan = await self._run_fallback(
                text,
                limit=effective_limit,
                reason=reason,
                traces=traces,
            )
            return fallback_plan, traces, clarifications, True, reason

        if unresolved and self._fallback is not None:
            extracted = await extract_unresolved(
                self._fallback,
                text,
                unresolved,
                resolved=filters,
                db_type=self._db_type(),
            )
            remaining: list[UnresolvedFilter] = []
            for item in unresolved:
                if item.field in extracted:
                    filters.append(FieldFilter(field=item.field, value=extracted[item.field]))
                else:
                    remaining.append(item)
            unresolved = remaining

        plan = SearchPlan(
            table=table,
            select=select_cols,
            aggregations=aggregations,
            group_by=group_by,
            filters=filters,
            order_by=order_by,
            unresolved=unresolved,
            limit=resolved_limit,
        )
        return plan, traces, clarifications, False, None

    async def plan(
        self,
        text: str,
        *,
        limit: int | None = None,
        values: Mapping[str, Any] | None = None,
        reference_date: date | None = None,
    ) -> tuple[SearchPlan, list[DecisionTrace]]:
        """Run decision steps and return a backend-agnostic `SearchPlan` and trace.

        Args:
            text: Natural-language search or reporting query.
            limit: Optional explicit row limit. When set, skips the `report.limit`
                decision step and uses this limit directly. When omitted, defaults
                to `50` (or the model's chosen preset when `clauses=True`).
            values: Optional mapping of `field_name -> value` overrides for concrete
                filter values (skips extraction/candidate lookup for supplied fields).
            reference_date: Anchor date used to generate relative date candidates
                (e.g. today, this week, current year). Defaults to `date.today()`.
        """
        search_plan, traces, _, _, _ = await self._plan_with_meta(
            text,
            limit=limit,
            values=values,
            reference_date=reference_date,
        )
        return search_plan, traces

    async def query(
        self,
        text: str,
        *,
        limit: int | None = None,
        values: Mapping[str, Any] | None = None,
        reference_date: date | None = None,
    ) -> SearchResult:
        """Plan via decision steps, validate, compile with `QueryCompiler`, and execute.

        Args:
            text: Natural-language search or reporting query.
            limit: Optional explicit row limit. When set, skips the `report.limit`
                decision step and uses this limit directly. When omitted, defaults
                to `50` (or the model's chosen preset when `clauses=True`).
            values: Optional mapping of `field_name -> value` overrides for concrete
                filter values (skips extraction/candidate lookup for supplied fields).
            reference_date: Anchor date used to generate relative date candidates
                (e.g. today, this week, current year). Defaults to `date.today()`.
        """
        (
            search_plan,
            traces,
            clarifications,
            used_fallback,
            fallback_reason,
        ) = await self._plan_with_meta(
            text,
            limit=limit,
            values=values,
            reference_date=reference_date,
        )
        errors = validate_plan(search_plan, self._field_kinds_by_table())
        if errors:
            if not used_fallback and self._fallback is not None:
                fallback_reason = f"validation: {'; '.join(errors)}"
                search_plan = await self._run_fallback(
                    text,
                    limit=limit if limit is not None else 50,
                    reason=fallback_reason,
                    traces=traces,
                )
                used_fallback = True
            else:
                raise PlanValidationError(errors)

        compiled: CompiledQuery = self._compiler.compile(search_plan)
        result = self._reader_adapter.query(
            compiled.statement,
            compiled.params,
            limit=search_plan.limit,
        )
        return SearchResult(
            query=text,
            table=search_plan.table,
            sql=compiled.statement,
            params=compiled.params,
            select=search_plan.select,
            aggregations=search_plan.aggregations,
            group_by=search_plan.group_by,
            order_by=search_plan.order_by,
            filters=search_plan.filters,
            unresolved=search_plan.unresolved,
            clarifications=clarifications,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            decisions=traces,
            result=result,
        )
