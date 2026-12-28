"""Provider-agnostic interface for decision models."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, JsonValue


class BooleanQuestion(BaseModel):
    """A yes/no decision question evaluated as a probability in [0, 1]."""

    type: Literal["boolean"] = "boolean"
    instructions: JsonValue = None
    true_criteria: JsonValue = None
    false_criteria: JsonValue = None


class ChoiceQuestion(BaseModel):
    """A multiple-choice decision question over named options."""

    type: Literal["choice"] = "choice"
    instructions: JsonValue = None
    criteria: dict[str, JsonValue]


class ScoreQuestion(BaseModel):
    """An ordered rubric scoring question."""

    type: Literal["score"] = "score"
    instructions: JsonValue = None
    criteria: list[JsonValue]


DecisionQuestion = Annotated[
    BooleanQuestion | ChoiceQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


class BooleanAnswer(BaseModel):
    """Probability answer for a boolean question."""

    type: Literal["boolean"] = "boolean"
    probability: float = Field(ge=0.0, le=1.0)


class ChoiceAnswer(BaseModel):
    """Selected option and probabilities for a choice question."""

    type: Literal["choice"] = "choice"
    choice: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class ScoreAnswer(BaseModel):
    """Numeric score and distribution for a rubric scoring question."""

    type: Literal["score"] = "score"
    score: float
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[int, float] = Field(default_factory=dict)
    legend: dict[int, JsonValue] = Field(default_factory=dict)


DecisionAnswer = Annotated[
    BooleanAnswer | ChoiceAnswer | ScoreAnswer,
    Field(discriminator="type"),
]


class DecisionRequest(BaseModel):
    """Input state and typed questions sent to a decision provider."""

    state: JsonValue
    questions: dict[str, DecisionQuestion]


class DecisionResponse(BaseModel):
    """Structured answers returned by a decision provider."""

    answers: dict[str, DecisionAnswer]
    provider: str
    model_name: str
    provider_response_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class DecisionProvider(Protocol):
    """Contract implemented by any decision-model backend."""

    @property
    def name(self) -> str:
        """Unique identifier for this provider instance."""
        ...

    async def decide(
        self,
        request: DecisionRequest,
        **options: Any,
    ) -> DecisionResponse:
        """Evaluate all questions in `request` against `request.state`."""
        ...
