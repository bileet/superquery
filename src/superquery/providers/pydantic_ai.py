"""Adapter that plugs Pydantic AI `DecisionModel` backends into `DecisionProvider`."""

from __future__ import annotations

from typing import Any

from pydantic_ai.models import infer_model
from pydantic_ai.models.decision import (
    ChoiceAnswer as PydanticChoiceAnswer,
    ChoiceQuestion as PydanticChoiceQuestion,
    DecisionAnswer as PydanticDecisionAnswer,
    DecisionModel,
    DecisionModelSettings,
    DecisionQuestion as PydanticDecisionQuestion,
    DecisionRequest as PydanticDecisionRequest,
    NoulAnswer as PydanticNoulAnswer,
    NoulCriteria,
    NoulQuestion as PydanticNoulQuestion,
    ScoreAnswer as PydanticScoreAnswer,
    ScoreQuestion as PydanticScoreQuestion,
)

from .base import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
    ScoreQuestion,
)


def _to_pydantic_question(question: DecisionQuestion) -> PydanticDecisionQuestion:
    if isinstance(question, BooleanQuestion):
        criteria = (
            NoulCriteria(true=question.true_criteria, false=question.false_criteria)
            if question.true_criteria is not None or question.false_criteria is not None
            else None
        )
        return PydanticNoulQuestion(
            instructions=question.instructions,
            criteria=criteria,
        )
    if isinstance(question, ChoiceQuestion):
        return PydanticChoiceQuestion(
            criteria=question.criteria,
            instructions=question.instructions,
        )
    if isinstance(question, ScoreQuestion):
        return PydanticScoreQuestion(
            criteria=question.criteria,
            instructions=question.instructions,
        )
    raise TypeError(f"Unsupported question type: {type(question)!r}")


def _from_pydantic_answer(answer: PydanticDecisionAnswer) -> DecisionAnswer:
    if isinstance(answer, PydanticNoulAnswer):
        return BooleanAnswer(probability=answer.noul)
    if isinstance(answer, PydanticChoiceAnswer):
        return ChoiceAnswer(
            choice=answer.choice,
            confidence=answer.confidence,
            probabilities=dict(answer.probabilities),
        )
    if isinstance(answer, PydanticScoreAnswer):
        return ScoreAnswer(
            score=answer.score,
            confidence=answer.confidence,
            probabilities=dict(answer.probabilities),
            legend=dict(answer.legend),
        )
    raise TypeError(f"Unsupported answer type: {type(answer)!r}")


DEFAULT_DECISION_MODEL = "openrouter-decisions:typesafe/jev-1.14"


class PydanticAIDecisionProvider:
    """`DecisionProvider` implementation backed by a Pydantic AI `DecisionModel`.

    Pass either an instantiated `DecisionModel` or any model string supported by
    `pydantic_ai.models.infer_model` (for example,
    ``"openrouter-decisions:liquid/d1.2"``, ``"openai-decisions:..."``,
    ``"google-decisions:..."``, or ``"cloudflare-decisions:..."``).
    """

    def __init__(
        self,
        model: DecisionModel | str = DEFAULT_DECISION_MODEL,
        *,
        name: str | None = None,
        default_settings: DecisionModelSettings | None = None,
    ) -> None:
        resolved = infer_model(model) if isinstance(model, str) else model
        if not isinstance(resolved, DecisionModel):
            raise TypeError(
                f"Expected a pydantic_ai DecisionModel, got {type(resolved).__name__}."
            )
        self._model = resolved
        self._name = name or f"pydantic-ai:{resolved.model_name}"
        self._default_settings: DecisionModelSettings = (
            dict(default_settings) if default_settings else {}  # type: ignore[assignment]
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> DecisionModel:
        """Underlying Pydantic AI `DecisionModel` instance."""
        return self._model

    async def decide(
        self,
        request: DecisionRequest,
        **options: Any,
    ) -> DecisionResponse:
        """Translate `request`, invoke `model.decide(...)`, and normalize answers."""
        pydantic_request = PydanticDecisionRequest(
            state=request.state,
            questions={
                key: _to_pydantic_question(question)
                for key, question in request.questions.items()
            },
            messages=[],
        )
        settings: DecisionModelSettings = {**self._default_settings, **options}  # type: ignore[typeddict-item]
        response = await self._model.decide(pydantic_request, settings)
        return DecisionResponse(
            answers={
                key: _from_pydantic_answer(answer)
                for key, answer in response.answers.items()
            },
            provider=self.name,
            model_name=response.model_name,
            provider_response_id=response.provider_response_id,
            metadata={"usage": response.usage},
        )
