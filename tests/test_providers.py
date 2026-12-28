from __future__ import annotations

import unittest
from typing import Any

from pydantic_ai.models.decision import (
    ChoiceAnswer as PydanticChoiceAnswer,
    ChoiceQuestion as PydanticChoiceQuestion,
    DecisionModel,
    DecisionModelSettings,
    DecisionRequest as PydanticDecisionRequest,
    DecisionResponse as PydanticDecisionResponse,
    NoulAnswer as PydanticNoulAnswer,
    NoulQuestion as PydanticNoulQuestion,
    ScoreAnswer as PydanticScoreAnswer,
    ScoreQuestion as PydanticScoreQuestion,
)
from pydantic_ai.usage import RequestUsage

from superquery.providers import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionProvider,
    DecisionRequest,
    DecisionResponse,
    PydanticAIDecisionProvider,
    ScoreAnswer,
    ScoreQuestion,
)


class CustomProvider:
    """Minimal non-Pydantic provider implementing DecisionProvider."""

    def __init__(self, name: str = "custom") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    async def decide(
        self,
        request: DecisionRequest,
        **options: Any,
    ) -> DecisionResponse:
        answers = {}
        for key, question in request.questions.items():
            if isinstance(question, BooleanQuestion):
                answers[key] = BooleanAnswer(probability=0.9)
            elif isinstance(question, ChoiceQuestion):
                first = next(iter(question.criteria))
                answers[key] = ChoiceAnswer(
                    choice=first,
                    confidence=0.8,
                    probabilities={first: 0.8},
                )
            elif isinstance(question, ScoreQuestion):
                answers[key] = ScoreAnswer(
                    score=1.0,
                    confidence=0.75,
                    probabilities={1: 0.75},
                    legend={0: "low", 1: "high"},
                )
        return DecisionResponse(
            answers=answers,
            provider=self.name,
            model_name="custom-v1",
            metadata={"options": options},
        )


class FakePydanticDecisionModel(DecisionModel):
    """Fake DecisionModel subclass for testing the Pydantic AI adapter offline."""

    def __init__(self) -> None:
        self.last_request: PydanticDecisionRequest | None = None
        self.last_settings: DecisionModelSettings | None = None

    @property
    def model_name(self) -> str:
        return "fake-decision-model"

    @property
    def system(self) -> str:
        return "fake"

    async def decide(
        self,
        request: PydanticDecisionRequest,
        model_settings: DecisionModelSettings,
    ) -> PydanticDecisionResponse:
        self.last_request = request
        self.last_settings = model_settings
        answers = {}
        for key, question in request.questions.items():
            if isinstance(question, PydanticNoulQuestion):
                answers[key] = PydanticNoulAnswer(noul=0.42)
            elif isinstance(question, PydanticChoiceQuestion):
                first = next(iter(question.criteria))
                answers[key] = PydanticChoiceAnswer(
                    choice=first,
                    confidence=0.91,
                    probabilities={first: 0.91},
                )
            elif isinstance(question, PydanticScoreQuestion):
                answers[key] = PydanticScoreAnswer(
                    score=2.0,
                    confidence=0.85,
                    probabilities={2: 0.85},
                    legend={i: v for i, v in enumerate(question.criteria)},
                )
        return PydanticDecisionResponse(
            answers=answers,
            model_name=self.model_name,
            usage=RequestUsage(input_tokens=10, output_tokens=2),
            provider_response_id="resp-123",
        )


class DecisionProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_custom_provider_protocol(self) -> None:
        provider: DecisionProvider = CustomProvider()
        self.assertIsInstance(provider, DecisionProvider)

        req = DecisionRequest(
            state="delete all rows",
            questions={
                "danger": BooleanQuestion(instructions="Is this destructive?"),
                "route": ChoiceQuestion(
                    instructions="Pick a handler",
                    criteria={"confirm": "Ask user", "run": "Execute"},
                ),
                "severity": ScoreQuestion(
                    instructions="Rate severity",
                    criteria=["low", "high"],
                ),
            },
        )
        res = await provider.decide(req, timeout=5)
        self.assertEqual(res.provider, "custom")
        self.assertEqual(res.model_name, "custom-v1")
        self.assertEqual(res.metadata["options"], {"timeout": 5})
        self.assertIsInstance(res.answers["danger"], BooleanAnswer)
        self.assertIsInstance(res.answers["route"], ChoiceAnswer)
        self.assertIsInstance(res.answers["severity"], ScoreAnswer)

    async def test_pydantic_ai_adapter_round_trip(self) -> None:
        fake_model = FakePydanticDecisionModel()
        provider: DecisionProvider = PydanticAIDecisionProvider(
            fake_model,
            name="pydantic-fake",
            default_settings={"temperature": 0.0},
        )
        self.assertIsInstance(provider, DecisionProvider)

        req = DecisionRequest(
            state={"query": "reset password"},
            questions={
                "is_urgent": BooleanQuestion(
                    instructions="Urgent?",
                    true_criteria="Account locked",
                    false_criteria="Routine request",
                ),
                "intent": ChoiceQuestion(
                    instructions="Classify intent",
                    criteria={"auth": "Login or password", "billing": "Payments"},
                ),
                "priority": ScoreQuestion(
                    instructions="Assign priority",
                    criteria=["low", "medium", "high"],
                ),
            },
        )
        res = await provider.decide(req, timeout=10)

        self.assertIsNotNone(fake_model.last_request)
        assert fake_model.last_request is not None
        self.assertEqual(fake_model.last_request.state, {"query": "reset password"})
        noul_q = fake_model.last_request.questions["is_urgent"]
        assert isinstance(noul_q, PydanticNoulQuestion)
        assert noul_q.criteria is not None
        self.assertEqual(noul_q.criteria.true, "Account locked")
        self.assertEqual(noul_q.criteria.false, "Routine request")
        self.assertEqual(fake_model.last_settings, {"temperature": 0.0, "timeout": 10})

        self.assertEqual(res.provider, "pydantic-fake")
        self.assertEqual(res.model_name, "fake-decision-model")
        self.assertEqual(res.provider_response_id, "resp-123")
        self.assertEqual(res.answers["is_urgent"], BooleanAnswer(probability=0.42))
        self.assertEqual(
            res.answers["intent"],
            ChoiceAnswer(choice="auth", confidence=0.91, probabilities={"auth": 0.91}),
        )
        self.assertEqual(
            res.answers["priority"],
            ScoreAnswer(
                score=2.0,
                confidence=0.85,
                probabilities={2: 0.85},
                legend={0: "low", 1: "medium", 2: "high"},
            ),
        )

    def test_pydantic_ai_adapter_rejects_non_decision_model(self) -> None:
        with self.assertRaises(TypeError):
            PydanticAIDecisionProvider(object())  # type: ignore[arg-type]

    async def test_llm_provider_round_trip(self) -> None:
        from pydantic import BaseModel
        from pydantic_ai.models.test import TestModel

        from superquery.providers import LLMProvider, PydanticAILLMProvider

        class Summary(BaseModel):
            label: str

        provider = PydanticAILLMProvider(TestModel(), name="test-llm")
        self.assertIsInstance(provider, LLMProvider)
        self.assertEqual(provider.name, "test-llm")
        output = await provider.generate("summarize", output_type=Summary, instructions="be brief")
        self.assertIsInstance(output, Summary)


if __name__ == "__main__":
    unittest.main()
