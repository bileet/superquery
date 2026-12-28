"""Provider-agnostic interface for structured-output LLM models."""

from __future__ import annotations

from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import KnownModelName, Model

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class LLMProvider(Protocol):
    """Contract implemented by any structured-output LLM backend."""

    @property
    def name(self) -> str:
        """Unique identifier for this provider instance."""
        ...

    async def generate(
        self,
        prompt: str,
        *,
        output_type: type[T],
        instructions: str | None = None,
        **options: Any,
    ) -> T:
        """Run `prompt` against the LLM and return a validated `output_type` instance."""
        ...


class PydanticAILLMProvider:
    """`LLMProvider` implementation backed by Pydantic AI structured output."""

    def __init__(
        self,
        model: Model | KnownModelName | str,
        *,
        name: str | None = None,
    ) -> None:
        self._model: Model | KnownModelName | str = model
        model_label = model if isinstance(model, str) else model.model_name
        self._name = name or f"pydantic-ai:{model_label}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> Model | KnownModelName | str:
        """Underlying Pydantic AI model instance or model name string."""
        return self._model

    async def generate(
        self,
        prompt: str,
        *,
        output_type: type[T],
        instructions: str | None = None,
        **options: Any,
    ) -> T:
        agent: Agent[None, T] = Agent(
            self._model,
            output_type=output_type,
            instructions=instructions,
        )
        run = await agent.run(prompt, **options)
        return run.output
