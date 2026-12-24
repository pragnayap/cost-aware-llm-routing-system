"""Provider-agnostic model interface. Routing code depends only on this module."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

CHEAP_MODEL = "cheap_model"
STRONG_MODEL = "strong_model"
MODEL_NAMES = (CHEAP_MODEL, STRONG_MODEL)


class ModelError(Exception):
    """Base class for model-layer errors."""


class InvalidModelError(ModelError, ValueError):
    """Requested model name is not supported."""


class ProviderError(ModelError):
    """The provider failed to produce a response."""


@dataclass(frozen=True)
class ModelResponse:
    answer: str
    model_name: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    latency_ms: float
    estimated_cost: float  # USD


class Provider(ABC):
    """A source of model completions (mock now, real APIs later)."""

    @abstractmethod
    def generate(self, prompt: str, model_name: str) -> ModelResponse:
        """Return a ModelResponse or raise InvalidModelError / ProviderError."""
