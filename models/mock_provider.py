"""Deterministic mock provider. No network, no API keys, no randomness."""
import hashlib
from typing import Iterable, Optional

from models.base import (
    CHEAP_MODEL,
    InvalidModelError,
    ModelResponse,
    Provider,
    ProviderError,
)
from models.pricing import (
    calculate_cost,
    calculate_latency_ms,
    estimate_tokens,
    get_spec,
)


class MockProvider(Provider):
    def __init__(self, failing_models: Optional[Iterable[str]] = None) -> None:
        # Models listed here raise ProviderError, to test failure handling.
        self._failing = set(failing_models or [])

    def generate(self, prompt: str, model_name: str) -> ModelResponse:
        spec = get_spec(model_name)  # raises InvalidModelError
        if not isinstance(prompt, str) or not prompt.strip():
            raise ProviderError("Prompt must be a non-empty string")
        if model_name in self._failing:
            raise ProviderError("Mock provider failure for %s" % model_name)

        answer = self._make_answer(prompt, model_name)
        in_tok = estimate_tokens(prompt)
        out_tok = estimate_tokens(answer)
        return ModelResponse(
            answer=answer,
            model_name=model_name,
            estimated_input_tokens=in_tok,
            estimated_output_tokens=out_tok,
            latency_ms=calculate_latency_ms(spec, out_tok),
            estimated_cost=calculate_cost(spec, in_tok, out_tok),
        )

    @staticmethod
    def _make_answer(prompt: str, model_name: str) -> str:
        digest = hashlib.sha256(
            (model_name + "\x00" + prompt).encode("utf-8")
        ).hexdigest()[:8]
        if model_name == CHEAP_MODEL:
            return "[mock cheap answer %s] Brief response." % digest
        return (
            "[mock strong answer %s] Detailed response with step-by-step "
            "reasoning and additional supporting context." % digest
        )
