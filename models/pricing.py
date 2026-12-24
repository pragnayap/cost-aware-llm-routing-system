"""Mock pricing and latency settings, and the estimation formulas."""
import math
from dataclasses import dataclass
from typing import Dict

from models.base import CHEAP_MODEL, STRONG_MODEL, InvalidModelError


@dataclass(frozen=True)
class ModelSpec:
    input_cost_per_1k: float   # USD per 1,000 input tokens
    output_cost_per_1k: float  # USD per 1,000 output tokens
    base_latency_ms: float     # fixed overhead per call
    ms_per_output_token: float


MODEL_SPECS: Dict[str, ModelSpec] = {
    CHEAP_MODEL: ModelSpec(0.0005, 0.0015, 150.0, 8.0),
    STRONG_MODEL: ModelSpec(0.0100, 0.0300, 400.0, 25.0),
}


def get_spec(model_name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_name]
    except (KeyError, TypeError):
        raise InvalidModelError("Unknown model: %r" % (model_name,))


def estimate_tokens(text: str) -> int:
    """Rough estimate: ~4 characters per token, minimum 1 for non-empty text."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def calculate_latency_ms(spec: ModelSpec, output_tokens: int) -> float:
    return round(spec.base_latency_ms + spec.ms_per_output_token * output_tokens, 3)


def calculate_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    cost = (input_tokens / 1000.0) * spec.input_cost_per_1k + (
        output_tokens / 1000.0
    ) * spec.output_cost_per_1k
    return round(cost, 8)
