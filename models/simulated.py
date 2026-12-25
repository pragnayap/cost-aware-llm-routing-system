"""Simulated-quality mock provider for evaluation runs. No network, deterministic.

The plain MockProvider returns placeholder text that cannot be scored. This
provider instead returns answers whose quality depends on the model and on the
question's difficulty, so cost/quality trade-offs can be exercised offline.

IMPORTANT: the success rates below are ASSUMPTIONS, not measurements of any real
model. Evaluation results built on them describe this simulation only.
"""
import hashlib
import math
from typing import Dict, Iterable, Optional

from models.base import CHEAP_MODEL, STRONG_MODEL
from models.mock_provider import MockProvider

# Probability that a model answers fully correctly, by question difficulty.
P_CORRECT = {
    CHEAP_MODEL: {"easy": 0.95, "medium": 0.60, "hard": 0.20},
    STRONG_MODEL: {"easy": 0.98, "medium": 0.95, "hard": 0.85},
}
WRONG_ANSWER = "I am not certain, but this appears to concern a different matter entirely."


def _uniform(model_name: str, prompt: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from (model, prompt)."""
    h = hashlib.sha256(("%s\x00%s\x00sim" % (model_name, prompt)).encode("utf-8"))
    return int(h.hexdigest()[:15], 16) / float(16 ** 15)


class SimulatedQualityProvider(MockProvider):
    """`knowledge` maps a question (the prompt) to its expected answer and difficulty."""

    def __init__(self, knowledge: Dict[str, Dict[str, str]],
                 failing_models: Optional[Iterable[str]] = None) -> None:
        super().__init__(failing_models=failing_models)
        self._knowledge = dict(knowledge)

    def _make_answer(self, prompt: str, model_name: str) -> str:
        entry = self._knowledge.get(prompt)
        if entry is None:  # unknown prompt: fall back to the placeholder answer
            return MockProvider._make_answer(prompt, model_name)
        p = P_CORRECT[model_name][entry["difficulty"]]
        u = _uniform(model_name, prompt)
        expected = entry["expected_answer"]
        if u < p:
            return expected
        words = expected.split()
        if len(words) >= 3 and u < p + (1.0 - p) / 2.0:
            return " ".join(words[: int(math.ceil(len(words) / 2.0))])  # incomplete
        return WRONG_ANSWER


def provider_from_dataset(rows, failing_models: Optional[Iterable[str]] = None):
    knowledge = {
        r["question"]: {"expected_answer": r["expected_answer"], "difficulty": r["difficulty"]}
        for r in rows
    }
    return SimulatedQualityProvider(knowledge, failing_models=failing_models)
