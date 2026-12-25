"""Lightweight, deterministic feature extraction for incoming questions.

The same FEATURE_NAMES (and order) must be used for training and prediction.
"""
import re
from typing import Dict, List

QUESTION_TYPES = (
    "calculation",
    "comparison",
    "explanation",
    "definition",
    "factual",
    "other",
)

# Fixed order: numeric features, then one-hot question type.
FEATURE_NAMES = [
    "char_count",
    "word_count",
    "question_mark_count",
    "number_count",
    "complexity_score",
] + ["type_" + t for t in QUESTION_TYPES]

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"\S+")

# Words that suggest multi-step reasoning or a longer, explanatory answer.
_REASONING_WORDS = (
    "explain", "why", "how", "difference", "trade-off", "tradeoff", "compare",
    "versus", "complexity", "probability", "worst", "average", "properties",
    "when", "should", "role", "affect", "preferred", "and",
)
_CALC_WORDS = ("calculate", "compute", "how much", "how many", "multiplied",
               "divided", "average speed", "accuracy", "convert", "probability")


def _validate(question: object) -> str:
    if not isinstance(question, str):
        raise TypeError("question must be a string, got %s" % type(question).__name__)
    if not question.strip():
        raise ValueError("question must not be empty or whitespace-only")
    return question.strip()


def detect_question_type(question: str) -> str:
    """Rule-based type; returns 'other' when it cannot be determined reliably."""
    q = question.lower()
    has_number = bool(_NUMBER_RE.search(q))
    if any(w in q for w in ("difference between", "compare", "versus", " vs ", "trade-off", "tradeoff")):
        return "comparison"
    if has_number and any(w in q for w in _CALC_WORDS):
        return "calculation"
    if re.match(r"^\s*what is \d|^\s*(what is|find|solve)\b.*\d", q):
        return "calculation"
    if re.match(r"^\s*(explain|why|how (does|do|is|are)|what causes|what are the)\b", q):
        return "explanation"
    if re.match(r"^\s*(what is|what does|what are|define)\b", q):
        return "definition"
    if re.match(r"^\s*(who|when|where|which|how many)\b", q):
        return "factual"
    return "other"


def estimate_complexity(question: str) -> float:
    """Heuristic complexity in [0, 1]: length, reasoning cues, and numbers."""
    words = _WORD_RE.findall(question.lower())
    n = len(words)
    cues = sum(1 for w in words if w.strip("?,.:;'\"()") in _REASONING_WORDS)
    clauses = question.count(",") + question.count(";") + question.count("?")
    score = (
        0.45 * min(n / 30.0, 1.0)
        + 0.35 * min(cues / 4.0, 1.0)
        + 0.20 * min(clauses / 3.0, 1.0)
    )
    return round(score, 4)


def extract_features(question: str) -> Dict[str, float]:
    """Return features as an ordered dict keyed by FEATURE_NAMES."""
    q = _validate(question)
    qtype = detect_question_type(q)
    values = {
        "char_count": len(q),
        "word_count": len(_WORD_RE.findall(q)),
        "question_mark_count": q.count("?"),
        "number_count": len(_NUMBER_RE.findall(q)),
        "complexity_score": estimate_complexity(q),
    }
    for t in QUESTION_TYPES:
        values["type_" + t] = 1 if t == qtype else 0
    return {name: values[name] for name in FEATURE_NAMES}


def features_to_vector(features: Dict[str, float]) -> List[float]:
    """Convert a feature dict to a list in FEATURE_NAMES order."""
    missing = [n for n in FEATURE_NAMES if n not in features]
    if missing:
        raise ValueError("missing features: %s" % missing)
    return [float(features[n]) for n in FEATURE_NAMES]


def extract_vector(question: str) -> List[float]:
    return features_to_vector(extract_features(question))
