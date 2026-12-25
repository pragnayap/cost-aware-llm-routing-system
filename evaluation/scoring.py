"""Deterministic, explainable answer-quality scoring (no LLM judge).

Three separate scores, each in [0, 1]:

* correctness  - does the answer contain the information in `expected_answer`?
* relevance    - is the answer on-topic for the question?
* completeness - how much of `required_information` does the answer cover?

All matching is token based: lowercase, punctuation ignored, common stopwords
dropped, light suffix stemming. Scores come with the evidence used, so a
reviewer can see why an answer scored the way it did.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set

# Aggregate weights (sum to 1). Correctness matters most.
WEIGHTS = {"correctness": 0.5, "relevance": 0.2, "completeness": 0.3}

# Minimum overall score for each dataset `acceptable_quality_level`.
QUALITY_THRESHOLDS = {"high": 0.8, "medium": 0.6, "acceptable": 0.4}

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?|[a-z]+")
_STOPWORDS = frozenset(
    "a an the is are was were be been of to in on at for by with and or as it its "
    "this that these those from into than then so do does did what which how "
    "you your we our they their i can could should would will may might has have had".split()
)
# Words that carry meaning here even though they look like stopwords elsewhere.
_STOPWORDS = _STOPWORDS - {"should"}
_NEED_CAP = 3  # on-topic tokens needed for full relevance credit


def _stem(tok: str) -> str:
    if tok[0].isdigit():
        return tok
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def content_tokens(text: str) -> List[str]:
    """Normalised, stemmed, stopword-free tokens in order of appearance."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # 1,000 -> 1000
    return [_stem(t) for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS]


def _token_set(text: str) -> Set[str]:
    return set(content_tokens(text))


@dataclass(frozen=True)
class QualityScore:
    correctness: float
    relevance: float
    completeness: float
    overall: float
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "correctness": self.correctness,
            "relevance": self.relevance,
            "completeness": self.completeness,
            "overall": self.overall,
            "details": self.details,
        }


def _clip(x: float) -> float:
    return round(max(0.0, min(1.0, x)), 4)


def _validate(question, expected_answer, required_information, answer) -> None:
    for name, val in (("question", question), ("expected_answer", expected_answer)):
        if not isinstance(val, str) or not val.strip():
            raise ValueError("%s must be a non-empty string" % name)
    if not isinstance(required_information, (list, tuple)) or not required_information:
        raise ValueError("required_information must be a non-empty list")
    if not all(isinstance(x, str) and x.strip() for x in required_information):
        raise ValueError("required_information items must be non-empty strings")
    if not isinstance(answer, str):
        raise TypeError("answer must be a string, got %s" % type(answer).__name__)


def score_correctness(question: str, expected_answer: str, answer: str) -> Dict:
    """Weighted recall of the answer-bearing tokens of the expected answer.

    Tokens already present in the question are ignored (echoing the question
    must not earn credit) unless nothing else is left. Numbers count double,
    since a wrong number is a wrong answer.
    """
    exp = content_tokens(expected_answer)
    q = _token_set(question)
    bearing = [t for t in dict.fromkeys(exp) if t not in q] or list(dict.fromkeys(exp))
    ans = _token_set(answer)
    weight = {t: (2.0 if t[0].isdigit() else 1.0) for t in bearing}
    total = sum(weight.values())
    found = [t for t in bearing if t in ans]
    score = sum(weight[t] for t in found) / total if total else 0.0
    return {
        "score": _clip(score),
        "matched": found,
        "missing": [t for t in bearing if t not in ans],
    }


def score_completeness(required_information: Sequence[str], answer: str) -> Dict:
    """Mean per-item coverage; each item scores the share of its tokens present."""
    ans = _token_set(answer)
    items = []
    for item in required_information:
        toks = list(dict.fromkeys(content_tokens(item)))
        cov = (sum(1 for t in toks if t in ans) / len(toks)) if toks else 0.0
        items.append({"item": item, "coverage": round(cov, 4)})
    score = sum(i["coverage"] for i in items) / len(items)
    return {
        "score": _clip(score),
        "items": items,
        "missing": [i["item"] for i in items if i["coverage"] < 1.0],
    }


def score_relevance(question: str, expected_answer: str,
                    required_information: Sequence[str], answer: str) -> Dict:
    """On-topic check: 0.7 * topic-token hits + 0.3 * question-term overlap.

    Topic tokens come from the expected answer and required information. An
    answer that fully supplies them is treated as addressing the question
    (a direct answer need not repeat it). A wrong but on-topic answer earns
    only the question-overlap part; empty or off-topic answers score 0.
    """
    ans = _token_set(answer)
    if not ans:
        return {"score": 0.0, "topic_hits": [], "question_hits": []}
    topic = set(content_tokens(expected_answer))
    for item in required_information:
        topic |= _token_set(item)
    q_terms = _token_set(question)
    # Words copied from the question are not evidence of an answer.
    topic = (topic - q_terms) or topic
    topic_hits = sorted(topic & ans)
    q_hits = sorted(q_terms & ans)
    topic_part = min(1.0, len(topic_hits) / float(max(1, min(len(topic), _NEED_CAP))))
    q_part = 1.0 if topic_part >= 1.0 else (
        len(q_hits) / float(max(1, min(len(q_terms), _NEED_CAP))))
    q_part = min(1.0, q_part)
    return {
        "score": _clip(0.7 * topic_part + 0.3 * q_part),
        "topic_hits": topic_hits,
        "question_hits": q_hits,
    }


def score_answer(question: str, expected_answer: str,
                 required_information: Sequence[str], answer: str) -> QualityScore:
    """Score one answer. Individual scores are always returned alongside `overall`."""
    _validate(question, expected_answer, required_information, answer)
    if not answer.strip():
        zero = {"empty_answer": True}
        return QualityScore(0.0, 0.0, 0.0, 0.0, zero)
    corr = score_correctness(question, expected_answer, answer)
    rel = score_relevance(question, expected_answer, required_information, answer)
    comp = score_completeness(required_information, answer)
    overall = (
        WEIGHTS["correctness"] * corr["score"]
        + WEIGHTS["relevance"] * rel["score"]
        + WEIGHTS["completeness"] * comp["score"]
    )
    return QualityScore(
        corr["score"], rel["score"], comp["score"], _clip(overall),
        {"weights": dict(WEIGHTS), "correctness": corr, "relevance": rel,
         "completeness": comp},
    )


def score_row(row: Dict, answer: str) -> QualityScore:
    """Score an answer against a dataset row."""
    return score_answer(row["question"], row["expected_answer"],
                        row["required_information"], answer)


def meets_quality_level(score: QualityScore, level: str) -> bool:
    """True if the overall score reaches the threshold for a dataset quality level."""
    if level not in QUALITY_THRESHOLDS:
        raise ValueError("unknown quality level: %r" % (level,))
    return score.overall >= QUALITY_THRESHOLDS[level]
