"""Loader for the fixed evaluation dataset (read-only; never regenerated)."""
import json
import os
from typing import Dict, List

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "eval_dataset.json",
)

FIELDS = [
    "question_id",
    "question",
    "difficulty",
    "expected_answer",
    "required_information",
    "acceptable_quality_level",
]


def load_dataset(path: str = DATASET_PATH) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


DIFFICULTIES = ("easy", "medium", "hard")
QUALITY_LEVELS = ("high", "medium", "acceptable")


def validate_dataset(rows: List[Dict]) -> None:
    """Raise ValueError if the dataset is malformed."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a non-empty list")
    seen = set()
    counts = {d: 0 for d in DIFFICULTIES}
    for i, r in enumerate(rows):
        if list(r.keys()) != FIELDS:
            raise ValueError("row %d has wrong fields: %s" % (i, list(r.keys())))
        for key in ("question_id", "question", "expected_answer"):
            if not isinstance(r[key], str) or not r[key].strip():
                raise ValueError("row %d: empty %s" % (i, key))
        if r["question_id"] in seen:
            raise ValueError("duplicate question_id %s" % r["question_id"])
        seen.add(r["question_id"])
        if r["difficulty"] not in DIFFICULTIES:
            raise ValueError("%s: bad difficulty" % r["question_id"])
        counts[r["difficulty"]] += 1
        info = r["required_information"]
        if not (isinstance(info, list) and info and all(isinstance(x, str) and x.strip() for x in info)):
            raise ValueError("%s: bad required_information" % r["question_id"])
        if r["acceptable_quality_level"] not in QUALITY_LEVELS:
            raise ValueError("%s: bad acceptable_quality_level" % r["question_id"])
    if len(set(counts.values())) != 1:
        raise ValueError("difficulty levels not balanced: %s" % counts)


def load_validated_dataset(path: str = DATASET_PATH) -> List[Dict]:
    rows = load_dataset(path)
    validate_dataset(rows)
    return rows
