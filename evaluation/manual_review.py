"""Manual review sheet: a person records 0-1 scores for selected answers.

Workflow: paste a model answer into `generated_answer`, fill the three
`human_*` columns (0 to 1), add notes, then call `compare_with_automated`
to see how far the automatic scorer is from the human judgement.
"""
import csv
import os
from typing import Dict, List, Optional

from evaluation.scoring import score_answer

REVIEW_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "reports",
    "manual_review.csv",
)

COLUMNS = [
    "question_id", "difficulty", "question", "expected_answer",
    "required_information", "generated_answer",
    "human_correctness", "human_relevance", "human_completeness",
    "reviewer", "notes",
]
HUMAN_COLUMNS = ["human_correctness", "human_relevance", "human_completeness"]
SEPARATOR = " | "  # joins required_information items in the sheet


def _parse_score(value: str, column: str, question_id: str) -> Optional[float]:
    value = (value or "").strip()
    if not value:
        return None
    try:
        num = float(value)
    except ValueError:
        raise ValueError("%s %s: not a number: %r" % (question_id, column, value))
    if not 0.0 <= num <= 1.0:
        raise ValueError("%s %s: %s is outside 0-1" % (question_id, column, num))
    return num


def load_manual_reviews(path: str = REVIEW_PATH, columns: List[str] = COLUMNS,
                        score_columns: List[str] = HUMAN_COLUMNS) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError("unexpected columns: %s" % reader.fieldnames)
        rows = []
        for raw in reader:
            row = dict(raw)
            for col in score_columns:
                row[col] = _parse_score(raw[col], col, raw["question_id"])
            row["required_information"] = [
                x.strip() for x in raw["required_information"].split(SEPARATOR) if x.strip()
            ]
            rows.append(row)
    ids = [r["question_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question_id in manual review sheet")
    return rows


def compare_with_automated(reviews: List[Dict]) -> Dict:
    """Mean absolute difference per dimension over fully reviewed rows."""
    diffs = {"correctness": [], "relevance": [], "completeness": []}
    for r in reviews:
        humans = [r[c] for c in HUMAN_COLUMNS]
        if not r["generated_answer"].strip() or any(h is None for h in humans):
            continue
        auto = score_answer(r["question"], r["expected_answer"],
                            r["required_information"], r["generated_answer"])
        for dim, human in zip(diffs, humans):
            diffs[dim].append(abs(getattr(auto, dim) - human))
    n = len(diffs["correctness"])
    return {
        "reviewed_rows": n,
        "mean_abs_difference": {
            d: (round(sum(v) / n, 4) if n else None) for d, v in diffs.items()
        },
    }
