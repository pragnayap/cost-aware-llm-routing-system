"""Train and compare the three routers on one fixed, reproducible split."""
import time
from typing import Dict, List, Tuple

from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

from evaluation.dataset import load_validated_dataset
from models.base import CHEAP_MODEL, STRONG_MODEL
from router.features import extract_features
from router.routers import RANDOM_SEED, Router, build_routers

TEST_SIZE = 15  # of 45 questions (5 per difficulty level when stratified)
# Ground-truth label: which model a question should use.
# Assumption: only 'hard' questions need the strong model.
STRONG_DIFFICULTIES = ("hard",)
LABELS = [CHEAP_MODEL, STRONG_MODEL]  # confusion-matrix order; strong = positive class


def label_for(row: Dict) -> str:
    return STRONG_MODEL if row["difficulty"] in STRONG_DIFFICULTIES else CHEAP_MODEL


def make_split(rows: List[Dict] = None, seed: int = RANDOM_SEED) -> Tuple[List[Dict], List[Dict]]:
    """Stratified (by difficulty) train/eval split; identical for every router."""
    rows = rows if rows is not None else load_validated_dataset()
    train, test = train_test_split(
        rows, test_size=TEST_SIZE, random_state=seed,
        stratify=[r["difficulty"] for r in rows],
    )
    return train, test


def _prepare(rows: List[Dict]):
    return [extract_features(r["question"]) for r in rows], [label_for(r) for r in rows]


def evaluate_router(router: Router, train_rows, test_rows) -> Dict:
    X_train, y_train = _prepare(train_rows)
    X_test, y_test = _prepare(test_rows)

    start = time.perf_counter()
    router.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    preds = router.predict(X_test)
    n = len(preds)
    routed = {m: sum(1 for p in preds if p == m) for m in LABELS}
    return {
        "router": router.name,
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, pos_label=STRONG_MODEL, zero_division=0)),
        "recall": float(recall_score(y_test, preds, pos_label=STRONG_MODEL, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=LABELS).tolist(),
        "training_time_seconds": training_time,
        "model_complexity": {
            "n_parameters": router.n_parameters,
            "description": router.complexity_description(),
        },
        "routed_counts": routed,
        "routed_percentages": {m: round(100.0 * routed[m] / n, 2) for m in LABELS},
        "n_train": len(train_rows),
        "n_eval": n,
    }


def compare_routers(seed: int = RANDOM_SEED) -> Dict:
    train_rows, test_rows = make_split(seed=seed)
    return {
        "seed": seed,
        "positive_class": STRONG_MODEL,
        "confusion_matrix_labels": LABELS,
        "eval_question_ids": [r["question_id"] for r in test_rows],
        "results": [evaluate_router(r, train_rows, test_rows) for r in build_routers()],
    }


def format_report(comparison: Dict) -> str:
    lines = [
        "Eval questions: %d (seed %d). Positive class: %s. Matrix rows=actual, cols=predicted %s"
        % (len(comparison["eval_question_ids"]), comparison["seed"],
           comparison["positive_class"], comparison["confusion_matrix_labels"]),
        "",
    ]
    for r in comparison["results"]:
        lines += [
            r["router"],
            "  accuracy=%.3f precision=%.3f recall=%.3f train_time=%.4fs"
            % (r["accuracy"], r["precision"], r["recall"], r["training_time_seconds"]),
            "  confusion_matrix=%s" % r["confusion_matrix"],
            "  complexity: %s" % r["model_complexity"]["description"],
            "  routed: %s (%s%%)" % (r["routed_counts"], r["routed_percentages"]),
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(compare_routers()))
