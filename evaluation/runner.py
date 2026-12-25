"""Run every dataset question through five routing methods; record quality, cost, latency.

Mock mode only. Detailed rows go to CSV; per-method summaries go to CSV as well.
"""
import csv
import os
import time
from typing import Dict, List, Optional, Sequence

from evaluation.dataset import load_validated_dataset
from evaluation.router_comparison import label_for, make_split
from evaluation.scoring import score_row
from models.base import (
    CHEAP_MODEL,
    MODEL_NAMES,
    STRONG_MODEL,
    InvalidModelError,
    Provider,
    ProviderError,
)
from models.simulated import provider_from_dataset
from router.features import extract_features
from router.routers import (
    LogisticRegressionRouter,
    NeuralNetworkRouter,
    Router,
    RuleBasedRouter,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(ROOT, "reports", "eval_results.csv")
SUMMARY_PATH = os.path.join(ROOT, "reports", "eval_summary.csv")

METHODS = ["cheap_only", "strong_only", "rule_based", "logistic_regression", "neural_network"]
RESULT_COLUMNS = [
    "question_id", "split", "difficulty", "routing_method", "selected_model",
    "routing_decision", "answer", "correctness", "relevance", "completeness",
    "overall_quality", "estimated_input_tokens", "estimated_output_tokens",
    "estimated_cost", "latency_ms", "error_status",
]
SUMMARY_COLUMNS = [
    "routing_method", "scope", "n_questions", "total_cost", "avg_correctness",
    "avg_relevance", "avg_completeness", "avg_overall_quality", "avg_latency_ms",
    "max_latency_ms", "error_rate", "pct_strong_model",
]


class FixedModelRouter(Router):
    """Always routes to one model (baseline). Validates the model name."""

    def __init__(self, model_name: str) -> None:
        if model_name not in MODEL_NAMES:
            raise InvalidModelError("Unknown model: %r" % (model_name,))
        self.model_name = model_name
        self.name = "cheap_only" if model_name == CHEAP_MODEL else "strong_only"

    def fit(self, features, labels):
        return self

    def predict(self, features):
        return [self.model_name for _ in features]

    @property
    def n_parameters(self) -> int:
        return 0


def build_method_routers(train_rows: List[Dict],
                         timings: Optional[Dict[str, float]] = None) -> Dict[str, Router]:
    """Create all five methods; learned routers are fit on the training split only.

    If `timings` is given, it is filled with each router's fit time in seconds."""
    X = [extract_features(r["question"]) for r in train_rows]
    y = [label_for(r) for r in train_rows]
    routers = {
        "cheap_only": FixedModelRouter(CHEAP_MODEL),
        "strong_only": FixedModelRouter(STRONG_MODEL),
        "rule_based": RuleBasedRouter(),
        "logistic_regression": LogisticRegressionRouter(),
        "neural_network": NeuralNetworkRouter(),
    }
    for name, router in routers.items():
        start = time.perf_counter()
        router.fit(X, y)
        if timings is not None:
            timings[name] = time.perf_counter() - start
    return routers


def evaluate_method(method: str, router: Router, rows: List[Dict],
                    split_of: Dict[str, str], provider: Provider) -> List[Dict]:
    out = []
    for row in rows:
        model = router.predict([extract_features(row["question"])])[0]
        record = {
            "question_id": row["question_id"],
            "split": split_of[row["question_id"]],
            "difficulty": row["difficulty"],
            "routing_method": method,
            "selected_model": model,
            "routing_decision": "%s chose %s" % (method, model),
        }
        try:
            resp = provider.generate(row["question"], model)
        except ProviderError as exc:  # recorded, never hidden; counted as zero quality
            record.update(
                answer="", correctness=0.0, relevance=0.0, completeness=0.0,
                overall_quality=0.0, estimated_input_tokens=0, estimated_output_tokens=0,
                estimated_cost=0.0, latency_ms=0.0, error_status="error: %s" % exc,
            )
        else:
            s = score_row(row, resp.answer)
            record.update(
                answer=resp.answer, correctness=s.correctness, relevance=s.relevance,
                completeness=s.completeness, overall_quality=s.overall,
                estimated_input_tokens=resp.estimated_input_tokens,
                estimated_output_tokens=resp.estimated_output_tokens,
                estimated_cost=resp.estimated_cost, latency_ms=resp.latency_ms,
                error_status="ok",
            )
        out.append(record)
    return out


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def summarize(results: List[Dict], method: str, scope: str = "all") -> Dict:
    """Summary for one method. Quality averages count failed calls as 0;
    latency and cost come from successful calls only (failures cost nothing)."""
    rows = [r for r in results if r["routing_method"] == method
            and (scope == "all" or r["split"] == scope)]
    ok = [r for r in rows if r["error_status"] == "ok"]
    n = len(rows)
    return {
        "routing_method": method,
        "scope": scope,
        "n_questions": n,
        "total_cost": round(sum(r["estimated_cost"] for r in ok), 8),
        "avg_correctness": _mean([r["correctness"] for r in rows]),
        "avg_relevance": _mean([r["relevance"] for r in rows]),
        "avg_completeness": _mean([r["completeness"] for r in rows]),
        "avg_overall_quality": _mean([r["overall_quality"] for r in rows]),
        "avg_latency_ms": _mean([r["latency_ms"] for r in ok]),
        "max_latency_ms": max([r["latency_ms"] for r in ok], default=0.0),
        "error_rate": round((n - len(ok)) / float(n), 6) if n else 0.0,
        "pct_strong_model": round(
            100.0 * sum(1 for r in rows if r["selected_model"] == STRONG_MODEL) / n, 2
        ) if n else 0.0,
    }


def run_evaluation(methods: Optional[Sequence[str]] = None,
                   provider: Optional[Provider] = None) -> Dict:
    """Evaluate every dataset question with each method (default: all five).

    Scopes: 'all' = all 45 questions; 'eval' = the 15 held-out questions the
    learned routers never trained on ('train' = their 30 training questions).
    """
    methods = list(methods) if methods is not None else list(METHODS)
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError("Unknown routing method(s) %s; valid: %s" % (unknown, METHODS))
    rows = load_validated_dataset()
    train, test = make_split()
    split_of = {r["question_id"]: "train" for r in train}
    split_of.update({r["question_id"]: "eval" for r in test})
    if provider is None:
        provider = provider_from_dataset(rows)  # mock mode (default)
    routers = build_method_routers(train)

    results = []
    for m in methods:
        results.extend(evaluate_method(m, routers[m], rows, split_of, provider))
    summaries = [summarize(results, m, scope) for m in methods for scope in ("all", "eval")]
    return {"results": results, "summaries": summaries}


def _write_csv(path: str, columns: List[str], rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def save_evaluation(evaluation: Dict, results_path: str = RESULTS_PATH,
                    summary_path: str = SUMMARY_PATH) -> None:
    _write_csv(results_path, RESULT_COLUMNS, evaluation["results"])
    _write_csv(summary_path, SUMMARY_COLUMNS, evaluation["summaries"])


def format_summary(evaluation: Dict) -> str:
    head = "%-20s %-5s %9s %6s %6s %6s %6s %8s %8s %5s %7s" % (
        "method", "scope", "cost($)", "corr", "relev", "compl", "overall",
        "avg_ms", "max_ms", "err", "%strong")
    lines = [head]
    for s in evaluation["summaries"]:
        lines.append("%-20s %-5s %9.5f %6.3f %6.3f %6.3f %6.3f %8.1f %8.1f %5.2f %7.1f" % (
            s["routing_method"], s["scope"], s["total_cost"], s["avg_correctness"],
            s["avg_relevance"], s["avg_completeness"], s["avg_overall_quality"],
            s["avg_latency_ms"], s["max_latency_ms"], s["error_rate"], s["pct_strong_model"]))
    return "\n".join(lines)


if __name__ == "__main__":
    ev = run_evaluation()
    save_evaluation(ev)
    print(format_summary(ev))
    print("\nWrote %s and %s" % (RESULTS_PATH, SUMMARY_PATH))
