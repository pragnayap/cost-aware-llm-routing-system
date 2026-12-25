import argparse
import csv
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from evaluation.dataset import load_validated_dataset
from evaluation.manual_review import (
    COLUMNS,
    HUMAN_COLUMNS,
    REVIEW_PATH,
    SEPARATOR,
    load_manual_reviews,
)
from evaluation.scoring import WEIGHTS, score_answer
from models.anthropic_provider import AnthropicProvider
from models.base import CHEAP_MODEL, MODEL_NAMES, ModelError, Provider
from models.config import MODE_MOCK, load_config
from models.simulated import provider_from_dataset

COMPLETED_PATH = os.path.join(os.path.dirname(REVIEW_PATH), "manual_review_completed.csv")
AUTO_COLUMNS = ["auto_correctness", "auto_relevance", "auto_completeness", "auto_overall"]
COMPLETED_COLUMNS = COLUMNS + ["model_name"] + AUTO_COLUMNS
SCORE_COLUMNS = HUMAN_COLUMNS + AUTO_COLUMNS
DIMENSIONS = ["correctness", "relevance", "completeness"]
MIN_RATINGS_FOR_CORRELATION = 5

NOTE = (
    "Automatic scores are a rough lexical heuristic, not ground truth. Human review is the "
    "final quality check; use differences to find where the scorer needs improving."
)


def validate_blank_sheet(rows: List[Dict]) -> None:
    if not rows:
        raise ValueError("review sheet has no questions")
    known = {r["question_id"] for r in load_validated_dataset()}
    for r in rows:
        if r["question_id"] not in known:
            raise ValueError("unknown question_id %s" % r["question_id"])
        if r["generated_answer"].strip() or any(r[c] is not None for c in HUMAN_COLUMNS):
            raise ValueError(
                "%s is not blank: the original sheet must stay blank; "
                "ratings belong in the completed file" % r["question_id"])


def load_completed_reviews(path: str = COMPLETED_PATH) -> List[Dict]:
    return load_manual_reviews(path, COMPLETED_COLUMNS, SCORE_COLUMNS)


def _auto(row: Dict):
    return score_answer(row["question"], row["expected_answer"],
                        row["required_information"], row["generated_answer"])


def generate_review_file(provider: Provider, model_name: str, blank_path: str = REVIEW_PATH,
                         output_path: str = COMPLETED_PATH, force: bool = False) -> Dict:
    rows = load_manual_reviews(blank_path)
    validate_blank_sheet(rows)
    if os.path.exists(output_path) and not force:
        raise FileExistsError(
            "%s already exists and may hold human ratings; use --force to overwrite" % output_path)
    errors = 0
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPLETED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            out = {c: r[c] for c in COLUMNS}
            out["required_information"] = SEPARATOR.join(r["required_information"])
            out["model_name"] = model_name
            out.update({c: "" for c in HUMAN_COLUMNS + AUTO_COLUMNS})
            try:
                answer = provider.generate(r["question"], model_name).answer
            except ModelError as exc:
                errors += 1
                out["notes"] = "provider error: %s" % exc
            else:
                out["generated_answer"] = answer
                auto = _auto(dict(r, generated_answer=answer))
                out.update(auto_correctness=auto.correctness, auto_relevance=auto.relevance,
                           auto_completeness=auto.completeness, auto_overall=auto.overall)
            writer.writerow(out)
    return {"questions": len(rows), "errors": errors, "output_path": output_path}


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    n = len(x)
    if n < 2 or n != len(y):
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return round(sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy), 4)


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    return pearson(_ranks(x), _ranks(y)) if len(x) == len(y) else None


def human_overall(row: Dict) -> Optional[float]:
    values = [row[c] for c in HUMAN_COLUMNS]
    if any(v is None for v in values):
        return None
    return round(sum(WEIGHTS[d] * v for d, v in zip(DIMENSIONS, values)), 4)


def compare_reviews(rows: List[Dict]) -> Dict:
    counts = {"total": len(rows), "reviewed": 0, "partially_rated": 0,
              "unrated": 0, "no_answer": 0}
    compared, dim_diffs = [], {d: [] for d in DIMENSIONS}
    for r in rows:
        if not r["generated_answer"].strip():
            counts["no_answer"] += 1
            continue
        human = [r[c] for c in HUMAN_COLUMNS]
        given = [h for h in human if h is not None]
        if not given:
            counts["unrated"] += 1
            continue
        auto = _auto(r)
        for d, h in zip(DIMENSIONS, human):
            if h is not None:
                dim_diffs[d].append(abs(getattr(auto, d) - h))
        if len(given) < 3:
            counts["partially_rated"] += 1
            continue
        counts["reviewed"] += 1
        h_overall = human_overall(r)
        compared.append({"question_id": r["question_id"], "human_overall": h_overall,
                         "auto_overall": auto.overall,
                         "difference": round(auto.overall - h_overall, 4)})
    n = len(compared)
    hs = [c["human_overall"] for c in compared]
    ac = [c["auto_overall"] for c in compared]
    overall = {"n": n, "mean_abs_error": None, "mean_signed_difference": None,
               "pearson": None, "spearman": None, "correlation_note": ""}
    if n:
        overall["mean_abs_error"] = round(sum(abs(c["difference"]) for c in compared) / n, 4)
        overall["mean_signed_difference"] = round(sum(c["difference"] for c in compared) / n, 4)
    if n < MIN_RATINGS_FOR_CORRELATION:
        overall["correlation_note"] = "need at least %d fully rated answers for correlation (have %d)" % (
            MIN_RATINGS_FOR_CORRELATION, n)
    else:
        overall["pearson"], overall["spearman"] = pearson(hs, ac), spearman(hs, ac)
        if overall["pearson"] is None:
            overall["correlation_note"] = "correlation undefined: scores do not vary"
    return {
        "counts": counts,
        "rows": compared,
        "overall": overall,
        "per_dimension": {d: {"n": len(v), "mean_abs_error": round(sum(v) / len(v), 4) if v else None}
                          for d, v in dim_diffs.items()},
        "note": NOTE,
    }


def format_comparison(result: Dict) -> str:
    c, o = result["counts"], result["overall"]
    fmt = lambda v: "n/a" if v is None else "%.4f" % v
    lines = [
        "Rows: %(total)d total | %(reviewed)d fully rated | %(partially_rated)d partially rated | "
        "%(unrated)d unrated | %(no_answer)d without an answer" % c,
    ]
    if not result["rows"]:
        lines.append("No fully rated answers yet; fill the human_* columns (0-1) and run compare again.")
    else:
        lines.append("%-6s %8s %8s %8s" % ("id", "human", "auto", "auto-human"))
        for r in result["rows"]:
            lines.append("%-6s %8.3f %8.3f %+10.3f" % (
                r["question_id"], r["human_overall"], r["auto_overall"], r["difference"]))
    lines += [
        "Overall (n=%d): mean abs error %s, mean signed difference %s" % (
            o["n"], fmt(o["mean_abs_error"]), fmt(o["mean_signed_difference"])),
        "Correlation: Pearson %s, Spearman %s%s" % (
            fmt(o["pearson"]), fmt(o["spearman"]),
            " (%s)" % o["correlation_note"] if o["correlation_note"] else ""),
        "Per dimension mean abs error: " + ", ".join(
            "%s %s (n=%d)" % (d, fmt(v["mean_abs_error"]), v["n"])
            for d, v in result["per_dimension"].items()),
        result["note"],
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None,
         client: Optional[Any] = None, out=None, blank_path: str = REVIEW_PATH) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="python -m evaluation.review_workflow")
    sub = parser.add_subparsers(dest="command")
    sub.required = True
    gen = sub.add_parser("generate", help="write answers into a separate completed review file")
    gen.add_argument("--model", choices=MODEL_NAMES, default=CHEAP_MODEL)
    gen.add_argument("--output", default=COMPLETED_PATH)
    gen.add_argument("--force", action="store_true", help="overwrite an existing completed file")
    gen.add_argument("--real", action="store_true",
                     help="make real API calls (needs LLM_MODE=anthropic and LLM_API_KEY)")
    cmp_ = sub.add_parser("compare", help="compare human and automatic scores")
    cmp_.add_argument("--input", default=COMPLETED_PATH)
    args = parser.parse_args(argv)

    try:
        if args.command == "compare":
            print(format_comparison(compare_reviews(load_completed_reviews(args.input))), file=out)
            return 0

        if args.real:
            if env is None:
                from dotenv import load_dotenv
                load_dotenv()
            config = load_config(env)
            if config.mode == MODE_MOCK:
                print("--real needs LLM_MODE=anthropic; nothing was called.", file=out)
                return 2
            provider = AnthropicProvider(config, client=client)
            print("Making real API calls (one per review question).", file=out)
        else:
            provider = provider_from_dataset(load_validated_dataset())
            print("Mock mode: simulated answers, no network calls. Add --real for the real provider.", file=out)
        info = generate_review_file(provider, args.model, blank_path, args.output, args.force)
    except (ModelError, ValueError, OSError) as exc:
        print("Error: %s" % exc, file=out)
        return 2
    print("Wrote %d rows to %s (%d provider errors). The blank sheet was not changed." % (
        info["questions"], info["output_path"], info["errors"]), file=out)
    print("Next: fill the human_* columns (0-1) in that file, then run the compare command.", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
