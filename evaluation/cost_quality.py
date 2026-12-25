"""Cost-quality comparison of the five methods and transparent router selection.

Uses ONLY the held-out evaluation scope (the 15 questions no learned router
trained on). Quality comes from the SIMULATED provider, so every number here
describes the simulation and routing pipeline, not real model performance.
"""
import math
import os
from typing import Dict, List, Optional

from evaluation.router_comparison import make_split
from evaluation.runner import METHODS, build_method_routers, run_evaluation
from models.base import STRONG_MODEL  # noqa: F401  (documented reference model)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_PATH = os.path.join(ROOT, "reports", "router_selection_report.md")
FIGURE_PATH = os.path.join(ROOT, "reports", "cost_quality_curve.svg")
TABLE_PATH = os.path.join(ROOT, "reports", "router_comparison_eval.csv")

SCOPE = "eval"
ROUTER_METHODS = ["rule_based", "logistic_regression", "neural_network"]
BASELINES = ["cheap_only", "strong_only"]

DEFAULT_QUALITY_THRESHOLD = 0.85   # minimum average overall quality (configurable)
MAX_ERROR_RATE = 0.0               # routers must not fail on the eval questions
DEFAULT_WEIGHTS = {"quality": 0.30, "cost": 0.40, "latency": 0.20, "complexity": 0.10}
SENSITIVITY_PROFILES = {
    "default": DEFAULT_WEIGHTS,
    "quality_heavy": {"quality": 0.60, "cost": 0.20, "latency": 0.10, "complexity": 0.10},
    "cost_heavy": {"quality": 0.20, "cost": 0.60, "latency": 0.10, "complexity": 0.10},
}
SENSITIVITY_THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
CURVE_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50 ... 0.95

SELECTION_RULE = (
    "1. Only the three routers are candidates (the two single-model methods are references).\n"
    "2. Gate: a router must reach the quality threshold (average overall quality on the "
    "held-out questions) and have an error rate no higher than %.0f%%; otherwise it is "
    "excluded, however cheap it is.\n"
    "3. Rank the remaining routers by utility = w_quality x quality "
    "+ w_cost x (1 - cost / strong_only cost) "
    "+ w_latency x (1 - avg latency / strong_only avg latency) "
    "+ w_complexity x (1 - parameters / most complex router's parameters). "
    "Each term is clipped to [0, 1].\n"
    "4. Ties go to the router with fewer parameters, then lower cost, then name.\n"
    "5. If no router passes the gate, none is selected."
) % (MAX_ERROR_RATE * 100)


def _check_threshold(t: float) -> None:
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not 0.0 <= t <= 1.0:
        raise ValueError("quality_threshold must be a number between 0 and 1")


def _check_weights(w: Dict[str, float]) -> None:
    if set(w) != set(DEFAULT_WEIGHTS):
        raise ValueError("weights must have exactly the keys %s" % sorted(DEFAULT_WEIGHTS))
    if any(v < 0 for v in w.values()) or abs(sum(w.values()) - 1.0) > 1e-9:
        raise ValueError("weights must be non-negative and sum to 1")


def _ratio_saving(value: float, reference: float) -> float:
    if reference <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - value / reference))


def select_router(methods: List[Dict], quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
                  weights: Optional[Dict[str, float]] = None) -> Dict:
    """Apply the documented selection rule to `methods` (rows from build_comparison)."""
    weights = dict(weights or DEFAULT_WEIGHTS)
    _check_threshold(quality_threshold)
    _check_weights(weights)
    by_name = {m["routing_method"]: m for m in methods}
    ref = by_name["strong_only"]
    candidates = [by_name[n] for n in ROUTER_METHODS]
    max_params = max(c["n_parameters"] for c in candidates) or 1

    excluded, ranking = [], []
    for c in candidates:
        reasons = []
        if c["avg_overall_quality"] < quality_threshold:
            reasons.append("quality %.3f is below threshold %.2f"
                           % (c["avg_overall_quality"], quality_threshold))
        if c["error_rate"] > MAX_ERROR_RATE:
            reasons.append("error rate %.2f exceeds %.2f" % (c["error_rate"], MAX_ERROR_RATE))
        if reasons:
            excluded.append({"routing_method": c["routing_method"], "reasons": reasons})
            continue
        parts = {
            "quality": c["avg_overall_quality"],
            "cost": _ratio_saving(c["total_cost"], ref["total_cost"]),
            "latency": _ratio_saving(c["avg_latency_ms"], ref["avg_latency_ms"]),
            "complexity": 1.0 - c["n_parameters"] / float(max_params),
        }
        utility = sum(weights[k] * parts[k] for k in weights)
        ranking.append({
            "routing_method": c["routing_method"],
            "utility": round(utility, 6),
            "components": {k: round(v, 6) for k, v in parts.items()},
            "n_parameters": c["n_parameters"],
            "total_cost": c["total_cost"],
        })
    ranking.sort(key=lambda r: (-r["utility"], r["n_parameters"], r["total_cost"], r["routing_method"]))
    return {
        "selected": ranking[0]["routing_method"] if ranking else None,
        "ranking": ranking,
        "excluded": excluded,
        "quality_threshold": quality_threshold,
        "weights": weights,
        "rule": SELECTION_RULE,
    }


def cost_quality_curve(methods: List[Dict], thresholds: List[float] = None) -> List[Dict]:
    """For each quality threshold: the cheapest method that still meets it.

    Only five discrete methods exist, so this is a step curve, not a smooth one."""
    thresholds = thresholds if thresholds is not None else CURVE_THRESHOLDS
    ref_cost = {m["routing_method"]: m for m in methods}["strong_only"]["total_cost"]
    curve = []
    for t in thresholds:
        _check_threshold(t)
        ok = [m for m in methods if m["avg_overall_quality"] >= t and m["error_rate"] <= MAX_ERROR_RATE]
        if not ok:
            curve.append({"threshold": t, "cheapest_method": None, "total_cost": None,
                          "cost_saved_pct": None, "quality": None})
            continue
        best = min(ok, key=lambda m: (m["total_cost"], m["avg_latency_ms"], m["n_parameters"], m["routing_method"]))
        curve.append({
            "threshold": t,
            "cheapest_method": best["routing_method"],
            "total_cost": best["total_cost"],
            "cost_saved_pct": round(100.0 * _ratio_saving(best["total_cost"], ref_cost), 2),
            "quality": best["avg_overall_quality"],
        })
    return curve


def build_comparison(quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
                     weights: Optional[Dict[str, float]] = None,
                     evaluation: Optional[Dict] = None,
                     training_times: Optional[Dict[str, float]] = None) -> Dict:
    """Held-out-only comparison of all five methods plus router selection."""
    _check_threshold(quality_threshold)
    evaluation = evaluation if evaluation is not None else run_evaluation()
    train, test = make_split()
    timings = {} if training_times is None else None
    routers = build_method_routers(train, timings)
    if training_times is not None:
        timings = training_times

    summaries = {s["routing_method"]: s for s in evaluation["summaries"] if s["scope"] == SCOPE}
    missing = [m for m in METHODS if m not in summaries]
    if missing:
        raise ValueError("evaluation is missing methods: %s" % missing)
    ref_cost = summaries["strong_only"]["total_cost"]

    methods = []
    for name in METHODS:
        row = dict(summaries[name])
        row["kind"] = "router" if name in ROUTER_METHODS else "baseline"
        row["n_parameters"] = routers[name].n_parameters
        row["model_complexity"] = routers[name].complexity_description()
        row["training_time_seconds"] = timings.get(name) if name in ROUTER_METHODS else None
        row["cost_saved_vs_strong_pct"] = round(100.0 * _ratio_saving(row["total_cost"], ref_cost), 2)
        row["meets_quality_threshold"] = bool(
            row["avg_overall_quality"] >= quality_threshold and row["error_rate"] <= MAX_ERROR_RATE)
        methods.append(row)

    selection = select_router(methods, quality_threshold, weights)
    sensitivity = {
        "weights": {p: select_router(methods, quality_threshold, w)["selected"]
                    for p, w in SENSITIVITY_PROFILES.items()},
        "thresholds": {("%.2f" % t): select_router(methods, t, weights)["selected"]
                       for t in SENSITIVITY_THRESHOLDS},
    }
    return {
        "scope": SCOPE,
        "n_eval_questions": len(test),
        "eval_question_ids": [r["question_id"] for r in test],
        "quality_threshold": quality_threshold,
        "methods": methods,
        "curve": cost_quality_curve(methods),
        "selection": selection,
        "sensitivity": sensitivity,
    }


# ---------------------------------------------------------------- rendering

def _fmt(v, nd=3):
    return "n/a" if v is None else ("%.*f" % (nd, v))


def render_table_csv(comp: Dict) -> str:
    cols = ["routing_method", "kind", "n_questions", "total_cost", "avg_correctness",
            "avg_relevance", "avg_completeness", "avg_overall_quality", "avg_latency_ms",
            "max_latency_ms", "error_rate", "pct_strong_model", "n_parameters",
            "cost_saved_vs_strong_pct", "meets_quality_threshold"]
    lines = [",".join(cols)]
    for m in comp["methods"]:
        lines.append(",".join(str(m[c]) for c in cols))
    return "\n".join(lines) + "\n"


def render_report(comp: Dict) -> str:
    sel, t = comp["selection"], comp["quality_threshold"]
    L = []
    L.append("# Router Cost-Quality Comparison and Selection")
    L.append("")
    L.append("> **Simulated results.** Answers come from a deterministic mock provider whose "
             "per-model success rates are assumptions (see `models/simulated.py`). These numbers "
             "describe the routing pipeline under that simulation, **not real model performance "
             "or real prices**.")
    L.append("")
    L.append("Scope: **held-out evaluation questions only** (%d questions, never used to train "
             "any router). With so few questions, one answer moves averages noticeably; "
             "differences between routers are indicative, not statistically established."
             % comp["n_eval_questions"])
    L.append("Quality threshold: **%.2f** average overall quality (configurable)." % t)
    L.append("")
    L.append("## Selected router")
    L.append("")
    if sel["selected"]:
        chosen = next(r for r in sel["ranking"] if r["routing_method"] == sel["selected"])
        m = next(x for x in comp["methods"] if x["routing_method"] == sel["selected"])
        L.append("**%s** (utility %.3f).  Quality %.3f (threshold %.2f), cost $%.5f "
                 "(%.1f%% below strong_only), average latency %.1f ms, %d parameters."
                 % (sel["selected"], chosen["utility"], m["avg_overall_quality"], t,
                    m["total_cost"], m["cost_saved_vs_strong_pct"], m["avg_latency_ms"],
                    m["n_parameters"]))
    else:
        L.append("**No router meets the quality threshold**, so none is selected.")
    L.append("")
    L.append("### Selection rule")
    L.append("")
    L.append(sel["rule"])
    L.append("")
    L.append("Weights: " + ", ".join("%s %.2f" % (k, v) for k, v in sel["weights"].items()) + ".")
    L.append("")
    L.append("| Router | Utility | Quality | Cost term | Latency term | Complexity term |")
    L.append("|---|---|---|---|---|---|")
    for r in sel["ranking"]:
        c = r["components"]
        L.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
            r["routing_method"], r["utility"], c["quality"], c["cost"], c["latency"], c["complexity"]))
    for e in sel["excluded"]:
        L.append("| %s | excluded | %s | | | |" % (e["routing_method"], "; ".join(e["reasons"])))
    L.append("")
    L.append("### How sensitive is the choice?")
    L.append("")
    L.append("Selected router under other settings (same data):")
    L.append("")
    L.append("| Setting | Selected |")
    L.append("|---|---|")
    for k, v in comp["sensitivity"]["weights"].items():
        L.append("| weights: %s | %s |" % (k, v or "none"))
    for k, v in comp["sensitivity"]["thresholds"].items():
        L.append("| quality threshold %s | %s |" % (k, v or "none"))
    L.append("")
    L.append("## All five methods (held-out questions)")
    L.append("")
    L.append("| Method | Total cost ($) | Correct. | Relev. | Compl. | Overall | Avg latency (ms) | "
             "Error rate | % to strong | Parameters | Saved vs strong | Meets threshold |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in comp["methods"]:
        L.append("| %s | %.5f | %.3f | %.3f | %.3f | %.3f | %.1f | %.2f | %.1f | %d | %.1f%% | %s |" % (
            m["routing_method"], m["total_cost"], m["avg_correctness"], m["avg_relevance"],
            m["avg_completeness"], m["avg_overall_quality"], m["avg_latency_ms"], m["error_rate"],
            m["pct_strong_model"], m["n_parameters"], m["cost_saved_vs_strong_pct"],
            "yes" if m["meets_quality_threshold"] else "no"))
    L.append("")
    L.append("Model complexity: " + "; ".join(
        "%s = %s" % (m["routing_method"], m["model_complexity"]) for m in comp["methods"]) + ".")
    L.append("")
    L.append("## Cost-quality curve")
    L.append("")
    L.append("![Cost-quality curve](cost_quality_curve.svg)")
    L.append("")
    L.append("For each quality threshold, the cheapest method that still meets it and the cost "
             "saved relative to strong_only. With five discrete methods this is a step curve.")
    L.append("")
    L.append("| Quality threshold | Cheapest method meeting it | Quality | Total cost ($) | Cost saved vs strong_only |")
    L.append("|---|---|---|---|---|")
    for p in comp["curve"]:
        if p["cheapest_method"] is None:
            L.append("| %.2f | none | | | |" % p["threshold"])
        else:
            L.append("| %.2f | %s | %.3f | %.5f | %.1f%% |" % (
                p["threshold"], p["cheapest_method"], p["quality"], p["total_cost"], p["cost_saved_pct"]))
    L.append("")
    L.append("## Training time (measured; varies by machine and run, not used in selection)")
    L.append("")
    L.append("| Router | Training time (s) |")
    L.append("|---|---|")
    for m in comp["methods"]:
        if m["kind"] == "router":
            L.append("| %s | %s |" % (m["routing_method"], _fmt(m["training_time_seconds"], 4)))
    L.append("")
    return "\n".join(L)


_COLORS = {  # Okabe-Ito colour-blind-safe palette
    "cheap_only": "#E69F00", "strong_only": "#0072B2", "rule_based": "#009E73",
    "logistic_regression": "#CC79A7", "neural_network": "#D55E00",
}
_MARKERS = {"baseline": "square", "router": "circle"}


def render_figure(comp: Dict) -> str:
    """Hand-written SVG (no plotting dependency): cost vs quality, threshold, frontier."""
    W, H, ml, mr, mt, mb = 760, 460, 70, 40, 50, 70
    pw, ph = W - ml - mr, H - mt - mb
    methods = comp["methods"]
    max_cost = max(m["total_cost"] for m in methods) * 1.1 or 1.0
    ymin, ymax = 0.5, 1.0
    t = comp["quality_threshold"]

    def X(c):
        return ml + pw * c / max_cost

    def Y(q):
        return mt + ph * (1 - (min(max(q, ymin), ymax) - ymin) / (ymax - ymin))

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="sans-serif" font-size="12" role="img" aria-label="Cost versus quality '
           'for five routing methods on held-out questions (simulated)">' % (W, H, W, H),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="%d" y="24" font-size="15" font-weight="bold">Cost vs quality, held-out questions '
           '(simulated)</text>' % ml]
    for i in range(6):  # y grid
        q = ymin + (ymax - ymin) * i / 5.0
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e5e5"/>' % (ml, Y(q), ml + pw, Y(q)))
        out.append('<text x="%d" y="%.1f" text-anchor="end" fill="#444">%.2f</text>' % (ml - 8, Y(q) + 4, q))
    for i in range(6):  # x ticks
        c = max_cost * i / 5.0
        out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#444">%.4f</text>' % (X(c), mt + ph + 18, c))
    out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#222">Total cost on held-out '
               'questions (USD, simulated)</text>' % (ml + pw / 2.0, H - 20))
    out.append('<text transform="translate(18,%.1f) rotate(-90)" text-anchor="middle" fill="#222">'
               'Average overall quality</text>' % (mt + ph / 2.0))
    out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#444" stroke-dasharray="6 4"/>' % (ml, Y(t), ml + pw, Y(t)))
    out.append('<text x="%d" y="%.1f" text-anchor="end" fill="#444">quality threshold %.2f</text>' % (ml + pw - 4, Y(t) - 5, t))

    by = {m["routing_method"]: m for m in methods}
    a, b = by["cheap_only"], by["strong_only"]  # mixing the two single models
    out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#999" stroke-dasharray="2 4"/>' % (
        X(a["total_cost"]), Y(a["avg_overall_quality"]), X(b["total_cost"]), Y(b["avg_overall_quality"])))
    out.append('<text x="%.1f" y="%.1f" fill="#777">mixing cheap/strong at random</text>' % (
        X((a["total_cost"] + b["total_cost"]) / 2.0) + 6, Y((a["avg_overall_quality"] + b["avg_overall_quality"]) / 2.0) + 16))

    # Pareto frontier: cheapest-first, keep points that raise quality.
    front, best_q = [], -1.0
    for m in sorted(methods, key=lambda m: (m["total_cost"], -m["avg_overall_quality"])):
        if m["avg_overall_quality"] > best_q:
            front.append(m)
            best_q = m["avg_overall_quality"]
    pts = []
    for i, m in enumerate(front):
        if i:
            pts.append("%.1f,%.1f" % (X(m["total_cost"]), Y(front[i - 1]["avg_overall_quality"])))
        pts.append("%.1f,%.1f" % (X(m["total_cost"]), Y(m["avg_overall_quality"])))
    out.append('<polyline points="%s" fill="none" stroke="#222" stroke-width="1.5"/>' % " ".join(pts))

    offsets = {}
    for m in methods:
        n = m["routing_method"]
        cx, cy, col = X(m["total_cost"]), Y(m["avg_overall_quality"]), _COLORS[n]
        if m["kind"] == "baseline":
            out.append('<rect x="%.1f" y="%.1f" width="12" height="12" fill="%s"/>' % (cx - 6, cy - 6, col))
        else:
            out.append('<circle cx="%.1f" cy="%.1f" r="7" fill="%s"/>' % (cx, cy, col))
        key = (round(cx), round(cy))
        k = offsets.get(key, 0)
        offsets[key] = k + 1
        label = n + (" (selected)" if n == comp["selection"]["selected"] else "")
        out.append('<text x="%.1f" y="%.1f" fill="#222" stroke="white" stroke-width="4" '
                   'paint-order="stroke">%s</text>' % (cx + 11, cy - 9 - 14 * k, label))
    out.append('<text x="%d" y="%d" fill="#555">Square = single-model baseline, circle = router. '
               'Black line = best quality reachable at each cost.</text>' % (ml, H - 4))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def save_comparison(comp: Dict, report_path: str = REPORT_PATH, figure_path: str = FIGURE_PATH,
                    table_path: str = TABLE_PATH) -> None:
    for path, text in ((report_path, render_report(comp)), (figure_path, render_figure(comp)),
                       (table_path, render_table_csv(comp))):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


if __name__ == "__main__":
    comparison = build_comparison()
    save_comparison(comparison)
    print(render_report(comparison))
    print("Wrote %s, %s, %s" % (REPORT_PATH, FIGURE_PATH, TABLE_PATH))
