import filecmp
import re

import pytest

from evaluation.cost_quality import (
    DEFAULT_QUALITY_THRESHOLD,
    DEFAULT_WEIGHTS,
    FIGURE_PATH,
    REPORT_PATH,
    ROUTER_METHODS,
    TABLE_PATH,
    build_comparison,
    cost_quality_curve,
    render_figure,
    render_report,
    render_table_csv,
    save_comparison,
    select_router,
)
from evaluation.router_comparison import make_split
from evaluation.runner import METHODS, run_evaluation, summarize
from models import CHEAP_MODEL, STRONG_MODEL
from models.simulated import provider_from_dataset
from evaluation.dataset import load_validated_dataset


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

FIXED_TIMES = {m: 0.001 for m in METHODS}


@pytest.fixture(scope="module")
def evaluation():
    return run_evaluation()


@pytest.fixture(scope="module")
def comp(evaluation):
    return build_comparison(evaluation=evaluation, training_times=FIXED_TIMES)


def row(c, name):
    return next(m for m in c["methods"] if m["routing_method"] == name)


def synthetic(**overrides):
    """Hand-made method rows so selection logic can be tested exactly."""
    base = {
        "strong_only": dict(q=0.95, cost=1.00, lat=800.0, p=0),
        "cheap_only": dict(q=0.60, cost=0.05, lat=250.0, p=0),
        "rule_based": dict(q=0.90, cost=0.50, lat=500.0, p=2),
        "logistic_regression": dict(q=0.90, cost=0.50, lat=500.0, p=12),
        "neural_network": dict(q=0.90, cost=0.50, lat=500.0, p=100),
    }
    for k, v in overrides.items():
        base[k].update(v)
    return [{
        "routing_method": n, "kind": "router" if n in ROUTER_METHODS else "baseline",
        "avg_overall_quality": d["q"], "total_cost": d["cost"], "avg_latency_ms": d["lat"],
        "error_rate": d.get("err", 0.0), "n_parameters": d["p"],
    } for n, d in base.items()]


# ---- coverage and scope ----

def test_all_five_methods_compared(comp):
    assert [m["routing_method"] for m in comp["methods"]] == METHODS
    required = ["total_cost", "avg_correctness", "avg_relevance", "avg_completeness",
                "avg_overall_quality", "avg_latency_ms", "error_rate", "pct_strong_model",
                "n_parameters", "model_complexity", "training_time_seconds"]
    for m in comp["methods"]:
        for key in required:
            assert key in m
    # training time applies to routers only
    for m in comp["methods"]:
        assert (m["training_time_seconds"] is not None) == (m["kind"] == "router")
    assert {m["kind"] for m in comp["methods"]} == {"baseline", "router"}


def test_comparison_uses_only_held_out_questions(comp, evaluation):
    _, test = make_split()
    assert comp["scope"] == "eval"
    assert comp["n_eval_questions"] == 15
    assert comp["eval_question_ids"] == [r["question_id"] for r in test]
    for m in comp["methods"]:
        assert m["n_questions"] == 15 and m["scope"] == "eval"
        # equals a fresh summary restricted to eval rows, and is NOT the all-questions summary
        assert m["total_cost"] == summarize(evaluation["results"], m["routing_method"], "eval")["total_cost"]
        assert m["total_cost"] != summarize(evaluation["results"], m["routing_method"], "all")["total_cost"]


def test_values_recomputed_from_detail_rows(comp, evaluation):
    eval_ids = set(comp["eval_question_ids"])
    for m in comp["methods"]:
        rows = [r for r in evaluation["results"]
                if r["routing_method"] == m["routing_method"] and r["question_id"] in eval_ids]
        assert len(rows) == 15
        assert m["total_cost"] == pytest.approx(sum(r["estimated_cost"] for r in rows), abs=1e-7)
        assert m["avg_overall_quality"] == pytest.approx(sum(r["overall_quality"] for r in rows) / 15, abs=1e-5)
        assert m["avg_correctness"] == pytest.approx(sum(r["correctness"] for r in rows) / 15, abs=1e-5)
        assert m["avg_latency_ms"] == pytest.approx(sum(r["latency_ms"] for r in rows) / 15, abs=1e-5)
    strong = row(comp, "strong_only")["total_cost"]
    for m in comp["methods"]:
        assert m["cost_saved_vs_strong_pct"] == pytest.approx(100 * (1 - m["total_cost"] / strong), abs=0.01)
    assert row(comp, "strong_only")["pct_strong_model"] == 100.0
    assert row(comp, "cheap_only")["pct_strong_model"] == 0.0
    assert row(comp, "rule_based")["n_parameters"] == 2
    assert row(comp, "logistic_regression")["n_parameters"] == 12
    assert row(comp, "neural_network")["n_parameters"] == 105


def test_training_times_are_injectable_and_measured_otherwise(evaluation):
    c = build_comparison(evaluation=evaluation)  # measured
    for name in ROUTER_METHODS:
        assert row(c, name)["training_time_seconds"] > 0
    c2 = build_comparison(evaluation=evaluation, training_times={m: 9.5 for m in METHODS})
    assert row(c2, "neural_network")["training_time_seconds"] == 9.5


# ---- quality threshold behaviour ----

def test_threshold_gate_excludes_low_quality_routers():
    methods = synthetic(logistic_regression={"q": 0.80, "cost": 0.01})
    sel = select_router(methods, 0.85)
    assert "logistic_regression" not in [r["routing_method"] for r in sel["ranking"]]
    excl = {e["routing_method"]: e["reasons"] for e in sel["excluded"]}
    assert "below threshold" in excl["logistic_regression"][0]
    assert sel["selected"] != "logistic_regression"  # cheapest, but not good enough


def test_no_router_meets_threshold():
    sel = select_router(synthetic(), 0.99)
    assert sel["selected"] is None and sel["ranking"] == []
    assert len(sel["excluded"]) == 3


def test_threshold_changes_selection_on_real_results(comp):
    methods = comp["methods"]
    assert select_router(methods, 0.80)["selected"] == "logistic_regression"
    assert select_router(methods, 0.90)["selected"] == "rule_based"   # LR/NN fall below 0.90
    assert select_router(methods, 0.99)["selected"] is None
    for m in methods:
        assert m["meets_quality_threshold"] == (m["avg_overall_quality"] >= DEFAULT_QUALITY_THRESHOLD)


def test_failing_router_is_excluded_by_error_rate():
    sel = select_router(synthetic(rule_based={"err": 0.2, "cost": 0.01}), 0.5)
    assert "rule_based" in [e["routing_method"] for e in sel["excluded"]]
    assert sel["selected"] != "rule_based"


def test_invalid_threshold_and_weights():
    methods = synthetic()
    for bad in (-0.1, 1.1, "high", None, True):
        with pytest.raises(ValueError):
            select_router(methods, bad)
    with pytest.raises(ValueError):
        select_router(methods, 0.5, {"quality": 1.0})
    with pytest.raises(ValueError):
        select_router(methods, 0.5, {"quality": 0.5, "cost": 0.5, "latency": 0.5, "complexity": 0.5})
    with pytest.raises(ValueError):
        build_comparison(quality_threshold=2)


# ---- transparent selection ----

def test_selection_is_not_cost_alone():
    # LR is far cheapest but only slightly above the gate; quality-heavy weights must prefer rule_based
    methods = synthetic(logistic_regression={"q": 0.86, "cost": 0.05},
                        rule_based={"q": 0.95, "cost": 0.5})
    quality_heavy = {"quality": 0.8, "cost": 0.1, "latency": 0.05, "complexity": 0.05}
    assert select_router(methods, 0.85, quality_heavy)["selected"] == "rule_based"
    # and the default weights (cost 0.4) pick the cheaper one - proving weights decide, not a hidden rule
    assert select_router(methods, 0.85)["selected"] == "logistic_regression"


def test_utility_formula_is_transparent():
    methods = synthetic()
    sel = select_router(methods, 0.5)
    w = DEFAULT_WEIGHTS
    for r in sel["ranking"]:
        c = r["components"]
        assert r["utility"] == pytest.approx(sum(w[k] * c[k] for k in w), abs=1e-5)
    rb = next(r for r in sel["ranking"] if r["routing_method"] == "rule_based")
    assert rb["components"]["cost"] == pytest.approx(0.5)       # 1 - 0.5/1.0
    assert rb["components"]["latency"] == pytest.approx(1 - 500 / 800.0)
    assert rb["components"]["complexity"] == pytest.approx(1 - 2 / 100.0)
    assert rb["components"]["quality"] == 0.90


def test_ties_prefer_simpler_model():
    sel = select_router(synthetic(), 0.5)  # all three routers identical except parameters
    assert [r["routing_method"] for r in sel["ranking"]][0] == "rule_based"


def test_selected_router_explained_in_report(comp):
    text = render_report(comp)
    sel = comp["selection"]["selected"]
    assert sel in ROUTER_METHODS
    assert "**%s**" % sel in text
    for phrase in ["Selection rule", "Gate", "utility", "held-out evaluation questions only",
                   "Simulated results", "not real model performance"]:
        assert phrase in text
    assert comp["selection"]["rule"] in text
    # alternatives are shown, not hidden
    for name in ROUTER_METHODS:
        assert name in text


def test_selected_router_in_result_is_best_ranked_and_qualifying(comp):
    sel = comp["selection"]
    assert sel["selected"] == sel["ranking"][0]["routing_method"]
    q = row(comp, sel["selected"])["avg_overall_quality"]
    assert q >= comp["quality_threshold"]
    assert sel["ranking"] == sorted(sel["ranking"], key=lambda r: -r["utility"])


# ---- cost-quality curve ----

def test_curve_cost_saved_before_threshold(comp):
    curve = {p["threshold"]: p for p in comp["curve"]}
    assert curve[0.50]["cheapest_method"] == "cheap_only"
    assert curve[0.50]["cost_saved_pct"] == row(comp, "cheap_only")["cost_saved_vs_strong_pct"]
    assert curve[0.90]["cheapest_method"] == "rule_based"
    # higher thresholds can only cost the same or more (savings never increase)
    saved = [p["cost_saved_pct"] for p in comp["curve"] if p["cost_saved_pct"] is not None]
    assert saved == sorted(saved, reverse=True)


def test_curve_none_when_threshold_unreachable():
    curve = cost_quality_curve(synthetic(), [0.5, 0.97])
    assert curve[0]["cheapest_method"] == "cheap_only"
    assert curve[1]["cheapest_method"] is None and curve[1]["cost_saved_pct"] is None
    with pytest.raises(ValueError):
        cost_quality_curve(synthetic(), [1.5])


# ---- reproducibility and files ----

def test_reproducible(evaluation):
    a = build_comparison(evaluation=evaluation, training_times=FIXED_TIMES)
    b = build_comparison(training_times=FIXED_TIMES)  # fresh evaluation run
    assert a == b
    assert render_report(a) == render_report(b)
    assert render_figure(a) == render_figure(b)
    assert render_table_csv(a) == render_table_csv(b)


def test_saved_files_and_figure(tmp_path, comp):
    paths = [str(tmp_path / n) for n in ("r.md", "f.svg", "t.csv")]
    save_comparison(comp, *paths)
    svg = read(paths[1])
    assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
    for name in METHODS:
        assert name in svg
    assert "(selected)" in svg and "simulated" in svg
    import xml.dom.minidom
    xml.dom.minidom.parseString(svg)  # well-formed


def test_committed_reports_match_current_code(tmp_path, comp):
    paths = [str(tmp_path / n) for n in ("r.md", "f.svg", "t.csv")]
    save_comparison(comp, *paths)
    assert filecmp.cmp(paths[1], FIGURE_PATH, shallow=False), "run: python -m evaluation.cost_quality"
    assert filecmp.cmp(paths[2], TABLE_PATH, shallow=False), "run: python -m evaluation.cost_quality"
    # the markdown ends with the machine-dependent training-time section; compare everything before it
    marker = "## Training time"
    fresh = read(paths[0]).split(marker)[0]
    committed = read(REPORT_PATH).split(marker)[0]
    assert fresh == committed, "run: python -m evaluation.cost_quality"


def test_failures_change_comparison():
    provider = provider_from_dataset(load_validated_dataset(), failing_models=[STRONG_MODEL])
    c = build_comparison(evaluation=run_evaluation(provider=provider), training_times=FIXED_TIMES)
    assert row(c, "strong_only")["error_rate"] == 1.0
    assert row(c, "strong_only")["meets_quality_threshold"] is False
    assert row(c, "cheap_only")["error_rate"] == 0.0
