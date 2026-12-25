import csv
import filecmp

import pytest

from evaluation.dataset import load_validated_dataset
from evaluation.router_comparison import make_split
from evaluation.runner import (
    METHODS,
    RESULT_COLUMNS,
    RESULTS_PATH,
    SUMMARY_COLUMNS,
    SUMMARY_PATH,
    FixedModelRouter,
    build_method_routers,
    evaluate_method,
    run_evaluation,
    save_evaluation,
    summarize,
)
from evaluation.scoring import score_row
from models import CHEAP_MODEL, STRONG_MODEL, InvalidModelError, MockProvider
from models.pricing import calculate_cost, calculate_latency_ms, get_spec
from models.simulated import WRONG_ANSWER, provider_from_dataset
from router.routers import Router

ROWS = load_validated_dataset()
BY_ID = {r["question_id"]: r for r in ROWS}


@pytest.fixture(scope="module")
def evaluation():
    return run_evaluation()


def by_method(evaluation, method):
    return [r for r in evaluation["results"] if r["routing_method"] == method]


def test_all_five_methods_evaluated(evaluation):
    assert METHODS == ["cheap_only", "strong_only", "rule_based",
                       "logistic_regression", "neural_network"]
    assert len(evaluation["results"]) == 5 * 45
    for m in METHODS:
        assert len(by_method(evaluation, m)) == 45
    assert {s["routing_method"] for s in evaluation["summaries"]} == set(METHODS)
    assert {s["scope"] for s in evaluation["summaries"]} == {"all", "eval"}


def test_every_record_has_required_fields(evaluation):
    for r in evaluation["results"]:
        assert set(r) == set(RESULT_COLUMNS)


def test_identical_questions_for_every_method(evaluation):
    reference = [(r["question_id"], r["split"], r["difficulty"]) for r in by_method(evaluation, METHODS[0])]
    assert [q for q, _, _ in reference] == [r["question_id"] for r in ROWS]
    for m in METHODS[1:]:
        assert [(r["question_id"], r["split"], r["difficulty"]) for r in by_method(evaluation, m)] == reference
    train, test = make_split()
    split = {q: s for q, s, _ in reference}
    assert sum(1 for s in split.values() if s == "eval") == len(test) == 15
    assert all(split[r["question_id"]] == "eval" for r in test)


def test_fixed_baselines_use_one_model(evaluation):
    assert {r["selected_model"] for r in by_method(evaluation, "cheap_only")} == {CHEAP_MODEL}
    assert {r["selected_model"] for r in by_method(evaluation, "strong_only")} == {STRONG_MODEL}


def test_cost_and_latency_recorded(evaluation):
    for r in evaluation["results"]:
        assert r["error_status"] == "ok"
        spec = get_spec(r["selected_model"])
        assert r["estimated_input_tokens"] > 0 and r["estimated_output_tokens"] > 0
        assert r["estimated_cost"] == calculate_cost(
            spec, r["estimated_input_tokens"], r["estimated_output_tokens"])
        assert r["latency_ms"] == calculate_latency_ms(spec, r["estimated_output_tokens"])
        assert r["estimated_cost"] > 0 and r["latency_ms"] > 0
    cheap = summarize(evaluation["results"], "cheap_only")
    strong = summarize(evaluation["results"], "strong_only")
    assert strong["total_cost"] > cheap["total_cost"]
    assert strong["avg_latency_ms"] > cheap["avg_latency_ms"]


def test_quality_scores_match_the_recorded_answer(evaluation):
    for r in evaluation["results"]:
        s = score_row(BY_ID[r["question_id"]], r["answer"])
        assert (r["correctness"], r["relevance"], r["completeness"], r["overall_quality"]) == (
            s.correctness, s.relevance, s.completeness, s.overall)


def test_routing_decision_matches_selected_model(evaluation):
    for r in evaluation["results"]:
        assert r["routing_decision"] == "%s chose %s" % (r["routing_method"], r["selected_model"])


def test_summary_values_recomputable(evaluation):
    for method in METHODS:
        rows = by_method(evaluation, method)
        s = summarize(evaluation["results"], method)
        assert s["n_questions"] == 45
        assert s["total_cost"] == pytest.approx(sum(r["estimated_cost"] for r in rows), abs=1e-7)
        assert s["avg_correctness"] == pytest.approx(sum(r["correctness"] for r in rows) / 45, abs=1e-5)
        assert s["avg_relevance"] == pytest.approx(sum(r["relevance"] for r in rows) / 45, abs=1e-5)
        assert s["avg_completeness"] == pytest.approx(sum(r["completeness"] for r in rows) / 45, abs=1e-5)
        assert s["avg_overall_quality"] == pytest.approx(sum(r["overall_quality"] for r in rows) / 45, abs=1e-5)
        assert s["avg_latency_ms"] == pytest.approx(sum(r["latency_ms"] for r in rows) / 45, abs=1e-5)
        assert s["max_latency_ms"] == max(r["latency_ms"] for r in rows)
        assert s["error_rate"] == 0.0
        strong = sum(1 for r in rows if r["selected_model"] == STRONG_MODEL)
        assert s["pct_strong_model"] == pytest.approx(100.0 * strong / 45, abs=0.01)
    assert summarize(evaluation["results"], "cheap_only")["pct_strong_model"] == 0.0
    assert summarize(evaluation["results"], "strong_only")["pct_strong_model"] == 100.0
    assert summarize(evaluation["results"], "rule_based", "eval")["n_questions"] == 15


def test_deterministic_results_and_files(tmp_path):
    a, b = run_evaluation(), run_evaluation()
    assert a == b
    p = {k: str(tmp_path / (k + ".csv")) for k in ("r1", "s1", "r2", "s2")}
    save_evaluation(a, p["r1"], p["s1"])
    save_evaluation(b, p["r2"], p["s2"])
    assert filecmp.cmp(p["r1"], p["r2"], shallow=False)
    assert filecmp.cmp(p["s1"], p["s2"], shallow=False)


def test_saved_csv_structure(tmp_path, evaluation):
    rp, sp = str(tmp_path / "r.csv"), str(tmp_path / "s.csv")
    save_evaluation(evaluation, rp, sp)
    with open(rp, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == RESULT_COLUMNS
        assert len(list(reader)) == 225
    with open(sp, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == SUMMARY_COLUMNS
        assert len(list(reader)) == 10


def test_committed_report_files_match_current_code(tmp_path, evaluation):
    rp, sp = str(tmp_path / "r.csv"), str(tmp_path / "s.csv")
    save_evaluation(evaluation, rp, sp)
    assert filecmp.cmp(rp, RESULTS_PATH, shallow=False), "regenerate with: python -m evaluation.runner"
    assert filecmp.cmp(sp, SUMMARY_PATH, shallow=False), "regenerate with: python -m evaluation.runner"


def test_model_failures_are_recorded():
    ev = run_evaluation(provider=provider_from_dataset(ROWS, failing_models=[STRONG_MODEL]))
    strong_only = by_method(ev, "strong_only")
    assert all(r["error_status"].startswith("error:") for r in strong_only)
    assert all("strong_model" in r["error_status"] for r in strong_only)
    for r in strong_only:
        assert r["answer"] == ""
        assert (r["correctness"], r["overall_quality"], r["estimated_cost"], r["latency_ms"]) == (0, 0, 0, 0)
    s = summarize(ev["results"], "strong_only")
    assert s["error_rate"] == 1.0 and s["total_cost"] == 0 and s["avg_overall_quality"] == 0
    # cheap model unaffected
    assert summarize(ev["results"], "cheap_only")["error_rate"] == 0.0
    # routers fail only on the questions they sent to the strong model
    rb = by_method(ev, "rule_based")
    failed = {r["question_id"] for r in rb if r["error_status"] != "ok"}
    to_strong = {r["question_id"] for r in rb if r["selected_model"] == STRONG_MODEL}
    assert failed == to_strong and failed
    assert summarize(ev["results"], "rule_based")["error_rate"] == pytest.approx(len(failed) / 45.0, abs=1e-5)


def test_invalid_method_and_model_names():
    with pytest.raises(ValueError):
        run_evaluation(methods=["cheap_only", "magic_router"])
    with pytest.raises(InvalidModelError):
        FixedModelRouter("gpt-4")
    with pytest.raises(InvalidModelError):
        FixedModelRouter(None)

    class BadRouter(Router):
        name = "bad"

        def fit(self, f, l):
            return self

        def predict(self, f):
            return ["not_a_model" for _ in f]

        @property
        def n_parameters(self):
            return 0

    with pytest.raises(InvalidModelError):  # a programming error is not swallowed as a failure
        evaluate_method("bad", BadRouter(), ROWS[:2], {r["question_id"]: "eval" for r in ROWS},
                        provider_from_dataset(ROWS))


def test_method_subset_and_default_provider_is_mock():
    ev = run_evaluation(methods=["strong_only"])
    assert {r["routing_method"] for r in ev["results"]} == {"strong_only"}
    assert len(ev["results"]) == 45


def test_learned_routers_are_fit_on_training_split_only():
    train, _ = make_split()
    routers = build_method_routers(train)
    assert list(routers) == METHODS
    assert routers["rule_based"].complexity_threshold is not None


def test_simulated_provider_behaviour():
    p = provider_from_dataset(ROWS)
    q = ROWS[0]["question"]
    assert p.generate(q, CHEAP_MODEL) == p.generate(q, CHEAP_MODEL)
    # unknown prompts fall back to the plain placeholder answer
    assert p.generate("unknown prompt", CHEAP_MODEL) == MockProvider().generate("unknown prompt", CHEAP_MODEL)
    # on hard questions the strong model is better than the cheap one overall
    def mean_quality(model):
        hard = [r for r in ROWS if r["difficulty"] == "hard"]
        return sum(score_row(r, p.generate(r["question"], model).answer).overall for r in hard) / len(hard)
    assert mean_quality(STRONG_MODEL) > mean_quality(CHEAP_MODEL)
    answers = {p.generate(r["question"], CHEAP_MODEL).answer for r in ROWS}
    assert WRONG_ANSWER in answers  # the simulation does include failures
