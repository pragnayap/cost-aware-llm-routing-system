import io

import pytest

from evaluation.benchmark import (
    CSV_PATH,
    DEFAULT_SCENARIOS,
    MEASURED_HEADING,
    REPORT_PATH,
    FailureConfig,
    FailureInjectingProvider,
    compute_metrics,
    main,
    percentile,
    render_csv,
    render_report,
    run_benchmark,
    save_benchmark,
)
from evaluation.dataset import load_validated_dataset
from evaluation.runner import METHODS
from models import CHEAP_MODEL, STRONG_MODEL, InvalidModelError, ModelResponse, Provider, ProviderError
from models.simulated import provider_from_dataset

BASE = ("baseline", FailureConfig())


class CountingProvider(Provider):
    def __init__(self, cost=0.01, latency=100.0):
        self.calls = []
        self.cost, self.latency = cost, latency

    def generate(self, prompt, model_name):
        self.calls.append(model_name)
        return ModelResponse("some answer", model_name, 10, 5, self.latency, self.cost)


@pytest.fixture(scope="module")
def default_result():
    return run_benchmark()


def scenario(result, name):
    return next(s for s in result["scenarios"] if s["name"] == name)


def method(result, scen, name):
    return next(m for m in scenario(result, scen)["methods"] if m["routing_method"] == name)


def test_all_five_methods_and_request_counts(default_result):
    assert default_result["n_requests_per_method"] == 15
    for sc in default_result["scenarios"]:
        assert [m["routing_method"] for m in sc["methods"]] == METHODS
        for m in sc["methods"]:
            assert m["total_requests"] == 15
            assert m["successful_requests"] + m["provider_errors"] == 15
            assert m["pct_cheap_model"] + m["pct_strong_model"] == pytest.approx(100.0)


def test_zero_failures(default_result):
    for m in scenario(default_result, "baseline")["methods"]:
        assert m["provider_errors"] == 0 and m["error_rate"] == 0.0
        assert m["successful_requests"] == 15
        assert m["injected_failures"] == 0 and m["failures_recorded_correctly"]
        assert m["avg_latency_ms"] > 0 and m["max_latency_ms"] >= m["p95_latency_ms"] >= m["p50_latency_ms"]
        assert m["simulated_throughput_rps"] > 0


def test_baseline_matches_step_8_eval_results(default_result):
    from evaluation.runner import run_evaluation, summarize
    ev = run_evaluation()
    for m in scenario(default_result, "baseline")["methods"]:
        s = summarize(ev["results"], m["routing_method"], "eval")
        assert m["total_cost"] == pytest.approx(s["total_cost"], abs=1e-7)
        assert m["avg_latency_ms"] == pytest.approx(s["avg_latency_ms"], abs=1e-3)
        assert m["avg_quality"] == pytest.approx(s["avg_overall_quality"], abs=1e-5)
        assert m["pct_strong_model"] == pytest.approx(s["pct_strong_model"], abs=0.01)


def test_injected_request_numbers(default_result):
    inj = scenario(default_result, "injected")
    assert "requests [3, 8] fail" in inj["failures"]
    for m in inj["methods"]:
        assert m["provider_errors"] == 2 and m["injected_failures"] == 2
        assert m["error_rate"] == pytest.approx(2 / 15.0, abs=1e-5)
        assert m["failures_recorded_correctly"]
        base = method(default_result, "baseline", m["routing_method"])
        assert m["total_cost"] < base["total_cost"] and m["avg_quality"] < base["avg_quality"]


def test_failures_on_exact_request_numbers():
    inner = CountingProvider()
    wrapper = FailureInjectingProvider(inner, FailureConfig(fail_requests=(2, 4)))
    outcomes = []
    for _ in range(5):
        try:
            wrapper.generate("q", CHEAP_MODEL)
            outcomes.append("ok")
        except ProviderError as exc:
            outcomes.append("fail")
            assert "injected failure" in str(exc)
    assert outcomes == ["ok", "fail", "ok", "fail", "ok"]
    assert wrapper.injected_failures == [(2, CHEAP_MODEL), (4, CHEAP_MODEL)]
    assert len(inner.calls) == 3 and wrapper.request_count == 5


def test_strong_model_failures_are_recorded_without_fallback():
    inner = CountingProvider()
    result = run_benchmark([("strong_down", FailureConfig(fail_models=(STRONG_MODEL,)))], provider=inner)
    by = {m["routing_method"]: m for m in result["scenarios"][0]["methods"]}
    assert by["strong_only"]["error_rate"] == 1.0 and by["strong_only"]["total_cost"] == 0
    assert by["strong_only"]["avg_latency_ms"] is None and by["strong_only"]["simulated_throughput_rps"] is None
    assert by["cheap_only"]["error_rate"] == 0.0
    for name in ("rule_based", "logistic_regression", "neural_network"):
        errors = by[name]["provider_errors"]
        assert errors == round(by[name]["pct_strong_model"] * 15 / 100.0)
        assert by[name]["failures_recorded_correctly"]
    # nothing was retried or rerouted: the inner provider only served the successful requests
    successes = sum(m["successful_requests"] for m in by.values())
    assert len(inner.calls) == successes
    assert STRONG_MODEL not in inner.calls


def test_cheap_model_failures():
    result = run_benchmark([("cheap_down", FailureConfig(fail_models=(CHEAP_MODEL,)))], provider=CountingProvider())
    by = {m["routing_method"]: m for m in result["scenarios"][0]["methods"]}
    assert by["cheap_only"]["error_rate"] == 1.0 and by["strong_only"]["error_rate"] == 0.0


def test_slow_responses_add_latency_but_not_cost():
    inner = CountingProvider(latency=100.0)
    cfg = FailureConfig(slow_models=(CHEAP_MODEL,), slow_requests=(1,), slow_extra_ms=500.0)
    w = FailureInjectingProvider(inner, cfg)
    assert w.generate("q", STRONG_MODEL).latency_ms == 600.0    # request 1 is slow
    assert w.generate("q", STRONG_MODEL).latency_ms == 100.0
    assert w.generate("q", CHEAP_MODEL).latency_ms == 600.0     # cheap is always slow
    assert w.generate("q", CHEAP_MODEL).estimated_cost == 0.01
    result = run_benchmark([BASE, ("slow", FailureConfig(slow_models=(CHEAP_MODEL,), slow_extra_ms=1000.0))])
    base, slow = result["scenarios"]
    b, s = base["methods"][0], slow["methods"][0]  # cheap_only
    assert s["avg_latency_ms"] == pytest.approx(b["avg_latency_ms"] + 1000.0, abs=1e-3)
    assert s["total_cost"] == b["total_cost"] and s["error_rate"] == 0
    assert slow["methods"][1]["avg_latency_ms"] == base["methods"][1]["avg_latency_ms"]  # strong_only unaffected


def test_cost_calculation_with_known_values():
    result = run_benchmark([("fixed", FailureConfig(fail_requests=(1, 2, 3)))], provider=CountingProvider(cost=0.01))
    for m in result["scenarios"][0]["methods"]:
        assert m["successful_requests"] == 12
        assert m["total_cost"] == pytest.approx(0.12)
        assert m["avg_cost_per_request"] == pytest.approx(0.12 / 15, abs=1e-7)
        assert m["avg_latency_ms"] == 100.0
        assert m["simulated_throughput_rps"] == pytest.approx(12 / (12 * 0.1), abs=1e-3)


def test_percentile_calculation():
    assert percentile([10, 20, 30, 40], 50) == 25.0
    assert percentile([10, 20, 30, 40], 95) == 38.5
    assert percentile([40, 10, 30, 20], 0) == 10 and percentile([40, 10, 30, 20], 100) == 40
    assert percentile([7], 95) == 7
    assert percentile(list(range(1, 102)), 95) == 96.0
    assert percentile([], 50) is None
    for bad in (-1, 101, None, "50", True):
        with pytest.raises(ValueError):
            percentile([1, 2], bad)


def test_compute_metrics_from_handmade_records():
    def rec(status, lat, cost, q, model):
        return {"error_status": status, "latency_ms": lat, "estimated_cost": cost,
                "overall_quality": q, "selected_model": model, "answer": "a" if status == "ok" else ""}
    records = [rec("ok", 100.0, 0.02, 1.0, STRONG_MODEL), rec("ok", 300.0, 0.04, 0.5, STRONG_MODEL),
               rec("ok", 200.0, 0.00, 0.0, CHEAP_MODEL), rec("error: x", 0.0, 0.0, 0.0, CHEAP_MODEL)]
    m = compute_metrics(records, injected=1)
    assert (m["total_requests"], m["successful_requests"], m["provider_errors"]) == (4, 3, 1)
    assert m["error_rate"] == 0.25
    assert (m["avg_latency_ms"], m["p50_latency_ms"], m["max_latency_ms"]) == (200.0, 200.0, 300.0)
    assert m["p95_latency_ms"] == 290.0
    assert m["total_cost"] == pytest.approx(0.06) and m["avg_cost_per_request"] == pytest.approx(0.015)
    assert m["avg_quality"] == pytest.approx(0.375)
    assert (m["pct_cheap_model"], m["pct_strong_model"]) == (50.0, 50.0)
    assert m["simulated_throughput_rps"] == pytest.approx(3 / 0.6, abs=1e-3)
    assert m["failures_recorded_correctly"] is True
    assert compute_metrics(records, injected=0)["failures_recorded_correctly"] is False  # mismatch is flagged


def test_non_timing_results_reproducible():
    a, b = run_benchmark(), run_benchmark()
    assert a["scenarios"] == b["scenarios"]
    assert render_csv(a) == render_csv(b)
    split = lambda r: render_report(r).split(MEASURED_HEADING)[0]
    assert split(a) == split(b)
    assert set(a["measured"]) == {"baseline", "injected"}
    assert all(v["wall_seconds"] >= 0 for per in a["measured"].values() for v in per.values())


def test_committed_files_match_current_code(tmp_path, default_result):
    report, csv_path = str(tmp_path / "r.md"), str(tmp_path / "r.csv")
    save_benchmark(default_result, report, csv_path)
    with open(csv_path, encoding="utf-8") as f, open(CSV_PATH, encoding="utf-8") as g:
        assert f.read() == g.read(), "run: python -m evaluation.benchmark"
    with open(report, encoding="utf-8") as f, open(REPORT_PATH, encoding="utf-8") as g:
        assert f.read().split(MEASURED_HEADING)[0] == g.read().split(MEASURED_HEADING)[0]
    text = render_report(default_result)
    for phrase in ["Simulated", "no fallback", "Failures recorded correctly", "never retried"]:
        assert phrase in text


def test_default_provider_is_simulated_and_makes_no_network_calls():
    assert [n for n, _ in DEFAULT_SCENARIOS] == ["baseline", "injected"]
    run_benchmark([BASE])  # the suite-wide socket guard would raise on any network use
    inner = provider_from_dataset(load_validated_dataset())
    assert run_benchmark([BASE], provider=inner)["scenarios"] == run_benchmark([BASE])["scenarios"]


@pytest.mark.parametrize("kwargs,exc", [
    ({"fail_models": ("gpt-4",)}, InvalidModelError),
    ({"slow_models": ("",)}, InvalidModelError),
    ({"fail_requests": (0,)}, ValueError),
    ({"fail_requests": (-2,)}, ValueError),
    ({"fail_requests": (True,)}, ValueError),
    ({"slow_requests": ("3",)}, ValueError),
    ({"slow_extra_ms": -1}, ValueError),
    ({"slow_extra_ms": float("nan")}, ValueError),
    ({"slow_extra_ms": "fast"}, ValueError),
])
def test_invalid_failure_settings(kwargs, exc):
    with pytest.raises(exc):
        FailureConfig(**kwargs)


def test_invalid_benchmark_settings():
    with pytest.raises(ValueError):
        run_benchmark([])
    with pytest.raises(ValueError):
        run_benchmark([BASE, ("baseline", FailureConfig())])
    with pytest.raises(ValueError):
        run_benchmark([("", FailureConfig())])
    with pytest.raises(ValueError):
        run_benchmark([("x", {"fail_models": []})])
    with pytest.raises(ValueError, match="out of range"):
        run_benchmark([("x", FailureConfig(fail_requests=(16,)))])
    with pytest.raises(InvalidModelError):
        FailureInjectingProvider(CountingProvider(), FailureConfig()).generate("q", "gpt-4")


def test_cli(tmp_path):
    report, csv_path = str(tmp_path / "r.md"), str(tmp_path / "r.csv")
    out = io.StringIO()
    code = main(["--fail-model", "strong_model", "--slow-requests", "2,4", "--slow-ms", "50",
                 "--report", report, "--csv", csv_path], out=out)
    assert code == 0 and "all strong_model requests fail" in out.getvalue()
    with open(csv_path, encoding="utf-8") as f:
        text = f.read()
    assert "baseline,cheap_only" in text and "injected,strong_only" in text
    out = io.StringIO()
    assert main(["--fail-requests", "99", "--report", report, "--csv", csv_path], out=out) == 2
    assert "out of range" in out.getvalue()
    with pytest.raises(SystemExit):
        main(["--fail-requests", "a,b"], out=io.StringIO())
    with pytest.raises(SystemExit):
        main(["--fail-model", "gpt-4"], out=io.StringIO())
