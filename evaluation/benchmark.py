import argparse
import csv
import dataclasses
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from evaluation.dataset import load_validated_dataset
from evaluation.router_comparison import make_split
from evaluation.runner import METHODS, build_method_routers, evaluate_method
from models.base import CHEAP_MODEL, MODEL_NAMES, STRONG_MODEL, InvalidModelError, ModelResponse, Provider, ProviderError
from models.pricing import get_spec
from models.simulated import provider_from_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_PATH = os.path.join(ROOT, "reports", "routing_benchmark.md")
CSV_PATH = os.path.join(ROOT, "reports", "routing_benchmark.csv")
MEASURED_HEADING = "## Measured timing"
DEFAULT_SLOW_MS = 2000.0

CSV_COLUMNS = [
    "scenario", "routing_method", "total_requests", "successful_requests", "provider_errors",
    "error_rate", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "max_latency_ms",
    "total_cost", "avg_cost_per_request", "avg_quality", "pct_cheap_model", "pct_strong_model",
    "simulated_throughput_rps", "injected_failures", "failures_recorded_correctly",
]


@dataclass(frozen=True)
class FailureConfig:
    fail_models: Tuple[str, ...] = ()
    fail_requests: Tuple[int, ...] = ()
    slow_models: Tuple[str, ...] = ()
    slow_requests: Tuple[int, ...] = ()
    slow_extra_ms: float = DEFAULT_SLOW_MS

    def __post_init__(self):
        for name in self.fail_models + self.slow_models:
            if name not in MODEL_NAMES:
                raise InvalidModelError("Unknown model: %r" % (name,))
        for n in self.fail_requests + self.slow_requests:
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                raise ValueError("request numbers must be integers >= 1, got %r" % (n,))
        extra = self.slow_extra_ms
        if isinstance(extra, bool) or not isinstance(extra, (int, float)) or extra < 0 or math.isnan(extra):
            raise ValueError("slow_extra_ms must be a number >= 0")

    def describe(self) -> str:
        parts = []
        if self.fail_models:
            parts.append("all %s requests fail" % "/".join(self.fail_models))
        if self.fail_requests:
            parts.append("requests %s fail" % list(self.fail_requests))
        if self.slow_models:
            parts.append("%s responses +%g ms" % ("/".join(self.slow_models), self.slow_extra_ms))
        if self.slow_requests:
            parts.append("requests %s +%g ms" % (list(self.slow_requests), self.slow_extra_ms))
        return "; ".join(parts) or "no failures injected"


class FailureInjectingProvider(Provider):
    """Wraps a provider; request numbers count calls, starting at 1. Never falls back."""

    def __init__(self, inner: Provider, config: FailureConfig) -> None:
        self._inner = inner
        self._config = config
        self.request_count = 0
        self.injected_failures: List[Tuple[int, str]] = []

    def generate(self, prompt: str, model_name: str) -> ModelResponse:
        get_spec(model_name)
        c = self._config
        self.request_count += 1
        n = self.request_count
        if model_name in c.fail_models or n in c.fail_requests:
            self.injected_failures.append((n, model_name))
            raise ProviderError("injected failure for %s (request %d)" % (model_name, n))
        resp = self._inner.generate(prompt, model_name)
        if model_name in c.slow_models or n in c.slow_requests:
            resp = dataclasses.replace(resp, latency_ms=round(resp.latency_ms + c.slow_extra_ms, 3))
        return resp


DEMO_FAILURES = FailureConfig(fail_requests=(3, 8), slow_models=(CHEAP_MODEL,), slow_extra_ms=DEFAULT_SLOW_MS)
DEFAULT_SCENARIOS = [("baseline", FailureConfig()), ("injected", DEMO_FAILURES)]


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (same as numpy's default); None if empty."""
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def compute_metrics(records: List[Dict], injected: int = 0) -> Dict:
    n = len(records)
    ok = [r for r in records if r["error_status"] == "ok"]
    errors = n - len(ok)
    lat = [r["latency_ms"] for r in ok]
    total_cost = round(sum(r["estimated_cost"] for r in ok), 8)
    busy_s = sum(lat) / 1000.0
    recorded = all(
        r["answer"] == "" and r["estimated_cost"] == 0 and r["error_status"].startswith("error: ")
        for r in records if r["error_status"] != "ok"
    ) and errors == injected
    return {
        "total_requests": n,
        "successful_requests": len(ok),
        "provider_errors": errors,
        "error_rate": round(errors / float(n), 6) if n else 0.0,
        "avg_latency_ms": round(sum(lat) / len(lat), 3) if lat else None,
        "p50_latency_ms": percentile(lat, 50),
        "p95_latency_ms": percentile(lat, 95),
        "max_latency_ms": max(lat) if lat else None,
        "total_cost": total_cost,
        "avg_cost_per_request": round(total_cost / n, 8) if n else 0.0,
        "avg_quality": round(sum(r["overall_quality"] for r in records) / n, 6) if n else 0.0,
        "pct_cheap_model": round(100.0 * sum(r["selected_model"] == CHEAP_MODEL for r in records) / n, 2) if n else 0.0,
        "pct_strong_model": round(100.0 * sum(r["selected_model"] == STRONG_MODEL for r in records) / n, 2) if n else 0.0,
        "simulated_throughput_rps": round(len(ok) / busy_s, 3) if busy_s > 0 else None,
        "injected_failures": injected,
        "failures_recorded_correctly": bool(recorded),
    }


def run_benchmark(scenarios: Optional[List[Tuple[str, FailureConfig]]] = None,
                  provider: Optional[Provider] = None) -> Dict:
    """Run all five methods on the held-out questions for each scenario (default: baseline + demo)."""
    scenarios = list(DEFAULT_SCENARIOS if scenarios is None else scenarios)
    if not scenarios:
        raise ValueError("at least one scenario is required")
    names = [name for name, _ in scenarios]
    if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("scenario names must be unique non-empty strings")
    train, test = make_split()
    for name, cfg in scenarios:
        if not isinstance(cfg, FailureConfig):
            raise ValueError("scenario %r needs a FailureConfig" % name)
        for n in cfg.fail_requests + cfg.slow_requests:
            if n > len(test):
                raise ValueError("request number %d is out of range 1..%d" % (n, len(test)))
    inner = provider or provider_from_dataset(load_validated_dataset())
    routers = build_method_routers(train)
    split_of = {r["question_id"]: "eval" for r in test}

    result = {"n_requests_per_method": len(test), "scenarios": [], "measured": {}}
    for name, cfg in scenarios:
        methods, measured = [], {}
        for m in METHODS:
            wrapper = FailureInjectingProvider(inner, cfg)
            start = time.perf_counter()
            records = evaluate_method(m, routers[m], test, split_of, wrapper)
            wall = time.perf_counter() - start
            row = compute_metrics(records, len(wrapper.injected_failures))
            row["routing_method"] = m
            methods.append(row)
            measured[m] = {"wall_seconds": wall,
                           "requests_per_second": len(records) / wall if wall > 0 else None}
        result["scenarios"].append({"name": name, "failures": cfg.describe(), "methods": methods})
        result["measured"][name] = measured
    return result


def _num(v, fmt="%.1f"):
    return "n/a" if v is None else fmt % v


def render_report(result: Dict) -> str:
    L = ["# Routing Benchmark", "",
         "> **Simulated.** Latency and cost come from the deterministic simulated provider's formulas "
         "(`models/pricing.py`), failures are injected, and no real API is called. "
         "Numbers show how the routing pipeline behaves, not real provider speed or reliability.", "",
         "Requests: the %d held-out evaluation questions, once per method (request numbers 1-%d, in order). "
         "A failed request is recorded as an error with zero cost and zero quality; it is never retried or "
         "sent to another model (the routing policy has no fallback). Latency statistics use successful "
         "requests only; percentiles use linear interpolation. Average cost is total cost divided by all "
         "requests. Simulated throughput = successful requests / total simulated latency (sequential)."
         % (result["n_requests_per_method"], result["n_requests_per_method"]), ""]
    for sc in result["scenarios"]:
        L += ["## Scenario: %s" % sc["name"], "", "Failure settings: %s." % sc["failures"], "",
              "| Method | Req | OK | Errors | Error rate | Avg ms | p50 | p95 | Max | Total $ | $/req | Avg quality "
              "| % cheap | % strong | Sim. req/s | Failures recorded correctly |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in sc["methods"]:
            L.append("| %s | %d | %d | %d | %.3f | %s | %s | %s | %s | %.5f | %.6f | %.3f | %.1f | %.1f | %s | %s |" % (
                m["routing_method"], m["total_requests"], m["successful_requests"], m["provider_errors"],
                m["error_rate"], _num(m["avg_latency_ms"]), _num(m["p50_latency_ms"]), _num(m["p95_latency_ms"]),
                _num(m["max_latency_ms"]), m["total_cost"], m["avg_cost_per_request"], m["avg_quality"],
                m["pct_cheap_model"], m["pct_strong_model"], _num(m["simulated_throughput_rps"]),
                "yes (%d injected)" % m["injected_failures"] if m["failures_recorded_correctly"] else "NO"))
        L.append("")
    L += [MEASURED_HEADING + " (varies by machine and run; not part of reproducibility checks)", "",
          "Wall-clock time of the benchmark code itself with the simulated provider (no sleeping or network), "
          "so these figures say nothing about provider throughput.", "",
          "| Scenario | Method | Wall seconds | Requests/second |", "|---|---|---|---|"]
    for name, per in result["measured"].items():
        for m, v in per.items():
            L.append("| %s | %s | %.5f | %s |" % (name, m, v["wall_seconds"], _num(v["requests_per_second"], "%.0f")))
    return "\n".join(L) + "\n"


def render_csv(result: Dict) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    for sc in result["scenarios"]:
        for m in sc["methods"]:
            w.writerow(dict(m, scenario=sc["name"]))
    return buf.getvalue()


def save_benchmark(result: Dict, report_path: str = REPORT_PATH, csv_path: str = CSV_PATH) -> None:
    for path, text in ((report_path, render_report(result)), (csv_path, render_csv(result))):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


def _ints(text: str) -> Tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated integers, got %r" % text)


def main(argv: Optional[Sequence[str]] = None, out=None) -> int:
    out = out or sys.stdout
    p = argparse.ArgumentParser(prog="python -m evaluation.benchmark",
                                description="Benchmark all routing methods with the simulated provider.")
    p.add_argument("--fail-model", action="append", default=[], choices=MODEL_NAMES)
    p.add_argument("--fail-requests", type=_ints, default=())
    p.add_argument("--slow-model", action="append", default=[], choices=MODEL_NAMES)
    p.add_argument("--slow-requests", type=_ints, default=())
    p.add_argument("--slow-ms", type=float, default=DEFAULT_SLOW_MS)
    p.add_argument("--report", default=REPORT_PATH)
    p.add_argument("--csv", default=CSV_PATH)
    args = p.parse_args(argv)
    custom = args.fail_model or args.fail_requests or args.slow_model or args.slow_requests
    try:
        injected = FailureConfig(tuple(args.fail_model), tuple(args.fail_requests), tuple(args.slow_model),
                                 tuple(args.slow_requests), args.slow_ms) if custom else DEMO_FAILURES
        result = run_benchmark([("baseline", FailureConfig()), ("injected", injected)])
    except (ValueError, InvalidModelError) as exc:
        print("Error: %s" % exc, file=out)
        return 2
    save_benchmark(result, args.report, args.csv)
    print(render_report(result), file=out)
    print("Wrote %s and %s" % (args.report, args.csv), file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
