# Cost-Aware LLM Routing System

A small, fully offline project that decides, per question, whether to send it to a **cheap** or a
**strong** LLM, then measures the cost, latency and answer quality of that decision. It compares
three routers (rule-based, logistic regression, small neural network) against two single-model
baselines, and exposes the result through a FastAPI service.

> **Important: simulated results are not real model benchmarks.** Everything in this repository runs
> in mock mode by default. Answers, quality, latency and prices come from a deterministic simulation
> with assumed success rates and placeholder prices. The numbers below show how the routing pipeline
> behaves, not how any real model performs or what it costs. The evaluation set is also tiny (45
> questions, 15 held out). See [Limitations](#limitations).

Stack: Python 3.9+, scikit-learn, FastAPI, Pytest (plus `httpx` and `python-dotenv`). There is no
database; SQLite is not used.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> F[router/features.py<br/>feature extraction]
    F --> R{Router<br/>rule / logistic / neural net<br/>or fixed model}
    R -->|cheap_model| P[Provider interface]
    R -->|strong_model| P
    P --> M[Simulated mock provider<br/>default]
    P -.->|only if LLM_MODE=anthropic| A[Anthropic provider]
    P --> S[evaluation/scoring.py<br/>correctness, relevance, completeness]
    S --> E[Evaluation, router selection,<br/>benchmark, manual review, API]
```

Routing code depends only on the `Provider` interface in `models/base.py`, so providers can be
swapped without touching routers or evaluation.

| Path | Purpose |
|---|---|
| `models/` | provider interface, deterministic mock and simulated providers, optional Anthropic provider, pricing, config, smoke test |
| `router/` | question feature extraction and the three routers |
| `evaluation/` | fixed dataset loader, scoring, router comparison, evaluation runner, cost-quality selection, benchmark, manual review |
| `api/` | FastAPI app (`main.py`) and request/response models (`schemas.py`) |
| `data/eval_dataset.json` | fixed 45-question evaluation set (15 easy, 15 medium, 15 hard) |
| `reports/` | committed, reproducible results (listed below) and the blank manual review sheet |
| `tests/` | Pytest suite |
| `.env.example` | environment variable template (`.env` itself is git-ignored) |

## Setup and mock-mode quick start

```bash
git clone <your-repo-url> && cd cost-aware-llm-routing-system
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env               # optional; LLM_MODE=mock is the default
python -m pytest -q                # all tests run offline
python -m evaluation.cost_quality  # regenerate the router selection report
```

Mock mode makes no network calls. Tests also block network access, so they cannot reach a real API.

## API

```bash
uvicorn api.main:app --reload      # http://127.0.0.1:8000, interactive docs at /docs
```

No authentication: keep it local.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, provider mode, `ready`, non-secret `detail` (never includes keys) |
| `POST /route` | `question` and optional `routing_method` give the selected model, answer, estimated cost, latency and token counts |
| `POST /score` | `question`, `answer`, optional `expected_answer` / `required_information` give correctness, relevance, completeness, overall |

Routing methods: `cheap_only`, `strong_only`, `rule_based`, `logistic_regression` (default),
`neural_network`.

```bash
curl -s localhost:8000/health
```
```json
{"status":"ok","provider_mode":"mock","ready":true,"detail":"ready","routing_methods":["cheap_only","strong_only","rule_based","logistic_regression","neural_network"],"default_routing_method":"logistic_regression"}
```

```bash
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"question": "What is the capital of France?"}'
```
```json
{"question":"What is the capital of France?","routing_method":"logistic_regression","selected_model":"cheap_model","answer":"Paris","estimated_cost":7e-6,"estimated_latency_ms":166.0,"estimated_input_tokens":8,"estimated_output_tokens":2,"provider_mode":"mock"}
```

```bash
curl -s localhost:8000/score -H 'content-type: application/json' \
  -d '{"question": "What is the capital of France?", "answer": "The capital is Paris.", "expected_answer": "Paris"}'
```
```json
{"correctness":1.0,"relevance":1.0,"completeness":1.0,"overall":1.0,"details":{"...":"matched and missing evidence"}}
```

An empty question returns `422 {"detail":"question must not be empty or whitespace-only"}`.
A provider failure returns 502 (no fallback to another model). A configuration problem such as a
missing API key leaves the service running with `ready: false` and makes `/route` return 503.
In mock mode, questions outside the evaluation dataset get a placeholder answer.

## Commands

| Command | What it does | Output |
|---|---|---|
| `python -m evaluation.router_comparison` | trains and compares the three routers on one fixed split | printed table |
| `python -m evaluation.runner` | runs all 45 questions through five methods | [eval_results.csv](reports/eval_results.csv), [eval_summary.csv](reports/eval_summary.csv) |
| `python -m evaluation.cost_quality` | held-out comparison and router selection | [router_selection_report.md](reports/router_selection_report.md), [cost_quality_curve.svg](reports/cost_quality_curve.svg), [router_comparison_eval.csv](reports/router_comparison_eval.csv) |
| `python -m evaluation.benchmark` | latency, cost and failure-injection benchmark | [routing_benchmark.md](reports/routing_benchmark.md), [routing_benchmark.csv](reports/routing_benchmark.csv) |
| `python -m evaluation.review_workflow generate` / `compare` | manual quality review (below) | `reports/manual_review_completed.csv` (created on demand; commit it only if you want to keep your ratings) |

Committed reports are deterministic; tests fail if they differ from freshly generated output
(except the clearly separated machine-dependent timing sections).

## How it works

- **Dataset:** [data/eval_dataset.json](data/eval_dataset.json) is fixed (its SHA-256 is pinned in a test). Each row has
  `question_id`, `question`, `difficulty`, `expected_answer`, `required_information` and
  `acceptable_quality_level`.
- **Features:** character, word, question-mark and number counts, a 0-1 complexity heuristic and a
  one-hot question type. Feature names and order are fixed for training and prediction.
- **Routers:** each predicts `cheap_model` or `strong_model`. Training label: **`hard` questions need the
  strong model; `easy` and `medium` use the cheap one** (a judgment call, `STRONG_DIFFICULTIES` in
  `evaluation/router_comparison.py`). One stratified split (seed 42): 30 train, 15 held-out. The
  rule-based thresholds are learned from the training split only; no router is tuned on held-out data.
- **Scoring:** deterministic and explainable, no LLM judge. Correctness (expected-answer recall),
  relevance (on-topic check) and completeness (required-information coverage) each 0-1;
  overall = 0.5 x correctness + 0.2 x relevance + 0.3 x completeness. Matching is lexical, so paraphrases
  can lose credit.
- **Simulated provider:** `models/simulated.py` answers fully correctly with an assumed probability that
  depends on model and difficulty (cheap 95% / 60% / 20%, strong 98% / 95% / 85% for easy / medium / hard),
  otherwise with an incomplete or off-topic answer. Prices in `models/pricing.py` are placeholders.
- **Failures:** a provider error is recorded as an error with zero quality and cost. The routing policy has
  no fallback, so a failed request is never silently sent to another model.

## Results (simulated, held-out 15 questions)

Source: [reports/router_selection_report.md](reports/router_selection_report.md). Quality is average overall score (0-1).

| Method | Total cost ($) | Correct. | Relev. | Compl. | Overall | Avg latency (ms) | Error rate | % to strong | Saved vs strong_only |
|---|---|---|---|---|---|---|---|---|---|
| cheap_only | 0.00047 | 0.776 | 0.800 | 0.652 | 0.743 | 278.0 | 0 | 0 | 95.5% |
| strong_only | 0.01042 | 1.000 | 1.000 | 0.859 | 0.958 | 861.7 | 0 | 100 | 0% |
| rule_based | 0.00568 | 1.000 | 1.000 | 0.859 | 0.958 | 558.7 | 0 | 40 | 45.5% |
| logistic_regression | 0.00336 | 0.909 | 0.933 | 0.770 | 0.872 | 433.3 | 0 | 20 | 67.8% |
| neural_network | 0.00336 | 0.909 | 0.933 | 0.770 | 0.872 | 433.3 | 0 | 20 | 67.8% |

**Router selection: `logistic_regression`.** Rule: only routers are candidates; a router must reach an
average quality of at least 0.85 with no errors; survivors are ranked by utility = 0.30 x quality +
0.40 x cost saving + 0.20 x latency saving + 0.10 x simplicity (savings relative to `strong_only`).
Logistic regression keeps about 91% of strong-only quality for 32% of its cost, with 12 parameters.
The neural network ties it on every metric but uses 105 parameters. **This choice is fragile:** at a
quality threshold of 0.90 or above, or with quality-heavy weights, `rule_based` wins instead (the report
includes the sensitivity table). The threshold and weights are my assumptions.

Benchmark ([report](reports/routing_benchmark.md)): with no failures every method succeeded on all 15
requests. In the demo failure scenario (requests 3 and 8 fail, cheap-model responses +2000 ms) every method
recorded exactly 2 errors (error rate 0.133), failures were counted correctly and none was retried.

## Manual quality review

Human review is the final quality check; automatic scores are a heuristic, not ground truth.
[reports/manual_review.csv](reports/manual_review.csv) is a blank 9-question sheet that is never modified.

```bash
python -m evaluation.review_workflow generate              # mock answers into reports/manual_review_completed.csv
python -m evaluation.review_workflow generate --real       # real answers; needs LLM_MODE=anthropic and a key
# fill human_correctness / human_relevance / human_completeness (0-1) in the completed file
python -m evaluation.review_workflow compare               # mean absolute error, Pearson and Spearman
```

Real API calls happen only with `--real`. `generate` will not overwrite an existing completed file
without `--force`. Correlations are reported once at least 5 answers are fully rated; with so few
ratings they are noisy.

## Optional real provider (Anthropic)

Mock mode is the default and the only mode used by tests and committed reports. To try a real provider:

1. Create an account at https://console.anthropic.com, add a small amount of credit, create an API key.
2. **Set a low monthly spend limit first** (billing or limits settings in the Console; menu names may
   change). Prepaid credit with auto-reload off is another cap.
3. Copy `.env.example` to `.env` (git-ignored) and set `LLM_MODE=anthropic` and `LLM_API_KEY=...`.
   Never commit the key or paste it into code, logs or chat. Optional: `LLM_CHEAP_MODEL`,
   `LLM_STRONG_MODEL`, `LLM_TIMEOUT_SECONDS`, `LLM_MAX_OUTPUT_TOKENS`.
4. Run one manual check: `python -m models.smoke_test --run` (without `--run` it makes no call).

If real mode is selected without a key, the CLI stops with a clear error and the API reports
`ready: false`. The key is never printed. Update the placeholder prices in `models/pricing.py` before
trusting any real cost figure. The request format has not been exercised against the live API in this
repository's tests (they use a fake HTTP client).

## Tests

```bash
python -m pytest -q -W error
```

266 tests pass (at the time of writing), including checks that mock mode and the test suite make no
network calls.

## Limitations

- **Simulated results are not real model benchmarks.** Quality comes from assumed success rates, latency
  from a fixed formula (no jitter, queueing or rate limits), and prices are placeholders.
- **Tiny evaluation set:** 45 hand-written questions, only 15 held out; one question moves a held-out
  average by several points, so differences between routers are indicative, not statistically established.
- **Label assumption:** "hard needs the strong model" is a choice; the routers learn that rule, not
  real model needs.
- **Lexical scoring:** correct paraphrases can lose credit, wrong answers using the right words can
  gain it, and several `required_information` phrases are worded differently from the expected answers.
- **Router selection** depends on the chosen threshold and weights.
- **Benchmark:** simulated throughput is sequential, not a concurrency test; measured timing sections are
  wall-clock time of local code only.
- **API:** no authentication, rate limiting or persistence; intended for local use.
- **Real provider:** not exercised against the live API here; it is optional and off by default.
