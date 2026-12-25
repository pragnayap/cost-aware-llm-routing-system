# Cost-Aware LLM Routing System

Routes each prompt to a cheaper or stronger LLM based on predicted difficulty.
Currently in **mock mode**: no real LLM provider or paid API is used.

Stack: Python 3.9+, scikit-learn, SQLite, FastAPI, Pytest.

## Structure

| Folder | Purpose |
|---|---|
| `router/` | Routing logic (difficulty classifier, policy) |
| `models/` | Model definitions / mock LLM clients and costs |
| `evaluation/` | Cost vs. quality evaluation |
| `data/` | Datasets and the SQLite database |
| `api/` | FastAPI app |
| `tests/` | Pytest tests |
| `reports/` | Generated reports |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Check

```bash
python -m pytest
```

Deactivate the environment with `deactivate`.

## Evaluation dataset

`data/eval_dataset.json` is a fixed set of 45 questions (15 easy, 15 medium, 15 hard).
It is never regenerated; `tests/test_eval_dataset.py` pins its SHA-256 hash.
Load it with `evaluation.dataset.load_dataset()`.

Fields: `question_id`, `question`, `difficulty`, `expected_answer`,
`required_information` (key facts a good answer must contain),
`acceptable_quality_level` (`high` for easy, `medium` for medium, `acceptable` for hard).

## Model interface (mock only)

`models/` defines a provider-agnostic interface: `Provider.generate(prompt, model_name)`
returns a `ModelResponse` (`answer`, `model_name`, `estimated_input_tokens`,
`estimated_output_tokens`, `latency_ms`, `estimated_cost`). Models are `cheap_model`
and `strong_model`. `MockProvider` is deterministic (same prompt + model = same result)
and makes no network calls. Get one with `models.get_provider("mock")`.

## Question features

`router/features.py` extracts deterministic features: `char_count`, `word_count`,
`question_mark_count`, `number_count`, `complexity_score` (0-1 heuristic), and a one-hot
question type (`calculation`, `comparison`, `explanation`, `definition`, `factual`,
`other`). `FEATURE_NAMES` fixes the order for training and prediction; use
`extract_vector(question)` to get a list in that order. Empty input raises `ValueError`,
non-string input raises `TypeError`. No embeddings are used.

## Router comparison

`router/routers.py` has three routers (`rule_based`, `logistic_regression`,
`neural_network`) that predict `cheap_model` or `strong_model` from question features.
`evaluation/router_comparison.py` trains them on one fixed stratified split (seed 42,
30 train / 15 eval, identical for all three routers) and reports accuracy, precision,
recall (positive class = `strong_model`), confusion matrix, training time, parameter
count, and routing counts. No winner is selected.

```bash
python -m evaluation.router_comparison
```

### Label assumption
The dataset has no "which model is needed" field, so the label is derived from
difficulty: **`hard` -> `strong_model`; `easy` and `medium` -> `cheap_model`.** This is
a judgment call, set by `STRONG_DIFFICULTIES` in `evaluation/router_comparison.py`.
Changing it changes every metric.

### Threshold selection (no evaluation leakage)
The rule-based router uses two thresholds (`complexity_score`, `word_count`). They are
**derived from the training split only**: `fit()` searches candidate thresholds for the
best training accuracy (ties go to the lowest thresholds, so it is deterministic).
Evaluation rows are never passed to `fit()`, and no router is tuned on evaluation labels
or features. `tests/test_routers.py` proves that rewriting every evaluation row leaves
the fitted thresholds and routing behaviour unchanged.

An earlier draft used hand-picked thresholds chosen after viewing the whole dataset,
including evaluation questions; that leakage has been removed.

### Limitations
- **Tiny evaluation set:** only 15 questions (5 hard). One question moves accuracy by
  about 6.7 points, so differences between routers of one or two questions are not
  statistically meaningful. Do not treat the results as a reliable ranking.
- **Why rule-based may differ from the learned models:** it has only 2 parameters on
  two very direct signals (answer length and a hand-built complexity score), so it can
  suit this small, hand-written dataset well and has little room to overfit. The
  logistic regression (12 parameters) and neural network (105 parameters) fit many more
  parameters to only 30 training rows, and the question-type features are noisy. Their
  predictions are also more conservative (they route fewer questions to the strong
  model). With this little data, a difference may reflect the particular split rather
  than a real quality gap.

## Answer quality scoring

`evaluation/scoring.py` scores an answer with deterministic, explainable rules (no LLM
judge). `score_row(row, answer)` returns separate `correctness`, `relevance` and
`completeness` scores (each 0-1), an `overall` score, and `details` showing the matched
and missing evidence.

- **correctness:** weighted recall of the expected answer's tokens (numbers count double;
  words copied from the question are ignored).
- **relevance:** 0.7 x topic-token hits + 0.3 x question-term overlap. Wrong but on-topic
  answers keep a little relevance; off-topic or empty answers get 0.
- **completeness:** mean coverage of the `required_information` items.
- **overall:** 0.5 x correctness + 0.2 x relevance + 0.3 x completeness. Minimum overall
  per `acceptable_quality_level`: high 0.8, medium 0.6, acceptable 0.4.

Limitations: matching is lexical, so correct paraphrases can lose credit and a wrong
answer that happens to use the right words can gain it. Several `required_information`
phrases are worded differently from `expected_answer`, so a perfect expected answer can
score below 1 on completeness (lowest overall for any expected answer: 0.81).

`reports/manual_review.csv` is a blank sheet of 9 selected questions. Paste an answer into
`generated_answer`, fill the `human_*` scores (0-1), then use
`evaluation.manual_review.compare_with_automated` to compare with the automatic scores.

## Cost and latency evaluation

`python -m evaluation.runner` sends all 45 questions through five methods
(`cheap_only`, `strong_only`, `rule_based`, `logistic_regression`, `neural_network`),
scores each answer, and writes `reports/eval_results.csv` (one row per question and
method) and `reports/eval_summary.csv` (per-method totals and averages). Mock mode is the
default; no real provider exists.

- **Simulated answers:** `models/simulated.py` returns answers whose quality depends on the
  model and difficulty (e.g. cheap model fully correct 95% / 60% / 20% of the time on
  easy / medium / hard; strong 98% / 95% / 85%), chosen deterministically per question.
  **These rates are assumptions, not measurements of any real model**, so results describe
  the simulation and the router pipeline, not real LLM quality or pricing.
- **Scopes:** each method is summarised over `all` 45 questions and over the 15 `eval`
  questions. The learned routers trained on the other 30, so `all` is partly in-sample;
  prefer `eval` for comparisons (and remember it is only 15 questions).
- **Failures:** a provider error is recorded in `error_status`, counted as zero quality,
  zero cost and zero latency, and shown in `error_rate`. Latency and cost averages use
  successful calls only. There is no fallback to another model.
- The CSV files are deterministic; a test fails if they differ from freshly generated
  output, so re-run the command after an intentional change.

## Router selection

`python -m evaluation.cost_quality` compares all five methods on the **held-out 15
questions only** and writes `reports/router_selection_report.md`,
`reports/cost_quality_curve.svg` and `reports/router_comparison_eval.csv`.

Selection rule (also printed in the report): only the three routers are candidates; a router
must reach the quality threshold (default 0.85 average overall quality, configurable via
`build_comparison(quality_threshold=...)`) with no errors; survivors are ranked by
utility = 0.30 x quality + 0.40 x cost saving + 0.20 x latency saving + 0.10 x simplicity
(savings relative to `strong_only`, simplicity relative to the most complex router).
Ties go to the simpler model. The report shows how the choice changes under other
weights and thresholds. The threshold and weights are judgment calls, and the results come
from the simulated provider, so they are not real model performance. Training times are
measured at run time and not used for selection.

## Optional real provider (Anthropic)

Mock mode is the default and the only mode used by tests and the evaluation reports.
A real provider is available behind the same `Provider` interface, but is never called
unless you explicitly run it.

**1. Create an account and key.** Sign up at https://console.anthropic.com, add a small
amount of credit, then create a key under *API keys*. Keys are shown once; copy it then.

**2. Set a low spending limit first.** In the Console, open the billing/limits settings
(*Settings -> Limits*; menu names may change) and set a low monthly spend limit, for
example $5, before you create any key. Prepaid credit with auto-reload turned off is
another safe cap. Check usage in the Console after your first calls.

**3. Store the key locally.** Copy `.env.example` to `.env` (already git-ignored) and set:

```
LLM_MODE=anthropic
LLM_API_KEY=your-key-here
```

Optional: `LLM_CHEAP_MODEL`, `LLM_STRONG_MODEL` (defaults `claude-haiku-5-5` and
`claude-sonnet-5-5`), `LLM_TIMEOUT_SECONDS` (default 30), `LLM_MAX_OUTPUT_TOKENS`
(default 300). Never commit `.env` or paste the key into code, logs or chat. If
`LLM_MODE=anthropic` and the key is missing, the app stops with a clear error. The key is
never printed.

**4. Run one manual check.**

```bash
python -m models.smoke_test            # makes no call, prints usage
python -m models.smoke_test --run      # one real request with the cheap model
python -m models.smoke_test --run --model strong_model --prompt "What is 2 + 2?"
```

To use the provider in code: `models.provider_from_env()` returns the mock provider unless
`LLM_MODE=anthropic`.

Notes: `estimated_cost` still uses the placeholder prices in `models/pricing.py`, so update
them to your real model prices before trusting cost figures. Latency is measured wall-clock
time and token counts come from the API response. Tests block network access and use a fake
HTTP client.

## Manual quality review

Human review is the final quality check. The automatic scores are a lexical heuristic, not
ground truth; this workflow shows where they agree or disagree with a person.

`reports/manual_review.csv` is the **blank** 9-question sheet and is never modified.

```bash
# 1. Write answers to a separate file (mock mode: simulated answers, no network)
python -m evaluation.review_workflow generate

# optional: real answers. Needs LLM_MODE=anthropic and LLM_API_KEY in .env (see above)
python -m evaluation.review_workflow generate --real --model cheap_model

# 2. Open reports/manual_review_completed.csv and fill human_correctness,
#    human_relevance, human_completeness (0 to 1) for each answer; add reviewer and notes.
#    Auto scores are already in the auto_* columns.

# 3. Compare human and automatic scores
python -m evaluation.review_workflow compare
```

- Real API calls happen only with `--real`; without it the command always uses mock mode,
  even if `.env` selects the real provider. Provider errors are written to the `notes`
  column. The API key is never printed or written.
- `generate` refuses to overwrite an existing completed file (it may hold your ratings)
  unless you pass `--force`.
- Human overall = 0.5 x correctness + 0.2 x relevance + 0.3 x completeness, the same
  weights as the automatic overall score.
- `compare` reports the number of fully rated, partially rated, unrated and answerless rows,
  per-answer differences, mean absolute error, mean signed difference (auto minus human),
  and Pearson and Spearman correlation once at least 5 answers are fully rated.
  Partially rated rows are excluded from the overall comparison.
- With only a handful of ratings these statistics are noisy. A low error means the scorer
  agrees with you on these answers, not that either is correct.

## Routing benchmark

```bash
python -m evaluation.benchmark
python -m evaluation.benchmark --fail-model strong_model --slow-requests 2,4 --slow-ms 1500
```

Runs all five methods on the 15 held-out questions with the deterministic simulated provider
(never a real API) in a `baseline` scenario and an `injected` failure scenario, and writes
`reports/routing_benchmark.md` and `reports/routing_benchmark.csv`. Options: `--fail-model`
(repeatable), `--fail-requests 3,8`, `--slow-model`, `--slow-requests`, `--slow-ms`. Request
numbers count each method's requests from 1.

Reported per method: requests, successes, provider errors, error rate, average / p50 / p95 /
maximum latency, total and per-request cost, average quality, share routed to each model, and
simulated throughput. Failed requests are recorded as errors with zero cost and quality and are
never retried or sent to another model (the routing policy has no fallback); a "failures
recorded correctly" column checks that every injected failure appears as exactly one recorded
error.

Limitations:
- Latency is simulated: a fixed formula (base time + time per output token), plus any injected
  slowdown. It has no jitter, queueing, rate limits or network effects, so p50/p95 reflect
  answer length and model choice only, and 15 requests make percentiles coarse.
- Simulated throughput assumes requests run one after another. It is not a concurrency test.
- The "Measured timing" section is real wall-clock time of the benchmark code and varies
  between runs; it says nothing about provider speed. Only the deterministic sections are
  compared in tests.
- Real-provider latency and reliability must be measured separately, with the real provider.

## API

```bash
source .venv/bin/activate
uvicorn api.main:app --reload        # http://127.0.0.1:8000, interactive docs at /docs
```

Mock mode is the default: answers come from the deterministic simulated provider and no
network calls are made. Questions outside the evaluation dataset get a placeholder answer.
The real provider is used only when `LLM_MODE=anthropic` and `LLM_API_KEY` are set in `.env`
(see "Optional real provider"). There is no authentication, so keep the service local.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, provider mode, `ready`, and a non-secret `detail` message |
| `POST /route` | `{"question": "...", "routing_method": "rule_based"}` (method optional) returns the selected model, answer, estimated cost, latency and token counts |
| `POST /score` | `{"question", "answer", "expected_answer"?, "required_information"?}` returns correctness, relevance, completeness, overall and the scoring details |

```bash
curl -s localhost:8000/route -H 'content-type: application/json' \
  -d '{"question": "What is the capital of France?"}'
```

- Routing methods: `cheap_only`, `strong_only`, `rule_based`, `logistic_regression`,
  `neural_network`. The default is `logistic_regression`, the router selected in the
  (simulated) step 8 comparison; routers are trained on the 30-question training split at
  startup.
- `/score` needs an expected answer: pass `expected_answer` (`required_information` defaults to
  that answer), or send a question from the fixed dataset and its stored fields are used.
- Errors: empty or invalid input and unknown methods return 422 with a clear message; a provider
  failure returns 502 (no fallback to another model); a configuration problem (for example a
  missing API key) leaves the service running with `ready: false` and makes `/route` return 503.
  `/health` never includes secrets.

## Status

Initial structure only. Routing, API, and evaluation are not implemented yet.
