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

## Status

Initial structure only. Routing, API, and evaluation are not implemented yet.
