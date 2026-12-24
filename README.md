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

## Status

Initial structure only. Routing, API, and evaluation are not implemented yet.
