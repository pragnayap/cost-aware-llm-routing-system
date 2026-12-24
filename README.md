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

## Status

Initial structure only. Routing, API, and evaluation are not implemented yet.
