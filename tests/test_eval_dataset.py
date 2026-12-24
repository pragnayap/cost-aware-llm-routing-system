import hashlib
from collections import Counter

from evaluation.dataset import DATASET_PATH, FIELDS, load_dataset

# If this fails, the fixed dataset was modified. Only update the hash after a
# deliberate, reviewed change to data/eval_dataset.json.
EXPECTED_SHA256 = "a39ae1ef9afd8262268aa69d7d1602669adadf73ac3b8c14be98a5fb6991f4ae"


def test_dataset_file_unchanged():
    with open(DATASET_PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == EXPECTED_SHA256


def test_size_and_balance():
    rows = load_dataset()
    assert len(rows) == 45
    assert Counter(r["difficulty"] for r in rows) == {"easy": 15, "medium": 15, "hard": 15}


def test_schema_and_values():
    rows = load_dataset()
    for r in rows:
        assert list(r.keys()) == FIELDS
        assert r["question"].strip() and r["expected_answer"].strip()
        assert isinstance(r["required_information"], list) and r["required_information"]
        assert all(isinstance(x, str) and x.strip() for x in r["required_information"])
        assert r["acceptable_quality_level"] in {"high", "medium", "acceptable"}


def test_ids_and_questions_unique():
    rows = load_dataset()
    assert len({r["question_id"] for r in rows}) == 45
    assert len({r["question"] for r in rows}) == 45


def test_loading_is_deterministic():
    assert load_dataset() == load_dataset()


def test_validate_accepts_real_dataset():
    from evaluation.dataset import load_validated_dataset
    assert len(load_validated_dataset()) == 45


def test_validate_rejects_bad_data():
    import copy
    import pytest
    from evaluation.dataset import validate_dataset

    rows = load_dataset()

    missing = copy.deepcopy(rows)
    del missing[0]["expected_answer"]
    dup = copy.deepcopy(rows)
    dup[1]["question_id"] = dup[0]["question_id"]
    bad_diff = copy.deepcopy(rows)
    bad_diff[0]["difficulty"] = "impossible"
    unbalanced = copy.deepcopy(rows)[:-1]
    for bad in (missing, dup, bad_diff, unbalanced, []):
        with pytest.raises(ValueError):
            validate_dataset(bad)
