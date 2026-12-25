import pytest

from evaluation.dataset import load_dataset
from router.features import (
    FEATURE_NAMES,
    QUESTION_TYPES,
    detect_question_type,
    extract_features,
    extract_vector,
    features_to_vector,
)

EXPECTED_NAMES = [
    "char_count", "word_count", "question_mark_count", "number_count",
    "complexity_score", "type_calculation", "type_comparison",
    "type_explanation", "type_definition", "type_factual", "type_other",
]


def test_feature_names_fixed():
    assert FEATURE_NAMES == EXPECTED_NAMES


def test_short_question():
    f = extract_features("Capital of France?")
    assert f["char_count"] == 18
    assert f["word_count"] == 3
    assert f["question_mark_count"] == 1
    assert f["number_count"] == 0


def test_long_question_scores_higher_complexity():
    short = extract_features("What is the capital of France?")
    long_q = extract_features(
        "Explain the bias-variance tradeoff, and why regularization affects it, "
        "when should a model be preferred over a simpler one?"
    )
    assert long_q["char_count"] > short["char_count"]
    assert long_q["word_count"] > short["word_count"]
    assert long_q["complexity_score"] > short["complexity_score"]


def test_numbers_counted():
    assert extract_features("What is 12 multiplied by 8?")["number_count"] == 2
    assert extract_features("Invest $1,000 at 5.5% for 3 years?")["number_count"] == 3
    assert extract_features("No digits here?")["number_count"] == 0


def test_punctuation():
    f = extract_features("Why? How? Really??")
    assert f["question_mark_count"] == 4
    assert extract_features("A statement.")["question_mark_count"] == 0
    # punctuation-only but non-empty input is accepted
    assert extract_features("???")["question_mark_count"] == 3


def test_whitespace_is_stripped():
    assert extract_features("  hello world?  ") == extract_features("hello world?")


@pytest.mark.parametrize("bad", ["", "   ", "\n\t "])
def test_empty_or_whitespace_rejected(bad):
    with pytest.raises(ValueError):
        extract_features(bad)


@pytest.mark.parametrize("bad", [None, 123, 4.5, ["a question"], b"bytes"])
def test_invalid_input_type_rejected(bad):
    with pytest.raises(TypeError):
        extract_features(bad)


def test_deterministic():
    q = "A train travels 180 km in 2.5 hours. What is its average speed?"
    assert extract_features(q) == extract_features(q)
    assert extract_vector(q) == extract_vector(q)


def test_consistent_order_and_vector():
    for q in ["Who wrote Hamlet?", "Explain TCP versus UDP, briefly.", "42?"]:
        f = extract_features(q)
        assert list(f.keys()) == FEATURE_NAMES
        assert len(extract_vector(q)) == len(FEATURE_NAMES)
    f = extract_features("What is 2 plus 2?")
    assert extract_vector("What is 2 plus 2?") == features_to_vector(f)
    # vector order follows FEATURE_NAMES even if the dict is shuffled
    shuffled = {k: f[k] for k in reversed(list(f))}
    assert features_to_vector(shuffled) == features_to_vector(f)


def test_features_to_vector_missing_feature():
    with pytest.raises(ValueError):
        features_to_vector({"char_count": 1})


def test_question_type_exactly_one_hot():
    for r in load_dataset():
        f = extract_features(r["question"])
        assert sum(f["type_" + t] for t in QUESTION_TYPES) == 1


@pytest.mark.parametrize("q,expected", [
    ("Who wrote Romeo and Juliet?", "factual"),
    ("What does CPU stand for?", "definition"),
    ("Explain what an API is.", "explanation"),
    ("What is the difference between TCP and UDP?", "comparison"),
    ("What is 12 multiplied by 8?", "calculation"),
    ("Tell me something", "other"),
])
def test_question_type_detection(q, expected):
    assert detect_question_type(q) == expected


def test_complexity_in_range_and_rises_with_difficulty():
    by_diff = {"easy": [], "medium": [], "hard": []}
    for r in load_dataset():
        score = extract_features(r["question"])["complexity_score"]
        assert 0.0 <= score <= 1.0
        by_diff[r["difficulty"]].append(score)
    mean = {d: sum(v) / len(v) for d, v in by_diff.items()}
    assert mean["easy"] < mean["medium"] < mean["hard"]
