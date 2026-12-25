import csv

import pytest

from evaluation.dataset import load_dataset
from evaluation.manual_review import (
    COLUMNS,
    SEPARATOR,
    compare_with_automated,
    load_manual_reviews,
)
from evaluation.scoring import (
    QUALITY_THRESHOLDS,
    WEIGHTS,
    QualityScore,
    content_tokens,
    meets_quality_level,
    score_answer,
    score_row,
)

ROWS = {r["question_id"]: r for r in load_dataset()}
CAPITAL = ROWS["Q01"]           # "What is the capital of France?" -> Paris
TUPLE = ROWS["Q16"]             # list vs tuple
ACID = ROWS["Q39"]              # four required properties
SPEED = ROWS["Q18"]             # 72 km/h
ARITH = ROWS["Q05"]             # 96


def scores(s):
    return [s.correctness, s.relevance, s.completeness, s.overall]


def test_strong_answers():
    for row in (CAPITAL, TUPLE, ACID, SPEED):
        s = score_row(row, row["expected_answer"])
        assert s.correctness == 1.0
        assert s.relevance == 1.0
        assert s.overall >= 0.8
        assert meets_quality_level(s, "high")
    # a paraphrased full answer is also strong
    s = score_row(CAPITAL, "The capital of France is Paris.")
    assert s.overall == 1.0


def test_incomplete_answer_scores_lower_than_full():
    full = score_row(ACID, ACID["expected_answer"])
    partial = score_row(ACID, "Atomicity means all or nothing, and durability keeps committed data.")
    assert partial.completeness < full.completeness
    assert partial.correctness < full.correctness
    assert 0 < partial.completeness < 1
    assert partial.overall < full.overall


def test_incorrect_answer():
    s = score_row(CAPITAL, "The capital of France is Lyon.")
    assert s.correctness == 0.0
    assert s.completeness == 0.0
    assert 0 < s.relevance < 1   # on topic, but wrong
    assert s.overall < 0.2
    assert not meets_quality_level(s, "acceptable")


def test_wrong_number_is_incorrect():
    assert score_row(ARITH, "12 times 8 is 95.").correctness == 0.0
    assert score_row(ARITH, "12 times 8 is 96.").correctness == 1.0
    assert score_row(SPEED, "About 70 km/h.").correctness < score_row(SPEED, "72 km/h").correctness


def test_irrelevant_answer():
    s = score_row(CAPITAL, "I enjoy bananas and sunny weather at the beach.")
    assert s.correctness == 0.0
    assert s.relevance == 0.0
    assert s.completeness == 0.0
    assert s.overall == 0.0


def test_echoing_the_question_earns_little():
    for row in (CAPITAL, TUPLE, ACID):
        s = score_row(row, row["question"])
        assert s.correctness == 0.0
        assert s.overall < 0.4


@pytest.mark.parametrize("empty", ["", "   ", "\n\t "])
def test_empty_answers(empty):
    s = score_row(CAPITAL, empty)
    assert scores(s) == [0.0, 0.0, 0.0, 0.0]
    assert s.details == {"empty_answer": True}


def test_missing_required_information_is_reported():
    s = score_row(ACID, "Atomicity and consistency matter for transactions.")
    comp = s.details["completeness"]
    assert s.completeness < 1.0
    assert "isolation" in comp["missing"]
    assert "durability" in comp["missing"]
    assert "atomicity" not in comp["missing"]
    # completeness reflects the share of covered items
    full = score_row(ACID, ACID["expected_answer"])
    assert full.details["completeness"]["missing"] == []


def test_scores_stay_between_zero_and_one():
    answers = [
        "", "x", "Paris", "word " * 500, "!!!???", "12345 67890", ROWS["Q36"]["expected_answer"] * 5,
        "Completely unrelated text about football.",
    ]
    for row in ROWS.values():
        candidates = answers + [row["expected_answer"], row["question"]]
        for a in candidates:
            s = score_row(row, a)
            for v in scores(s):
                assert 0.0 <= v <= 1.0


def test_aggregate_is_transparent():
    s = score_row(TUPLE, "Lists are mutable but tuples are immutable.")
    assert isinstance(s, QualityScore)
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    expected = (WEIGHTS["correctness"] * s.correctness
                + WEIGHTS["relevance"] * s.relevance
                + WEIGHTS["completeness"] * s.completeness)
    assert s.overall == pytest.approx(expected, abs=1e-3)
    d = s.to_dict()
    for key in ["correctness", "relevance", "completeness", "overall", "details"]:
        assert key in d
    assert d["details"]["weights"] == WEIGHTS


def test_deterministic():
    answer = "Lists are mutable, tuples are not mutable."
    a = score_row(TUPLE, answer)
    for _ in range(3):
        assert score_row(TUPLE, answer) == a
    assert score_row(TUPLE, answer).to_dict() == a.to_dict()


def test_matching_ignores_case_punctuation_and_thousands_separators():
    assert score_row(CAPITAL, "PARIS!!!").correctness == 1.0
    assert content_tokens("Cost: $1,000.") == ["cost", "1000"]
    assert content_tokens("3/8") == ["3/8"]


def test_quality_levels():
    assert QUALITY_THRESHOLDS["high"] > QUALITY_THRESHOLDS["medium"] > QUALITY_THRESHOLDS["acceptable"]
    s = score_row(CAPITAL, "Paris")
    for level in QUALITY_THRESHOLDS:
        assert meets_quality_level(s, level)
    with pytest.raises(ValueError):
        meets_quality_level(s, "perfect")


def test_invalid_inputs():
    args = (CAPITAL["question"], CAPITAL["expected_answer"], CAPITAL["required_information"])
    with pytest.raises(TypeError):
        score_answer(*args, None)
    with pytest.raises(TypeError):
        score_answer(*args, 42)
    with pytest.raises(ValueError):
        score_answer("", args[1], args[2], "Paris")
    with pytest.raises(ValueError):
        score_answer(args[0], "  ", args[2], "Paris")
    with pytest.raises(ValueError):
        score_answer(args[0], args[1], [], "Paris")
    with pytest.raises(ValueError):
        score_answer(args[0], args[1], [""], "Paris")


def test_every_dataset_answer_beats_its_own_irrelevant_answers():
    rows = list(ROWS.values())
    for i, row in enumerate(rows):
        good = score_row(row, row["expected_answer"]).overall
        other = score_row(row, rows[(i + 7) % len(rows)]["expected_answer"]).overall
        assert good > other
        assert good >= QUALITY_THRESHOLDS["high"] - 0.05  # allows for wording mismatch


# ---- manual review sheet ----

def test_manual_review_template_is_valid_and_consistent_with_dataset():
    reviews = load_manual_reviews()
    assert 5 <= len(reviews) <= 15
    for r in reviews:
        row = ROWS[r["question_id"]]
        assert r["question"] == row["question"]
        assert r["expected_answer"] == row["expected_answer"]
        assert r["required_information"] == row["required_information"]
        assert r["difficulty"] == row["difficulty"]
    assert {r["difficulty"] for r in reviews} == {"easy", "medium", "hard"}
    # the committed template is blank: nothing pre-filled
    assert all(r[c] is None for r in reviews for c in
               ["human_correctness", "human_relevance", "human_completeness"])
    assert compare_with_automated(reviews)["reviewed_rows"] == 0


def _write_sheet(path, overrides):
    rows = load_manual_reviews()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for i, r in enumerate(rows):
            out = dict(r)
            out["required_information"] = SEPARATOR.join(r["required_information"])
            for c in ["human_correctness", "human_relevance", "human_completeness"]:
                out[c] = "" if r[c] is None else r[c]
            out.update(overrides.get(i, {}))
            w.writerow(out)


def test_manual_review_scores_validated(tmp_path):
    for bad in ("1.5", "-0.1", "abc"):
        path = str(tmp_path / ("bad_%s.csv" % bad))
        _write_sheet(path, {0: {"human_correctness": bad}})
        with pytest.raises(ValueError):
            load_manual_reviews(path)


def test_manual_review_comparison(tmp_path):
    path = str(tmp_path / "filled.csv")
    _write_sheet(path, {0: {
        "generated_answer": "Paris", "human_correctness": "1",
        "human_relevance": "1", "human_completeness": "1", "reviewer": "tester",
    }})
    result = compare_with_automated(load_manual_reviews(path))
    assert result["reviewed_rows"] == 1
    assert result["mean_abs_difference"] == {
        "correctness": 0.0, "relevance": 0.0, "completeness": 0.0}


def test_manual_review_rejects_wrong_columns(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_manual_reviews(str(path))
