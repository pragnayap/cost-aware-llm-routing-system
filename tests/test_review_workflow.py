import csv
import hashlib
import io

import pytest

from evaluation.dataset import load_validated_dataset
from evaluation.manual_review import REVIEW_PATH, load_manual_reviews
from evaluation.review_workflow import (
    COMPLETED_COLUMNS,
    HUMAN_COLUMNS,
    compare_reviews,
    generate_review_file,
    human_overall,
    load_completed_reviews,
    main,
    pearson,
    spearman,
    validate_blank_sheet,
)
from evaluation.scoring import score_answer
from models import CHEAP_MODEL, STRONG_MODEL, ModelResponse, Provider, ProviderError
from models.simulated import provider_from_dataset

KEY = "sk-test-SECRET-123"
ROWS = {r["question_id"]: r for r in load_validated_dataset()}


class FakeProvider(Provider):
    def __init__(self, answers=None, fail_ids=()):
        self.answers = answers or {}
        self.fail = set(fail_ids)
        self.calls = []

    def generate(self, prompt, model_name):
        self.calls.append((prompt, model_name))
        qid = next(q for q, r in ROWS.items() if r["question"] == prompt)
        if qid in self.fail:
            raise ProviderError("boom")
        return ModelResponse(self.answers.get(qid, ROWS[qid]["expected_answer"]),
                             model_name, 1, 1, 1.0, 0.0)


class FakeClient:
    def __init__(self):
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(url)
        raise AssertionError("no real call expected")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rate(path, ratings):
    """ratings: {question_id: (correctness, relevance, completeness)} written into the file."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["question_id"] in ratings:
            for col, v in zip(HUMAN_COLUMNS, ratings[r["question_id"]]):
                r[col] = "" if v is None else str(v)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COMPLETED_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def completed(tmp_path):
    path = str(tmp_path / "completed.csv")
    generate_review_file(FakeProvider(), CHEAP_MODEL, output_path=path)
    return path


# ---- blank sheet ----

def test_blank_sheet_is_valid():
    rows = load_manual_reviews()
    validate_blank_sheet(rows)
    assert len(rows) == 9


def test_filled_or_unknown_sheet_rejected():
    rows = load_manual_reviews()
    rows[0]["generated_answer"] = "Paris"
    with pytest.raises(ValueError, match="not blank"):
        validate_blank_sheet(rows)
    rows = load_manual_reviews()
    rows[1]["human_correctness"] = 0.5
    with pytest.raises(ValueError, match="not blank"):
        validate_blank_sheet(rows)
    rows = load_manual_reviews()
    rows[0]["question_id"] = "Q99"
    with pytest.raises(ValueError, match="unknown"):
        validate_blank_sheet(rows)
    with pytest.raises(ValueError):
        validate_blank_sheet([])


def test_generate_leaves_blank_sheet_untouched(tmp_path):
    before = digest(REVIEW_PATH)
    generate_review_file(FakeProvider(), CHEAP_MODEL, output_path=str(tmp_path / "c.csv"))
    assert digest(REVIEW_PATH) == before


# ---- completed review loading ----

def test_generated_file_structure_and_auto_scores(completed):
    rows = load_completed_reviews(completed)
    assert len(rows) == 9
    for r in rows:
        src = ROWS[r["question_id"]]
        assert r["model_name"] == CHEAP_MODEL
        assert r["generated_answer"] == src["expected_answer"]
        assert all(r[c] is None for c in HUMAN_COLUMNS)
        expected = score_answer(src["question"], src["expected_answer"],
                                src["required_information"], r["generated_answer"])
        assert r["auto_correctness"] == expected.correctness
        assert r["auto_relevance"] == expected.relevance
        assert r["auto_completeness"] == expected.completeness
        assert r["auto_overall"] == expected.overall


def test_completed_loading_with_ratings(completed):
    rate(completed, {"Q01": (1, 1, 1), "Q05": (0.5, 0.5, 0)})
    rows = {r["question_id"]: r for r in load_completed_reviews(completed)}
    assert rows["Q05"]["human_correctness"] == 0.5 and rows["Q05"]["human_completeness"] == 0.0
    assert rows["Q16"]["human_correctness"] is None


def test_completed_loader_rejects_wrong_columns(tmp_path):
    with pytest.raises(ValueError, match="columns"):
        load_completed_reviews(REVIEW_PATH)  # the blank sheet lacks the extra columns


def test_existing_completed_file_is_not_overwritten(completed):
    rate(completed, {"Q01": (1, 1, 1)})
    with pytest.raises(FileExistsError):
        generate_review_file(FakeProvider(), CHEAP_MODEL, output_path=completed)
    assert load_completed_reviews(completed)[0]["human_correctness"] == 1.0
    generate_review_file(FakeProvider(), CHEAP_MODEL, output_path=completed, force=True)
    assert load_completed_reviews(completed)[0]["human_correctness"] is None


def test_provider_error_is_recorded_not_hidden(tmp_path):
    path = str(tmp_path / "c.csv")
    info = generate_review_file(FakeProvider(fail_ids=["Q05"]), CHEAP_MODEL, output_path=path)
    assert info["errors"] == 1
    row = next(r for r in load_completed_reviews(path) if r["question_id"] == "Q05")
    assert row["generated_answer"] == "" and "provider error: boom" in row["notes"]
    assert row["auto_overall"] is None
    assert compare_reviews(load_completed_reviews(path))["counts"]["no_answer"] == 1


# ---- missing and invalid ratings ----

def test_missing_ratings_are_reported_clearly(completed):
    rate(completed, {"Q01": (1, 1, 1), "Q05": (0.5, None, None)})
    result = compare_reviews(load_completed_reviews(completed))
    assert result["counts"] == {"total": 9, "reviewed": 1, "partially_rated": 1,
                                "unrated": 7, "no_answer": 0}
    assert result["overall"]["n"] == 1
    assert result["per_dimension"]["correctness"]["n"] == 2
    assert result["per_dimension"]["relevance"]["n"] == 1
    assert "at least 5" in result["overall"]["correlation_note"]


def test_no_ratings_at_all(completed):
    result = compare_reviews(load_completed_reviews(completed))
    assert result["rows"] == [] and result["overall"]["mean_abs_error"] is None
    code, text = run(["compare", "--input", completed])
    assert code == 0 and "No fully rated answers yet" in text and "n/a" in text


@pytest.mark.parametrize("bad", ["1.5", "-0.2", "abc", "nan", "inf"])
def test_invalid_rating_values_rejected(completed, bad):
    rate(completed, {"Q01": (bad, 1, 1)})
    with pytest.raises(ValueError, match="Q01"):
        load_completed_reviews(completed)


# ---- comparison maths ----

def test_human_vs_automatic_comparison_values(completed):
    rate(completed, {
        "Q01": (1, 1, 1), "Q05": (1, 1, 1), "Q09": (0.5, 1, 1),
        "Q16": (1, 1, 0), "Q19": (0, 0, 0),
    })
    result = compare_reviews(load_completed_reviews(completed))
    by_id = {r["question_id"]: r for r in result["rows"]}
    assert by_id["Q01"]["human_overall"] == 1.0 and by_id["Q01"]["difference"] == 0.0
    assert by_id["Q09"]["human_overall"] == pytest.approx(0.5 * 0.5 + 0.2 + 0.3)
    assert by_id["Q19"]["human_overall"] == 0.0
    diffs = [r["auto_overall"] - r["human_overall"] for r in result["rows"]]
    o = result["overall"]
    assert o["n"] == 5
    assert o["mean_abs_error"] == pytest.approx(sum(abs(d) for d in diffs) / 5, abs=1e-3)
    assert o["mean_signed_difference"] == pytest.approx(sum(diffs) / 5, abs=1e-3)
    assert result["per_dimension"]["correctness"]["mean_abs_error"] == pytest.approx((0 + 0 + 0.5 + 0 + 1) / 5)
    assert "not ground truth" in result["note"] and "final quality check" in result["note"]


def test_correlation_needs_enough_varied_ratings(tmp_path):
    path = str(tmp_path / "c.csv")
    answers = {"Q01": "Lyon", "Q05": "95", "Q09": "went", "Q16": "Lists are mutable"}
    generate_review_file(FakeProvider(answers), CHEAP_MODEL, output_path=path)
    rate(path, {q: (v, v, v) for q, v in
                {"Q01": 0, "Q05": 0, "Q09": 1, "Q16": 0.5, "Q19": 1, "Q23": 1}.items()})
    o = compare_reviews(load_completed_reviews(path))["overall"]
    assert o["n"] == 6 and o["correlation_note"] == ""
    assert -1.0 <= o["pearson"] <= 1.0 and -1.0 <= o["spearman"] <= 1.0
    assert o["pearson"] > 0 and o["spearman"] > 0  # automatic scores track the human ones here


def test_constant_scores_give_no_correlation(completed):
    rate(completed, {q: (1, 1, 1) for q in ["Q01", "Q05", "Q09", "Q16", "Q19"]})
    o = compare_reviews(load_completed_reviews(completed))["overall"]
    assert o["pearson"] is None and "do not vary" in o["correlation_note"]


def test_pearson_spearman_helpers():
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0
    assert pearson([1, 2, 3, 4], [8, 6, 4, 2]) == -1.0
    assert pearson([1, 1, 1], [1, 2, 3]) is None and pearson([1], [1]) is None
    assert spearman([1, 2, 3, 4], [1, 4, 9, 100]) == 1.0   # monotonic, not linear
    assert spearman([1, 2, 2, 4], [1, 2, 2, 4]) == 1.0     # ties handled
    assert human_overall({"human_correctness": 1, "human_relevance": 1, "human_completeness": None}) is None


# ---- command line ----

def run(argv, env=None, client=None, blank_path=REVIEW_PATH):
    out = io.StringIO()
    code = main(argv, env=env if env is not None else {}, client=client, out=out, blank_path=blank_path)
    return code, out.getvalue()


def test_mock_mode_is_reproducible(tmp_path):
    a, b = str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    for path in (a, b):
        code, text = run(["generate", "--output", path])
        assert code == 0 and "no network calls" in text
    assert digest(a) == digest(b)
    rows = load_completed_reviews(a)
    assert all(r["generated_answer"] for r in rows)
    expected = provider_from_dataset(load_validated_dataset())
    assert rows[0]["generated_answer"] == expected.generate(rows[0]["question"], CHEAP_MODEL).answer


def test_mock_mode_ignores_real_env_without_flag(tmp_path):
    client = FakeClient()
    env = {"LLM_MODE": "anthropic", "LLM_API_KEY": KEY}
    code, text = run(["generate", "--output", str(tmp_path / "c.csv")], env, client)
    assert code == 0 and "Mock mode" in text
    assert client.calls == [] and KEY not in text


def test_real_provider_refused_without_flag_and_without_config(tmp_path):
    client = FakeClient()
    code, text = run(["generate", "--real", "--output", str(tmp_path / "c.csv")],
                     {"LLM_MODE": "mock"}, client)
    assert code == 2 and "LLM_MODE=anthropic" in text and client.calls == []
    code, text = run(["generate", "--real", "--output", str(tmp_path / "c.csv")],
                     {"LLM_MODE": "anthropic"}, client)
    assert code == 2 and "LLM_API_KEY" in text and client.calls == []
    assert not (tmp_path / "c.csv").exists()


def test_real_flag_uses_the_real_provider_through_the_client(tmp_path):
    class OkClient:
        def __init__(self):
            self.calls = 0

        def post(self, url, headers=None, json=None, timeout=None):
            self.calls += 1

            class R:
                status_code = 200

                @staticmethod
                def json():
                    return {"content": [{"type": "text", "text": "Paris"}],
                            "usage": {"input_tokens": 5, "output_tokens": 1}}
            return R()

    client = OkClient()
    path = str(tmp_path / "c.csv")
    code, text = run(["generate", "--real", "--model", STRONG_MODEL, "--output", path],
                     {"LLM_MODE": "anthropic", "LLM_API_KEY": KEY}, client)
    assert code == 0 and client.calls == 9
    assert KEY not in text
    assert {r["model_name"] for r in load_completed_reviews(path)} == {STRONG_MODEL}
    with open(path, encoding="utf-8") as f:
        assert KEY not in f.read()


def test_cli_refuses_overwrite_and_reports_errors(tmp_path):
    path = str(tmp_path / "c.csv")
    assert run(["generate", "--output", path])[0] == 0
    code, text = run(["generate", "--output", path])
    assert code == 2 and "--force" in text
    assert run(["generate", "--output", path, "--force"])[0] == 0
    code, text = run(["compare", "--input", str(tmp_path / "missing.csv")])
    assert code == 2 and "Error" in text


def test_cli_compare_output(completed):
    rate(completed, {q: (1, 1, 1) for q in ["Q01", "Q05", "Q09", "Q16", "Q19"]})
    code, text = run(["compare", "--input", completed])
    assert code == 0
    assert "5 fully rated" in text and "Overall (n=5): mean abs error 0." in text
    assert "not ground truth" in text
