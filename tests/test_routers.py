import pytest

from evaluation.dataset import load_validated_dataset
from evaluation.router_comparison import (
    LABELS,
    _prepare,
    compare_routers,
    evaluate_router,
    label_for,
    make_split,
)
from models.base import CHEAP_MODEL, STRONG_MODEL
from router.features import extract_features
from router.routers import (
    LogisticRegressionRouter,
    NeuralNetworkRouter,
    RuleBasedRouter,
    build_routers,
)

ROUTER_NAMES = ["rule_based", "logistic_regression", "neural_network"]


@pytest.fixture(scope="module")
def split():
    return make_split()


@pytest.fixture(scope="module")
def data(split):
    train, test = split
    return _prepare(train), _prepare(test)


@pytest.mark.parametrize("cls", [RuleBasedRouter, LogisticRegressionRouter, NeuralNetworkRouter])
def test_router_trains_and_predicts_valid_names(cls, data):
    (X_train, y_train), (X_test, _) = data
    router = cls().fit(X_train, y_train)
    preds = router.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(preds) <= {CHEAP_MODEL, STRONG_MODEL}
    assert router.n_parameters > 0


@pytest.mark.parametrize("cls", [RuleBasedRouter, LogisticRegressionRouter, NeuralNetworkRouter])
def test_predictions_deterministic(cls, data):
    (X_train, y_train), (X_test, _) = data
    a = cls().fit(X_train, y_train).predict(X_test)
    b = cls().fit(X_train, y_train).predict(X_test)
    assert a == b


def test_route_question_from_text(data):
    (X_train, y_train), _ = data
    for router in build_routers():
        router.fit(X_train, y_train)
        assert router.route_question("What is the capital of France?") in LABELS


@pytest.mark.parametrize("cls", [RuleBasedRouter, LogisticRegressionRouter, NeuralNetworkRouter])
def test_missing_or_invalid_features(cls, data):
    (X_train, y_train), _ = data
    router = cls().fit(X_train, y_train)
    incomplete = dict(X_train[0])
    del incomplete["word_count"]
    with pytest.raises(ValueError):
        router.predict([incomplete])
    with pytest.raises(ValueError):
        router.predict([])
    with pytest.raises(TypeError):
        router.predict(["not a feature dict"])
    with pytest.raises(TypeError):
        router.predict(None)
    with pytest.raises(ValueError):
        cls().fit([incomplete], [CHEAP_MODEL])


@pytest.mark.parametrize("cls", [LogisticRegressionRouter, NeuralNetworkRouter])
def test_bad_training_input(cls, data):
    (X_train, y_train), _ = data
    with pytest.raises(RuntimeError):
        cls().predict(X_train[:1])  # not fitted
    with pytest.raises(ValueError):
        cls().fit(X_train, y_train[:-1])  # length mismatch
    with pytest.raises(ValueError):
        cls().fit(X_train, ["gpt-4"] * len(X_train))  # invalid labels
    with pytest.raises(ValueError):
        cls().fit(X_train, [CHEAP_MODEL] * len(X_train))  # single class


def test_split_is_fixed_and_fair(split):
    train, test = split
    assert make_split() == split  # reproducible
    assert len(train) == 30 and len(test) == 15
    train_ids = {r["question_id"] for r in train}
    test_ids = {r["question_id"] for r in test}
    assert not train_ids & test_ids
    assert len(train_ids | test_ids) == 45
    # stratified: equal difficulty mix in eval
    assert sorted(r["difficulty"] for r in test).count("hard") == 5
    assert {label_for(r) for r in test} == {CHEAP_MODEL, STRONG_MODEL}


def test_comparison_contains_all_routers_with_same_split():
    comp = compare_routers()
    assert [r["router"] for r in comp["results"]] == ROUTER_NAMES
    assert comp["eval_question_ids"] == [r["question_id"] for r in make_split()[1]]
    for r in comp["results"]:
        assert r["n_eval"] == 15 and r["n_train"] == 30
        for key in ["accuracy", "precision", "recall", "confusion_matrix",
                    "training_time_seconds", "model_complexity",
                    "routed_counts", "routed_percentages"]:
            assert key in r
        assert 0.0 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["precision"] <= 1.0
        assert 0.0 <= r["recall"] <= 1.0
        assert r["training_time_seconds"] >= 0
        cm = r["confusion_matrix"]
        assert sum(sum(row) for row in cm) == 15
        assert sum(r["routed_counts"].values()) == 15
        assert sum(r["routed_percentages"].values()) == pytest.approx(100.0)
        # routed counts equal the confusion-matrix column sums
        assert r["routed_counts"][CHEAP_MODEL] == cm[0][0] + cm[1][0]
        assert r["routed_counts"][STRONG_MODEL] == cm[0][1] + cm[1][1]
        # accuracy equals the diagonal share
        assert r["accuracy"] == pytest.approx((cm[0][0] + cm[1][1]) / 15.0)
    assert "winner" not in comp


def test_comparison_metrics_deterministic():
    def strip_time(c):
        for r in c["results"]:
            r.pop("training_time_seconds")
        return c
    assert strip_time(compare_routers()) == strip_time(compare_routers())


def test_every_router_scored_on_identical_eval_rows(split):
    train, test = split
    seen = []
    for router in build_routers():
        res = evaluate_router(router, train, test)
        seen.append((res["n_eval"], sum(sum(r) for r in res["confusion_matrix"])))
    assert seen == [(15, 15)] * 3


def test_rule_based_requires_fit(data):
    (X_train, _), _ = data
    with pytest.raises(RuntimeError):
        RuleBasedRouter().predict(X_train[:1])


def test_rule_based_thresholds_ignore_evaluation_rows(split):
    train, test = split
    baseline = evaluate_router(RuleBasedRouter(), train, test)

    # Corrupt the evaluation rows: flip every difficulty and rewrite every question.
    flipped = {"easy": "hard", "medium": "hard", "hard": "easy"}
    altered = []
    for r in test:
        r2 = dict(r)
        r2["difficulty"] = flipped[r["difficulty"]]
        r2["question"] = "Explain " + r["question"] * 3
        altered.append(r2)

    r1, r2 = RuleBasedRouter(), RuleBasedRouter()
    res1 = evaluate_router(r1, train, test)
    res2 = evaluate_router(r2, train, altered)
    assert (r1.complexity_threshold, r1.word_threshold) == (
        r2.complexity_threshold, r2.word_threshold)
    assert res1["accuracy"] == baseline["accuracy"]  # unchanged baseline
    # The altered eval set changes the metrics but not the fitted behaviour
    probe = [extract_features(q) for q in [
        "What is the capital of France?",
        "Explain the CAP theorem and why partition tolerance forces a trade-off, briefly.",
    ]]
    assert r1.predict(probe) == r2.predict(probe)
    assert res2["confusion_matrix"] != res1["confusion_matrix"]


def test_rule_based_thresholds_depend_on_training_rows_only(split):
    train, _ = split
    X, y = _prepare(train)
    a = RuleBasedRouter().fit(X, y)
    b = RuleBasedRouter().fit(list(X), list(y))
    assert (a.complexity_threshold, a.word_threshold) == (b.complexity_threshold, b.word_threshold)
    # changing training labels does change the thresholds (they are learned)
    y_inverted = [CHEAP_MODEL if v == STRONG_MODEL else STRONG_MODEL for v in y]
    c = RuleBasedRouter().fit(X, y_inverted)
    assert (c.complexity_threshold, c.word_threshold) != (a.complexity_threshold, a.word_threshold)


def test_thresholds_not_computed_from_full_dataset():
    # The dataset is pinned, so this is stable: thresholds fit on the 30-row
    # training split differ from thresholds fit on all 45 rows.
    train, _ = make_split()
    full = RuleBasedRouter().fit(*_prepare(load_validated_dataset()))
    part = RuleBasedRouter().fit(*_prepare(train))
    assert part.complexity_threshold != full.complexity_threshold
