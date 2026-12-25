"""Three routers that choose cheap_model or strong_model from question features."""
from abc import ABC, abstractmethod
from typing import Dict, List, Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from models.base import CHEAP_MODEL, STRONG_MODEL
from router.features import FEATURE_NAMES, extract_features, features_to_vector

RANDOM_SEED = 42
FeatureDict = Dict[str, float]


def _to_matrix(features: Sequence[FeatureDict]) -> List[List[float]]:
    """Validate features and convert to rows in FEATURE_NAMES order."""
    if isinstance(features, dict) or isinstance(features, str) or features is None:
        raise TypeError("features must be a sequence of feature dicts")
    rows = []
    for f in features:
        if not isinstance(f, dict):
            raise TypeError("each item must be a feature dict")
        rows.append(features_to_vector(f))  # ValueError if a feature is missing
    if not rows:
        raise ValueError("no feature rows given")
    return rows


def _check_labels(labels: Sequence[str]) -> None:
    bad = [y for y in labels if y not in (CHEAP_MODEL, STRONG_MODEL)]
    if bad:
        raise ValueError("invalid labels: %r" % (bad[:3],))
    if len(set(labels)) < 2:
        raise ValueError("training labels must contain both models")


class Router(ABC):
    name = "router"

    @abstractmethod
    def fit(self, features: Sequence[FeatureDict], labels: Sequence[str]) -> "Router":
        ...

    @abstractmethod
    def predict(self, features: Sequence[FeatureDict]) -> List[str]:
        ...

    @property
    @abstractmethod
    def n_parameters(self) -> int:
        """Model complexity: number of learned weights or fixed rule parameters."""

    def complexity_description(self) -> str:
        return "%d parameters" % self.n_parameters

    def route_question(self, question: str) -> str:
        return self.predict([extract_features(question)])[0]


class RuleBasedRouter(Router):
    """Threshold rules whose thresholds are derived from the TRAINING data only.

    Strong model if complexity_score >= complexity_threshold
    or word_count >= word_threshold. fit() searches candidate thresholds
    (midpoints between observed training values) for the best training accuracy;
    ties break toward the lowest thresholds, so the result is deterministic.
    Evaluation rows are never seen by fit().
    """

    name = "rule_based"

    def __init__(self):
        self.complexity_threshold = None
        self.word_threshold = None

    @staticmethod
    def _candidates(values):
        uniq = sorted(set(values))
        mids = [(a + b) / 2.0 for a, b in zip(uniq[:-1], uniq[1:])]
        return mids + [float("inf")]  # inf = this rule never fires

    def fit(self, features, labels):
        _to_matrix(features)
        if len(features) != len(labels):
            raise ValueError("features and labels differ in length")
        _check_labels(labels)
        truth = [y == STRONG_MODEL for y in labels]
        comp = [f["complexity_score"] for f in features]
        words = [f["word_count"] for f in features]
        best = None
        for tc in self._candidates(comp):
            for tw in self._candidates(words):
                correct = sum(
                    ((c >= tc) or (w >= tw)) == t for c, w, t in zip(comp, words, truth)
                )
                if best is None or correct > best[0]:  # strict: lowest thresholds win ties
                    best = (correct, tc, tw)
        self.complexity_threshold, self.word_threshold = best[1], best[2]
        return self

    def predict(self, features):
        _to_matrix(features)
        if self.complexity_threshold is None:
            raise RuntimeError("router must be fit before predict")
        return [
            STRONG_MODEL
            if (f["complexity_score"] >= self.complexity_threshold
                or f["word_count"] >= self.word_threshold)
            else CHEAP_MODEL
            for f in features
        ]

    @property
    def n_parameters(self) -> int:
        return 2  # two thresholds, learned from training data only

    def complexity_description(self):
        return "2 thresholds (complexity_score, word_count) fit on training split only"


class _SklearnRouter(Router):
    def __init__(self):
        self._scaler = StandardScaler()
        self._clf = None
        self._fitted = False

    def _make_classifier(self):
        raise NotImplementedError

    def fit(self, features, labels):
        X = _to_matrix(features)
        if len(X) != len(labels):
            raise ValueError("features and labels differ in length")
        _check_labels(labels)
        y = [1 if label == STRONG_MODEL else 0 for label in labels]
        self._clf = self._make_classifier()
        self._clf.fit(self._scaler.fit_transform(X), y)
        self._fitted = True
        return self

    def predict(self, features):
        X = _to_matrix(features)
        if not self._fitted:
            raise RuntimeError("router must be fit before predict")
        preds = self._clf.predict(self._scaler.transform(X))
        return [STRONG_MODEL if p == 1 else CHEAP_MODEL for p in preds]


class LogisticRegressionRouter(_SklearnRouter):
    name = "logistic_regression"

    def _make_classifier(self):
        return LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)

    @property
    def n_parameters(self) -> int:
        return len(FEATURE_NAMES) + 1  # one weight per feature + intercept

    def complexity_description(self):
        return "%d parameters (linear: %d weights + intercept)" % (
            self.n_parameters, len(FEATURE_NAMES))


class NeuralNetworkRouter(_SklearnRouter):
    name = "neural_network"
    HIDDEN = (8,)

    def _make_classifier(self):
        # lbfgs is deterministic for a fixed seed and suits tiny datasets.
        return MLPClassifier(
            hidden_layer_sizes=self.HIDDEN, solver="lbfgs", alpha=1e-2,
            max_iter=2000, random_state=RANDOM_SEED,
        )

    @property
    def n_parameters(self) -> int:
        sizes = [len(FEATURE_NAMES)] + list(self.HIDDEN) + [1]
        return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))

    def complexity_description(self):
        return "%d parameters (MLP, hidden layers %s)" % (self.n_parameters, self.HIDDEN)


def build_routers() -> List[Router]:
    return [RuleBasedRouter(), LogisticRegressionRouter(), NeuralNetworkRouter()]
