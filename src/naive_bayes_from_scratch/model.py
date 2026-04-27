"""Discrete Naive Bayes classifier with Laplace smoothing."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field


FeatureValue = int | str
ClassLabel = int | str


@dataclass
class DiscreteNaiveBayes:
    """Naive Bayes for categorical/discrete features.

    The implementation uses log-probabilities for numerical stability and
    Laplace smoothing for feature values that are rare or unseen in training.
    """

    alpha: float = 1.0
    classes_: list[ClassLabel] = field(default_factory=list)
    feature_values_: list[set[FeatureValue]] = field(default_factory=list)
    class_counts_: dict[ClassLabel, int] = field(default_factory=dict)
    feature_value_counts_: dict[ClassLabel, list[dict[FeatureValue, int]]] = field(default_factory=dict)
    n_features_: int = 0
    n_samples_: int = 0

    def fit(self, X: list[list[FeatureValue]], y: list[ClassLabel]) -> "DiscreteNaiveBayes":
        if not X:
            raise ValueError("X must contain at least one row")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        self.n_features_ = len(X[0])
        if any(len(row) != self.n_features_ for row in X):
            raise ValueError("All rows must have the same number of features")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")

        self.n_samples_ = len(y)
        self.classes_ = sorted(set(y))
        self.feature_values_ = [set(row[col] for row in X) for col in range(self.n_features_)]
        self.class_counts_ = {label: 0 for label in self.classes_}
        self.feature_value_counts_ = {
            label: [defaultdict(int) for _ in range(self.n_features_)] for label in self.classes_
        }

        for row, label in zip(X, y):
            self.class_counts_[label] += 1
            for col, value in enumerate(row):
                self.feature_value_counts_[label][col][value] += 1
        return self

    def predict(self, X: list[list[FeatureValue]]) -> list[ClassLabel]:
        return [self.predict_one(row) for row in X]

    def predict_one(self, row: list[FeatureValue]) -> ClassLabel:
        scores = self.predict_log_proba_one(row)
        return max(scores.items(), key=lambda item: item[1])[0]

    def predict_proba(self, X: list[list[FeatureValue]]) -> list[dict[ClassLabel, float]]:
        return [self.predict_proba_one(row) for row in X]

    def predict_proba_one(self, row: list[FeatureValue]) -> dict[ClassLabel, float]:
        log_scores = self.predict_log_proba_one(row)
        max_log = max(log_scores.values())
        exp_scores = {label: math.exp(score - max_log) for label, score in log_scores.items()}
        total = sum(exp_scores.values())
        return {label: value / total for label, value in exp_scores.items()}

    def predict_log_proba_one(self, row: list[FeatureValue]) -> dict[ClassLabel, float]:
        self._check_is_fit()
        if len(row) != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {len(row)}")

        scores: dict[ClassLabel, float] = {}
        n_classes = len(self.classes_)
        for label in self.classes_:
            class_count = self.class_counts_[label]
            prior = (class_count + self.alpha) / (self.n_samples_ + self.alpha * n_classes)
            score = math.log(prior)
            for col, value in enumerate(row):
                known_values = self.feature_values_[col] | {value}
                value_count = self.feature_value_counts_[label][col].get(value, 0)
                denominator = class_count + self.alpha * len(known_values)
                likelihood = (value_count + self.alpha) / denominator
                score += math.log(likelihood)
            scores[label] = score
        return scores

    def class_prior(self, label: ClassLabel) -> float:
        self._check_is_fit()
        n_classes = len(self.classes_)
        return (self.class_counts_[label] + self.alpha) / (self.n_samples_ + self.alpha * n_classes)

    def likelihood(self, label: ClassLabel, feature_index: int, value: FeatureValue) -> float:
        self._check_is_fit()
        class_count = self.class_counts_[label]
        known_values = self.feature_values_[feature_index] | {value}
        value_count = self.feature_value_counts_[label][feature_index].get(value, 0)
        return (value_count + self.alpha) / (class_count + self.alpha * len(known_values))

    def _check_is_fit(self) -> None:
        if not self.classes_:
            raise RuntimeError("Model must be fit before prediction")
