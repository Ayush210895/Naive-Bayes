"""Small data utilities for discrete classification experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    features: list[list[int]]
    labels: list[int]
    feature_names: list[str]

    @property
    def rows(self) -> int:
        return len(self.labels)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def generate_binary_dataset(
    n_samples: int = 1000,
    n_features: int = 2,
    noise: float = 0.08,
    seed: int = 42,
) -> Dataset:
    """Generate a binary-feature classification dataset.

    The target is mostly the OR rule over the features, with configurable label
    noise. This mirrors the original assignment's discrete x1/x2 setup while
    still producing a meaningful train/test evaluation.
    """

    rng = random.Random(seed)
    features: list[list[int]] = []
    labels: list[int] = []
    for _ in range(n_samples):
        row = [rng.randint(0, 1) for _ in range(n_features)]
        label = 1 if any(row) else 0
        if rng.random() < noise:
            label = 1 - label
        features.append(row)
        labels.append(label)
    return Dataset(features=features, labels=labels, feature_names=[f"x{i + 1}" for i in range(n_features)])


def train_test_split(
    dataset: Dataset,
    test_size: float = 0.3,
    seed: int = 42,
) -> tuple[Dataset, Dataset]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    indices = list(range(dataset.rows))
    random.Random(seed).shuffle(indices)
    test_count = max(1, int(dataset.rows * test_size))
    test_indices = set(indices[:test_count])

    train_x: list[list[int]] = []
    train_y: list[int] = []
    test_x: list[list[int]] = []
    test_y: list[int] = []
    for idx, row in enumerate(dataset.features):
        if idx in test_indices:
            test_x.append(row)
            test_y.append(dataset.labels[idx])
        else:
            train_x.append(row)
            train_y.append(dataset.labels[idx])

    names = dataset.feature_names.copy()
    return Dataset(train_x, train_y, names), Dataset(test_x, test_y, names)
