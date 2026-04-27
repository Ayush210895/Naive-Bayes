#!/usr/bin/env python3
"""Run a reproducible discrete Naive Bayes experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from naive_bayes_from_scratch import (
    DiscreteNaiveBayes,
    accuracy_score,
    generate_binary_dataset,
    precision_recall_f1,
    train_test_split,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/experiment_report.md")
    args = parser.parse_args()

    dataset = generate_binary_dataset(
        n_samples=args.samples,
        n_features=args.features,
        noise=args.noise,
        seed=args.seed,
    )
    train, test = train_test_split(dataset, test_size=0.3, seed=args.seed)
    model = DiscreteNaiveBayes(alpha=args.alpha).fit(train.features, train.labels)
    predictions = model.predict(test.features)
    prf = precision_recall_f1(test.labels, predictions)
    metrics = {
        "samples": dataset.rows,
        "features": dataset.n_features,
        "train_rows": train.rows,
        "test_rows": test.rows,
        "laplace_alpha": args.alpha,
        "accuracy": accuracy_score(test.labels, predictions),
        **prf,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(metrics, model), encoding="utf-8")
    print(args.output)


def render_report(metrics: dict[str, float | int], model: DiscreteNaiveBayes) -> str:
    lines = [
        "# Discrete Naive Bayes Experiment",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in metrics.items():
        display = f"{value:.4f}" if isinstance(value, float) else str(value)
        lines.append(f"| {key} | {display} |")

    lines.extend(["", "## Learned Class Priors", "", "| Class | Prior |", "| --- | ---: |"])
    for label in model.classes_:
        lines.append(f"| {label} | {model.class_prior(label):.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
