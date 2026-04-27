# Naive Bayes From Scratch

A clean implementation of discrete Naive Bayes for categorical features, built from first principles with Laplace smoothing. The original notebook is preserved as `NaiveBayesGrp15.ipynb`; the repo now adds a reusable Python package, a reproducible experiment script, tests, and CI.

## Project Highlights

- Implements discrete/categorical Naive Bayes without scikit-learn.
- Supports any number of discrete input features, not only `x1` and `x2`.
- Uses log-probabilities for stable prediction.
- Includes Laplace smoothing for rare or unseen feature values.
- Generates a reproducible binary-feature experiment similar to the original assignment.
- Adds tests and GitHub Actions CI.

## Model

For each class `y`, the classifier estimates:

```text
P(y | x1, ..., xd) proportional to P(y) * product_i P(xi | y)
```

Laplace smoothing is applied as:

```text
P(xi = v | y) = (count(xi = v, y) + alpha) / (count(y) + alpha * K)
```

where `K` is the number of possible values for that feature.

## Current Result

The default experiment generates 1,000 binary-feature samples with light label noise and evaluates on a 30% test split.

| Metric | Value |
| --- | ---: |
| Samples | 1,000 |
| Features | 2 |
| Train rows | 700 |
| Test rows | 300 |
| Laplace alpha | 1.0000 |
| Accuracy | 0.9300 |
| Precision | 0.9409 |
| Recall | 0.9696 |
| F1 | 0.9550 |

The generated report is saved at `outputs/experiment_report.md`.

## Repository Structure

```text
.
|-- NaiveBayesGrp15.ipynb              # Original notebook
|-- src/naive_bayes_from_scratch/      # Reusable package
|-- scripts/run_experiment.py          # Reproducible experiment runner
|-- tests/                             # Unit tests
|-- outputs/experiment_report.md       # Generated metrics
|-- pyproject.toml                     # Package metadata
`-- .github/workflows/tests.yml        # CI
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python scripts/run_experiment.py
python -m unittest discover -s tests
```

## Example Usage

```python
from naive_bayes_from_scratch import DiscreteNaiveBayes

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 1]

model = DiscreteNaiveBayes(alpha=1.0).fit(X, y)
print(model.predict([[1, 1], [0, 0]]))
print(model.predict_proba_one([1, 0]))
```

## Why This Project Matters

This repo is part of a broader "ML from scratch" portfolio thread: it shows the mechanics of probabilistic classification clearly, without hiding the model behind a library call. It is intentionally small, readable, and testable.
