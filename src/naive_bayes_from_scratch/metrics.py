"""Evaluation metrics implemented without external dependencies."""

from __future__ import annotations


def accuracy_score(y_true: list[int | str], y_pred: list[int | str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("Inputs must have the same length")
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def confusion_matrix(y_true: list[int | str], y_pred: list[int | str]) -> dict[str, int]:
    if len(y_true) != len(y_pred):
        raise ValueError("Inputs must have the same length")
    tp = sum(true == 1 and pred == 1 for true, pred in zip(y_true, y_pred))
    tn = sum(true == 0 and pred == 0 for true, pred in zip(y_true, y_pred))
    fp = sum(true == 0 and pred == 1 for true, pred in zip(y_true, y_pred))
    fn = sum(true == 1 and pred == 0 for true, pred in zip(y_true, y_pred))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def precision_recall_f1(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred)
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
    recall = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
