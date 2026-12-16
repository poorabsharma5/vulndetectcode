"""Calibration metrics: ECE, Brier, AUROC, reliability bins.

All operate on P(vulnerable) in [0,1] and binary labels {0,1}.
"""

from __future__ import annotations

import numpy as np


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean squared error of the probabilistic prediction."""
    probs = np.asarray(probs, float)
    labels = np.asarray(labels, float)
    return float(np.mean((probs - labels) ** 2))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width confidence bins).

    Confidence = max(p, 1-p); accuracy in a bin = fraction correctly classified
    at 0.5 threshold. Gap weighted by bin population.
    """
    probs = np.asarray(probs, float)
    labels = np.asarray(labels, int)
    conf = np.maximum(probs, 1 - probs)
    pred = (probs >= 0.5).astype(int)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(probs)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        total += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """AUROC of the score vs the binary label. None if only one class present."""
    labels = np.asarray(labels, int)
    if len(np.unique(labels)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, np.asarray(scores, float)))


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    """Return per-bin (mean_confidence, accuracy, count) for reliability plots."""
    probs = np.asarray(probs, float)
    labels = np.asarray(labels, int)
    pred = (probs >= 0.5).astype(int)
    correct = (pred == labels).astype(float)
    conf = np.maximum(probs, 1 - probs)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            out.append((float(conf[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return out
