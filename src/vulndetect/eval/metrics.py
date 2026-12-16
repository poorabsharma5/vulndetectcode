"""Detection metrics: F1 / precision / recall / FPR / VD-S / pairwise accuracy.

Operates on lists of :class:`DetectionResult`. Unparseable predictions are not
silently dropped: ``coverage`` reports the parse rate and a ``strict`` view
counts an unparsed prediction as wrong, so a model cannot game the score by
refusing to answer.

Bootstrap CIs are provided (percentile method) since the briefing asks for
intervals + effect sizes over bare p-values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np

from ..detect.runner import DetectionResult
from .stats import pair_up


@dataclass
class DetectionMetrics:
    model: str
    n: int
    n_parsed: int
    coverage: float          # parsed / n
    precision: float
    recall: float
    f1: float
    fpr: float
    accuracy: float
    vd_s: float | None       # FNR at FPR <= target (needs confidences)
    pairwise_acc: float | None
    n_pairs: int

    def as_dict(self) -> dict:
        return asdict(self)


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return tp, fp, tn, fn


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp, fp, tn, fn = _counts(y_true, y_pred)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fpr = _safe_div(fp, fp + tn)
    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "accuracy": accuracy,
    }


def vd_score(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.005) -> float | None:
    """VD-S = false-negative rate at the strictest threshold with FPR <= target.

    Sweeps candidate thresholds over observed scores. Returns None if there are
    no negatives to bound FPR. With few negatives (smoke data) this is coarse —
    it is meaningful on the full PrimeVul negative pool.
    """
    neg = scores[y_true == 0]
    pos = scores[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return None
    best_fnr: float | None = None
    for thr in np.unique(np.concatenate([scores, [1.0001]])):
        fpr = float(np.mean(neg >= thr))
        if fpr <= target_fpr:
            fnr = float(np.mean(pos < thr))
            best_fnr = fnr if best_fnr is None else min(best_fnr, fnr)
    return best_fnr


def pairwise_accuracy(results: Sequence[DetectionResult]) -> tuple[float | None, int]:
    """Fraction of (vuln, patched) pairs where BOTH are predicted correctly.

    Prefers explicit ``pair_id`` + ``variant`` carried on each result (PrimeVul
    paired data). Falls back to the ``-vuln`` / ``-patched`` id-suffix heuristic
    used by the smoke set when pair fields are absent.
    """
    # pair_id is the fixing commit, which can hold several pairs: match in source order.
    complete = pair_up(results, key=lambda r: (r.pair_id, r.variant))
    if not complete:  # fallback: smoke-style id suffixes
        def suffix_key(r: DetectionResult):
            for suffix, variant in (("-vuln", "vulnerable"), ("-patched", "patched")):
                if r.sample_id.endswith(suffix):
                    return r.sample_id[: -len(suffix)], variant
            return None, None
        complete = pair_up(results, key=suffix_key)
    if not complete:
        return None, 0
    correct = sum(1 for v, p in complete if v.pred == 1 and p.pred == 0)
    return correct / len(complete), len(complete)


def compute_metrics(
    results: Sequence[DetectionResult], model: str, strict: bool = True
) -> DetectionMetrics:
    """Aggregate metrics for one model's results.

    ``strict``: treat unparsed predictions as label-mismatched (wrong) rather
    than excluding them.
    """
    model_res = [r for r in results if r.model == model]
    n = len(model_res)
    parsed = [r for r in model_res if r.pred is not None]
    n_parsed = len(parsed)

    if strict:
        y_true = np.array([r.label for r in model_res])
        # Unparsed -> deliberately wrong prediction.
        y_pred = np.array([r.pred if r.pred is not None else (1 - r.label) for r in model_res])
    else:
        y_true = np.array([r.label for r in parsed]) if parsed else np.array([])
        y_pred = np.array([r.pred for r in parsed]) if parsed else np.array([])

    base = prf(y_true, y_pred) if len(y_true) else {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "fpr": 0.0, "accuracy": 0.0,
    }

    # VD-S needs confidences; use verbalized p_vuln where present.
    conf_res = [r for r in model_res if r.p_vuln is not None and r.pred is not None]
    vd = None
    if conf_res:
        vd = vd_score(
            np.array([r.label for r in conf_res]),
            np.array([r.p_vuln for r in conf_res]),
        )

    pw_acc, n_pairs = pairwise_accuracy(model_res)

    return DetectionMetrics(
        model=model,
        n=n,
        n_parsed=n_parsed,
        coverage=_safe_div(n_parsed, n),
        precision=base["precision"],
        recall=base["recall"],
        f1=base["f1"],
        fpr=base["fpr"],
        accuracy=base["accuracy"],
        vd_s=vd,
        pairwise_acc=pw_acc,
        n_pairs=n_pairs,
    )


def bootstrap_ci(
    results: Sequence[DetectionResult],
    model: str,
    stat: Callable[[Sequence[DetectionResult]], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for any scalar statistic over a model's results."""
    model_res = [r for r in results if r.model == model]
    if not model_res:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(model_res))
    vals = []
    for _ in range(n_boot):
        take = rng.choice(idx, size=len(idx), replace=True)
        vals.append(stat([model_res[i] for i in take]))
    lo = float(np.quantile(vals, alpha / 2))
    hi = float(np.quantile(vals, 1 - alpha / 2))
    return lo, hi
