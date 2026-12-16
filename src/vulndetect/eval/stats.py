"""Inference helpers that respect the paired, commit-clustered structure of PrimeVul.

* ``pair_up``: vulnerable/patched pairs within a commit, in source order. A fixing
  commit can hold several pairs, so keying on ``pair_id`` (the commit) alone loses pairs.
* ``cluster_bootstrap_ci``: percentile CI that resamples whole commits, not functions,
  because the two halves of a pair (and pairs from one commit) are not independent.
* ``grouped_half_split``: disjoint calibration/test halves with no commit on both sides.
* ``mcnemar_exact``: paired comparison of two classifiers' correctness.
* ``paired_permutation_auroc``: AUROC difference of two score vectors on the same items,
  swapping rank-normalised scores within clusters (so differently scaled signals compare).
* ``within_pair_label_swap_auroc``: AUROC against the null that the score cannot tell a
  function from its own patch (labels swapped at random within each pair).
* ``pair_rank_auroc``: P(score(vulnerable) > score(patched)) over pairs, ties = 1/2.
* ``holm``: Holm step-down adjustment.
"""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Callable, Hashable, Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def pair_up(items: Sequence, key: Callable = lambda r: (r["pair_id"], r["variant"])) -> list[tuple]:
    """Return (vulnerable, patched) item pairs, matching the k-th vulnerable item of a
    commit with its k-th patched item (PrimeVul's paired files list pairs in order)."""
    vul: dict[Hashable, list] = defaultdict(list)
    pat: dict[Hashable, list] = defaultdict(list)
    order: list[Hashable] = []
    for it in items:
        pid, variant = key(it)
        if pid is None:
            continue
        if pid not in vul and pid not in pat:
            order.append(pid)
        if variant == "vulnerable":
            vul[pid].append(it)
        elif variant == "patched":
            pat[pid].append(it)
    return [pr for pid in order for pr in zip(vul[pid], pat[pid])]


def _cluster_index(clusters: Sequence[Hashable]) -> list[np.ndarray]:
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    return [np.array(v) for v in groups.values()]


def cluster_bootstrap_ci(
    stat: Callable[[np.ndarray], float | None],
    clusters: Sequence[Hashable],
    reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> list[float] | None:
    """Percentile CI of ``stat(idx)`` where ``idx`` is a resample of whole clusters."""
    groups = _cluster_index(clusters)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat(np.concatenate([groups[g] for g in pick]))
        if v is not None and not np.isnan(v):
            vals.append(v)
    if len(vals) < reps // 2:
        return None
    lo = (1 - level) / 2 * 100
    return [float(np.percentile(vals, lo)), float(np.percentile(vals, 100 - lo))]


def grouped_half_split(groups: Sequence[Hashable], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (a, b) splitting items into two halves of the distinct groups."""
    uniq = sorted(set(groups), key=str)
    perm = rng.permutation(len(uniq))
    in_a = {uniq[i] for i in perm[: len(uniq) // 2]}
    a = np.array([g in in_a for g in groups])
    return a, ~a


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired correctness indicators."""
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # a right, b wrong
    n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return {"n": len(a), "a_only": 0, "b_only": 0, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return {"n": len(a), "a_only": n01, "b_only": n10, "p": float(p)}


def _auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def _unit_ranks(s: np.ndarray) -> np.ndarray:
    return (rankdata(s) - 0.5) / len(s)


def paired_permutation_auroc(
    y: Sequence[int],
    s1: Sequence[float],
    s2: Sequence[float],
    clusters: Sequence[Hashable],
    reps: int = 2000,
    seed: int = 0,
) -> dict:
    """Two-sided permutation test of AUROC(s1) - AUROC(s2) on the same items.

    Scores are rank-normalised first (AUROC is rank-based), then the two models' scores
    are swapped for whole clusters at random under the null of exchangeability.
    """
    y = np.asarray(y, int)
    r1, r2 = _unit_ranks(np.asarray(s1, float)), _unit_ranks(np.asarray(s2, float))
    obs = _auroc(y, r1) - _auroc(y, r2)
    groups = _cluster_index(clusters)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        a, b = r1.copy(), r2.copy()
        for g in groups:
            if rng.random() < 0.5:
                a[g], b[g] = r2[g], r1[g]
        if abs(_auroc(y, a) - _auroc(y, b)) >= abs(obs) - 1e-12:
            hits += 1
    return {"diff": float(obs), "p": (hits + 1) / (reps + 1)}


def within_pair_label_swap_auroc(
    s_vuln: Sequence[float], s_patched: Sequence[float], reps: int = 2000, seed: int = 0
) -> dict:
    """Two-sided test of AUROC = 0.5 for complete pairs: under the null the score cannot
    tell a function from its patch, so the two labels are exchangeable within a pair."""
    sv, sp = np.asarray(s_vuln, float), np.asarray(s_patched, float)
    s = np.concatenate([sv, sp])
    y = np.r_[np.ones(len(sv), int), np.zeros(len(sp), int)]
    obs = _auroc(y, s)
    rng = np.random.default_rng(seed)
    n = len(sv)
    hits = 0
    for _ in range(reps):
        flip = rng.random(n) < 0.5
        yy = np.r_[np.where(flip, 0, 1), np.where(flip, 1, 0)]
        if abs(_auroc(yy, s) - 0.5) >= abs(obs - 0.5) - 1e-12:
            hits += 1
    return {"auroc": obs, "p": (hits + 1) / (reps + 1)}


def pair_rank_auroc(s_vuln: Sequence[float], s_patched: Sequence[float]) -> dict:
    """Within-pair ranking: share of pairs where the vulnerable version scores higher."""
    sv, sp = np.asarray(s_vuln, float), np.asarray(s_patched, float)
    gt, eq = float((sv > sp).mean()), float((sv == sp).mean())
    return {"pairs": len(sv), "auroc": gt + eq / 2, "higher": gt, "tied": eq, "lower": 1 - gt - eq}


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def smd(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardised mean difference (mean_a - mean_b) / sqrt((var_a + var_b) / 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return 0.0 if pooled == 0 else float((a.mean() - b.mean()) / pooled)


def cluster_robust_logit(X: np.ndarray, y: Sequence[int], clusters: Sequence[Hashable]) -> dict:
    """Unpenalised logistic regression with cluster-robust (sandwich) standard errors.

    X must include an intercept column. Uses the CR1 small-sample factor G/(G-1).
    Returns coefficients, standard errors and Wald 95% CIs.
    """
    from sklearn.linear_model import LogisticRegression

    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = LogisticRegression(penalty=None, fit_intercept=False, max_iter=5000).fit(X, y).coef_[0]
    p = 1 / (1 + np.exp(-X @ beta))
    bread = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    groups = _cluster_index(clusters)
    for g in groups:
        s = X[g].T @ (y[g] - p[g])
        meat += np.outer(s, s)
    G = len(groups)
    se = np.sqrt(np.diag(bread @ meat @ bread) * G / max(1, G - 1))
    return {"coef": beta.tolist(), "se": se.tolist(),
            "ci": [[float(b - 1.96 * s), float(b + 1.96 * s)] for b, s in zip(beta, se)], "n": len(y), "clusters": G}
