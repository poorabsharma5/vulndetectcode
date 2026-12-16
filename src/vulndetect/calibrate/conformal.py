"""Split conformal prediction for binary vulnerability detection.

Turns a confidence score P(vuln) into prediction SETS with a guaranteed error
budget alpha: P(true label in set) >= 1 - alpha, under exchangeability.

Nonconformity of a calibration example = 1 - p_hat(true label), where
p_hat(1)=p_vuln and p_hat(0)=1-p_vuln. The threshold q_hat is the
ceil((n+1)(1-alpha))/n empirical quantile. A new point's set is every label
whose p_hat >= 1 - q_hat.

Sets:  {vuln} / {safe} = confident;  {vuln,safe} = ABSTAIN (escalate to human);
       {} = reject (too uncertain even to abstain).

MondrianConformal computes a separate q_hat per true class so coverage holds
within the (rare) vulnerable class too — important under heavy imbalance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _phat(p_vuln: np.ndarray) -> np.ndarray:
    """Return array shape (n, 2): [P(safe), P(vuln)]."""
    p_vuln = np.asarray(p_vuln, float)
    return np.stack([1 - p_vuln, p_vuln], axis=1)


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level, method="higher"))


class SplitConformal:
    """Marginal split conformal (one shared threshold)."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.qhat: float = 1.0

    def fit(self, p_vuln: np.ndarray, labels: np.ndarray) -> "SplitConformal":
        ph = _phat(p_vuln)
        labels = np.asarray(labels, int)
        nonconf = 1 - ph[np.arange(len(labels)), labels]
        self.qhat = _quantile(nonconf, self.alpha)
        return self

    def predict_sets(self, p_vuln: np.ndarray) -> list[set[int]]:
        ph = _phat(p_vuln)
        keep = ph >= (1 - self.qhat)
        return [set(np.where(row)[0].tolist()) for row in keep]


class MondrianConformal:
    """Class-conditional split conformal (per-class thresholds)."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.qhat: dict[int, float] = {0: 1.0, 1: 1.0}

    def fit(self, p_vuln: np.ndarray, labels: np.ndarray) -> "MondrianConformal":
        ph = _phat(p_vuln)
        labels = np.asarray(labels, int)
        for cls in (0, 1):
            idx = labels == cls
            nonconf = 1 - ph[idx, cls]
            self.qhat[cls] = _quantile(nonconf, self.alpha)
        return self

    def predict_sets(self, p_vuln: np.ndarray) -> list[set[int]]:
        ph = _phat(p_vuln)
        out = []
        for row in ph:
            s = set()
            for cls in (0, 1):
                if row[cls] >= (1 - self.qhat[cls]):
                    s.add(cls)
            out.append(s)
        return out


@dataclass
class ConformalReport:
    alpha: float
    coverage: float          # fraction with true label in the set
    avg_set_size: float
    abstain_rate: float      # set == {0,1}  (escalate to human)
    reject_rate: float       # set == {}     (too uncertain)
    singleton_rate: float    # confident single-label decisions


def conformal_report(sets: list[set[int]], labels: np.ndarray, alpha: float) -> ConformalReport:
    labels = np.asarray(labels, int)
    n = len(sets)
    cov = np.mean([labels[i] in sets[i] for i in range(n)])
    sizes = np.array([len(s) for s in sets])
    return ConformalReport(
        alpha=alpha,
        coverage=float(cov),
        avg_set_size=float(sizes.mean()),
        abstain_rate=float(np.mean(sizes == 2)),
        reject_rate=float(np.mean(sizes == 0)),
        singleton_rate=float(np.mean(sizes == 1)),
    )


class WeightedSplitConformal:
    """Split conformal under covariate shift (Tibshirani et al., 2019).

    Each calibration score is weighted by the likelihood ratio w(x) = dP_test/dP_cal, and the
    test point's own weight goes to +inf. The (1 - alpha) quantile of that weighted distribution
    is the threshold for that test point. With ``mondrian=True`` the quantile is taken within
    the calibration points of each candidate class.
    """

    def __init__(self, alpha: float = 0.1, mondrian: bool = False) -> None:
        self.alpha = alpha
        self.mondrian = mondrian

    def fit(self, p_vuln: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> "WeightedSplitConformal":
        labels = np.asarray(labels, int)
        self.labels = labels
        self.scores = 1 - _phat(p_vuln)[np.arange(len(labels)), labels]
        self.w = np.asarray(weights, float)
        return self

    def _qhat(self, scores: np.ndarray, w: np.ndarray, w_test: float) -> float:
        order = np.argsort(scores)
        s, ww = scores[order], w[order]
        probs = ww / (ww.sum() + w_test)
        cum = np.cumsum(probs)
        idx = np.searchsorted(cum, 1 - self.alpha - 1e-12)
        return float(s[idx]) if idx < len(s) else np.inf

    def predict_sets(self, p_vuln: np.ndarray, test_weights: np.ndarray) -> list[set[int]]:
        ph = _phat(p_vuln)
        out = []
        for row, wt in zip(ph, np.asarray(test_weights, float)):
            s = set()
            for cls in (0, 1):
                if self.mondrian:
                    m = self.labels == cls
                    q = self._qhat(self.scores[m], self.w[m], wt)
                else:
                    q = self._qhat(self.scores, self.w, wt)
                if 1 - row[cls] <= q:
                    s.add(cls)
            out.append(s)
        return out
