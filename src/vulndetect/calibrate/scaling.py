"""Post-hoc calibration maps: temperature scaling and isotonic regression.

Both learn a monotonic correction on a calibration set and apply it to new
scores, so a stated confidence matches observed accuracy. Neither changes the
0.5-threshold decision for temperature scaling (order-preserving); isotonic is
also monotonic. Fit on calibration data ONLY, then transform eval data.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def _to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class TemperatureScaler:
    """Single-parameter scaling: p' = sigmoid(logit(p) / T).

    T > 1 softens overconfidence; T fit by minimizing NLL on calibration data.
    """

    def __init__(self) -> None:
        self.T: float = 1.0

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        from scipy.optimize import minimize_scalar

        z = _to_logit(probs)
        y = np.asarray(labels, float)

        def nll(T: float) -> float:
            p = _sigmoid(z / T)
            p = np.clip(p, _EPS, 1 - _EPS)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
        self.T = float(res.x)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return _sigmoid(_to_logit(probs) / self.T)


class IsotonicScaler:
    """Non-parametric monotonic map (sklearn IsotonicRegression)."""

    def __init__(self) -> None:
        self._iso = None

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "IsotonicScaler":
        from sklearn.isotonic import IsotonicRegression

        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(np.asarray(probs, float), np.asarray(labels, float))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if self._iso is None:
            raise RuntimeError("IsotonicScaler not fitted")
        return self._iso.predict(np.asarray(probs, float))
