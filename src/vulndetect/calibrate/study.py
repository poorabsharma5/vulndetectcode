"""Study A driver: calibration + conformal analysis over collected signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .collect import ConfidenceRecord
from .conformal import MondrianConformal, SplitConformal, conformal_report
from .metrics import auroc, brier, ece
from .scaling import TemperatureScaler

SIGNALS = {
    "verbalized": "p_verbalized",
    "logprob": "p_logprob",
    "selfcons": "p_selfcons",
}


def _extract(records: Sequence[ConfidenceRecord], attr: str):
    """Return (probs, labels) for records with a usable score for this signal."""
    p, y = [], []
    for r in records:
        val = getattr(r, attr)
        if val is not None and r.label is not None and not r.skipped:
            p.append(float(val))
            y.append(int(r.label))
    return np.array(p), np.array(y)


@dataclass
class SignalResult:
    signal: str
    n_eval: int
    ece_raw: float
    ece_cal: float
    brier_raw: float
    brier_cal: float
    auroc: float | None
    temperature: float
    # conformal at the chosen alpha
    cov_marginal: float
    size_marginal: float
    abstain_marginal: float
    cov_mondrian: float
    size_mondrian: float
    abstain_mondrian: float


def analyze_signal(
    calib: Sequence[ConfidenceRecord],
    eval_: Sequence[ConfidenceRecord],
    signal: str,
    alpha: float,
) -> SignalResult | None:
    attr = SIGNALS[signal]
    pc, yc = _extract(calib, attr)
    pe, ye = _extract(eval_, attr)
    if len(pc) < 10 or len(pe) < 5 or len(np.unique(yc)) < 2:
        return None

    # Calibration: fit temperature on calib, apply to eval.
    ts = TemperatureScaler().fit(pc, yc)
    pe_cal = ts.transform(pe)

    # Conformal: fit thresholds on calib (raw scores), evaluate on eval.
    sc = SplitConformal(alpha).fit(pc, yc)
    mc = MondrianConformal(alpha).fit(pc, yc)
    rep_m = conformal_report(sc.predict_sets(pe), ye, alpha)
    rep_c = conformal_report(mc.predict_sets(pe), ye, alpha)

    return SignalResult(
        signal=signal,
        n_eval=len(pe),
        ece_raw=ece(pe, ye),
        ece_cal=ece(pe_cal, ye),
        brier_raw=brier(pe, ye),
        brier_cal=brier(pe_cal, ye),
        auroc=auroc(pe, ye),
        temperature=ts.T,
        cov_marginal=rep_m.coverage,
        size_marginal=rep_m.avg_set_size,
        abstain_marginal=rep_m.abstain_rate,
        cov_mondrian=rep_c.coverage,
        size_mondrian=rep_c.avg_set_size,
        abstain_mondrian=rep_c.abstain_rate,
    )


def run_study_a(
    calib: Sequence[ConfidenceRecord],
    eval_: Sequence[ConfidenceRecord],
    alpha: float = 0.1,
) -> list[SignalResult]:
    out = []
    for signal in SIGNALS:
        res = analyze_signal(calib, eval_, signal, alpha)
        if res is not None:
            out.append(res)
    return out
