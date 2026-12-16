import numpy as np

from vulndetect.calibrate.conformal import (
    MondrianConformal,
    SplitConformal,
    conformal_report,
)
from vulndetect.calibrate.metrics import brier, ece
from vulndetect.calibrate.scaling import IsotonicScaler, TemperatureScaler
from vulndetect.detect.confidence import p_vuln_from_logprobs, self_consistency_score
from vulndetect.models.base import Response


def test_brier_and_ece_perfect():
    p = np.array([1.0, 0.0, 1.0, 0.0])
    y = np.array([1, 0, 1, 0])
    assert brier(p, y) == 0.0
    assert ece(p, y) < 1e-9


def test_temperature_softens_overconfidence():
    # Overconfident: says ~0.99 but right only ~60% of the time.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.where(y == 1, 0.99, 0.01)
    # Flip 40% of labels so confidence is unwarranted.
    flip = rng.random(400) < 0.4
    y2 = np.where(flip, 1 - y, y)
    ts = TemperatureScaler().fit(p, y2)
    assert ts.T > 1.0  # softening
    assert ece(ts.transform(p), y2) < ece(p, y2)


def test_isotonic_monotonic():
    p = np.linspace(0, 1, 50)
    y = (p > 0.5).astype(int)
    iso = IsotonicScaler().fit(p, y)
    out = iso.transform(p)
    assert np.all(np.diff(out) >= -1e-9)


def test_conformal_coverage_guarantee():
    rng = np.random.default_rng(1)
    n = 500
    y = rng.integers(0, 2, n)
    # Decent but imperfect scores.
    p = np.clip(np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.15, n), 0, 1)
    alpha = 0.1
    sc = SplitConformal(alpha).fit(p[:250], y[:250])
    sets = sc.predict_sets(p[250:])
    rep = conformal_report(sets, y[250:], alpha)
    assert rep.coverage >= 1 - alpha - 0.05  # empirical coverage near guarantee


def test_mondrian_per_class_sets():
    rng = np.random.default_rng(2)
    n = 400
    y = rng.integers(0, 2, n)
    p = np.clip(np.where(y == 1, 0.65, 0.35) + rng.normal(0, 0.2, n), 0, 1)
    mc = MondrianConformal(0.1).fit(p, y)
    sets = mc.predict_sets(p[:5])
    assert all(isinstance(s, set) for s in sets)


def test_logprob_confidence_from_response():
    resp = Response(text="Yes", model="m", token_logprobs=[
        {"token": "Yes", "logprob": -0.05,
         "top": [{"token": "Yes", "logprob": -0.05}, {"token": "No", "logprob": -3.0}]}
    ])
    p = p_vuln_from_logprobs(resp)
    assert p is not None and p > 0.9


def test_self_consistency_fraction():
    assert self_consistency_score([1, 1, 0, 1, None]) == (0.75, 4)
    assert self_consistency_score([None, None]) == (None, 0)


def test_weighted_conformal_equal_weights_matches_split():
    import numpy as np
    from vulndetect.calibrate.conformal import SplitConformal, WeightedSplitConformal
    rng = np.random.default_rng(3)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(int)
    pt = rng.random(50)
    plain = SplitConformal(0.1).fit(p, y).predict_sets(pt)
    weighted = WeightedSplitConformal(0.1).fit(p, y, np.ones(200)).predict_sets(pt, np.ones(50))
    assert plain == weighted


def test_weighted_conformal_upweights_relevant_calibration_points():
    import numpy as np
    from vulndetect.calibrate.conformal import WeightedSplitConformal
    # Two calibration regimes: easy (scores near 0) and hard (scores near 1).
    p = np.r_[np.full(50, 0.99), np.full(50, 0.6)]
    y = np.ones(100, int)
    w_easy = np.r_[np.ones(50), np.full(50, 1e-6)]
    w_hard = np.r_[np.full(50, 1e-6), np.ones(50)]
    easy = WeightedSplitConformal(0.1).fit(p, y, w_easy).predict_sets(np.array([0.7]), np.array([1.0]))
    hard = WeightedSplitConformal(0.1).fit(p, y, w_hard).predict_sets(np.array([0.7]), np.array([1.0]))
    assert 1 not in easy[0]      # threshold from easy points is strict
    assert 1 in hard[0]          # threshold from hard points admits the label
