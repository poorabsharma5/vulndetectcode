import numpy as np

from vulndetect.detect.runner import DetectionResult
from vulndetect.eval.metrics import compute_metrics, pairwise_accuracy, prf, vd_score


def _r(sid, label, pred, p=None, model="m"):
    return DetectionResult(
        sample_id=sid, model=model, label=label, pred=pred, p_vuln=p,
        parsed_ok=pred is not None, cached=False, few_shot=0, text="",
    )


def test_prf_hand_computed():
    # 2 TP, 1 FP, 1 FN, 1 TN
    y_true = np.array([1, 1, 0, 1, 0])
    y_pred = np.array([1, 1, 1, 0, 0])
    m = prf(y_true, y_pred)
    assert abs(m["precision"] - 2 / 3) < 1e-9
    assert abs(m["recall"] - 2 / 3) < 1e-9
    assert abs(m["f1"] - 2 / 3) < 1e-9
    assert abs(m["fpr"] - 0.5) < 1e-9
    assert abs(m["accuracy"] - 3 / 5) < 1e-9


def test_pairwise_accuracy():
    res = [
        _r("bof-vuln", 1, 1), _r("bof-patched", 0, 0),   # correct pair
        _r("fmt-vuln", 1, 1), _r("fmt-patched", 0, 1),   # wrong (patched flagged)
    ]
    acc, n = pairwise_accuracy(res)
    assert n == 2
    assert acc == 0.5


def test_strict_counts_unparsed_wrong():
    res = [_r("a", 1, None), _r("b", 0, 0)]
    m = compute_metrics(res, "m", strict=True)
    assert m.coverage == 0.5
    # unparsed vuln -> predicted 0 (wrong) -> recall 0
    assert m.recall == 0.0


def test_vd_score_perfect_separation():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    # FPR<=0.005 achievable at threshold above 0.2; all positives caught -> FNR 0
    assert vd_score(y, scores, target_fpr=0.005) == 0.0
