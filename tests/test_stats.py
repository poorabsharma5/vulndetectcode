import numpy as np

from vulndetect.detect.runner import DetectionResult
from vulndetect.eval.metrics import pairwise_accuracy
from vulndetect.eval.stats import (
    cluster_bootstrap_ci,
    grouped_half_split,
    holm,
    mcnemar_exact,
    pair_rank_auroc,
    pair_up,
    paired_permutation_auroc,
    within_pair_label_swap_auroc,
)


def _r(sid, label, pred, pair, variant):
    return DetectionResult(sample_id=sid, model="m", label=label, pred=pred, p_vuln=None, parsed_ok=True,
                           cached=False, few_shot=0, text="", pair_id=pair, variant=variant)


def test_pair_up_keeps_every_pair_of_a_multi_pair_commit():
    rows = [{"id": i, "pair_id": c, "variant": v} for i, (c, v) in enumerate(
        [("c1", "vulnerable"), ("c1", "patched"), ("c1", "vulnerable"), ("c1", "patched"),
         ("c2", "vulnerable"), ("c2", "patched")])]
    pairs = pair_up(rows)
    assert [(a["id"], b["id"]) for a, b in pairs] == [(0, 1), (2, 3), (4, 5)]


def test_pairwise_accuracy_multi_pair_commit():
    # One commit, two pairs: the first is correct, the second is not. Keying on the commit
    # alone used to keep only the second pair.
    res = [_r("a", 1, 1, "c", "vulnerable"), _r("b", 0, 0, "c", "patched"),
           _r("x", 1, 1, "c", "vulnerable"), _r("y", 0, 1, "c", "patched")]
    acc, n = pairwise_accuracy(res)
    assert n == 2 and acc == 0.5


def test_cluster_bootstrap_resamples_whole_clusters():
    # Two clusters whose members are identical: every resample mean is 0, 0.5 or 1.
    x = np.array([0, 0, 0, 1, 1, 1], float)
    ci = cluster_bootstrap_ci(lambda i: x[i].mean(), ["a", "a", "a", "b", "b", "b"], reps=500)
    assert ci[0] == 0.0 and ci[1] == 1.0


def test_grouped_half_split_is_disjoint_by_group():
    groups = ["a", "a", "b", "b", "c", "d", "d"]
    a, b = grouped_half_split(groups, np.random.default_rng(0))
    assert (a ^ b).all()
    assert not ({g for g, m in zip(groups, a) if m} & {g for g, m in zip(groups, b) if m})


def test_mcnemar_exact_hand_computed():
    # 5 discordant pairs all favouring a: p = 2 * 0.5**5 = 0.0625
    a = [True] * 5 + [True, False]
    b = [False] * 5 + [True, False]
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (5, 0)
    assert abs(r["p"] - 0.0625) < 1e-12
    assert mcnemar_exact([True, False], [True, False])["p"] == 1.0


def test_permutation_auroc_detects_large_difference_only():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(60, int), np.zeros(60, int)]
    good = y + rng.normal(0, 0.3, 120)
    noise = rng.normal(0, 1, 120)
    clusters = list(range(120))
    assert paired_permutation_auroc(y, good, noise, clusters, reps=300)["p"] < 0.01
    assert paired_permutation_auroc(y, good, good * 10, clusters, reps=300)["p"] > 0.5  # same ranks


def test_within_pair_swap_and_pair_rank():
    sv = np.array([0.9, 0.8, 0.5, 0.5])
    sp = np.array([0.1, 0.2, 0.5, 0.6])
    r = pair_rank_auroc(sv, sp)
    assert r["higher"] == 0.5 and r["tied"] == 0.25 and abs(r["auroc"] - 0.625) < 1e-12
    # identical scores within every pair: AUROC exactly 0.5 and p = 1
    t = within_pair_label_swap_auroc([0.3, 0.7, 0.9], [0.3, 0.7, 0.9], reps=200)
    assert t["auroc"] == 0.5 and t["p"] == 1.0


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_smd():
    from vulndetect.eval.stats import smd
    assert smd([1, 2, 3], [1, 2, 3]) == 0.0
    assert abs(smd([2, 3, 4], [1, 2, 3]) - 1.0) < 1e-12


def test_cluster_robust_logit_recovers_sign_and_widens_with_clustering():
    from vulndetect.eval.stats import cluster_robust_logit
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = (rng.random(400) < 1 / (1 + np.exp(-1.5 * x))).astype(int)
    X = np.c_[np.ones(400), x]
    indep = cluster_robust_logit(X, y, list(range(400)))
    assert 1.0 < indep["coef"][1] < 2.2 and indep["ci"][1][0] > 0
    # duplicate every row into a 2-member cluster: point estimate same, SE should not shrink
    X2, y2 = np.r_[X, X], np.r_[y, y]
    dup = cluster_robust_logit(X2, y2, list(range(400)) * 2)
    assert abs(dup["coef"][1] - indep["coef"][1]) < 1e-3
    assert dup["se"][1] > 0.95 * indep["se"][1]
