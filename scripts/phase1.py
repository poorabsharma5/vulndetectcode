"""Phase 1: re-analysis of saved results (no model calls, cache untouched).

1a in-distribution conformal control (commit-grouped halves of the paired slice)
1b the same over many random commit-grouped splits
1c AUROC under the paired design (all functions, discordant pairs, within-pair ranking, S1/S3)
1d commit-clustered bootstrap CIs, McNemar tests, AUROC permutation tests (Holm-adjusted)
1e the "same verdict" inconsistency in Table 14
plus precision at PrimeVul's natural base rate.

Usage:  .venv/bin/python scripts/phase1.py [n_splits]
Writes data/results/phase1_metrics.json and reports/phase1.md.
"""

from __future__ import annotations

import collections
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from vulndetect.calibrate.conformal import MondrianConformal, SplitConformal, conformal_report
from vulndetect.calibrate.metrics import auroc, ece
from vulndetect.calibrate.scaling import TemperatureScaler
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

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data/results"
P = ROOT / "data/processed/primevul"
ALPHA = 0.10
N_SPLITS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
REPS = 2000

# name -> (S1 file, S2 file, Study A name)
MODELS = {
    "qwen2.5-coder-3b": ("pilot_qwencoder3b.jsonl", "eval_qwencoder3b_paired.jsonl", "pilot-local"),
    "phi-4-mini": ("r2_phi-4-mini_S1.jsonl", "r2_phi-4-mini_S2.jsonl", "phi-4-mini"),
    "qwen3-4b": ("r2_qwen3-4b_S1.jsonl", "r2_qwen3-4b_S2.jsonl", "qwen3-4b"),
    "qwen2.5-coder-7b": ("r2_qwen2.5-coder-7b_S1.jsonl", "r2_qwen2.5-coder-7b_S2.jsonl", "qwen2.5-coder-7b"),
}
NAMES = {"qwen2.5-coder-3b": "Qwen2.5-Coder-3B", "phi-4-mini": "Phi-4-mini",
         "qwen3-4b": "Qwen3-4B-2507", "qwen2.5-coder-7b": "Qwen2.5-Coder-7B"}
SIGNALS = {"verbalized": "p_verbalized", "logprob": "p_logprob", "selfcons": "p_selfcons"}
SIG_NAMES = {"verbalized": "Verbalized", "logprob": "Logprob", "selfcons": "Self-consistency"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def commit_map() -> dict[str, str]:
    out = {}
    for split in ("valid", "test", "test_paired"):
        for line in open(P / f"{split}.jsonl"):
            d = json.loads(line)
            out[d["id"]] = d["pair_id"]
    return out


COMMIT = commit_map()


# ------------------------------------------------------------------ conformal control
def conformal_eval(pc, yc, pe, ye) -> dict:
    sc, mc = SplitConformal(ALPHA).fit(pc, yc), MondrianConformal(ALPHA).fit(pc, yc)
    rs, rm = conformal_report(sc.predict_sets(pe), ye, ALPHA), conformal_report(mc.predict_sets(pe), ye, ALPHA)
    ts = TemperatureScaler().fit(pc, yc)
    return {"n_cal": len(pc), "n_test": len(pe),
            "cov": rs.coverage, "size": rs.avg_set_size, "abstain": rs.abstain_rate,
            "cov_m": rm.coverage, "size_m": rm.avg_set_size, "abstain_m": rm.abstain_rate,
            "T": ts.T, "ece_raw": ece(pe, ye), "ece_T": ece(ts.transform(pe), ye)}


def control(p, y, groups, shift_cal=None) -> dict:
    """1a: one fixed commit-grouped split, both directions. 1b: N_SPLITS random splits.
    shift_cal = (p, y) of S3: the same test halves scored with S3-fitted thresholds."""
    p, y, groups = np.asarray(p, float), np.asarray(y, int), list(groups)
    a, b = grouped_half_split(groups, np.random.default_rng(0))
    out = {"fixed": {"A_to_B": conformal_eval(p[a], y[a], p[b], y[b]),
                     "B_to_A": conformal_eval(p[b], y[b], p[a], y[a])}}
    if shift_cal is not None:
        out["fixed"]["S3_to_B"] = conformal_eval(*shift_cal, p[b], y[b])
        out["fixed"]["S3_to_A"] = conformal_eval(*shift_cal, p[a], y[a])
    keys = ("cov", "size", "abstain", "cov_m", "size_m", "abstain_m")
    runs, shift_runs = collections.defaultdict(list), collections.defaultdict(list)
    for s in range(N_SPLITS):
        a, b = grouped_half_split(groups, np.random.default_rng(1000 + s))
        if len(np.unique(y[a])) < 2:
            continue
        sc, mc = SplitConformal(ALPHA).fit(p[a], y[a]), MondrianConformal(ALPHA).fit(p[a], y[a])
        rs, rm = conformal_report(sc.predict_sets(p[b]), y[b], ALPHA), conformal_report(mc.predict_sets(p[b]), y[b], ALPHA)
        for k, v in zip(keys, (rs.coverage, rs.avg_set_size, rs.abstain_rate, rm.coverage, rm.avg_set_size, rm.abstain_rate)):
            runs[k].append(v)
        if shift_cal is not None:
            ss = SplitConformal(ALPHA).fit(*shift_cal)
            sm = MondrianConformal(ALPHA).fit(*shift_cal)
            shift_runs["cov"].append(conformal_report(ss.predict_sets(p[b]), y[b], ALPHA).coverage)
            shift_runs["cov_m"].append(conformal_report(sm.predict_sets(p[b]), y[b], ALPHA).coverage)

    def summ(v):
        v = np.asarray(v)
        return {"mean": float(v.mean()), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                "share_ge_target": float((v >= 1 - ALPHA - 1e-12).mean())}
    out["repeated"] = {"n_splits": len(runs["cov"]), **{k: summ(v) for k, v in runs.items()}}
    if shift_runs:
        out["repeated_S3"] = {k: summ(v) for k, v in shift_runs.items()}
    return out


# ------------------------------------------------------------------ AUROC under pairing
def tie_share(p, y) -> dict:
    """Share of (vulnerable, safe) comparisons that are tied, and the share of those
    ties that come from the two halves of one pair."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    ties = float((pos[:, None] == neg[None, :]).sum())
    return {"tied_comparisons": ties / (len(pos) * len(neg)), "distinct_values": int(len(np.unique(p)))}


def auroc_block(recs, attr, verdict) -> dict:
    """recs: S4 study-A records; verdict(rec) -> 0/1 decision for the discordance split."""
    ok = [r for r in recs if not r["skipped"] and r[attr] is not None]
    p = np.array([r[attr] for r in ok], float)
    y = np.array([r["label"] for r in ok], int)
    cl = [r["pair_id"] for r in ok]
    out = {"n": len(ok), "auroc": auroc(p, y),
           "auroc_ci": cluster_bootstrap_ci(lambda i: auroc(p[i], y[i]), cl, REPS), **tie_share(p, y)}
    pairs = [(v, q) for v, q in pair_up(ok)]
    sv, sp = [v[attr] for v, _ in pairs], [q[attr] for _, q in pairs]
    out["pair_rank"] = pair_rank_auroc(sv, sp)
    out["pair_rank"]["ci"] = cluster_bootstrap_ci(
        lambda i: pair_rank_auroc(np.asarray(sv)[i], np.asarray(sp)[i])["auroc"], [v["pair_id"] for v, _ in pairs], REPS)
    out["swap_test"] = within_pair_label_swap_auroc(sv, sp, REPS)
    disc = [(v, q) for v, q in pairs if verdict(v) is not None and verdict(q) is not None and verdict(v) != verdict(q)]
    out["discordant_pairs"] = len(disc)
    if len(disc) >= 5:
        pd = np.array([r[attr] for pr in disc for r in pr], float)
        yd = np.array([r["label"] for pr in disc for r in pr], int)
        out["auroc_discordant"] = auroc(pd, yd)
        out["auroc_discordant_ci"] = cluster_bootstrap_ci(lambda i: auroc(pd[i], yd[i]), [r["pair_id"] for pr in disc for r in pr], REPS)
    return out


def simple_auroc(recs, attr, cluster=lambda r: COMMIT.get(r["sample_id"], r["sample_id"])) -> dict:
    ok = [r for r in recs if not r.get("skipped") and r.get(attr) is not None]
    p = np.array([r[attr] for r in ok], float)
    y = np.array([r["label"] for r in ok], int)
    return {"n": len(ok), "auroc": auroc(p, y), "auroc_ci": cluster_bootstrap_ci(lambda i: auroc(p[i], y[i]), [cluster(r) for r in ok], REPS),
            **tie_share(p, y)}


# ------------------------------------------------------------------ detection with clustered CIs
def detection(rows) -> dict:
    sc = [r for r in rows if not r["skipped"]]
    ok = [r for r in sc if r["pred"] is not None]
    y, p = np.array([r["label"] for r in ok]), np.array([r["pred"] for r in ok])
    cl = [COMMIT.get(r["sample_id"], r["sample_id"]) for r in ok]
    tpr = lambda i: ((y[i] == 1) & (p[i] == 1)).sum() / max(1, (y[i] == 1).sum())
    fpr = lambda i: ((y[i] == 0) & (p[i] == 1)).sum() / max(1, (y[i] == 0).sum())
    return {"scored": len(sc), "parsed": len(ok), "acc": float((y == p).mean()),
            "acc_ci": cluster_bootstrap_ci(lambda i: (y[i] == p[i]).mean(), cl, REPS),
            "tpr": float(tpr(np.arange(len(y)))), "fpr": float(fpr(np.arange(len(y)))),
            "_y": y, "_p": p, "_cl": cl}


def precision_at(tpr, fpr, base) -> float:
    return tpr * base / max(1e-12, tpr * base + fpr * (1 - base))


def pairs_table(rows) -> dict:
    """1e: complete pairs in source order, with unparsed verdicts made explicit."""
    pairs = [(v, q) for v, q in pair_up(rows) if not v["skipped"] and not q["skipped"]]
    names = {(1, 0): "P-C", (1, 1): "P-V", (0, 0): "P-B", (0, 1): "P-R"}
    cats = collections.Counter(names.get((v["pred"], q["pred"]), "unparsed") for v, q in pairs)
    n, parsed = len(pairs), len(pairs) - cats["unparsed"]
    c = np.array([v["pred"] == 1 and q["pred"] == 0 for v, q in pairs], float)
    cp = np.array([v["pred"] == 1 and q["pred"] == 0 for v, q in pairs if (v["pred"], q["pred"]) in names], float)
    cl = [v["pair_id"] for v, _ in pairs]
    clp = [v["pair_id"] for v, q in pairs if (v["pred"], q["pred"]) in names]
    return {"pairs": n, "parsed_pairs": parsed, "cats": dict(cats),
            "pa_strict": float(c.mean()), "pa_strict_ci": cluster_bootstrap_ci(lambda i: c[i].mean(), cl, REPS),
            "pa_parsed": float(cp.mean()), "pa_parsed_ci": cluster_bootstrap_ci(lambda i: cp[i].mean(), clp, REPS),
            "same_over_all": (cats["P-V"] + cats["P-B"]) / n, "same_over_parsed": (cats["P-V"] + cats["P-B"]) / parsed,
            "_pc": {(v["sample_id"], q["sample_id"]): bool(v["pred"] == 1 and q["pred"] == 0) for v, q in pairs}}


def old_pairs_table(rows) -> dict:
    """The pairing Table 14 used (keyed on the commit), for the 1e reconciliation."""
    d = collections.defaultdict(dict)
    for r in rows:
        d[r["pair_id"]][r["variant"]] = r
    full = [v for v in d.values() if "vulnerable" in v and "patched" in v
            and not v["vulnerable"]["skipped"] and not v["patched"]["skipped"]]
    names = {(1, 0): "P-C", (1, 1): "P-V", (0, 0): "P-B", (0, 1): "P-R"}
    cats = collections.Counter(names.get((v["vulnerable"]["pred"], v["patched"]["pred"]), "unparsed") for v in full)
    return {"pairs": len(full), "cats": dict(cats), "same_verdict": (cats["P-V"] + cats["P-B"]) / len(full)}


# ------------------------------------------------------------------ contamination gap, clustered
def contamination_gap() -> dict:
    spec = importlib.util.spec_from_file_location("ac", ROOT / "scripts/contamination/analyze_contamination.py")
    ac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ac)
    seen_s, unseen_s = ac.load_jsonl(ac.SEEN), ac.load_jsonl(ac.UNSEEN)
    by_pair = collections.defaultdict(dict)
    for s in seen_s + unseen_s:
        by_pair[s.pair_id][s.variant] = s.id
    matches = [ac.MatchedPair(**m) for m in json.loads(ac.MATCHES.read_text())]
    seen_pairs = [(by_pair[m.seen_pair_id]["vulnerable"], by_pair[m.seen_pair_id]["patched"]) for m in matches]
    unseen_pairs = [(by_pair[m.unseen_pair_id]["vulnerable"], by_pair[m.unseen_pair_id]["patched"]) for m in matches]
    out = {}
    for m, seen_file in ac.MODELS.items():
        so = ac.pair_outcomes(ac.load_rows(R / seen_file), seen_pairs)
        uo = ac.pair_outcomes(ac.load_rows(R / "contam" / f"unseen_{m}.jsonl"), unseen_pairs)
        res = {}
        for key in ("acc", "pa"):
            val = (lambda a, b: float(a == 1 and b == 0)) if key == "pa" else (lambda a, b: ((a == 1) + (b == 0)) / 2)
            units = [(val(*s), val(*u), mt.seen_pair_id) for s, u, mt in zip(so, uo, matches)
                     if None not in s and None not in u]
            d = np.array([s - u for s, u, _ in units])
            res[key] = {"n": len(d), "gap": float(d.mean()),
                        "seen": float(np.mean([s for s, _, _ in units])), "unseen": float(np.mean([u for _, u, _ in units])),
                        "ci_clustered": cluster_bootstrap_ci(lambda i: d[i].mean(), [c for *_, c in units], REPS)}
        out[m] = res
    return out


def slice_composition() -> dict:
    """Commits and projects behind each class of the non-paired slices S1 and S3."""
    meta = {}
    for split in ("valid", "test"):
        for line in open(P / f"{split}.jsonl"):
            d = json.loads(line)
            meta[d["id"]] = (d["pair_id"], d["project"], d["label"])
    out = {}
    for name, f, key in (("S1 (test)", "pilot_qwencoder3b.jsonl", "sample_id"), ("S3 (validation)", "studyA_pilot-local_calib.jsonl", "sample_id")):
        rows = [meta[r[key]] for r in load(R / f)]
        e = {}
        for lab, tag in ((1, "vuln"), (0, "safe")):
            sub = [r for r in rows if r[2] == lab]
            top = collections.Counter(r[1] for r in sub).most_common(1)[0]
            e.update({f"{tag}_n": len(sub), f"{tag}_commits": len({r[0] for r in sub}), f"{tag}_top": f"{top[0]} ({top[1]})"})
        out[name] = e
    return out


# ------------------------------------------------------------------ main
def main():
    out = {"alpha": ALPHA, "n_splits": N_SPLITS, "bootstrap": {"reps": REPS, "seed": 0, "cluster": "fixing commit"},
           "models": {}}
    det = {}
    for m, (s1f, s2f, sa) in MODELS.items():
        s1, s2 = load(R / s1f), load(R / s2f)
        cal, ev = load(R / f"studyA_{sa}_calib.jsonl"), load(R / f"studyA_{sa}_eval.jsonl")
        e = out["models"][m] = {}
        # 1e
        e["pairs_old"] = old_pairs_table(s2)
        e["pairs"] = pairs_table(s2)
        # detection with clustered CIs
        d1, d2 = detection(s1), detection(s2)
        det[m] = {"S1": d1, "S2": d2, "pc": e["pairs"].pop("_pc")}
        e["S1"] = {k: v for k, v in d1.items() if not k.startswith("_")}
        e["S2"] = {k: v for k, v in d2.items() if not k.startswith("_")}
        base = 549 / 24788  # PrimeVul test split vulnerable rate (Table 2)
        e["precision_at_base_rate"] = {
            "base_rate": base, "S1_precision_balanced": precision_at(d1["tpr"], d1["fpr"], 0.5),
            "S1_precision_at_base": precision_at(d1["tpr"], d1["fpr"], base),
            "S1_precision_at_base_ci": cluster_bootstrap_ci(
                lambda i: precision_at(((d1["_y"][i] == 1) & (d1["_p"][i] == 1)).sum() / max(1, (d1["_y"][i] == 1).sum()),
                                       ((d1["_y"][i] == 0) & (d1["_p"][i] == 1)).sum() / max(1, (d1["_y"][i] == 0).sum()), base),
                d1["_cl"], REPS)}
        # 1a/1b on S4 (three signals) and S2 (verbalized, larger n)
        e["control"] = {}
        for sig, attr in SIGNALS.items():
            okv = [r for r in ev if not r["skipped"] and r[attr] is not None]
            okc = [r for r in cal if not r["skipped"] and r[attr] is not None]
            e["control"][f"S4_{sig}"] = control([r[attr] for r in okv], [r["label"] for r in okv], [r["pair_id"] for r in okv],
                                                 (np.array([r[attr] for r in okc]), np.array([r["label"] for r in okc])))
        ok2 = [r for r in s2 if not r["skipped"] and r["p_vuln"] is not None]
        okc = [r for r in cal if not r["skipped"] and r["p_verbalized"] is not None]
        e["control"]["S2_verbalized"] = control([r["p_vuln"] for r in ok2], [r["label"] for r in ok2], [r["pair_id"] for r in ok2],
                                                (np.array([r["p_verbalized"] for r in okc]), np.array([r["label"] for r in okc])))
        # 1c
        e["auroc"] = {}
        for sig, attr in SIGNALS.items():
            verdict = (lambda r: r["pred_verbalized"]) if sig == "verbalized" else (lambda r, a=attr: int(r[a] >= 0.5))
            e["auroc"][sig] = {"S4": auroc_block(ev, attr, verdict), "S3": simple_auroc(cal, attr)}
        e["auroc"]["verbalized"]["S1"] = simple_auroc(s1, "p_vuln")
        s2b = auroc_block([{**r, "p": r["p_vuln"]} for r in s2 if r["p_vuln"] is not None or r["skipped"]],
                          "p", lambda r: r["pred"])
        e["auroc"]["verbalized"]["S2"] = s2b
        print(f"done {m}", flush=True)

    # 1d: McNemar between models
    tests = []
    for a, b in itertools.combinations(MODELS, 2):
        for sl in ("S1", "S2"):
            ra = {r["sample_id"]: r for r in load(R / MODELS[a][0 if sl == "S1" else 1]) if not r["skipped"]}
            rb = {r["sample_id"]: r for r in load(R / MODELS[b][0 if sl == "S1" else 1]) if not r["skipped"]}
            ids = sorted(set(ra) & set(rb))
            ca = [ra[i]["pred"] == ra[i]["label"] for i in ids]  # strict: unparsed counts as wrong
            cb = [rb[i]["pred"] == rb[i]["label"] for i in ids]
            tests.append({"family": f"McNemar per-function {sl}", "a": a, "b": b, **mcnemar_exact(ca, cb)})
        keys = sorted(set(det[a]["pc"]) & set(det[b]["pc"]))
        tests.append({"family": "McNemar pairwise-correct S2", "a": a, "b": b,
                      **mcnemar_exact([det[a]["pc"][k] for k in keys], [det[b]["pc"][k] for k in keys])})
    # AUROC permutation tests on S4 (shared functions)
    evs = {m: {r["sample_id"]: r for r in load(R / f"studyA_{MODELS[m][2]}_eval.jsonl") if not r["skipped"]} for m in MODELS}
    for m in MODELS:
        for s1_, s2_ in itertools.combinations(SIGNALS, 2):
            rs = [r for r in evs[m].values() if r[SIGNALS[s1_]] is not None and r[SIGNALS[s2_]] is not None]
            t = paired_permutation_auroc([r["label"] for r in rs], [r[SIGNALS[s1_]] for r in rs], [r[SIGNALS[s2_]] for r in rs],
                                         [r["pair_id"] for r in rs], REPS)
            tests.append({"family": "AUROC difference between signals (S4)", "a": f"{m}:{s1_}", "b": f"{m}:{s2_}", "n": len(rs), **t})
    for sig, attr in SIGNALS.items():
        for a, b in itertools.combinations(MODELS, 2):
            ids = sorted(i for i in set(evs[a]) & set(evs[b]) if evs[a][i][attr] is not None and evs[b][i][attr] is not None)
            t = paired_permutation_auroc([evs[a][i]["label"] for i in ids], [evs[a][i][attr] for i in ids],
                                         [evs[b][i][attr] for i in ids], [evs[a][i]["pair_id"] for i in ids], REPS)
            tests.append({"family": "AUROC difference between models (S4)", "a": f"{a}:{sig}", "b": f"{b}:{sig}", "n": len(ids), **t})
    for m in MODELS:
        for sig in SIGNALS:
            t = out["models"][m]["auroc"][sig]["S4"]["swap_test"]
            tests.append({"family": "AUROC vs 0.5, within-pair label swap (S4)", "a": f"{m}:{sig}", "b": "chance",
                          "n": out["models"][m]["auroc"][sig]["S4"]["pair_rank"]["pairs"], "diff": t["auroc"] - 0.5, "p": t["p"]})
        t = out["models"][m]["auroc"]["verbalized"]["S2"]["swap_test"]
        tests.append({"family": "AUROC vs 0.5, within-pair label swap (S2)", "a": f"{m}:verbalized", "b": "chance",
                      "n": out["models"][m]["auroc"]["verbalized"]["S2"]["pair_rank"]["pairs"], "diff": t["auroc"] - 0.5, "p": t["p"]})
    fams = collections.defaultdict(list)
    for i, t in enumerate(tests):
        fams[t["family"]].append(i)
    for idx in fams.values():
        for i, adj in zip(idx, holm([tests[i]["p"] for i in idx])):
            tests[i]["p_holm"] = adj
    out["tests"] = tests
    out["contamination_gap"] = contamination_gap()
    out["slice_composition"] = slice_composition()

    (R / "phase1_metrics.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/phase1.md").write_text(render(out))
    print("-> data/results/phase1_metrics.json, reports/phase1.md")


# ------------------------------------------------------------------ report
def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}%"


def ci(c, scale=100, d=1):
    return "—" if not c else f"[{scale * c[0]:.{d}f}, {scale * c[1]:.{d}f}]"


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def render(o) -> str:
    M = o["models"]
    L = ["# Phase 1 — re-analysis of existing data", "",
         "Generated by `.venv/bin/python scripts/phase1.py` from the saved result files in `data/results/` "
         "(no model calls; the response cache is not touched). Raw numbers: `data/results/phase1_metrics.json`.",
         f"All CIs are 95% percentile intervals from a commit-clustered bootstrap ({o['bootstrap']['reps']} resamples, seed 0). "
         f"Conformal α = {o['alpha']}.", ""]

    sc = o["slice_composition"]
    c3 = M["qwen2.5-coder-3b"]["control"]["S4_logprob"]
    a3 = M["qwen2.5-coder-3b"]["auroc"]
    s7 = M["qwen2.5-coder-7b"]["auroc"]["selfcons"]["S4"]
    L += ["## Summary", "",
          f"* **Shift is the cause of the 3B coverage failure.** With logprob, thresholds fitted on S3 give "
          f"{pct(c3['repeated_S3']['cov']['mean'])} coverage on random halves of the paired slice; thresholds fitted on the other half "
          f"of the paired slice give {pct(c3['repeated']['cov']['mean'])} (5th–95th pct {pct(c3['repeated']['cov']['p5'], 0)}–"
          f"{pct(c3['repeated']['cov']['p95'], 0)}). Coverage returns, but only by abstaining on "
          f"{pct(c3['repeated']['abstain']['mean'], 0)} of inputs, because the score carries no information on paired data. "
          "For the round-2 models S3-fitted and in-distribution coverage are about the same (there was little shift to begin with).",
          f"* **Confidence is informative on non-paired data, not on pairs.** 3B AUROC on S3 is {f3(a3['verbalized']['S3']['auroc'])} / "
          f"{f3(a3['logprob']['S3']['auroc'])} / {f3(a3['selfcons']['S3']['auroc'])} (verbalized / logprob / self-consistency) against "
          f"{f3(a3['verbalized']['S4']['auroc'])} / {f3(a3['logprob']['S4']['auroc'])} / {f3(a3['selfcons']['S4']['auroc'])} on S4. "
          "But see the slice-composition caveat below: the safe half of S1 and S3 is a single commit.",
          f"* **One significant below-chance signal.** Qwen2.5-Coder-7B self-consistency ranks the *patched* version above the vulnerable "
          f"one within pairs (within-pair AUROC {f3(s7['pair_rank']['auroc'])}, label-swap p = {s7['swap_test']['p']:.3f}, Holm-adjusted "
          "in the p-value table). Every other signal is indistinguishable from chance within pairs.",
          "* **No model differs from another on the paired set** (McNemar, per function and per pair, all Holm p > 0.05). "
          "On S1 the 3B beats Phi-4-mini and the 7B, but S1's safe class is a single commit (below).",
          "* **Pair counts change from 387 to 401** (1e); PA moves by at most 0.3 points.", "",
          "## New finding: the “balanced random” slices S1 and S3 are not random", "",
          "`_balanced_sample` in `cli.py` takes the *first* n/2 vulnerable and the *first* n/2 safe functions in file order. In the "
          "PrimeVul files the first 50 safe functions all belong to one fixing commit:", "",
          "| Slice | Vulnerable half: functions / commits / top project | Safe half: functions / commits / project |", "|---|---|---|"]
    for name, s in sc.items():
        L.append(f"| {name} | {s['vuln_n']} / {s['vuln_commits']} / {s['vuln_top']} | {s['safe_n']} / {s['safe_commits']} / {s['safe_top']} |")
    L += ["", "Consequences: (i) the S1 accuracy (77.3% for the 3B), and the 77% → 5% contrast built on it, compare against a safe class that "
          "is 50 functions of one Chrome commit; (ii) S3, the calibration split, has the same structure, so “calibrated on S3” means calibrated "
          "on one commit's safe functions; (iii) commit-clustered CIs on S1 and S3 are very wide (the safe class is one cluster), which is the "
          "honest width. Fixing this needs new model calls (re-draw S1 and S3 as commit-stratified random samples and re-run) and is "
          "proposed for Phase 2. The paired slices S2/S4 are not affected.", ""]

    # 1e first: it changes the pair counts used everywhere else
    L += ["## 1e. Why “Same verdict” ≠ 1 − (P-C + P-R)/N in Table 14", "",
          "Two independent causes, both in `pairwise()` of `scripts/analyze_round2.py` (and the library's `pairwise_accuracy`):", "",
          "1. **Unparsed replies.** A pair where either verdict is unparsed was counted in N but in none of P-C, P-V, P-B, P-R. "
          "The 3B model has no unparsed S2 replies, which is why its row adds up and the others do not.",
          "2. **Pairs keyed on the commit.** `pair_id` is the fixing commit, and 12 commits hold two or three pairs "
          "(10 × 2, 2 × 3). Keying a dict on (commit, variant) kept only the last pair of each such commit, so 14 complete "
          "pairs were silently dropped (401 → 387) for every model. Pairs are now matched in source order (`vulndetect.eval.stats.pair_up`).", "",
          "| Model | Old N | Old P-C / P-R / P-V / P-B / unparsed | Old “same” | New N | New P-C / P-R / P-V / P-B / unparsed | Same (all N) | Same (parsed pairs) | PA strict [CI] | PA parsed [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, e in M.items():
        a, b = e["pairs_old"], e["pairs"]
        fa = lambda c: " / ".join(str(c.get(k, 0)) for k in ("P-C", "P-R", "P-V", "P-B", "unparsed"))
        L.append(f"| {NAMES[m]} | {a['pairs']} | {fa(a['cats'])} | {pct(a['same_verdict'])} | {b['pairs']} | {fa(b['cats'])} | "
                 f"{pct(b['same_over_all'])} | {pct(b['same_over_parsed'])} | {pct(b['pa_strict'])} {ci(b['pa_strict_ci'])} | "
                 f"{pct(b['pa_parsed'])} {ci(b['pa_parsed_ci'])} |")
    L += ["", "PA strict counts a pair with an unparsed verdict as wrong (denominator = all complete pairs); "
          "PA parsed drops those pairs. Four of the 401 PrimeVul pairs join two *different* functions of the same commit "
          "(e.g. `HttpFileImpl::save` / `saveAs`, `relocs` / `maps`); that is how the source file pairs them, and it is "
          "a small instance of PrimeVul label noise.", ""]

    L += ["## 1a. In-distribution control (one fixed commit-grouped split)", "",
          "The paired slice is split into two halves with no fixing commit on both sides (seed 0). Temperature and conformal "
          "thresholds are fitted on one half and evaluated on the other, in both directions. For comparison, the S3 → half "
          "columns score **the same test half** with thresholds fitted on S3 (the shifted calibration used in the paper), so the "
          "only difference between the columns is where the calibration data came from.", "",
          "| Model | Signal (slice) | n cal → test | Cov. split A→B / B→A | Cov. Mondrian A→B / B→A | Abstain split A→B / B→A | Set size A→B / B→A | Cov. split S3→B / S3→A |",
          "|---|---|---|---|---|---|---|---|"]
    for m, e in M.items():
        for key, c in e["control"].items():
            f = c["fixed"]
            ab, ba = f["A_to_B"], f["B_to_A"]
            sig = key.split("_", 1)[1]
            L.append(f"| {NAMES[m]} | {SIG_NAMES[sig]} ({key.split('_')[0]}) | {ab['n_cal']} → {ab['n_test']} | "
                     f"{pct(ab['cov'])} / {pct(ba['cov'])} | {pct(ab['cov_m'])} / {pct(ba['cov_m'])} | "
                     f"{pct(ab['abstain'])} / {pct(ba['abstain'])} | {ab['size']:.2f} / {ba['size']:.2f} | "
                     f"{pct(f['S3_to_B']['cov'])} / {pct(f['S3_to_A']['cov'])} |")

    L += ["", f"## 1b. Repeated commit-grouped splits ({o['n_splits']} random 50/50 splits)", "",
          "Mean and 5th–95th percentile over splits. “≥ 90%” is the share of splits whose test-half coverage reached the target "
          "(split conformal guarantees ≥ 90% only *on average* over calibration draws, so individual splits may fall below). "
          "The last column scores the same test halves with S3-fitted thresholds.", "",
          "| Model | Signal (slice) | Coverage split, mean [p5, p95] | ≥ 90% | Coverage Mondrian, mean [p5, p95] | Abstain split, mean [p5, p95] | Set size, mean | Coverage S3-fitted, mean [p5, p95] |",
          "|---|---|---|---|---|---|---|---|"]
    for m, e in M.items():
        for key, c in e["control"].items():
            r, s3 = c["repeated"], c.get("repeated_S3", {})
            sig = key.split("_", 1)[1]
            rng_ = lambda d: f"{pct(d['mean'])} [{pct(d['p5'], 0)}, {pct(d['p95'], 0)}]"
            L.append(f"| {NAMES[m]} | {SIG_NAMES[sig]} ({key.split('_')[0]}) | {rng_(r['cov'])} | {pct(r['cov']['share_ge_target'], 0)} | "
                     f"{rng_(r['cov_m'])} | {rng_(r['abstain'])} | {r['size']['mean']:.2f} | {rng_(s3['cov']) if s3 else '—'} |")

    L += ["", "## 1c. AUROC under the paired design", "",
          "AUROC is computed over every (vulnerable, safe) comparison in the slice. In the paired slice only one of those "
          "comparisons per function is with its own twin (about 1/70 of comparisons on S4, 1/400 on S2), so identical scores "
          "*within* a pair cannot by themselves pull the global AUROC to 0.5. What does produce ties is that the signals take "
          "few distinct values (the 3B's verbalized confidence takes two). The table therefore separates four views: "
          "(i) the usual AUROC over all functions, with the share of tied comparisons; (ii) AUROC restricted to pairs whose two "
          "verdicts differ (P-C and P-R pairs), where no within-pair tie is possible; (iii) the within-pair ranking AUROC "
          "P(s(vulnerable) > s(patched)) + ½ P(tie), which is the quantity the paired design is built to measure, with its tie share "
          "and a within-pair label-swap permutation p-value; and (iv) AUROC on the non-paired slices S3 (validation) and S1 (test, "
          "verbalized only).", "",
          "| Model | Signal | S4 all fns [CI] | tied comps | distinct values | Discordant pairs: n, AUROC [CI] | Within-pair AUROC [CI] | pairs tied | swap p | S3 (non-paired) [CI] | S1 (non-paired) [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, e in M.items():
        for sig in SIGNALS:
            a = e["auroc"][sig]
            s4, s3 = a["S4"], a["S3"]
            s1 = a.get("S1")
            L.append(f"| {NAMES[m]} | {SIG_NAMES[sig]} | {f3(s4['auroc'])} {ci(s4['auroc_ci'], 1, 2)} | {pct(s4['tied_comparisons'], 0)} | "
                     f"{s4['distinct_values']} | {s4['discordant_pairs']}, {f3(s4.get('auroc_discordant'))} {ci(s4.get('auroc_discordant_ci'), 1, 2)} | "
                     f"{f3(s4['pair_rank']['auroc'])} {ci(s4['pair_rank']['ci'], 1, 2)} | {pct(s4['pair_rank']['tied'], 0)} | "
                     f"{s4['swap_test']['p']:.3f} | {f3(s3['auroc'])} {ci(s3['auroc_ci'], 1, 2)} | "
                     f"{(f3(s1['auroc']) + ' ' + ci(s1['auroc_ci'], 1, 2)) if s1 else '—'} |")
    L += ["", "Verbalized confidence on the full paired set S2 (larger n):", "",
          "| Model | S2 all fns [CI] | tied comps | Discordant pairs: n, AUROC [CI] | Within-pair AUROC [CI] | pairs tied | swap p |",
          "|---|---|---|---|---|---|---|"]
    for m, e in M.items():
        s = e["auroc"]["verbalized"]["S2"]
        L.append(f"| {NAMES[m]} | {f3(s['auroc'])} {ci(s['auroc_ci'], 1, 2)} | {pct(s['tied_comparisons'], 0)} | "
                 f"{s['discordant_pairs']}, {f3(s.get('auroc_discordant'))} {ci(s.get('auroc_discordant_ci'), 1, 2)} | "
                 f"{f3(s['pair_rank']['auroc'])} {ci(s['pair_rank']['ci'], 1, 2)} | {pct(s['pair_rank']['tied'], 0)} | {s['swap_test']['p']:.3f} |")

    L += ["", "## 1d. Detection with commit-clustered CIs", "",
          "| Model | S1 acc [CI] | S2 acc per fn [CI] | PA strict [CI] | Precision on S1 (balanced) | Precision at PrimeVul base rate (2.21%) [CI] |",
          "|---|---|---|---|---|---|"]
    for m, e in M.items():
        pb = e["precision_at_base_rate"]
        L.append(f"| {NAMES[m]} | {pct(e['S1']['acc'])} {ci(e['S1']['acc_ci'])} | {pct(e['S2']['acc'])} {ci(e['S2']['acc_ci'])} | "
                 f"{pct(e['pairs']['pa_strict'])} {ci(e['pairs']['pa_strict_ci'])} | {pb['S1_precision_balanced']:.3f} | "
                 f"{pb['S1_precision_at_base']:.3f} {ci(pb['S1_precision_at_base_ci'], 1, 3)} |")
    L += ["", "Precision at the base rate π is TPR·π / (TPR·π + FPR·(1 − π)), using each model's S1 TPR and FPR and π = 549/24,788 "
          "(PrimeVul test). It assumes S1's TPR/FPR carry over to the full test split. S1 CIs are wide and lopsided because S1's safe "
          "half is one commit, i.e. one bootstrap cluster (see above); the S1 rows should be re-estimated on a re-drawn S1.", "",
          "Contamination gap Δ = seen − unseen on the 200 matched pairs, re-estimated with a bootstrap clustered on the PrimeVul commit:", "",
          "| Model | Δ acc [clustered CI] | Δ PA [clustered CI] | n |", "|---|---|---|---|"]
    for m, g in o["contamination_gap"].items():
        L.append(f"| {NAMES[m]} | {100 * g['acc']['gap']:+.1f} {ci(g['acc']['ci_clustered'])} | {100 * g['pa']['gap']:+.1f} {ci(g['pa']['ci_clustered'])} | {g['acc']['n']} |")

    L += ["", "### p-values", "",
          "McNemar: exact two-sided, strict scoring (unparsed = wrong), on functions scored by both models. AUROC differences: "
          f"two-sided permutation test ({REPS} permutations) swapping rank-normalised scores between the two arms for whole commits. "
          "AUROC vs 0.5: within-pair label-swap permutation. Holm adjustment within each family.", "",
          "| Family | A | B | n | A-only / B-only (or diff) | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for t in o["tests"]:
        eff = f"{t['a_only']} / {t['b_only']}" if "a_only" in t else f"{t['diff']:+.3f}"
        L.append(f"| {t['family']} | {t['a']} | {t['b']} | {t['n']} | {eff} | {t['p']:.4f} | {t['p_holm']:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
