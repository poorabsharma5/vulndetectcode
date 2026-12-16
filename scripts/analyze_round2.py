"""Cross-model analysis of round-2 results (cache-free: reads saved result files only).

Usage:  .venv/bin/python scripts/analyze_round2.py [out.json]

Detection on S2 uses the common subset (first 400 paired functions) so every model is
compared on the same pairs; full-S2 numbers are added when a model has a full run.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

from vulndetect.calibrate.collect import ConfidenceRecord
from vulndetect.calibrate.study import analyze_signal
from vulndetect.eval.metrics import vd_score
from vulndetect.eval.stats import cluster_bootstrap_ci, pair_up

R = Path(__file__).resolve().parent.parent / "data/results"
SUBSET = 400
COMMIT = {}  # sample id -> fixing commit, the bootstrap cluster
for _split in ("valid", "test", "test_paired"):
    for _line in open(R.parent / "processed/primevul" / f"{_split}.jsonl"):
        _d = json.loads(_line)
        COMMIT[_d["id"]] = _d["pair_id"]

# name -> (S1 file, full S2 file, subset-only S2 file, Study A name, size)
MODELS = {
    "qwen2.5-coder-3b": ("pilot_qwencoder3b.jsonl", "eval_qwencoder3b_paired.jsonl", None, "pilot-local", "3B"),
    "phi-4-mini": ("r2_phi-4-mini_S1.jsonl", "r2_phi-4-mini_S2.jsonl", "r2_phi-4-mini_S2_400.jsonl", "phi-4-mini", "3.8B"),
    "qwen3-4b": ("r2_qwen3-4b_S1.jsonl", "r2_qwen3-4b_S2.jsonl", "r2_qwen3-4b_S2_400.jsonl", "qwen3-4b", "4B"),
    "qwen2.5-coder-7b": ("r2_qwen2.5-coder-7b_S1.jsonl", "r2_qwen2.5-coder-7b_S2.jsonl", "r2_qwen2.5-coder-7b_S2_400.jsonl", "qwen2.5-coder-7b", "7B"),
}
FOOTER = re.compile(r"VERDICT:\s*\**\s*(VULNERABLE|SAFE)", re.I)
CONF = re.compile(r"CONFIDENCE:\s*\**\s*[0-9.]+", re.I)


def load(path):
    return [json.loads(line) for line in open(path)]


def boot(stat, ids, reps=2000):
    """95% CI from a bootstrap that resamples whole fixing commits (seed 0)."""
    return cluster_bootstrap_ci(stat, [COMMIT.get(i, i) for i in ids], reps)


def f1(y, p):
    tp = ((y == 1) & (p == 1)).sum()
    return float(2 * tp / max(1, 2 * tp + ((y == 0) & (p == 1)).sum() + ((y == 1) & (p == 0)).sum()))


def detection(rows):
    scored = [r for r in rows if not r["skipped"]]
    ok = [r for r in scored if r["pred"] is not None]
    y = np.array([r["label"] for r in ok])
    p = np.array([r["pred"] for r in ok])
    ids = [r["sample_id"] for r in ok]
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    tn, fn = int(((y == 0) & (p == 0)).sum()), int(((y == 1) & (p == 0)).sum())
    conf = [r for r in ok if r["p_vuln"] is not None]
    toks = [r["usage"].get("completion_tokens") for r in scored if r.get("usage")]
    return dict(
        n=len(rows), scored=len(scored), parsed=len(ok), tp=tp, fp=fp, tn=tn, fn=fn,
        footer=float(np.mean([bool(FOOTER.search(r["text"]) and CONF.search(r["text"])) for r in scored])),
        acc=float((y == p).mean()), acc_ci=boot(lambda i: (y[i] == p[i]).mean(), ids),
        precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), f1=f1(y, p),
        f1_ci=boot(lambda i: f1(y[i], p[i]), ids), fpr=fp / max(1, fp + tn), pred_vuln=float(p.mean()),
        vds=vd_score(np.array([r["label"] for r in conf]), np.array([r["p_vuln"] for r in conf])),
        med_tokens=float(np.median([t for t in toks if t is not None])) if toks else None,
    )


def pairwise(rows):
    # pair_id is the fixing commit and can hold several pairs: pair in source order.
    full = [(v, q) for v, q in pair_up(rows) if not v["skipped"] and not q["skipped"]]
    names = {(1, 0): "P-C", (1, 1): "P-V", (0, 0): "P-B", (0, 1): "P-R"}
    cats = collections.Counter(names.get((v["pred"], q["pred"]), "unparsed") for v, q in full)
    c = np.array([v["pred"] == 1 and q["pred"] == 0 for v, q in full])
    parsed = len(full) - cats["unparsed"]
    # pa is strict (a pair with an unparsed verdict counts as wrong); same_verdict is over parsed pairs
    return dict(pairs=len(full), parsed_pairs=parsed, pa=float(c.mean()),
                pa_ci=boot(lambda i: c[i].mean(), [v["sample_id"] for v, _ in full]),
                cats=dict(cats), same_verdict=(cats["P-V"] + cats["P-B"]) / parsed)


def study_a(name):
    recs = {}
    for split in ("calib", "eval"):
        f = R / f"studyA_{name}_{split}.jsonl"
        if not f.exists():
            return None
        recs[split] = [ConfidenceRecord(d["sample_id"], d["label"], d["pair_id"], d["variant"],
                                        d["pred_verbalized"], d["p_verbalized"], d["p_logprob"],
                                        d["p_selfcons"], d["sc_n"], skipped=d["skipped"]) for d in load(f)]
    out = {}
    for sig, attr in (("verbalized", "p_verbalized"), ("logprob", "p_logprob"), ("selfcons", "p_selfcons")):
        res = analyze_signal(recs["calib"], recs["eval"], sig, alpha=0.1)
        if res is None:
            continue
        acc = {s: float(np.mean([(getattr(r, attr) >= 0.5) == r.label for r in recs[s]
                                 if getattr(r, attr) is not None and not r.skipped])) for s in recs}
        out[sig] = {**res.__dict__, "acc_calib": acc["calib"], "acc_eval": acc["eval"]}
    return out


def main():
    result = {}
    for m, (s1, s2_full, s2_sub, sa, size) in MODELS.items():
        if not (R / s1).exists():
            continue
        full_path = R / s2_full
        s2 = load(full_path) if full_path.exists() else (load(R / s2_sub) if s2_sub and (R / s2_sub).exists() else None)
        if s2 is None:
            continue
        e = {"size": size, "S1": detection(load(R / s1))}
        e["S2_subset"] = {**detection(s2[:SUBSET]), **pairwise(s2[:SUBSET])}
        if len(s2) > SUBSET:
            e["S2_full"] = {**detection(s2), **pairwise(s2)}
        e["studyA"] = study_a(sa)
        result[m] = e
    out = sys.argv[1] if len(sys.argv) > 1 else str(R / "round2_analysis.json")
    json.dump(result, open(out, "w"), indent=1, default=float)
    for m, e in result.items():
        a, b = e["S1"], e["S2_subset"]
        print(f"{m:17s} S1 acc {a['acc']:.3f} FPR {a['fpr']:.2f} | S2sub acc {b['acc']:.3f} PA {b['pa']:.3f} "
              f"P-C {b['cats'].get('P-C', 0)} P-R {b['cats'].get('P-R', 0)} pairs {b['pairs']} same {b['same_verdict']:.2f}"
              + (f" | full PA {e['S2_full']['pa']:.3f} ({e['S2_full']['pairs']} pairs)" if "S2_full" in e else ""))
        for sig, v in (e["studyA"] or {}).items():
            print(f"    {sig:10s} ECE {v['ece_raw']:.3f}->{v['ece_cal']:.3f} AUROC {v['auroc']:.3f} "
                  f"cov {v['cov_marginal']:.2f} abstain {v['abstain_marginal']:.2f} acc {v['acc_calib']:.2f}->{v['acc_eval']:.2f}")
    print("->", out)


if __name__ == "__main__":
    main()
