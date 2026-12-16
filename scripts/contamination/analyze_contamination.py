"""Contamination analysis (study C): seen (PrimeVul) vs unseen (post-cutoff) on matched pairs.

Outputs, per model:
  * detection on matched seen vs matched unseen pairs: per-function accuracy, pairwise
    accuracy, P-C / P-R, and the gap Delta = seen - unseen with a paired bootstrap CI;
  * memorization: Min-K% Prob membership-inference AUROC (seen vs unseen), verbatim
    extraction similarity, and whether Min-K% predicts a correct pair on seen data
    after controlling for length and complexity (logistic regression, bootstrap CI);
and, model-free:
  * a TF-IDF + logistic-regression baseline trained on PrimeVul train, scored on both
    matched sets. Similar baseline scores => the sets are equally "easy", so a model
    gap reflects contamination rather than difficulty.

Usage:  .venv/bin/python scripts/contamination/analyze_contamination.py [out.json]
"""

from __future__ import annotations

import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vulndetect.data.matching import MatchedPair, build_matched_set, complexity_proxy  # noqa: E402
from vulndetect.data.schema import load_jsonl  # noqa: E402

R = ROOT / "data/results"
SEEN = ROOT / "data/processed/primevul/test_paired.jsonl"
UNSEEN = ROOT / "data/processed/postcutoff/pairs.jsonl"
MATCHES = ROOT / "data/processed/postcutoff/matches.json"  # frozen by select_matched.py
TRAIN = ROOT / "data/processed/primevul/train.jsonl"
rng = np.random.default_rng(0)

# probe name -> seen-results file (full paired S2 run)
MODELS = {
    "qwen2.5-coder-3b": "eval_qwencoder3b_paired.jsonl",
    "phi-4-mini": "r2_phi-4-mini_S2.jsonl",
    "qwen3-4b": "r2_qwen3-4b_S2.jsonl",
    "qwen2.5-coder-7b": "r2_qwen2.5-coder-7b_S2.jsonl",
}


def load_rows(path: Path) -> dict[str, dict]:
    return {r["sample_id"]: r for r in map(json.loads, open(path))} if path.exists() else {}


def pair_outcomes(rows: dict[str, dict], pairs: list[tuple[str, str]]) -> list[tuple[int | None, int | None]]:
    """(pred on vulnerable, pred on patched) per pair; None when skipped/unparsed/missing."""
    out = []
    for v, p in pairs:
        rv, rp = rows.get(v), rows.get(p)
        pv = None if not rv or rv.get("skipped") else rv.get("pred")
        pp = None if not rp or rp.get("skipped") else rp.get("pred")
        out.append((pv, pp))
    return out


def stats(outc: list[tuple[int | None, int | None]]) -> dict:
    ok = [(a, b) for a, b in outc if a is not None and b is not None]
    if not ok:
        return {"pairs": 0}
    pc = np.array([a == 1 and b == 0 for a, b in ok], float)
    acc = np.array([(a == 1) + (b == 0) for a, b in ok], float) / 2
    cats = collections.Counter({(1, 0): "P-C", (1, 1): "P-V", (0, 0): "P-B", (0, 1): "P-R"}[(a, b)] for a, b in ok)
    return {"pairs": len(ok), "pa": float(pc.mean()), "acc": float(acc.mean()), "cats": dict(cats)}


def paired_gap(seen_o, unseen_o, key: str, reps: int = 2000) -> dict:
    """Bootstrap CI of seen - unseen over matched pairs (resampling the match units)."""
    def val(a, b):
        if a is None or b is None:
            return None
        return float(a == 1 and b == 0) if key == "pa" else ((a == 1) + (b == 0)) / 2
    units = [(val(*s), val(*u)) for s, u in zip(seen_o, unseen_o)]
    units = [(s, u) for s, u in units if s is not None and u is not None]
    if len(units) < 10:
        return {"n": len(units)}
    d = np.array([s - u for s, u in units])
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return {"n": len(units), "gap": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def tfidf_baseline(seen_pairs, unseen_pairs, code: dict[str, str], n_per_class: int = 5000) -> dict:
    vul, safe = [], []
    with open(TRAIN) as f:
        for line in f:
            d = json.loads(line)
            (vul if d["label"] == 1 else safe).append(d["code"])
    random.seed(0)
    safe = random.sample(safe, min(len(safe), n_per_class))
    vul = vul[:n_per_class]
    X = vul + safe
    y = [1] * len(vul) + [0] * len(safe)
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|\S", ngram_range=(1, 2), min_df=3, max_features=50000)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(vec.fit_transform(X), y)

    def score(pairs):
        ids = [i for pr in pairs for i in pr]
        pred = dict(zip(ids, clf.predict(vec.transform([code[i] for i in ids]))))
        return stats([(int(pred[v]), int(pred[p])) for v, p in pairs])
    return {"seen": score(seen_pairs), "unseen": score(unseen_pairs), "train_size": len(X)}


def memorization(probe_path: Path, seen_vuln: set[str], unseen_vuln: set[str], seen_rows: dict, seen_pairs,
                  matched_patched: tuple[set[str], set[str]] = (set(), set())) -> dict:
    if not probe_path.exists():
        return {}
    P = {r["id"]: r for r in map(json.loads, open(probe_path))}
    s = [P[i] for i in seen_vuln if i in P]
    u = [P[i] for i in unseen_vuln if i in P]
    out = {"n_seen": len(s), "n_unseen": len(u)}
    if s and u:
        for k in ("min_k20", "mean_lp", "zlib_ratio"):
            sign = -1 if k == "zlib_ratio" else 1  # lower zlib ratio = more familiar
            y = [1] * len(s) + [0] * len(u)
            out[f"mia_auroc_{k}"] = float(roc_auc_score(y, [sign * r[k] for r in s + u]))
        # Patched versions: the unseen ones postdate every model's cutoff (the pre-fix code may not),
        # so this is the cleaner membership test.
        ps = [P[i] for i in matched_patched[0] if i in P]
        pu = [P[i] for i in matched_patched[1] if i in P]
        if ps and pu:
            y = [1] * len(ps) + [0] * len(pu)
            out["mia_auroc_min_k20_patched"] = float(roc_auc_score(y, [r["min_k20"] for r in ps + pu]))
            out["mia_auroc_zlib_ratio_patched"] = float(roc_auc_score(y, [-r["zlib_ratio"] for r in ps + pu]))
        ex_s = [r["extract_ratio"] for r in s if "extract_ratio" in r]
        ex_u = [r["extract_ratio"] for r in u if "extract_ratio" in r]
        if ex_s and ex_u:
            out["extract_ratio_seen"] = float(np.mean(ex_s))
            out["extract_ratio_unseen"] = float(np.mean(ex_u))
    # Does familiarity predict a correct pair on seen data, controlling for difficulty?
    rows = []
    for v, p in seen_pairs:
        rv, rp = seen_rows.get(v), seen_rows.get(p)
        if v in P and rv and rp and not rv.get("skipped") and not rp.get("skipped"):
            correct = int(rv.get("pred") == 1 and rp.get("pred") == 0)
            rows.append((P[v]["min_k20"], math.log1p(P[v]["n_tokens"]), correct))
    if len(rows) > 30 and len({r[2] for r in rows}) == 2:
        A = np.array(rows)
        X = (A[:, :2] - A[:, :2].mean(0)) / (A[:, :2].std(0) + 1e-9)
        y = A[:, 2]
        coefs = []
        for _ in range(500):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) < 2:
                continue
            coefs.append(LogisticRegression().fit(X[i], y[i]).coef_[0][0])
        b = LogisticRegression().fit(X, y).coef_[0][0]
        out["mink_predicts_correct"] = {"beta_std": float(b), "ci": [float(np.percentile(coefs, 2.5)), float(np.percentile(coefs, 97.5))], "n": len(rows)}
    return out


def main():
    seen_s = load_jsonl(SEEN)
    unseen_s = load_jsonl(UNSEEN)
    code = {s.id: s.code for s in seen_s + unseen_s}
    by_pair = collections.defaultdict(dict)
    for s in seen_s + unseen_s:
        by_pair[s.pair_id][s.variant] = s.id

    if MATCHES.exists():
        matches = [MatchedPair(**m) for m in json.loads(MATCHES.read_text())]
    else:
        matches = build_matched_set(seen_s, unseen_s)
    seen_pairs = [(by_pair[m.seen_pair_id]["vulnerable"], by_pair[m.seen_pair_id]["patched"]) for m in matches]
    unseen_pairs = [(by_pair[m.unseen_pair_id]["vulnerable"], by_pair[m.unseen_pair_id]["patched"]) for m in matches]
    all_seen_pairs = [(d["vulnerable"], d["patched"]) for pid, d in by_pair.items()
                      if "vulnerable" in d and "patched" in d and d["vulnerable"].startswith("primevul")]
    result = {
        "n_unseen_pairs": len({s.pair_id for s in unseen_s}),
        "n_matched": len(matches),
        "cwe_exact_rate": float(np.mean([m.cwe_exact for m in matches])) if matches else None,
        "match_balance": {
            "len_seen": float(np.median([len(code[v]) for v, _ in seen_pairs])) if matches else None,
            "len_unseen": float(np.median([len(code[v]) for v, _ in unseen_pairs])) if matches else None,
            "cx_seen": float(np.median([complexity_proxy(code[v]) for v, _ in seen_pairs])) if matches else None,
            "cx_unseen": float(np.median([complexity_proxy(code[v]) for v, _ in unseen_pairs])) if matches else None,
        },
        "tfidf": tfidf_baseline(seen_pairs, unseen_pairs, code) if matches else None,
        "models": {},
    }
    for m, seen_file in MODELS.items():
        seen_rows = load_rows(R / seen_file)
        unseen_rows = load_rows(R / "contam" / f"unseen_{m}.jsonl")
        if not seen_rows or not unseen_rows:
            continue
        so, uo = pair_outcomes(seen_rows, seen_pairs), pair_outcomes(unseen_rows, unseen_pairs)
        result["models"][m] = {
            "seen": stats(so), "unseen": stats(uo),
            "gap_acc": paired_gap(so, uo, "acc"), "gap_pa": paired_gap(so, uo, "pa"),
            "memorization": memorization(R / "contam" / f"mem_{m}.jsonl", {v for v, _ in all_seen_pairs},
                                         {v for v, _ in unseen_pairs}, seen_rows, all_seen_pairs,
                                         ({p for _, p in seen_pairs}, {p for _, p in unseen_pairs})),
        }
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "contamination_analysis.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "models"}, indent=1))
    for m, e in result["models"].items():
        s, u = e["seen"], e["unseen"]
        print(f"{m:17s} seen acc {s.get('acc', 0):.3f} PA {s.get('pa', 0):.3f} | unseen acc {u.get('acc', 0):.3f} PA {u.get('pa', 0):.3f} "
              f"| gap acc {e['gap_acc'].get('gap', float('nan')):+.3f} {e['gap_acc'].get('ci')} | mem {e['memorization']}")
    print("->", out)


if __name__ == "__main__":
    main()
