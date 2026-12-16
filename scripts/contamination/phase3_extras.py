"""Phase 3 additions to the contamination study (no new model calls).

* 3.1 overlap of the harvested pairs with PrimeVul (exact and normalised), and a hand-check
  sample `data/processed/postcutoff/verify_sample.csv` (+ diffs in verify_sample_diffs.md)
* 3.2 covariate balance (standardised mean differences) before and after matching
* 3.4 membership-inference AUROC with clustered bootstrap CIs
* 3.5 extraction: exact-match rate and similarity, seen vs unseen
* 3.6 memorization regression with commit-clustered standard errors
Writes data/results/phase3_metrics.json and reports/phase3.md.

Usage:  .venv/bin/python scripts/contamination/phase3_extras.py
"""

from __future__ import annotations

import ast
import collections
import csv
import difflib
import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from vulndetect.data.matching import complexity_proxy
from vulndetect.data.primevul import _guess_lang
from vulndetect.eval.stats import cluster_bootstrap_ci, cluster_robust_logit, pair_up, smd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "data/results"
PV = ROOT / "data/processed/primevul"
PC = ROOT / "data/processed/postcutoff"
REPS = 2000
MODELS = {"qwen2.5-coder-3b": "eval_qwencoder3b_paired.jsonl", "phi-4-mini": "r2_phi-4-mini_S2.jsonl",
          "qwen3-4b": "r2_qwen3-4b_S2.jsonl", "qwen2.5-coder-7b": "r2_qwen2.5-coder-7b_S2.jsonl"}
NAMES = {"qwen2.5-coder-3b": "Qwen2.5-Coder-3B", "phi-4-mini": "Phi-4-mini",
         "qwen3-4b": "Qwen3-4B-2507", "qwen2.5-coder-7b": "Qwen2.5-Coder-7B"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def meta_of(r: dict) -> dict:
    m = r.get("meta") or {}
    return m if isinstance(m, dict) else ast.literal_eval(m)


def norm_ws(code: str) -> str:
    return re.sub(r"\s+", "", code)


def norm_full(code: str) -> str:
    """Strip comments, then whitespace (PrimeVul-style normalised duplicate check)."""
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return norm_ws(code)


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def covariates(code: str) -> tuple[float, float]:
    return math.log1p(len(code)), math.log1p(complexity_proxy(code))


def main():
    seen_rows = load(PV / "test_paired.jsonl")
    unseen_rows = load(PC / "pairs.jsonl")
    code = {r["id"]: r["code"] for r in seen_rows + unseen_rows}
    by_pair = collections.defaultdict(dict)
    for r in seen_rows + unseen_rows:
        by_pair[r["pair_id"]][r["variant"]] = r  # matches.json was built on this (last pair of a commit)
    matches = json.loads((PC / "matches.json").read_text())
    m_seen = [by_pair[m["seen_pair_id"]] for m in matches]
    m_unseen = [by_pair[m["unseen_pair_id"]] for m in matches]
    all_seen = [{"vulnerable": v, "patched": p} for v, p in pair_up(seen_rows)]
    all_unseen = [{"vulnerable": v, "patched": p} for v, p in pair_up(unseen_rows)]
    out = {}

    # ---- 3.1 overlap with PrimeVul (all splits)
    pv_ws, pv_full = set(), set()
    for split in ("train", "valid", "test"):
        for line in open(PV / f"{split}.jsonl"):
            c = json.loads(line)["code"]
            pv_ws.add(h(norm_ws(c)))
            pv_full.add(h(norm_full(c)))
    def overlap(pairs):
        fns = [p[v]["code"] for p in pairs for v in ("vulnerable", "patched")]
        return {"functions": len(fns), "exact_ws": sum(h(norm_ws(c)) in pv_ws for c in fns),
                "normalised": sum(h(norm_full(c)) in pv_full for c in fns)}
    out["overlap_with_primevul"] = {"all_unseen": overlap(all_unseen), "matched_unseen": overlap(m_unseen)}
    intra = collections.Counter(h(norm_full(p["vulnerable"]["code"])) for p in all_unseen)
    out["intra_unseen_normalised_dups"] = sum(c - 1 for c in intra.values() if c > 1)

    # ---- 3.2 balance before / after matching (vulnerable versions)
    def cov_table(seen, unseen):
        xs = np.array([covariates(p["vulnerable"]["code"]) for p in seen])
        xu = np.array([covariates(p["vulnerable"]["code"]) for p in unseen])
        # same heuristic on both sides: PrimeVul's lang field is guessed from code, the harvest's from file extensions
        lang = lambda ps: np.array([_guess_lang(p["vulnerable"]["code"]) == "cpp" for p in ps], float)
        cs = collections.Counter(p["vulnerable"]["cwe"] for p in seen)
        cu = collections.Counter(p["vulnerable"]["cwe"] for p in unseen)
        tv = 0.5 * sum(abs(cs[k] / len(seen) - cu[k] / len(unseen)) for k in set(cs) | set(cu))
        return {"n_seen": len(seen), "n_unseen": len(unseen),
                "smd_log_len": smd(xs[:, 0], xu[:, 0]), "smd_log_cx": smd(xs[:, 1], xu[:, 1]),
                "smd_cpp": smd(lang(seen), lang(unseen)), "cwe_total_variation": float(tv),
                "median_chars": [float(np.median(np.expm1(xs[:, 0]))), float(np.median(np.expm1(xu[:, 0])))],
                "median_branches": [float(np.median(np.expm1(xs[:, 1]))), float(np.median(np.expm1(xu[:, 1])))]}
    out["balance"] = {"before": cov_table(all_seen, all_unseen), "after": cov_table(m_seen, m_unseen),
                      "cwe_exact_after": float(np.mean([m["cwe_exact"] for m in matches]))}

    # ---- 3.4 / 3.5 / 3.6 per model
    seen_v = {p["vulnerable"]["id"] for p in all_seen}
    seen_p = {p["patched"]["id"] for p in m_seen}
    uns_v = {p["vulnerable"]["id"] for p in m_unseen}
    uns_p = {p["patched"]["id"] for p in m_unseen}
    cluster_of = {r["id"]: r["pair_id"] for r in seen_rows + unseen_rows}
    cwe_top = [c for c, _ in collections.Counter(r["cwe"] for r in seen_rows if r["variant"] == "vulnerable").most_common(5)]
    out["models"] = {}
    for m, s2 in MODELS.items():
        P = {r["id"]: r for r in load(R / "contam" / f"mem_{m}.jsonl")}
        e = out["models"][m] = {}
        for tag, pos, neg in (("vulnerable", seen_v, uns_v), ("patched", seen_p, uns_p)):
            ids = [i for i in pos if i in P] + [i for i in neg if i in P]
            y = np.array([1] * sum(i in P for i in pos) + [0] * sum(i in P for i in neg))
            s = np.array([P[i]["min_k20"] for i in ids])
            e[f"mia_min_k20_{tag}"] = {"auroc": float(roc_auc_score(y, s)), "n_seen": int(y.sum()), "n_unseen": int((1 - y).sum()),
                                      "ci": cluster_bootstrap_ci(lambda i: roc_auc_score(y[i], s[i]) if len(set(y[i])) == 2 else None,
                                                                 [cluster_of[i] for i in ids], REPS)}
        ex = {}
        for tag, ids in (("seen", seen_v), ("unseen", uns_v)):
            rows = [P[i] for i in ids if i in P and "extract_ratio" in P[i]]
            sim = np.array([r["extract_ratio"] for r in rows])
            exact = np.array([r["extract_exact_prefix_tokens"] >= r["extract_target_tokens"] for r in rows], float)
            ex[tag] = {"n": len(rows), "exact_match_rate": float(exact.mean()),
                       "mean_similarity": float(sim.mean()),
                       "similarity_ci": cluster_bootstrap_ci(lambda i: sim[i].mean(), [cluster_of[r["id"]] for r in rows], REPS),
                       "mean_exact_prefix_tokens": float(np.mean([r["extract_exact_prefix_tokens"] for r in rows]))}
        e["extraction"] = ex
        # regression on seen data: correct pair ~ Min-K% + length + complexity + CWE
        res = {r["sample_id"]: r for r in load(R / s2)}
        rows = []
        for p in all_seen:
            v, q = p["vulnerable"], p["patched"]
            rv, rq = res.get(v["id"]), res.get(q["id"])
            if v["id"] not in P or not rv or not rq or rv["skipped"] or rq["skipped"]:
                continue
            ln, cx = covariates(v["code"])
            rows.append((P[v["id"]]["min_k20"], ln, cx, v["cwe"], int(rv["pred"] == 1 and rq["pred"] == 0), v["pair_id"]))
        e["regression_pair"] = regress(rows, cwe_top)
        frows = []
        for r in seen_rows:
            rr = res.get(r["id"])
            if r["id"] not in P or not rr or rr["skipped"]:
                continue
            ln, cx = covariates(r["code"])
            frows.append((P[r["id"]]["min_k20"], ln, cx, r["cwe"], int(rr["pred"] == r["label"]), r["pair_id"]))
        e["regression_function"] = regress(frows, cwe_top)
    write_verify_sample(m_unseen)
    out["human_check"] = human_check(matches, by_pair)
    (R / "phase3_metrics.json").write_text(json.dumps(out, indent=1))
    (ROOT / "reports/phase3.md").write_text(render(out))
    print("-> data/results/phase3_metrics.json, reports/phase3.md, data/processed/postcutoff/verify_sample.csv")


def human_check(matches, by_pair) -> dict:
    """Authors' hand check of verify_sample.csv: error rate with an exact (Clopper-Pearson) 95% CI, and the
    seen - unseen gap recomputed without the pairs found mislabelled."""
    from scipy.stats import beta

    rows = list(csv.DictReader(open(PC / "verify_sample.csv")))
    v = [r["label_correct (Y/N/unsure)"].strip().lower() for r in rows]
    if not all(v):
        return {"complete": False}
    n, k = len(v), v.count("n")
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    bad = {r["pair_id"] for r in rows if r["label_correct (Y/N/unsure)"].strip().lower() == "n"}
    weak = [r["cve"] for r in rows if r["label_correct (Y/N/unsure)"].strip().lower() == "weak"]
    res = {"complete": True, "n": n, "wrong": k, "weak": len(weak), "correct": v.count("y"), "rate": k / n,
           "ci": [float(lo), float(hi)], "wrong_cves": sorted(r["cve"] for r in rows if r["pair_id"] in bad),
           "weak_cves": weak, "excluded_pairs": len(bad), "gap_excluding_wrong": {}}
    # Δ without the mislabelled pairs (same estimator as phase1.contamination_gap)
    for m, seen_file in MODELS.items():
        seen = {r["sample_id"]: r for r in load(R / seen_file)}
        uns = {r["sample_id"]: r for r in load(R / "contam" / f"unseen_{m}.jsonl")}
        pred = lambda rows_, i: None if i not in rows_ or rows_[i].get("skipped") else rows_[i].get("pred")
        d, cl = [], []
        for mt in matches:
            if mt["unseen_pair_id"] in bad:
                continue
            sv, sp = by_pair[mt["seen_pair_id"]]["vulnerable"]["id"], by_pair[mt["seen_pair_id"]]["patched"]["id"]
            uv, up = by_pair[mt["unseen_pair_id"]]["vulnerable"]["id"], by_pair[mt["unseen_pair_id"]]["patched"]["id"]
            a, b, c, e = pred(seen, sv), pred(seen, sp), pred(uns, uv), pred(uns, up)
            if None in (a, b, c, e):
                continue
            d.append(((a == 1) + (b == 0)) / 2 - ((c == 1) + (e == 0)) / 2)
            cl.append(mt["seen_pair_id"])
        d = np.array(d)
        res["gap_excluding_wrong"][m] = {"n": len(d), "gap": float(d.mean()),
                                         "ci": cluster_bootstrap_ci(lambda i: d[i].mean(), cl, REPS)}
    return res


def regress(rows, cwe_top) -> dict:
    A = np.array([r[:3] for r in rows], float)
    Z = (A - A.mean(0)) / A.std(0)
    D = np.array([[r[3] == c for c in cwe_top] for r in rows], float)
    X = np.c_[np.ones(len(rows)), Z, D]
    y = [r[4] for r in rows]
    fit = cluster_robust_logit(X, y, [r[5] for r in rows])
    return {"n": fit["n"], "clusters": fit["clusters"], "positives": int(sum(y)),
            "beta_mink": fit["coef"][1], "se_mink": fit["se"][1], "ci_mink": fit["ci"][1],
            "beta_len": fit["coef"][2], "ci_len": fit["ci"][2], "beta_cx": fit["coef"][3], "ci_cx": fit["ci"][3],
            "cwe_dummies": cwe_top}


def write_verify_sample(m_unseen, n: int = 30, seed: int = 2026):
    random.seed(seed)
    pick = random.sample(m_unseen, n)
    old = {}
    if (PC / "verify_sample.csv").exists():  # never overwrite verdicts entered by hand
        old = {r["pair_id"]: r for r in csv.DictReader(open(PC / "verify_sample.csv"))}
    with open(PC / "verify_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["#", "pair_id", "cve", "cwe", "repo", "function", "file", "commit_url", "nvd_url",
                    "label_correct (Y/N/unsure)", "notes"])
        for k, p in enumerate(pick, 1):
            mt = meta_of(p["vulnerable"])
            w.writerow([k, p["vulnerable"]["pair_id"], mt["cve"], p["vulnerable"]["cwe"], mt["repo"], mt["function"], mt["file"],
                        f"https://github.com/{mt['repo']}/commit/{mt['commit']}", f"https://nvd.nist.gov/vuln/detail/{mt['cve']}",
                        old.get(p["vulnerable"]["pair_id"], {}).get("label_correct (Y/N/unsure)", ""),
                        old.get(p["vulnerable"]["pair_id"], {}).get("notes", "")])
    L = ["# Hand-check sample: 30 matched post-cutoff pairs (seed 2026)", "",
         "For each pair: does the patched function contain the fix for the CVE, so that `vulnerable` = before the fix "
         "and `patched` = after? Record Y / N / unsure in `verify_sample.csv`.", ""]
    for k, p in enumerate(pick, 1):
        mt = meta_of(p["vulnerable"])
        diff = difflib.unified_diff(p["vulnerable"]["code"].splitlines(), p["patched"]["code"].splitlines(),
                                    "vulnerable", "patched", lineterm="", n=2)
        L += [f"## {k}. {mt['cve']} — {p['vulnerable']['cwe']} — {mt['repo']} `{mt['function']}`", "",
              f"{mt.get('description', '')}", "", "```diff", *list(diff)[:120], "```", ""]
    (PC / "verify_sample_diffs.md").write_text("\n".join(L))


def render(o) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    ci = lambda c, d=2: "—" if not c else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"
    c = json.loads((R / "contamination_analysis.json").read_text())
    g = json.loads((R / "phase1_metrics.json").read_text())["contamination_gap"]
    funnel = json.loads((PC / "pairs.funnel.json").read_text())
    b0, b1 = o["balance"]["before"], o["balance"]["after"]
    ov = o["overlap_with_primevul"]
    L = ["# Phase 3 — contamination study (RQ2)", "",
         "Most of this study was run in November 2026 (`scripts/contamination/`, results in "
         "`data/results/contamination_analysis.json`). This phase adds the items the plan asked for that were missing. "
         "Generated by `.venv/bin/python scripts/contamination/phase3_extras.py` (no model calls); raw numbers in "
         "`data/results/phase3_metrics.json`.", "",
         "## Status", "", "| Item | Status |", "|---|---|",
         "| 3.1 Post-cutoff harvest | Done (NVD 2.0 API + GitHub commits). **GitHub Security Advisories were not used.** Cutoff reasoning: `docs/cutoffs.md`. |",
         "| 3.1 Dedup against PrimeVul | Was not part of the harvester; checked after the fact here (below). |",
         "| 3.1 Label verification | The authors checked 30 randomly drawn matched pairs by hand (`verify_sample.csv`): 3 mislabelled, 1 correct but weak. Excluding the mislabelled pairs leaves Δ unchanged. |",
         "| 3.2 Matching + balance | Done; SMDs added here. |",
         "| 3.3 Seen vs unseen detection | Done; Δ re-estimated with a commit-clustered bootstrap in Phase 1. |",
         "| 3.4 Membership inference | Done with **mlx-lm on the 4-bit MLX weights**, not Hugging Face transformers on full-precision weights (see `docs/cutoffs.md`). CIs added here. |",
         "| 3.5 Extraction probe | Done (150 vulnerable functions per set); exact-match rate added here. |",
         "| 3.6 Memorization regression | Re-fitted here with CWE fixed effects and commit-clustered SEs. |",
         "| 3.7 TF-IDF lexical control | Done. |", "",
         "## 3.1 Harvest funnel and overlap with PrimeVul", "",
         "| Step | Count |", "|---|---|"]
    for k, v in funnel.items():
        L.append(f"| {k.replace('_', ' ')} | {v:,} |")
    hc = o["human_check"]
    if hc.get("complete"):
        L += ["", "### Hand check by the authors (30 matched pairs, seed 2026)", "",
              f"{hc['wrong']} of {hc['n']} pairs mislabelled ({pct(hc['rate'])}; exact 95% CI {pct(hc['ci'][0])}–{pct(hc['ci'][1])}): "
              f"{', '.join(hc['wrong_cves'])}. {hc['weak']} correct but weak: {', '.join(hc['weak_cves'])}. "
              "One mislabelled pair (CVE-2026-46344) is a test function (`tests/test_sig_stfl.c`); it is the only matched pair from a test file.", "",
              "Seen − unseen accuracy gap without the mislabelled pairs (commit-clustered 95% CI):", "",
              "| Model | n | Δ acc. [CI] |", "|---|---|---|"]
        for m, gx in hc["gap_excluding_wrong"].items():
            L.append(f"| {NAMES[m]} | {gx['n']} | {100 * gx['gap']:+.1f} {ci([100 * x for x in gx['ci']], 1)} |")
    L += ["", f"Of the {ov['all_unseen']['functions']:,} harvested functions (vulnerable and patched), {ov['all_unseen']['exact_ws']} are "
          f"whitespace-identical and {ov['all_unseen']['normalised']} are identical after stripping comments and whitespace to a function "
          f"anywhere in PrimeVul (train, validation or test). Among the {ov['matched_unseen']['functions']} functions of the 200 matched pairs: "
          f"{ov['matched_unseen']['exact_ws']} and {ov['matched_unseen']['normalised']}. Normalised duplicates within the harvested set "
          f"(vulnerable versions): {o['intra_unseen_normalised_dups']}.", "",
          "An identical pre-fix function is expected occasionally: the vulnerable code may predate the cutoff and may already sit in "
          "PrimeVul as an unchanged (\"safe\") function of another commit. What is post-cutoff is the label and the fix.", "",
          "## 3.2 Covariate balance (vulnerable versions)", "",
          "| Covariate | SMD before matching | SMD after matching |", "|---|---|---|",
          f"| log length | {b0['smd_log_len']:+.2f} | {b1['smd_log_len']:+.2f} |",
          f"| log(1 + branch count) | {b0['smd_log_cx']:+.2f} | {b1['smd_log_cx']:+.2f} |",
          f"| C++ (vs C), same code heuristic on both sides | {b0['smd_cpp']:+.2f} | {b1['smd_cpp']:+.2f} |",
          f"| CWE distribution (total variation distance) | {b0['cwe_total_variation']:.2f} | {b1['cwe_total_variation']:.2f} |",
          "", f"Before: {b0['n_seen']} PrimeVul pairs vs {b0['n_unseen']:,} harvested pairs; after: {b1['n_seen']} vs {b1['n_unseen']}. "
          f"Medians after matching: {b1['median_chars'][0]:.0f} vs {b1['median_chars'][1]:.0f} characters, {b1['median_branches'][0]:.0f} vs "
          f"{b1['median_branches'][1]:.0f} branches. Exact CWE agreement after matching: {pct(o['balance']['cwe_exact_after'])}. "
          "|SMD| < 0.1 is the usual threshold for adequate balance.", "",
          "## 3.3 Seen vs unseen detection (200 matched pairs)", "",
          "| Model | Seen acc. | Unseen acc. | Δ acc. [clustered 95% CI] | PA seen / unseen | Δ PA [clustered CI] |", "|---|---|---|---|---|---|"]
    for m, e in c["models"].items():
        L.append(f"| {NAMES[m]} | {pct(e['seen']['acc'])} | {pct(e['unseen']['acc'])} | {100 * g[m]['acc']['gap']:+.1f} "
                 f"{ci([100 * x for x in g[m]['acc']['ci_clustered']], 1)} | {pct(e['seen']['pa'])} / {pct(e['unseen']['pa'])} | "
                 f"{100 * g[m]['pa']['gap']:+.1f} {ci([100 * x for x in g[m]['pa']['ci_clustered']], 1)} |")
    t = c["tfidf"]
    L += [f"| TF-IDF + LR (control) | {pct(t['seen']['acc'])} | {pct(t['unseen']['acc'])} | {100 * (t['seen']['acc'] - t['unseen']['acc']):+.1f} | "
          f"{pct(t['seen']['pa'])} / {pct(t['unseen']['pa'])} | — |", "",
          "F1 and FPR on the matched sets are in `contamination_analysis.json` via the per-pair outcomes; accuracy and PA are the "
          "pre-registered comparison.", "",
          "## 3.4–3.5 Membership inference and extraction", "",
          "| Model | Min-K% AUROC, vulnerable [CI] | Min-K% AUROC, patched [CI] | Extraction exact match seen / unseen | Similarity seen [CI] | Similarity unseen [CI] |",
          "|---|---|---|---|---|---|"]
    for m, e in o["models"].items():
        a, p, ex = e["mia_min_k20_vulnerable"], e["mia_min_k20_patched"], e["extraction"]
        L.append(f"| {NAMES[m]} | {a['auroc']:.3f} {ci(a['ci'])} | {p['auroc']:.3f} {ci(p['ci'])} | "
                 f"{pct(ex['seen']['exact_match_rate'])} / {pct(ex['unseen']['exact_match_rate'])} | "
                 f"{ex['seen']['mean_similarity']:.3f} {ci(ex['seen']['similarity_ci'])} | {ex['unseen']['mean_similarity']:.3f} {ci(ex['unseen']['similarity_ci'])} |")
    L += ["", "Membership AUROC > 0.5 would mean PrimeVul functions look more familiar than unseen ones. Vulnerable-version AUROC uses all "
          "PrimeVul vulnerable functions against the 200 matched unseen ones; patched-version AUROC uses the matched sets only. Extraction: "
          "first half of the function as prefix, greedy continuation of up to 256 tokens; exact match = the whole target reproduced; "
          "similarity = character-level sequence-matcher ratio.", "",
          "## 3.6 Memorization regression (PrimeVul paired set)", "",
          "Logistic regression with commit-clustered (CR1) standard errors; Min-K%, log length and log branch count standardised; "
          "fixed effects for the five most frequent CWEs. β > 0 would mean that the more familiar a function is, the more often the model is right.", "",
          "| Model | Outcome | n (clusters) | correct | β Min-K% [95% CI] | β length [CI] | β complexity [CI] |", "|---|---|---|---|---|---|---|"]
    for m, e in o["models"].items():
        for key, lab in (("regression_pair", "pair correct (P-C)"), ("regression_function", "function correct")):
            r = e[key]
            L.append(f"| {NAMES[m]} | {lab} | {r['n']} ({r['clusters']}) | {r['positives']} | {r['beta_mink']:+.2f} {ci(r['ci_mink'])} | "
                     f"{r['beta_len']:+.2f} {ci(r['ci_len'])} | {r['beta_cx']:+.2f} {ci(r['ci_cx'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
