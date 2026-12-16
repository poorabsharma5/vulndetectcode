"""Paper figures from the analysis outputs (run with a Python that has matplotlib).

  fig_reliability.png    Figure 2: reliability of the 3B's three signals on S3 and S4
  fig_conformal.png      Figure 3: 3B conformal coverage / abstention, S3-calibrated vs in-distribution
  fig_collapse.png       Figure 4: 3B accuracy on S1, per function on S2, pairwise
  fig_pairs.png          Figure 5: 3B pair outcome categories
  fig_contamination.png  Figure 6: seen vs unseen accuracy + membership-inference AUROC
  fig_crossmodel.png     Figure 7: detection + confidence AUROC for all four models

Inputs: data/results/{round2_analysis,phase1_metrics,contamination_analysis,phase3_metrics}.json
and studyA_pilot-local_{calib,eval}.jsonl.
Usage:  python3 scripts/paper/figures.py [out_dir]   (default: data/results/figures)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "data/results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "figures"
BLUE, GREEN, ORANGE, GREY = "#2a78d6", "#1bae78", "#ea6a35", "#8a8a8a"
MODELS = ["qwen2.5-coder-3b", "phi-4-mini", "qwen3-4b", "qwen2.5-coder-7b"]
LABELS = ["Qwen2.5-Coder\n3B", "Phi-4-mini\n3.8B", "Qwen3-4B\n2507", "Qwen2.5-Coder\n7B"]
SIGS = [("verbalized", "Verbalized", "p_verbalized"), ("logprob", "Logprob", "p_logprob"),
        ("selfcons", "Self-consistency", "p_selfcons")]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#444", "axes.titlesize": 12})


def js(name):
    return json.loads((R / name).read_text())


def bars(ax, groups, names, colors, fmt, offset=1.0, labels=LABELS, err=None):
    n = len(groups)
    w = 0.8 / n
    x = np.arange(len(labels))
    for i, (vals, name, c) in enumerate(zip(groups, names, colors)):
        xs = x - 0.4 + w * (i + 0.5)
        v = [np.nan if a is None else a for a in vals]
        yerr = None
        if err is not None and err[i] is not None:
            yerr = np.array([[vi - lo, hi - vi] for vi, (lo, hi) in zip(v, err[i])]).T
        ax.bar(xs, v, w * 0.94, color=c, label=name, zorder=3, yerr=yerr, capsize=3 if yerr is not None else 0,
               error_kw={"elinewidth": 1, "ecolor": "#333"})
        for j, (xi, vi) in enumerate(zip(xs, v)):
            if not np.isnan(vi):
                top = vi if yerr is None else vi + yerr[1][j]
                ax.text(xi, top + offset, fmt(vi), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels, fontsize=9.5)
    ax.grid(axis="y", color="#e2e2e2", zorder=0)


def records(split):
    return [json.loads(line) for line in open(R / f"studyA_pilot-local_{split}.jsonl")]


def reliability():
    cal, ev = records("calib"), records("eval")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    edges = np.linspace(0, 1, 11)
    for ax, (_, name, attr) in zip(axes, SIGS):
        for recs, lab, col, mk in ((cal, "Calibration slice S3 (validation)", BLUE, "o"), (ev, "Evaluation slice S4 (paired test)", ORANGE, "s")):
            ok = [r for r in recs if not r["skipped"] and r[attr] is not None]
            p, y = np.array([r[attr] for r in ok]), np.array([r["label"] for r in ok])
            idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
            xs, ys = zip(*[(p[idx == b].mean(), y[idx == b].mean()) for b in range(10) if (idx == b).any()])
            ax.plot(xs, ys, marker=mk, color=col, lw=2.5, label=lab)
        ax.plot([0, 1], [0, 1], ls="--", color="#555", lw=1.2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(name)
        ax.set_xlabel("Mean predicted P(vulnerable)")
        ax.grid(color="#e2e2e2")
    axes[0].set_ylabel("Observed fraction vulnerable")
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_reliability.png", dpi=150)


def conformal():
    A, P1 = js("round2_analysis.json"), js("phase1_metrics.json")
    sa, ctl = A["qwen2.5-coder-3b"]["studyA"], P1["models"]["qwen2.5-coder-3b"]["control"]
    names = [n for _, n, _ in SIGS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8))
    shift_cov = [100 * sa[s]["cov_marginal"] for s, _, _ in SIGS]
    shift_abs = [100 * sa[s]["abstain_marginal"] for s, _, _ in SIGS]
    rep = [ctl[f"S4_{s}"]["repeated"] for s, _, _ in SIGS]
    in_cov = [100 * r["cov"]["mean"] for r in rep]
    in_abs = [100 * r["abstain"]["mean"] for r in rep]
    cov_err = [(100 * r["cov"]["p5"], 100 * r["cov"]["p95"]) for r in rep]
    abs_err = [(100 * r["abstain"]["p5"], 100 * r["abstain"]["p95"]) for r in rep]
    lab = ["Calibrated on S3 (shifted)", "Calibrated on held-out paired half (in-distribution)"]
    bars(a, [shift_cov, in_cov], lab, [ORANGE, BLUE], lambda v: f"{v:.0f}%", labels=names, err=[None, cov_err])
    a.axhline(90, ls="--", color="#555", lw=1.2, zorder=4, label="Target coverage 1−α = 90%")
    a.set_ylim(0, 112)
    a.set_ylabel("Empirical coverage (%)")
    a.set_title("Coverage on the paired slice (split conformal)")
    bars(b, [shift_abs, in_abs], lab, [ORANGE, BLUE], lambda v: f"{v:.0f}%", labels=names, err=[None, abs_err])
    b.set_ylim(0, 112)
    b.set_ylabel("Abstention rate (%)")
    b.set_title("Abstention (prediction set contains both labels)")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_conformal.png", dpi=150)


def collapse():
    e = js("round2_analysis.json")["qwen2.5-coder-3b"]
    s1, s2 = e["S1"], e["S2_full"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    vals = [100 * s1["acc"], 100 * s2["acc"], 100 * s2["pa"]]
    labs = [f"S1: first-50 balanced slice\n(n={s1['parsed']}; illustrative)", f"S2: paired slice,\nper function (n={s2['parsed']})",
            f"S2: paired slice,\npairwise ({s2['pairs']} pairs)"]
    ax.bar(range(3), vals, 0.55, color=["#c9c9c9", BLUE, ORANGE], hatch=["//", "", ""], edgecolor="#888", zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center")
    ax.axhline(50, ls="--", color="#555", lw=1.2, zorder=4)
    ax.text(2.45, 51.5, "chance (per function)", ha="right", fontsize=9, color="#555")
    ax.set_xticks(range(3), labs)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color="#e2e2e2", zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_collapse.png", dpi=150)


def pairs():
    s2 = js("round2_analysis.json")["qwen2.5-coder-3b"]["S2_full"]
    c, n = s2["cats"], s2["pairs"]
    rows = [("Pair-wise correct (P-C)\nvuln→VULN, patched→SAFE", c.get("P-C", 0), ORANGE),
            ("Both VULNERABLE (P-V)", c.get("P-V", 0), BLUE), ("Both SAFE (P-B)", c.get("P-B", 0), BLUE),
            ("Reversed (P-R)", c.get("P-R", 0), BLUE)]
    fig, ax = plt.subplots(figsize=(10.5, 4))
    ys = np.arange(len(rows))[::-1]
    ax.barh(ys, [r[1] for r in rows], 0.55, color=[r[2] for r in rows], zorder=3)
    for y, r in zip(ys, rows):
        ax.text(r[1] + 4, y, f"{r[1]}  ({100 * r[1] / n:.1f}%)", va="center")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=10)
    ax.set_xlabel(f"Number of vulnerable/patched pairs (n = {n})")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.22)
    ax.grid(axis="x", color="#e2e2e2", zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pairs.png", dpi=150)


def contamination():
    c, g, p3 = js("contamination_analysis.json"), js("phase1_metrics.json")["contamination_gap"], js("phase3_metrics.json")
    M = c["models"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    # same subset as Δ: matched pairs with both sides fully parsed
    bars(a, [[100 * g[m]["acc"]["seen"] for m in MODELS], [100 * g[m]["acc"]["unseen"] for m in MODELS]],
         ["Seen: PrimeVul (pre-cutoff)", "Unseen: CVEs published from 1 Sep 2025"], [BLUE, ORANGE], lambda v: f"{v:.0f}")
    a.axhline(50, ls="--", color="#555", lw=1.2, zorder=4)
    tf = 100 * c["tfidf"]["seen"]["acc"]
    a.axhline(tf, ls=":", color=GREY, lw=1.4, zorder=4)
    a.text(3.45, 58, f"dotted: TF-IDF baseline, {tf:.1f}% on both sets", ha="right", fontsize=9, color="#555")
    for i, m in enumerate(MODELS):
        q = g[m]["acc"]
        a.text(i, 70, f"Δ {100 * q['gap']:+.1f}\n[{100 * q['ci_clustered'][0]:+.1f}, {100 * q['ci_clustered'][1]:+.1f}]",
               ha="center", fontsize=9, color="#333")
    a.set_ylim(0, 100)
    a.set_ylabel("Per-function accuracy (%)")
    a.set_title(f"Seen vs unseen on {c['n_matched']} matched pairs (same CWE, length, complexity)")
    a.legend(frameon=False, fontsize=9.5, loc="upper left")
    pm = p3["models"]
    probes = [("v", "Min-K% Prob, vulnerable versions", BLUE), ("p", "Min-K% Prob, patched versions", GREEN),
              ("z", "zlib ratio, vulnerable versions", ORANGE)]
    vals = [[pm[m]["mia_min_k20_vulnerable"]["auroc"] for m in MODELS], [pm[m]["mia_min_k20_patched"]["auroc"] for m in MODELS],
            [M[m]["memorization"]["mia_auroc_zlib_ratio"] for m in MODELS]]
    err = [[tuple(pm[m]["mia_min_k20_vulnerable"]["ci"]) for m in MODELS], [tuple(pm[m]["mia_min_k20_patched"]["ci"]) for m in MODELS], None]
    bars(b, vals, [n for _, n, _ in probes], [col for _, _, col in probes], lambda v: f"{v:.2f}", offset=0.01, err=err)
    b.axhline(0.5, ls="--", color="#555", lw=1.2, zorder=4)
    b.set_ylim(0, 1)
    b.set_ylabel("AUROC (seen vs unseen)")
    b.set_title("Can a membership probe tell PrimeVul from unseen code?")
    b.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_contamination.png", dpi=150)


def crossmodel():
    d = js("round2_analysis.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    n_pairs = d[MODELS[0]]["S2_full"]["pairs"]
    bars(a, [[100 * d[m]["S1"]["acc"] for m in MODELS], [100 * d[m]["S2_full"]["acc"] for m in MODELS],
             [100 * d[m]["S2_full"]["pa"] for m in MODELS]],
         ["S1: first-50 balanced slice", "S2: paired, per function", "S2: pairwise (both correct)"],
         [BLUE, GREEN, ORANGE], lambda v: f"{v:.0f}")
    a.axhline(50, ls="--", color="#555", lw=1.2, zorder=4)
    a.set_ylim(0, 100)
    a.set_ylabel("Accuracy (%)")
    a.set_title(f"Detection: S1 slice vs full paired set ({n_pairs} pairs)")
    a.legend(frameon=False, fontsize=9.5)
    bars(b, [[d[m]["studyA"][s]["auroc"] for m in MODELS] for s, _, _ in SIGS], [n for _, n, _ in SIGS],
         [BLUE, GREEN, ORANGE], lambda v: f"{v:.2f}", offset=0.01)
    b.axhline(0.5, ls="--", color="#555", lw=1.2, zorder=4)
    b.set_ylim(0, 1)
    b.set_ylabel("AUROC of P(vulnerable) vs label")
    b.set_title("Does confidence separate vulnerable from patched? (S4)")
    b.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_crossmodel.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (reliability, conformal, collapse, pairs, contamination, crossmodel):
        f()
    print("->", OUT)
