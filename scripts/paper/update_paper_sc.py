"""Stage 2 of the paper update: self-consistency (k = 5) for the round-2 models.

Called from update_paper.py (after stage 1) once round2_analysis.json has a "selfcons" entry in
studyA for every model. Adds a self-consistency row per model to Table 15 and replaces the text
that said these runs were pending.
"""

from __future__ import annotations

import copy

from docx.table import _Row
from update_paper import MODELS, NAMES, R, Doc, insert_after, set_cell, set_widths

T_MAX = 20.0  # optimizer upper bound for the fitted temperature


def _row_values(m: str, s: dict) -> list[str]:
    t = f"{s['temperature']:.2f}" + ("*" if s["temperature"] >= T_MAX - 1e-3 else "")
    return [NAMES[m], "Self-consistency",
            f"{100 * s['acc_calib']:.0f}% → {100 * s['acc_eval']:.0f}%",
            f"{s['ece_raw']:.3f} → {s['ece_cal']:.3f}",
            f"{s['brier_raw']:.3f} → {s['brier_cal']:.3f}",
            f"{s['auroc']:.3f}", t,
            f"{100 * s['cov_marginal']:.0f}% / {100 * s['cov_mondrian']:.0f}%",
            f"{100 * s['abstain_marginal']:.0f}% / {100 * s['abstain_mondrian']:.0f}%"]


def table15(D: Doc, A: dict):
    tbl = D.table_after("Table 15.")
    set_widths(tbl, [15, 13, 11, 11.6, 11.6, 7.8, 6.5, 11.5, 11.5])  # room for "Self-consistency" on one line
    for m in reversed(MODELS):
        rows = [r for r in tbl.rows if r.cells[0].text == NAMES[m]]
        assert rows and rows[-1].cells[1].text == "Logprob", (m, [r.cells[1].text for r in rows])
        ref = rows[-1]
        new = copy.deepcopy(ref._tr)
        ref._tr.addnext(new)
        for c, v in zip(_Row(new, tbl).cells, _row_values(m, A[m]["studyA"]["selfcons"])):
            set_cell(c, v)


def apply(D: Doc, A: dict):
    table15(D, A)
    text(D, A)


def _sc_extras() -> dict:
    """Per-model self-consistency details computed from the raw S4 records: unanimity, flag rate, and
    AUROC of confidence (max(p, 1 - p)) versus correctness next to the reported AUROC of P(vulnerable)
    versus the label, each with a 95% bootstrap CI (2,000 resamples, seed 0)."""
    import json

    import numpy as np
    from sklearn.metrics import roc_auc_score

    files = {"qwen2.5-coder-3b": "pilot-local", "phi-4-mini": "phi-4-mini", "qwen3-4b": "qwen3-4b",
             "qwen2.5-coder-7b": "qwen2.5-coder-7b"}

    def boot(f, n):
        rng, v = np.random.default_rng(0), []
        for _ in range(2000):
            i = rng.integers(0, n, n)
            try:
                v.append(f(i))
            except ValueError:  # one class only in this resample
                pass
        return np.percentile(v, [2.5, 97.5]).tolist()

    out = {}
    for m, f in files.items():
        rows = [json.loads(line) for line in open(R / f"studyA_{f}_eval.jsonl")]
        out[m] = {}
        for sig, attr in (("verbalized", "p_verbalized"), ("logprob", "p_logprob"), ("selfcons", "p_selfcons")):
            rr = [r for r in rows if not r["skipped"] and r[attr] is not None]
            p = np.array([r[attr] for r in rr], float)
            y = np.array([r["label"] for r in rr])
            corr = ((p >= 0.5).astype(int) == y).astype(int)
            conf = np.maximum(p, 1 - p)
            e = dict(auroc_ci=boot(lambda i: roc_auc_score(y[i], p[i]), len(p)),
                     auroc_cc=roc_auc_score(corr, conf),
                     flag=float((p >= 0.5).mean()))
            if sig == "selfcons":
                un = (p == 0) | (p == 1)
                e.update(unan=float(un.mean()), unan_acc=float(corr[un].mean()), split_acc=float(corr[~un].mean()))
            out[m][sig] = e
    return out


def text(D: Doc, A: dict):
    X = _sc_extras()
    r2 = MODELS[1:]
    SC = {m: A[m]["studyA"]["selfcons"] for m in MODELS}
    au = lambda m: f"{SC[m]['auroc']:.2f}"  # noqa: E731
    lo_hi = lambda vals: (min(vals), max(vals))  # noqa: E731
    all_au = [A[m]["studyA"][s]["auroc"] for m in MODELS for s in ("verbalized", "logprob", "selfcons")]
    r2_au = [A[m]["studyA"][s]["auroc"] for m in r2 for s in ("verbalized", "logprob", "selfcons")]
    cc = [X[m][s]["auroc_cc"] for m in MODELS for s in ("verbalized", "logprob", "selfcons")]
    unan, unan_acc = lo_hi([X[m]["selfcons"]["unan"] for m in r2]), lo_hi([X[m]["selfcons"]["unan_acc"] for m in r2])
    flag = lo_hi([X[m]["selfcons"]["flag"] for m in r2])
    abst = lo_hi([min(SC[m]["abstain_marginal"], SC[m]["abstain_mondrian"]) for m in r2] +
                 [max(SC[m]["abstain_marginal"], SC[m]["abstain_mondrian"]) for m in r2])
    worst = min(r2, key=lambda m: SC[m]["auroc"])
    wci = X[worst]["selfcons"]["auroc_ci"]
    b3 = X["qwen2.5-coder-3b"]["selfcons"]["auroc_ci"]

    # What AUROC measures: the tables report AUROC of P(vulnerable) against the label.
    D.rewrite("Calibration quality:", ("AUROC of confidence versus correctness (Eqs. 3–4)",
                                       "AUROC of P(vulnerable) against the ground-truth label (Eqs. 3–4), i.e. whether "
                                       "confidence separates vulnerable from safe functions; AUROC of confidence versus "
                                       "correctness is reported as a cross-check (Finding 13)"))
    D.rewrite("Figure 7.", ("AUROC of confidence versus correctness on S4", "AUROC of P(vulnerable) on S4 for all three "
                                                                             "confidence signals"))

    D.rewrite("Tables 14 and 15 and Figure 7 compare", (
        "Self-consistency was not yet run for the round-2 models, so Table 15 compares the verbalized and logprob signals.",
        "Table 15 compares all three confidence signals; self-consistency uses k = 5 samples at temperature 0.7 for "
        "every model."))
    cell = next(c for t in D.d.tables for r in t.rows for c in r.cells
                if "(3B; pending for round-2 models)" in c.text)  # experimental-settings table
    set_cell(cell, cell.text.replace("(3B; pending for round-2 models)", "(all four models)"))

    D.rewrite("Four models, modest", (" Round-2 Study A does not yet include self-consistency (k = 5 runs are pending).", ""))
    D.rewrite("Complete the remaining runs:", (
        "Complete the remaining runs: self-consistency (k = 5) for the round-2 models, then ", "Extend the model set: "))

    D.rewrite("Finding 12 - Calibration without information.",
              ("Temperature scaling therefore works on paper:",
               "For verbalized and logprob confidence, temperature scaling therefore works on paper:"),
              ("AUROC stays between 0.50 and 0.53 for every model and signal.",
               "AUROC stays between 0.50 and 0.53 for every model with these two signals."))
    D.replace_everywhere("Finding 13 - Output style", "Finding 14 - Output style")
    p12 = D.find("Finding 12 - Calibration without information.")
    pct0 = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    rng0 = lambda a, b: f"{100 * a:.0f}–{100 * b:.0f}%"  # noqa: E731
    free = [f"T = {SC[m]['temperature']:.1f} for {NAMES[m]}" for m in r2 if SC[m]["temperature"] < T_MAX - 1e-3]
    bound = [NAMES[m] for m in r2 if SC[m]["temperature"] >= T_MAX - 1e-3]
    t_text = "; ".join(free + ([f"{' and '.join(bound)} at the upper bound T = 20"] if bound else []))
    insert_after(p12, p12, lead="Finding 13 - Self-consistency is no better, and for the 7B model worse than chance.", body=(
        f" Sampling five answers at temperature 0.7 did not give any round-2 model a more useful signal. AUROC is "
        f"{au('phi-4-mini')} (Phi-4-mini), {au('qwen3-4b')} (Qwen3-4B) and {au('qwen2.5-coder-7b')} "
        f"(Qwen2.5-Coder-7B). For the 7B model the 95% bootstrap CI [{wci[0]:.2f}, {wci[1]:.2f}] lies entirely below "
        f"0.5, and for the 3B model it nearly does ({au('qwen2.5-coder-3b')}, [{b3[0]:.2f}, {b3[1]:.2f}]). "
        f"Measured directly as confidence versus correctness, AUROC is {min(cc):.2f}–{max(cc):.2f} across all models "
        f"and signals, the same conclusion. Unanimous agreement does not signal a correct answer: the five samples "
        f"agreed on {rng0(*unan)} of S4 functions, and those verdicts were right only "
        f"{rng0(*unan_acc)} of the time (the 7B model: "
        f"{pct0(X['qwen2.5-coder-7b']['selfcons']['unan_acc'])} when unanimous, "
        f"{pct0(X['qwen2.5-coder-7b']['selfcons']['split_acc'])} when the samples disagreed). Under sampling the models flag "
        f"{rng0(*flag)} of S4 functions as vulnerable. Temperature scaling again flattens the signal "
        f"({t_text}), and the 90% conformal target is "
        f"met only with prediction sets that contain both labels for {rng0(*abst)} of inputs. "
        f"Agreement across samples measures how stable the model's reaction to the code is, not whether it found "
        f"the defect, so it inherits the same blind spot as the other two channels."))

    D.rewrite("Large language models (LLMs) are increasingly proposed",
              ("and confidence AUROC stays between 0.50 and 0.53.",
               f"and confidence AUROC stays between {min(r2_au):.2f} and {max(r2_au):.2f} for all three signals; "
               f"self-consistency is below chance for the 7B model."),
              ("only by abstaining on 76–99% of inputs.", f"only by abstaining on 76–{pct0(abst[1])} of inputs."))
    D.rewrite("Scale is not the fix:", ("confidence AUROC stays at 0.50–0.53.",
                                       f"confidence AUROC stays at {min(all_au):.2f}–{max(all_au):.2f} for all three "
                                       f"signals."))
