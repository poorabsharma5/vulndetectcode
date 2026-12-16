"""Final manuscript revision (December 2026): Phase 1-3 results, corrected pair counts,
2026 related work, threats and limitations, regenerated figures.

Starts from the frozen "research paper (filled) v3.docx" (the November paper), so it can be
re-run. Every number is read from the analysis outputs:
  data/results/{round2_analysis,phase1_metrics,phase2_metrics,phase3_metrics,contamination_analysis}.json
Run with a Python that has python-docx (python3 here), after:
  .venv/bin/python scripts/analyze_round2.py
  .venv/bin/python scripts/phase1.py
  .venv/bin/python scripts/phase2.py
  .venv/bin/python scripts/contamination/phase3_extras.py
  python3 scripts/paper/figures.py
"""

from __future__ import annotations

import copy
import json
import shutil
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_paper import (  # noqa: E402
    Doc,
    lead_and_body,
    insert_after,
    pct,
    set_cell,
    set_par,
    set_widths,
    signed,
)

ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / "research paper (filled).docx"
BASE = ROOT / "research paper (filled) v3.docx"
OUT = CURRENT
R = ROOT / "data/results"
FIG = R / "figures"
MODELS = ["qwen2.5-coder-3b", "phi-4-mini", "qwen3-4b", "qwen2.5-coder-7b"]
NAMES = {"qwen2.5-coder-3b": "Qwen2.5-Coder-3B", "phi-4-mini": "Phi-4-mini",
         "qwen3-4b": "Qwen3-4B-2507", "qwen2.5-coder-7b": "Qwen2.5-Coder-7B"}
SIGS = [("verbalized", "Verbalized"), ("logprob", "Logprob"), ("selfcons", "Self-consistency")]
M3 = "qwen2.5-coder-3b"


def js(name):
    return json.loads((R / name).read_text())


def ci1(c, scale=100, nd=1):
    return f"[{scale * c[0]:.{nd}f}, {scale * c[1]:.{nd}f}]".replace("-", "−")


def rng(vals, fmt):
    return f"{fmt(min(vals))}–{fmt(max(vals))}"


# ---------------------------------------------------------------- table helpers
def _strip_merge(tc):
    pr = tc.find(qn("w:tcPr"))
    if pr is not None:
        for tag in ("w:gridSpan", "w:vMerge", "w:hMerge"):
            for e in pr.findall(qn(tag)):
                pr.remove(e)


def _fit_row(tr, n):
    tcs = tr.findall(qn("w:tc"))
    for tc in tcs:
        _strip_merge(tc)
    while len(tcs) > n:
        tr.remove(tcs.pop())
    while len(tcs) < n:
        new = copy.deepcopy(tcs[-1])
        tcs[-1].addnext(new)
        tcs.append(new)


def new_table(D: Doc, after_el, template, header: list[str], rows: list[list[str]], widths: list[float]):
    """Clone `template`'s styling into a new table placed after `after_el`."""
    tbl = copy.deepcopy(template._tbl)
    trs = tbl.findall(qn("w:tr"))
    head_proto, body_proto = trs[0], trs[1]
    for tr in trs:
        tbl.remove(tr)
    n = len(header)
    grid = tbl.find(qn("w:tblGrid"))
    for gc in grid.findall(qn("w:gridCol")):
        grid.remove(gc)
    for _ in range(n):
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), "1000")
        grid.append(gc)
    for i, texts in enumerate([header] + rows):
        tr = copy.deepcopy(head_proto if i == 0 else body_proto)
        _fit_row(tr, n)
        tbl.append(tr)
    after_el.addnext(tbl)
    t = next(x for x in D.d.tables if x._tbl is tbl)
    for r, texts in zip(t.rows, [header] + rows):
        for c, txt in zip(r._tr.findall(qn("w:tc")), texts):
            from docx.table import _Cell
            set_cell(_Cell(c, t), txt)
    set_widths(t, widths)
    return t


def add_row(table, before_row, texts):
    tr = copy.deepcopy(before_row._tr)
    before_row._tr.addprevious(tr)
    from docx.table import _Cell
    for c, txt in zip(tr.findall(qn("w:tc")), texts):
        set_cell(_Cell(c, table), txt)


def cells(row):
    """Distinct cells of a row (merged cells appear once)."""
    from docx.table import _Cell
    return [_Cell(tc, row.table) for tc in row._tr.findall(qn("w:tc"))]


def png_size(path: Path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def replace_figure(D: Doc, caption_prefix: str, png: Path):
    """Swap the image above a caption and keep its width, fixing the height to the new aspect."""
    cap = D.find(caption_prefix)
    el = cap._p.getprevious()
    blip = el.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
    D.d.part.related_parts[blip.get(qn("r:embed"))]._blob = png.read_bytes()
    w, h = png_size(png)
    ext = el.find(".//" + qn("wp:extent"))
    cx = int(ext.get("cx"))
    cy = int(cx * h / w)
    ext.set("cy", str(cy))
    for a_ext in el.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
        if a_ext.get("cx") == str(cx):
            a_ext.set("cy", str(cy))


# ---------------------------------------------------------------- data
def load_all():
    A = js("round2_analysis.json")
    P1 = js("phase1_metrics.json")
    P2 = js("phase2_metrics.json")
    P3 = js("phase3_metrics.json")
    C = js("contamination_analysis.json")
    # identical-confidence count among the 3B's same-verdict pairs (pairs in source order)
    rows = [json.loads(line) for line in open(R / "eval_qwencoder3b_paired.jsonl")]
    vul, pat, order = defaultdict(list), defaultdict(list), []
    for r in rows:
        if r["pair_id"] not in vul and r["pair_id"] not in pat:
            order.append(r["pair_id"])
        (vul if r["variant"] == "vulnerable" else pat)[r["pair_id"]].append(r)
    pairs = [(v, q) for pid in order for v, q in zip(vul[pid], pat[pid]) if not v["skipped"] and not q["skipped"]]
    same = [(v, q) for v, q in pairs if v["pred"] == q["pred"] and v["pred"] is not None]
    ident = sum(v["p_vuln"] == q["p_vuln"] for v, q in same)
    n_tests = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip().splitlines()[-1].split()[0]
    return A, P1, P2, P3, C, {"same": len(same), "ident": ident, "n_tests": int(n_tests)}


# ---------------------------------------------------------------- revision
def revise(D: Doc, A, P1, P2, P3, C, X):
    S1 = {m: A[m]["S1"] for m in MODELS}
    S2 = {m: A[m]["S2_full"] for m in MODELS}
    SA = {m: A[m]["studyA"] for m in MODELS}
    PM = P1["models"]
    G = P1["contamination_gap"]
    n_pairs = S2[M3]["pairs"]
    pa = {m: S2[m]["pa"] for m in MODELS}
    cats = {m: S2[m]["cats"] for m in MODELS}
    pc = {m: cats[m].get("P-C", 0) for m in MODELS}
    pr = {m: cats[m].get("P-R", 0) for m in MODELS}
    same = {m: S2[m]["same_verdict"] for m in MODELS}
    s4_auroc = [SA[m][s]["auroc"] for m in MODELS for s, _ in SIGS]
    ctl3 = PM[M3]["control"]["S4_logprob"]
    in_cov3, in_abs3 = ctl3["repeated"]["cov"]["mean"], ctl3["repeated"]["abstain"]["mean"]
    sh_cov3 = [SA[M3][s][k] for s in ("logprob", "selfcons") for k in ("cov_marginal", "cov_mondrian")]
    sc7 = PM["qwen2.5-coder-7b"]["auroc"]["selfcons"]["S4"]
    tests = P1["tests"]
    p_sc7 = next(t for t in tests if t["family"].startswith("AUROC vs 0.5, within-pair label swap (S4)") and t["a"] == "qwen2.5-coder-7b:selfcons")
    gaps = [G[m]["acc"]["gap"] for m in MODELS]
    upper = [G[m]["acc"]["ci_clustered"][1] for m in MODELS]
    prec = {m: PM[m]["precision_at_base_rate"]["S1_precision_at_base"] for m in MODELS}
    mia = P3["models"]
    mia_all = [mia[m][k]["auroc"] for m in MODELS for k in ("mia_min_k20_vulnerable", "mia_min_k20_patched")]
    mia_all += [C["models"][m]["memorization"][k] for m in MODELS for k in ("mia_auroc_zlib_ratio", "mia_auroc_mean_lp")]
    beta = {m: mia[m]["regression_pair"] for m in MODELS}
    bal = P3["balance"]["after"]
    ov = P3["overlap_with_primevul"]["matched_unseen"]
    pf = lambda x: f"{100 * x:.1f}"
    p0 = lambda x: f"{100 * x:.0f}"
    f2 = lambda x: f"{x:.2f}"
    tf = C["tfidf"]
    r2 = MODELS[1:]

    # ---------------- abstract
    D.rewrite("Large language models (LLMs) are increasingly proposed", body=(
        "Large language models (LLMs) are increasingly proposed as software vulnerability detectors. Whether such a detector "
        "can be deployed depends on two properties that headline F1 scores do not capture: whether its confidence is informative "
        "enough to support a controlled error rate, and whether its score reflects localization of the defect rather than surface "
        "pattern matching or memorized training data. We present a cached, model-agnostic measurement pipeline and apply it to four "
        "instruction-tuned open models (Qwen2.5-Coder-3B and -7B, Phi-4-mini and Qwen3-4B-Instruct-2507, run locally with 4-bit "
        "weights) on the PrimeVul benchmark. The pipeline elicits three confidence signals (verbalized, first-token log-probability "
        "and self-consistency), applies temperature scaling and split and Mondrian conformal prediction, and evaluates detection on "
        f"{n_pairs} vulnerable/patched function pairs, with all inference clustered by fixing commit. Per-function accuracy on the "
        f"paired set is at chance for every model ({rng([S2[m]['acc'] for m in MODELS], pf)}%), and pairwise accuracy is "
        f"{rng(list(pa.values()), pf)}%. Every model classifies about as many pairs in reverse as correctly, and no two models differ "
        "significantly on the paired set. On the paired slice no confidence signal separates vulnerable from patched code "
        f"(AUROC {rng(s4_auroc, f2)}); within pairs, every signal is at chance except the self-consistency of Qwen2.5-Coder-7B, which "
        f"systematically ranks the patched version higher (within-pair AUROC {sc7['pair_rank']['auroc']:.2f}). For the 3B model, conformal "
        f"thresholds fitted on validation data cover only {p0(min(sh_cov3))}–{p0(max(sh_cov3))}% of paired functions at a 90% target "
        "(split and Mondrian). "
        f"Recalibrating on held-out paired data restores a mean coverage of {p0(in_cov3)}%, but only by abstaining on {p0(in_abs3)}% of "
        f"inputs. To test for contamination, we harvested {C['n_unseen_pairs']:,} vulnerable/patched pairs from CVEs published after "
        f"every model's public release and matched {C['n_matched']} of them to PrimeVul pairs on CWE, length and complexity. Accuracy on "
        f"seen and unseen pairs differs by {signed(100 * min(gaps))} to {signed(100 * max(gaps))} points, with every 95% confidence "
        "interval including zero; a lexical baseline scores identically on both sets, and Min-K% Prob, zlib and extraction probes do "
        "not distinguish them. The failure is therefore not explained by memorization: the models do not locate the defect. We also "
        "report a limitation of our non-paired reference slices, whose safe class was drawn from a single commit."))

    # ---------------- contributions
    D.rewrite("A reusable, cached measurement pipeline", ("(23 unit tests)", f"({X['n_tests']} unit tests)"))
    D.rewrite("A conformal wrapper with an honest failure analysis.", body=(
        " Split and Mondrian conformal prediction turn any signal into a prediction set with a target coverage. We measure how the "
        "guarantee degrades under distribution shift and isolate the cause with an in-distribution control over 1,000 commit-grouped "
        "calibration/test splits."))
    D.rewrite("Pairwise evidence that benchmark scores overstate ability.", body=(
        " Independently of PrimeVul's authors, we reproduce the finding that models that appear competent on non-paired data almost "
        f"never distinguish a vulnerable function from its own patch, on all {n_pairs} pairs and for four models."))
    D.rewrite("A post-cutoff contamination audit.", ("A manual check of 50 harvested pairs found no mislabelled pair.",
                                                      "An audit of 50 harvested pairs found no mislabelled pair."),
              ("published after the models' training cutoffs", "published after every model's public release"))
    contrib = D.find("A post-cutoff contamination audit.")
    insert_after(contrib, contrib, lead="Inference that respects the paired design.", body=(
        " All confidence intervals resample whole fixing commits. Model comparisons use exact McNemar tests, AUROC comparisons use "
        "permutation tests, and the null hypothesis that a signal cannot tell a function from its patch is tested by swapping labels "
        "within pairs; p-values are Holm-adjusted within each family."))

    # ---------------- related work
    D.rewrite("Fine-tuned, task-specialized models form a stronger cluster.", body=(
        "Fine-tuned, task-specialized models form a stronger cluster. VulLLM [4] used multi-task instruction tuning (detection, "
        "localization and interpretation) on CodeLlama-13B. This improved cross-dataset generalization and robustness to adversarial "
        "transformations such as dead-code insertion."))
    D.rewrite("RAG-augmented approaches address a specific weakness", (
        " A later reproduction found that Vul-RAG's gains are sensitive to pipeline details and do not transfer cleanly to smaller open models.", ""))
    D.rewrite("Modern neural networks are systematically over-confident", (
        "We know of no work that compares these channels for vulnerability detection, where class imbalance and near-duplicate code "
        "pairs make calibration especially hard.",
        "Concurrent work evaluates uncertainty signals and post-hoc calibrators for fine-tuned code classifiers [46]; we are not aware "
        "of a comparison of verbalized, token-probability and sampling-based confidence for prompted LLM detectors, where class "
        "imbalance and near-duplicate code pairs make calibration especially hard."))
    D.rewrite("Carlini et al. [30] showed that LLMs can emit verbatim training data.", (
        "Vulnerability benchmarks are built from public CVE-fixing commits, which are almost certainly in pre-training corpora, yet we "
        "are aware of no controlled seen-versus-unseen audit for vulnerability detection. This is the gap that RQ2 targets.",
        "Vulnerability benchmarks are built from public CVE-fixing commits, which are almost certainly in pre-training corpora. "
        "Concurrent work compares CVEs before and after 2025 for fine-tuned detectors [45]; RQ2 provides a matched seen-versus-unseen "
        "audit for prompted open models, combined with membership-inference and extraction probes."))
    h26 = D.find("2.6 Data Contamination")
    body_tpl = D.find("Two evaluation studies directly question")
    set_par(D.find("2.7 Summary of Related Work"), "", lead="2.8 Summary of Related Work")
    anchor = D.find("2.8 Summary of Related Work")._p.getprevious()
    h27 = copy.deepcopy(h26._p)
    anchor.addnext(h27)
    h27p = set_par(Paragraph(h27, h26._parent), "", lead="2.7 Concurrent Work (2026)")
    p1 = insert_after(h27p, body_tpl, (
        "Three 2026 preprints address parts of our questions. Zibaeirad and Vieira [45] fine-tune Qwen3-4B, DeepSeek-R1-32B and "
        "Llama-3.1-8B with LoRA on five vulnerability datasets (including PrimeVul) and evaluate them, together with eight vanilla "
        "models, on CWE-Trace, a benchmark of 834 Linux kernel functions from 417 CVEs in vulnerable/patched pairs, split into CVEs "
        "before 2025 and a leakage-free set from 2025 onward. They report that data contamination provides no measurable advantage, "
        "that fine-tuning shifts the output threshold without changing the decision policy, and that the best detection score is "
        "52.1%, 2.1 points above chance. Their use of the word calibration refers to this threshold shift; they do not report "
        "calibration metrics or conformal prediction."))
    p2 = insert_after(p1, body_tpl, (
        "Rathnasuriya and Yang [46] study uncertainty calibration for seven fine-tuned code models (from CodeBERT to "
        "Qwen2.5-Coder-7B) on vulnerability detection (Devign) and defect prediction (CodeChef). They compare thirteen uncertainty "
        "signals under temperature scaling, Platt scaling and isotonic regression, and find that post-hoc calibrators often improve "
        "ECE without improving selective prediction, and that calibration metrics can disagree with selective-prediction "
        "performance. Their setting uses fine-tuned classifiers on a random split, without conformal prediction, distribution shift "
        "or paired evaluation."))
    p3 = insert_after(p2, body_tpl, (
        "Szolnoki and Antal [47] (presented at EASE 2026) fine-tune CodeBERT, GraphCodeBERT and UniXcoder on PrimeVul under five training strategies "
        "(a baseline and four imbalance-mitigation methods), with temperature scaling and validation-tuned thresholds. Across configurations, the Matthews correlation "
        "coefficient stays near zero, the false-negative rate under PrimeVul's strict false-positive constraint stays high, and "
        "neither imbalance handling, threshold optimization nor post-hoc calibration recovers a discriminative signal. They measure a "
        "median lexical similarity of 0.992 between the vulnerable and fixed versions of 4,416 function pairs and attribute part of "
        "the difficulty to minimal differences between versions and to annotation noise from commit-level labelling; they do not "
        "re-annotate the dataset."))
    insert_after(p3, body_tpl, (
        "How this work differs. We study prompted rather than fine-tuned detectors, and we treat confidence as a deployment "
        "question: three elicitation channels are compared on the same predictions, wrapped in split and Mondrian conformal "
        "prediction, and evaluated under a controlled shift with an in-distribution control. Detection is scored with pairwise "
        "accuracy and within-pair ranking, which isolates the failure that [45] and [47] observe at the level of per-function "
        "scores. Finally, our contamination audit matches post-release CVEs to PrimeVul pairs on CWE, length and complexity and "
        "adds membership-inference, extraction and lexical controls; [45] compares time periods without such matching."))

    # Table 1
    t1 = D.table_after("Table 1. Summary of related work.")
    this = next(r for r in t1.rows if r.cells[0].text.strip() == "This work")
    for texts in (
        ["[45]", "Fine-tuning limits; contamination", "LoRA fine-tuning; pre-2025 vs 2025 CVEs", "CWE-Trace (Linux, 834 functions in pairs)",
         "Qwen3-4B, DeepSeek-R1-32B, Llama-3.1-8B (+8 vanilla)", "Best detection 52.1%; no contamination advantage", "No calibration metrics or conformal; Linux only"],
        ["[46]", "Uncertainty calibration", "13 uncertainty signals; TS, Platt, isotonic", "Devign; CodeChef",
         "7 fine-tuned code models", "Calibrators lower ECE without better selective prediction", "No shift, conformal or pairs; fine-tuned only"],
        ["[47]", "PrimeVul reassessment", "Imbalance strategies, TS, threshold tuning", "PrimeVul",
         "CodeBERT, GraphCodeBERT, UniXcoder", "MCC near zero; pair similarity 0.992", "No re-annotation; fine-tuned encoders only"],
    ):
        add_row(t1, this, texts)
    set_cell(cells(this)[2], "Three-signal calibration, conformal with in-distribution control, pairwise audit, matched post-release audit")
    set_cell(cells(this)[3], f"PrimeVul paired ({n_pairs} pairs); 1,142 post-release CVE pairs")
    set_cell(cells(this)[5], f"Pairwise {rng(list(pa.values()), pf)}%; AUROC {rng(s4_auroc, f2)}; no seen/unseen gap")
    set_cell(cells(this)[6], "Prompted 3–7B open models; C/C++ only; non-paired slices not randomly drawn")

    # ---------------- method / data
    D.rewrite("The paired test set contains 433 vulnerable", body=(
        "The paired test set contains 433 vulnerable and 433 patched functions from 143 projects, grouped under 419 fixing commits "
        "(407 commits with one pair, 12 with two or three). It covers 62 CWE types, led by CWE-787 out-of-bounds write (71), CWE-125 "
        "out-of-bounds read (47), CWE-703 improper exception handling (46), CWE-476 NULL dereference (39) and CWE-416 use-after-free "
        "(29). Pairs are formed within a commit in the order PrimeVul lists them. In four of the 433 pairs the two members are "
        "different functions of the same commit (for example HttpFileImpl::save and saveAs), and a patched function is not "
        "guaranteed to be free of other vulnerabilities; both are properties of the benchmark that we retain."))
    t3 = D.table_after("Table 3. Experimental slices used in this paper.")
    for r in t3.rows:
        c = cells(r)
        name = c[0].text
        if name.startswith("S1"):
            set_cell(c[0], "S1 - Balanced (first-n)")
            set_cell(c[2], "First 50 vulnerable and first 50 safe functions in file order")
        elif name.startswith("S2"):
            set_cell(c[5], f"802 ({n_pairs} complete pairs)")
        elif name.startswith("S3"):
            set_cell(c[2], "First 50 vulnerable and first 50 safe functions in file order")
    D.rewrite("The round-2 models (Section 4.2) were run on S1, S2, S3 and S4 in full",
              ("387 complete pairs", f"{n_pairs} complete pairs"))
    sc = P1["slice_composition"]
    lim = D.find("The round-2 models (Section 4.2) were run on S1, S2, S3 and S4 in full")
    insert_after(lim, lim, lead="Composition of S1 and S3.", body=(
        " The balanced slices take the first n/2 functions of each class in file order rather than a random draw. Their vulnerable "
        f"halves span {sc['S1 (test)']['vuln_commits']} and {sc['S3 (validation)']['vuln_commits']} fixing commits, but in both "
        "splits the first 50 safe functions belong to a single commit of the Chrome project. The safe class of S1 and S3 is therefore one "
        "cluster of related code, not a sample of safe code. We did not re-draw these slices; results that depend on them (S1 "
        "accuracy and every quantity calibrated on S3) are reported with commit-clustered intervals, which are correspondingly "
        "wide, and are interpreted as illustrative. The paired slices S2 and S4, on which our main conclusions rest, are not affected."))
    D.rewrite("Because the token guard removes the longest functions", (
        "noticeably longer and more complex than a random sample", "noticeably longer and more complex than the functions in S1"))
    D.rewrite("For contamination, let Dseen be functions", (
        "matched on CWE, language, length and cyclomatic complexity",
        "matched on CWE, length and complexity (a branch-count proxy for cyclomatic complexity), with language balance checked after matching"))
    D.rewrite("Section 2 reviews related work", ("prompts, hyper-parameters and confusion matrices",
                                                 "prompts, hyper-parameters, confusion matrices and additional analyses"))
    D.rewrite("Round 1 used Qwen2.5-Coder-3B-Instruct [35].", (
        "All are MLX 4-bit builds served by LM Studio,",
        "All are 4-bit MLX builds (affine quantization, group size 64; lmstudio-community and mlx-community conversions) served by LM Studio,"))
    t5 = D.table_after("Table 5. Performance parameters (metrics).")
    for r in t5.rows:
        c = cells(r)
        if c[1].text.startswith("AUROC"):
            set_cell(c[1], "AUROC")
            set_cell(c[2], "Separation of vulnerable from safe functions by P(vulnerable); within-pair AUROC = P(s(vulnerable) > s(patched)) + ½ P(tie). 0.5 = chance")
        if c[1].text.startswith("Precision"):
            set_cell(c[1], "Accuracy, Precision, Recall, F1")
    t6 = D.table_after("Table 6. Fixed experimental settings.")
    for r in t6.rows:
        c = cells(r)
        if c[0].text.startswith("Statistics"):
            set_cell(c[1], "95% CIs from a bootstrap over fixing commits (2,000 resamples, seed 0); exact McNemar tests; "
                           "permutation tests for AUROC (2,000 permutations); Holm adjustment within each family of tests")
        if c[0].text.startswith("Hardware"):
            set_cell(c[1], "Apple MacBook Air M4, 16 GB unified memory, LM Studio (MLX, 4-bit weights), one model at a time")

    # ---------------- RQ1
    D.rewrite("Deliberate shift.", body=(
        " S3 is drawn from the validation split and S4 from the harder paired test slice. The experiment therefore tests the "
        "realistic case of a detector calibrated on one kind of code and deployed on another (see Section 4.1 for the composition of S3)."))
    D.rewrite("Planned sweep.", lead="In-distribution control.", body=(
        " To separate the effect of shift from the intrinsic weakness of a signal, we split the paired slice into two halves with no "
        "fixing commit in both, fit the temperature and conformal thresholds on one half and evaluate on the other. We repeat this "
        "over 1,000 random commit-grouped splits and, on the same test halves, compare against thresholds fitted on S3. The analysis "
        "is run on S4 for all three signals and on the full paired set S2 for verbalized confidence."))
    ctl_par = D.find("In-distribution control.")
    insert_after(ctl_par, ctl_par, lead="Weighted conformal prediction.", body=(
        " As a remedy for covariate shift, we re-weight the S3 calibration scores by the estimated likelihood ratio between S4 and "
        "S3 [29], using function length and branch count as covariates and a logistic domain classifier to estimate the ratio."))
    D.rewrite("Calibration quality: ECE, Brier score and AUROC", body=(
        "Calibration quality: ECE, Brier score and AUROC of P(vulnerable) against the ground-truth label (Eqs. 3–4), i.e. whether "
        "confidence separates vulnerable from safe functions. On paired data we also report the within-pair AUROC, the probability "
        "that a signal scores the vulnerable version above its own patch; AUROC of confidence versus correctness is reported as a "
        "cross-check (Finding 13). Conformal quality: empirical coverage, average prediction-set size and abstention rate (Eqs. 5–6), "
        "which together show the trade-off between reliability, informativeness and honesty."))
    sa3 = SA[M3]
    a3 = PM[M3]["auroc"]
    D.rewrite("Finding 1 - Confidence is uninformative on the hard slice.", body=(
        f" All three signals have AUROC from {min(sa3[s]['auroc'] for s, _ in SIGS):.2f} to {max(sa3[s]['auroc'] for s, _ in SIGS):.2f} on S4, so a confident verdict is no "
        "more likely to be correct than an unconfident one. Within pairs the picture is the same: the probability that a signal "
        f"scores the vulnerable version above its patch is {rng([a3[s]['S4']['pair_rank']['auroc'] for s, _ in SIGS], f2)}, and no "
        "signal differs from chance under a within-pair label-swap test. On S3 the same signals reach AUROC "
        f"{rng([a3[s]['S3']['auroc'] for s, _ in SIGS], f2)}, but S3's safe class is a single commit (Section 4.1), so this contrast "
        "cannot be read as a clean in-distribution baseline. Self-consistency is below chance on S4: on the 22 functions where all "
        "five samples agreed, the verdict was correct only 32% of the time."))
    t9cap = D.find("Table 9. Conformal prediction on S4")
    fig3 = D.find("Figure 3.")
    D.rewrite("Figure 3.", body=(
        " Conformal prediction for Qwen2.5-Coder-3B on the paired slice at α = 0.10. Orange: thresholds fitted on S3 (Table 9). Blue: "
        "thresholds fitted on a held-out half of the paired slice, mean over 1,000 commit-grouped splits with 5th–95th percentile "
        "whiskers. Left: empirical coverage; the dashed line is the 90% target. Right: abstention rate."))
    lp3, sc3 = PM[M3]["control"]["S4_logprob"], PM[M3]["control"]["S4_selfcons"]
    D.rewrite("Does coverage hold under temporal shift, and does re-calibration restore it?", lead="In-distribution control.", body=(
        " Calibrating on held-out paired data restores the guarantee. On the same test halves, logprob coverage rises from "
        f"{pf(lp3['repeated_S3']['cov']['mean'])}% with S3 thresholds to {pf(lp3['repeated']['cov']['mean'])}% (5th–95th percentile "
        f"{p0(lp3['repeated']['cov']['p5'])}–{p0(lp3['repeated']['cov']['p95'])}%), and self-consistency coverage from "
        f"{pf(sc3['repeated_S3']['cov']['mean'])}% to {pf(sc3['repeated']['cov']['mean'])}% (Figure 3; Table 17). The coverage failure "
        "is therefore caused by the shift between calibration and deployment data. The restored coverage is uninformative, however: "
        f"prediction sets contain both labels for {p0(lp3['repeated']['abstain']['mean'])}% (logprob) and "
        f"{p0(sc3['repeated']['abstain']['mean'])}% (self-consistency) of functions, because on paired data the signals do not rank "
        "the classes. Conformal prediction remains valid, but it cannot create information that the score does not carry."))
    w3 = P2["models"][M3]
    ctrl = D.find("In-distribution control. Calibrating on held-out paired data")
    insert_after(ctrl, ctrl, lead="Weighted conformal prediction.", body=(
        " Re-weighting S3 by length and complexity does not reliably restore coverage. S4 functions are much longer than S3 functions "
        f"(median {P2['shift']['median_chars_S3']:.0f} versus {P2['shift']['median_chars_S4']:.0f} characters; standardized mean "
        f"difference of log length {P2['shift']['smd_log_len']:+.2f}), so the weights are extreme and the effective calibration sample "
        f"shrinks to {P2['shift']['effective_n_cal']:.0f}. For the 3B model, weighted coverage falls to {pf(w3['logprob']['weighted']['cov'])}% "
        f"for logprob and rises to {pf(w3['selfcons']['weighted']['cov'])}% for self-consistency; the weighted Mondrian variant reaches "
        f"{pf(w3['logprob']['weighted_mondrian']['cov'])}% and {pf(w3['selfcons']['weighted_mondrian']['cov'])}% at abstention rates of "
        f"{p0(w3['logprob']['weighted_mondrian']['abstain'])}% and {p0(w3['selfcons']['weighted_mondrian']['abstain'])}%. The shift "
        "that matters is in what determines the label, a function versus its own patch, which length and complexity do not capture."))

    # ---------------- RQ2 method
    D.rewrite("Pairwise robustness (done).", lead="Pairwise robustness.", body=(
        " We run the detector on every function of the paired test set and score each complete vulnerable/patched pair with PA "
        "(Eq. 7), using PrimeVul's four outcome categories. A pair with an unparsed verdict counts as incorrect."))
    D.rewrite("Seen (pre-cutoff) versus unseen (post-cutoff) matched evaluation (done).",
              lead="Seen (pre-cutoff) versus unseen (post-cutoff) matched evaluation.", body=(
        " We queried the NVD 2.0 API for every CVE published from 1 September 2025 to 16 November 2026 and kept the 13,153 that "
        "reference a GitHub commit; GitHub Security Advisories were not used. We kept commits in C/C++ repositories (2,884), commits "
        "that change one to three code files (2,337), and commits whose diff changes exactly one function, which tree-sitter extracts "
        "before and after the fix (1,398). After whitespace-normalized de-duplication, 1,142 vulnerable/patched pairs remain. Only "
        "Phi-4-mini documents a training-data cutoff (June 2024); for the Qwen models we use the publication date of the weights as an "
        "upper bound, the latest being Qwen3-4B-Instruct-2507 on 5 August 2025. The fix, the patched version and the vulnerability label "
        "of every harvested pair therefore post-date every model's release, although the pre-fix code itself may have been public "
        "earlier. Each post-cutoff pair is matched to a distinct PrimeVul paired-test pair with the same CWE and the nearest log length "
        "and log branch count (greedy, caliper 0.5, exact-CWE matches first), and we keep the 200 closest matches. After matching, all "
        f"200 share the CWE and the standardized mean differences are {bal['smd_log_len']:+.2f} for log length, "
        f"{bal['smd_log_cx']:+.2f} for log branch count and {bal['smd_cpp']:+.2f} for language (before matching: "
        f"{P3['balance']['before']['smd_log_len']:+.2f}, {P3['balance']['before']['smd_log_cx']:+.2f} and "
        f"{P3['balance']['before']['smd_cpp']:+.2f}; CWE total-variation distance {P3['balance']['before']['cwe_total_variation']:.2f} "
        f"before, 0 after). Of the {ov['functions']} matched unseen functions, {ov['normalised']} are identical to a PrimeVul function "
        "after removing comments and whitespace. Every model is run on both matched sets with the S2 prompt and decoding."))
    D.rewrite("Membership-inference and verbatim-extraction probes (done).", lead="Membership-inference and verbatim-extraction probes.", body=(
        " Min-K% Prob (k = 20%) [31], mean token log-probability and the zlib ratio [30] are computed on each function's raw text with "
        "the same 4-bit MLX weights, using mlx-lm outside LM Studio. For extraction, the first half of 150 vulnerable functions per set "
        "is given as a prefix and the greedy continuation is compared with the true suffix (exact match and character-level similarity). "
        "Membership AUROC measures how well a probe separates seen from unseen functions."))
    D.rewrite("Memorization → correctness regression (done).", lead="Memorization → correctness regression.", body=(
        " A logistic regression of a correct pair (P-C) on the standardized Min-K% Prob of the vulnerable function, controlling for log "
        f"length, log branch count and the five most frequent CWEs, over all {n_pairs} PrimeVul pairs (Eq. 9), with commit-clustered "
        "standard errors. A function-level variant regresses per-function correctness on the function's own Min-K% Prob."))
    D.rewrite("Lexical baseline (done).", lead="Lexical baseline.", body=(
        " A TF-IDF (word uni- and bigrams) + logistic-regression classifier trained on 9,862 balanced PrimeVul training functions and "
        "scored on both matched sets [12]. It cannot have memorized anything, so equal scores on both sets indicate that the sets are "
        "equally difficult."))
    D.rewrite("Detection: accuracy, precision, recall, F1, FPR, VD-S and pairwise accuracy",
              ("with 95% bootstrap confidence intervals", "with 95% confidence intervals from a bootstrap over fixing commits"))

    # ---------------- RQ2 results
    D.rewrite("As in Section 5.3, this section covers Qwen2.5-Coder-3B", (
        "on the balanced random slice (S1)", "on the balanced slice S1"), (f"the {387} complete pairs", f"the {n_pairs} complete pairs"))
    D.rewrite("Table 10. Detection performance of Qwen2.5-Coder-3B-Instruct", (
        "95% bootstrap CIs in brackets", "95% commit-clustered bootstrap CIs in brackets"))
    t10 = D.table_after("Table 10. Detection performance of Qwen2.5-Coder-3B-Instruct")
    for r in t10.rows:
        c = cells(r)
        k = c[0].text
        if k == "Metric":
            set_cell(c[1], f"S1 - Balanced, first-n (n = {S1[M3]['parsed']})")
        elif k == "Accuracy":
            set_cell(c[1], f"{pf(S1[M3]['acc'])}% {ci1(S1[M3]['acc_ci'])}")
            set_cell(c[2], f"{pf(S2[M3]['acc'])}% {ci1(S2[M3]['acc_ci'])}")
        elif k == "F1":
            set_cell(c[1], f"{S1[M3]['f1']:.3f} {ci1(S1[M3]['f1_ci'], 1, 3)}")
        elif k.startswith("Pairwise"):
            set_cell(c[-1], f"{pf(pa[M3])}% ({pc[M3]} / {n_pairs}) {ci1(S2[M3]['pa_ci'])}")
    replace_figure(D, "Figure 4.", FIG / "fig_collapse.png")
    D.rewrite("Figure 4.", body=(
        f" The same model on the same task. Accuracy is {pf(S1[M3]['acc'])}% on the first-n balanced slice S1, at chance per function "
        f"on the paired slice, and {pf(pa[M3])}% when both functions of a vulnerable/patched pair must be classified correctly."))
    D.rewrite("Table 11. Outcome categories", body=f" Outcome categories over {n_pairs} complete vulnerable/patched pairs.")
    t11 = D.table_after("Table 11. Outcome categories")
    for r in t11.rows:
        c = cells(r)
        k = c[0].text[:3]
        if k in ("P-C", "P-V", "P-B", "P-R"):
            set_cell(c[-2], str(cats[M3].get(k, 0)))
            set_cell(c[-1], f"{pf(cats[M3].get(k, 0) / n_pairs)}%")
    replace_figure(D, "Figure 5.", FIG / "fig_pairs.png")
    D.rewrite("Figure 5.", body=(
        f" Distribution of pair outcomes. In {pf(same[M3])}% of pairs (P-V + P-B) the model gives the vulnerable function and its patch "
        "the same verdict."))
    D.rewrite("Finding 5 - Benchmark scores overstate ability.", body=(
        f" Pairwise accuracy is {pf(pa[M3])}% ({pc[M3]} of {n_pairs} pairs; 95% CI {pf(S2[M3]['pa_ci'][0])}–{pf(S2[M3]['pa_ci'][1])}%). The model gives "
        f"the same verdict to both versions in {X['same']} of {n_pairs} pairs ({pf(same[M3])}%), and in "
        f"{'all' if X['ident'] == X['same'] else X['ident'] + ' of'} {X['same']} of those pairs it also states the identical confidence. "
        f"Correct pairs ({pc[M3]}) barely outnumber reversed ones ({pr[M3]}), which is what a detector that ignores the defect would "
        "produce. Per-function accuracy on the same slice is 50.1%, so the collapse does not depend on the comparison with S1, whose "
        "safe class is a single commit (Section 4.1). This reproduces PrimeVul's central finding [11] on an independent pipeline and is "
        "consistent with the 0.06–0.14 pairwise accuracy that Vul-RAG reports for plain LLMs [5]."))
    D.rewrite("Finding 6 - The model reacts to \"risky-looking\" code.", body=(
        " The predicted-vulnerable rate rises from 38% on S1 to 63% on S2. Functions that later received a security patch are longer "
        "(median 1,143 versus 660 estimated tokens) and denser in memory operations, and the model flags them whether or not the fix "
        "has been applied. FPR rises from 0.12 to 0.63 at almost unchanged recall. At PrimeVul's natural prevalence of 2.2% vulnerable "
        f"functions, the S1 operating point would imply a precision of {prec[M3]:.2f} (about one true alert in nine); for the round-2 "
        f"models it would be {rng([prec[m] for m in r2], f2)}. These values extrapolate S1's true- and false-positive rates and inherit "
        "its sampling limitation."))
    D.rewrite("Finding 7 - VD-S is uninformative for a two-valued confidence.", (
        "A useful VD-S needs a continuous signal such as logprob, which we will adopt as the default ranking score in later runs.",
        "A useful VD-S requires a continuous signal such as the token log-probability."))
    D.rewrite("Seen versus unseen and the TF-IDF baseline.", body=(
        " Table 12 and Figure 6 compare every model on the 200 matched pairs. Unlike the rest of this section, they cover all four models."))
    D.rewrite("Table 12. Seen (PrimeVul) versus unseen", body=(
        " Seen (PrimeVul) versus unseen (post-cutoff) detection and memorization probes on 200 matched pairs. Accuracy, PA and Δ use the "
        "matched pairs on which both the seen and the unseen pair were fully parsed (175–188 per model); accuracy is per function. "
        "PA = pairwise accuracy; Δ = seen − unseen accuracy with a 95% CI from a bootstrap over PrimeVul commits. "
        "MIA AUROC: 0.5 means the probe cannot tell seen from unseen; v = vulnerable versions, p = patched versions. Extraction = mean "
        "prefix-completion similarity (one of 1,200 continuations reproduced its target exactly). β = standardized effect of Min-K% Prob on a correct pair, "
        "controlling for length, complexity and CWE, with a commit-clustered 95% CI."))
    t12 = D.table_after("Table 12. Seen (PrimeVul) versus unseen")
    for r in t12.rows:
        c = cells(r)
        m = next((k for k, v in NAMES.items() if c[0].text.startswith(v)), None)
        if m:
            q = G[m]["acc"]
            qp = G[m]["pa"]
            set_cell(c[1], pct(q["seen"]))
            set_cell(c[2], pct(q["unseen"]))
            set_cell(c[3], f"{signed(100 * q['gap'])} {ci1(q['ci_clustered'])}")
            set_cell(c[4], f"{pct(qp['seen'])} / {pct(qp['unseen'])}")
            b = beta[m]
            set_cell(c[8], f"{signed(b['beta_mink'], 2)} {ci1(b['ci_mink'], 1, 2)}")
    replace_figure(D, "Figure 6.", FIG / "fig_contamination.png")
    D.rewrite("Figure 6.", body=(
        " Contamination audit on 200 matched pairs. Left: per-function accuracy on seen (PrimeVul) and unseen (post-cutoff) pairs, with "
        "the seen − unseen gap and its commit-clustered 95% CI; the dotted line is the TF-IDF baseline, which scores the same on both "
        "sets. Right: membership-inference AUROC with clustered 95% CIs for Min-K% Prob; 0.5 is chance."))
    D.rewrite("Finding 8 - No contamination advantage.", body=(
        f" No model is more accurate on the seen pairs. The accuracy gaps are {signed(100 * min(gaps))} to {signed(100 * max(gaps))} "
        "points and every 95% CI includes zero; the pairwise gaps are likewise within noise. Two of the four models are slightly better "
        f"on the unseen code. The TF-IDF baseline scores the same on both sets ({pf(tf['seen']['acc'])}%), so the matched sets are "
        f"equally difficult. The upper confidence bounds range from {signed(100 * min(upper))} to {signed(100 * max(upper))} points, "
        "so a contamination advantage larger than about 6 points can be ruled out for every model. Unseen pairs reproduce the pairwise "
        f"failure: PA is {rng([C['models'][m]['unseen']['pa'] for m in MODELS], pf)}% on functions whose labels the models cannot "
        "have seen."))
    ex_seen = [mia[m]["extraction"]["seen"]["mean_similarity"] for m in MODELS]
    ex_uns = [mia[m]["extraction"]["unseen"]["mean_similarity"] for m in MODELS]
    exact = sum(round(mia[m]["extraction"][k]["exact_match_rate"] * mia[m]["extraction"][k]["n"]) for m in MODELS for k in ("seen", "unseen"))
    D.rewrite("Finding 9 - Probes find no memorization signal.", body=(
        f" Membership AUROC is {rng(mia_all, f2)} for every probe and model, also on the patched versions, where the unseen code "
        f"post-dates every release. Exact reproduction of the 256-token target suffix is essentially absent ({exact} of 1,200 "
        f"continuations across models and sets, an unseen function for the 7B model), and similarity is no higher on PrimeVul than on unseen code ({rng(ex_seen, f2)} versus {rng(ex_uns, f2)}). Min-K% Prob "
        f"does not predict a correct pair once length, complexity and CWE are controlled (β between "
        f"{signed(min(b['beta_mink'] for b in beta.values()), 2)} and {signed(max(b['beta_mink'] for b in beta.values()), 2)}; every "
        "commit-clustered CI includes zero). The slightly sub-0.5 AUROCs mean the unseen code is, if anything, a little more "
        "predictable, which points to recency or coding style rather than memorization. Reference-free membership inference is known to "
        "be weak on pre-training data [44], and our probes run on 4-bit weights, so the probes alone cannot show that PrimeVul was never "
        "seen. The detection gap is the decisive test, because the labels and fixes of the unseen pairs post-date the models, and it is null."))

    # ---------------- Section 7
    t13 = D.table_after("Table 13. Headline measurements")
    for r in t13.rows:
        c = cells(r)
        if c[0].text.startswith("Is the score real?"):
            set_cell(c[1], f"{pf(S1[M3]['acc'])}% accuracy, F1 {S1[M3]['f1']:.2f} (first-n balanced slice S1)")
            set_cell(c[2], f"{pf(pa[M3])}% pairwise accuracy")
        if c[0].text.startswith("Does the conformal guarantee hold?"):
            set_cell(c[2], f"63–75% when calibrated on S3; {p0(in_cov3)}% in-distribution, at {p0(in_abs3)}% abstention")
            set_cell(c[3], "Shift breaks exchangeability; without shift, coverage is bought with abstention")
        if c[0].text.startswith("Is the score memorized?"):
            set_cell(c[2], f"Unseen (post-cutoff): {pf(C['models'][M3]['unseen']['acc'])}%; MIA AUROC {mia[M3]['mia_min_k20_vulnerable']['auroc']:.2f}")
    D.rewrite("Three points come out of the joint analysis.", (
        "Third, calibration must be measured on the deployment distribution.",
        "Third, calibration must be measured on the deployment distribution, and even then it cannot exceed the information in the "
        "score: recalibrating on paired data restores nominal coverage only by abstaining on most inputs (Section 5.3)."))
    D.rewrite("Tables 14 and 15 and Figure 7 compare", (
        "(802 scored functions, 387 complete pairs)", f"(802 scored functions, {n_pairs} complete pairs)"))
    D.rewrite("Table 14. Detection across models.", body=(
        f" Detection across models. S1 = first-n balanced slice (n = 97, safe class from one commit); S2 = full paired set ({n_pairs} "
        "complete pairs). 95% CIs from a bootstrap over fixing commits in brackets. Pairwise accuracy counts a pair with an unparsed "
        "verdict as incorrect. P-R = reversed pairs (vulnerable → SAFE, patched → VULNERABLE). Same verdict is over pairs with both "
        "verdicts parsed. Footer = replies ending with the strict VERDICT/CONFIDENCE lines; tokens = median completion length on S2."))
    t14 = D.table_after("Table 14. Detection across models.")
    for r in t14.rows:
        c = cells(r)
        m = next((k for k, v in NAMES.items() if c[0].text.startswith(v)), None)
        if m:
            set_cell(c[2], f"{pf(S1[m]['acc'])}% {ci1(S1[m]['acc_ci'])}")
            set_cell(c[7], f"{pf(pa[m])}% ({pc[m]}/{n_pairs}) {ci1(S2[m]['pa_ci'])}")
            set_cell(c[8], str(pr[m]))
            set_cell(c[9], f"{p0(same[m])}%")
    replace_figure(D, "Figure 7.", FIG / "fig_crossmodel.png")
    D.rewrite("Figure 7.", body=(
        " Cross-model comparison. Left: accuracy on the first-n balanced slice S1, per function on the full paired set, and pairwise. "
        "Right: AUROC of P(vulnerable) on S4 for all three confidence signals; 0.5 is chance."))
    s1_tests = {(t["a"], t["b"]): t for t in tests if t["family"] == "McNemar per-function S1"}
    pc_tests = [t for t in tests if t["family"] == "McNemar pairwise-correct S2"]
    fn_tests = [t for t in tests if t["family"] == "McNemar per-function S2"]
    t_phi = s1_tests[(M3, "phi-4-mini")]
    D.rewrite("Finding 10 - Bigger or newer is not better", lead="Finding 10 - Bigger or newer is not better on S1.", body=(
        f" All three round-2 models score lower on S1 ({rng([S1[m]['acc'] for m in r2], pf)}%) than the 3B model "
        f"({pf(S1[M3]['acc'])}%); the difference from Phi-4-mini is significant in a paired McNemar test (Holm-adjusted "
        f"p {'< 0.001' if t_phi['p_holm'] < 0.001 else '= ' + format(t_phi['p_holm'], '.3f')}), although the commit-clustered intervals overlap because S1's safe class is a single commit. The gap "
        f"comes from a much higher false-positive rate ({rng([S1[m]['fpr'] for m in r2], f2)} versus {S1[M3]['fpr']:.2f}). Asked for a "
        "130–280-token justification, the newer models find something suspicious in most functions. On the full paired set all four "
        f"models are at chance per function ({rng([S2[m]['acc'] for m in MODELS], pf)}%) and flag "
        f"{rng([S2[m]['pred_vuln'] for m in MODELS], p0)}% of functions as vulnerable; no pair of models differs in per-function or "
        f"pairwise correctness (smallest Holm-adjusted p = {min(t['p_holm'] for t in pc_tests + fn_tests):.2f})."))
    ratios = ", ".join(f"{pc[m] / pr[m]:.2f}" for m in MODELS)
    D.rewrite("Finding 11 - No model locates the defect.", body=(
        f" Pairwise accuracy on the full paired set ranges from {pf(min(pa.values()))}% to {pf(max(pa.values()))}%, with overlapping confidence intervals. "
        f"More telling, every model produces about as many reversed pairs (P-R, {min(pr.values())}–{max(pr.values())}) as correct pairs "
        f"(P-C, {min(pc.values())}–{max(pc.values())}); the P-C : P-R ratio is {ratios} from the 3B to the 7B model. A model that used "
        "the defect would have P-C much larger than P-R. The newer models give both versions the same verdict less often "
        f"({rng([same[m] for m in r2], p0)}% versus {p0(same[M3])}%) and vary their confidence more, but their deviations go the wrong "
        "way as often as the right way. Independent random guessing at the same 63–77% vulnerable rate would give a pairwise accuracy "
        "of about 18–23%. All four models do worse than that, because their verdicts on the two versions of a pair are strongly "
        "correlated: they respond to the shared code, not to the fix."))
    in_r2 = [PM[m]["control"][f"S4_{s}"]["repeated"]["cov"]["mean"] for m in r2 for s in ("verbalized", "logprob")]
    D.rewrite("Finding 12 - Calibration without information.", (
        "Good calibration metrics can coexist", "In-distribution recalibration gives the same picture: mean coverage "
        f"{rng(in_r2, p0)}% with most inputs abstained (Table 17). Good calibration metrics can coexist"))
    sc_ci = {m: PM[m]["auroc"]["selfcons"]["S4"]["auroc_ci"] for m in MODELS}
    D.rewrite("Finding 13 - Self-consistency is no better", (
        "For the 7B model the 95% bootstrap CI [0.30, 0.48] lies entirely below 0.5, and for the 3B model it nearly does (0.43, [0.33, 0.53]).",
        f"For the 7B model the commit-clustered 95% CI {ci1(sc_ci['qwen2.5-coder-7b'], 1, 2)} lies entirely below 0.5, and for the "
        f"3B model it nearly does ({SA[M3]['selfcons']['auroc']:.2f}, {ci1(sc_ci[M3], 1, 2)}). Within pairs, the 7B model's agreement "
        f"rate is higher for the patched version than for the vulnerable one in most pairs (within-pair AUROC "
        f"{sc7['pair_rank']['auroc']:.2f} {ci1(sc7['pair_rank']['ci'], 1, 2)}; label-swap test, Holm-adjusted p = {p_sc7['p_holm']:.3f}), "
        "the only signal in the study that is significantly worse than chance within pairs."))

    # ---------------- Section 8
    D.rewrite("What the calibration and contamination results jointly imply for deployment.", (
        "would produce alerts with an FPR of 0.63 on realistic security-relevant code, and its confidence could not rank those alerts.",
        "would produce alerts with an FPR of 0.63 on realistic security-relevant code, and its confidence could not rank those alerts. "
        f"At PrimeVul's natural prevalence of 2.2%, the S1 operating points correspond to a precision of {rng(list(prec.values()), f2)}, "
        f"i.e. at least {['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][min(10, int((1 - max(prec.values())) / max(prec.values())))]} false alerts for every true one."))
    D.rewrite("Practical guidance: when to trust a verdict and when to escalate.", (
        "Use a continuous signal (logprob) or agreement across samples.",
        "Use a continuous signal (token log-probability or agreement across samples), and verify on labelled in-distribution data "
        "that it ranks correct above incorrect verdicts; agreement across samples was below chance for one of our models."))

    # ---------------- Section 9
    D.rewrite("Four models, modest sample sizes.", body=(
        " Results cover four open models of 3–7B. The contamination audit uses 200 matched pairs, enough to rule out gaps above about "
        "6 points but not smaller ones. Confidence intervals resample whole fixing commits and are therefore wider than function-level "
        "intervals, most of all on S1 (Table 14), so small differences between models are not significant; we adjust for multiple comparisons within "
        "each family of tests (Table 18)."))
    D.rewrite("Post-cutoff data can still leak", lead="Post-cutoff data can still leak.", body=(
        " Post-cutoff data can still leak through continued training or web retrieval, and the pre-fix code of an unseen pair may have "
        "been public before the cutoff. The label and the patched version cannot have been, which is what the detection gap tests. Only "
        "one of the four models documents a training-data cutoff; for the others we bound it by the publication date of the weights."))
    D.rewrite("Prompt and quantization sensitivity.", body=(
        " We use one prompt template and 4-bit MLX weights for every model, including the membership probes. Quantization perturbs "
        "token probabilities, so absolute log-probability, Min-K% and zlib values may differ from full-precision weights; comparisons "
        "within a model use the same weights on both sides. Other templates, few-shot counts or full-precision weights could shift "
        "absolute numbers; a prompt and few-shot sweep was not performed."))
    D.rewrite("Benchmark scope.", body=(
        " Only C/C++ (PrimeVul) is covered. Function-level labels inherit the context limitations described by Risse et al. [12]. "
        "PrimeVul pairs differ minimally [47], a patched function is not guaranteed to be free of other vulnerabilities, and four of "
        "the 433 pairs join different functions of the same commit."))
    scope = D.find("Benchmark scope.")
    new = insert_after(scope, scope, lead="Non-random reference slices.", body=(
        " S1 and S3 take the first 50 functions of each class in file order, and their safe halves each come from a single commit "
        "(Section 4.1). S1 accuracy, the S1 operating points used for precision at the natural base rate, and every quantity "
        "calibrated on S3 are affected and should be read as illustrative. The paired slices, on which the conclusions rest, are not."))
    new = insert_after(new, scope, lead="Unparsed replies.", body=(
        " The round-2 models left 6–16 of 401 pairs with at least one unparsed verdict. Pairwise accuracy counts these pairs as "
        "incorrect; excluding them changes it by at most 0.4 points."))
    insert_after(new, scope, lead="Commits with several pairs.", body=(
        " Twelve fixing commits contribute two or three pairs. We pair functions within a commit in source order; keying pairs on the "
        "commit alone would silently drop 14 of the 401 complete pairs (pairwise accuracy would change by at most 0.3 points). "
        "Bootstrap resampling is by commit, so pairs from one commit are never treated as independent."))

    # ---------------- Section 10, 11
    D.rewrite("77% → 4.9%:", lead=f"{p0(S1[M3]['acc'])}% → {pf(pa[M3])}%:", body=f" accuracy collapses when the vulnerable function must be told apart from its own patch.")
    D.rewrite("90% → 63%:", lead="90% → 63%:", body=(
        f" the conformal coverage guarantee breaks under distribution shift; recalibrating in-distribution restores "
        f"{p0(in_cov3)}% coverage only by abstaining on {p0(in_abs3)}% of inputs."))
    D.rewrite("Scale is not the fix:", lead="Scale is not the fix:", body=(
        f" from 3B to 7B, pairwise accuracy stays at {rng(list(pa.values()), p0)}%, reversed pairs are as common "
        f"as correct ones, and confidence AUROC stays at {rng(s4_auroc, f2)} for all three signals."))
    D.rewrite("We reframed LLM vulnerability detection as a measurement problem", body=(
        "We reframed LLM vulnerability detection as a measurement problem: when a model reports a vulnerability, can the verdict and its "
        "confidence be trusted? A cached, model-agnostic pipeline on PrimeVul showed that four open models of 3–7B parameters, which "
        "appear competent on non-paired data, cannot separate vulnerable functions from their patches "
        f"({rng(list(pa.values()), pf)}% pairwise accuracy on {n_pairs} pairs, with as many reversed pairs as correct ones). Their "
        "confidence, elicited three ways, does not separate the two versions, and a 90% conformal guarantee calibrated on validation data "
        "shrinks to 63–75% for the 3B model. Calibrating on in-distribution paired data restores the guarantee only through near-universal "
        "abstention, which shows that the limitation is the information in the score rather than the calibration procedure. Apparent "
        "calibration gains for the newer models came from flattening confidence to 0.5. A post-release audit on "
        f"{C['n_unseen_pairs']:,} newly harvested CVE pairs showed that the failure is not contamination: on 200 matched pairs no model "
        "did better on PrimeVul than on unseen code, and membership probes were at chance. Our contribution is the measurement "
        "methodology and a reusable evaluation procedure, not another detector; both carry over to any model or dataset."))
    fut = [
        "Re-draw the non-paired slices S1 and S3 as commit-stratified random samples and repeat the affected analyses for all four models.",
        "Read P(VULNERABLE) from the verdict token of the main prompt, so that the logprob signal belongs to the same prediction, and enlarge the calibration and evaluation slices to at least 400 functions each.",
        "Extend the model set (DeepSeek-Coder-6.7B, CodeAstra-7B, CodeLlama-7B, Llama-3.1-8B, Qwen3-8B, API models) and evaluate reasoning models with a protocol that allows free-form reasoning before a parsed verdict.",
        "Sweep α, k, few-shot count and prompt template, and evaluate full-precision weights to measure the effect of quantization on the confidence signals.",
        "Extend the post-cutoff audit: add GitHub Security Advisories as a source, complete an independent human label audit, re-run the comparison as newer models are released, and test reference-based membership inference.",
        "Add a learned combination of the three confidence signals, test retrieval augmentation (Vul-RAG style) as a way to raise pairwise accuracy, and extend the study to a second language and a CI/CD deployment setting.",
    ]
    items = [p for p in D.paras if p.text.startswith(("Extend the model set", "Evaluate reasoning models", "Run the in-distribution control",
                                                      "Extend the post-cutoff audit", "Add a learned combination", "Extend to a second language"))]
    assert len(items) == 6, len(items)
    for p, txt in zip(items, fut):
        set_par(p, txt)

    # ---------------- Appendix
    D.rewrite("All runs are reproduced from the response cache", body=(
        "All model outputs are stored in the SQLite response cache, and every analysis in this paper reads only saved result files. "
        "Commands: uv run vulndetect fetch-data primevul (normalize data); uv run vulndetect run (detection); uv run vulndetect study-a "
        "--calib valid.jsonl --eval test_paired.jsonl -m <model> --k 5 --alpha 0.1 (RQ1); scripts/contamination/run_contamination.sh "
        "(RQ2 model runs and probes). Analyses: scripts/analyze_round2.py (Tables 10, 11, 14, 15), scripts/phase1.py (in-distribution "
        "control, AUROC views, clustered intervals, tests; Tables 17–18), scripts/phase2.py (weighted conformal), "
        "scripts/contamination/analyze_contamination.py and scripts/contamination/phase3_extras.py (Table 12, matching balance, probes, "
        "regression), scripts/paper/figures.py (Figures 2–7). Training-cutoff sources and the exact weights are listed in docs/cutoffs.md."))
    repro = D.find("All model outputs are stored in the SQLite response cache")
    head_b = D.find("B. Confusion Matrices")
    hd = copy.deepcopy(head_b._p)
    repro._p.addnext(hd)
    hdp = set_par(Paragraph(hd, head_b._parent), "", lead="D. Additional Analyses")
    cap_tpl = D.find("Table 16. Confusion matrices")
    t16 = D.table_after("Table 16. Confusion matrices")
    cap17 = insert_after(hdp, cap_tpl, lead="Table 17.", body=(
        " In-distribution control and AUROC views on the paired slice S4 (α = 0.10, split conformal). Coverage (S3) uses thresholds "
        "fitted on S3; coverage and abstention (in-dist.) are means over 1,000 commit-grouped half splits, with 5th–95th percentiles. "
        "AUROC (S3) is on the non-paired calibration slice, whose safe class is one commit. Within-pair AUROC = P(s(vulnerable) > "
        "s(patched)) + ½ P(tie), with a commit-clustered 95% CI."))
    rows17 = []
    for m in MODELS:
        for s, sn in SIGS:
            c = PM[m]["control"][f"S4_{s}"]
            a = PM[m]["auroc"][s]
            rows17.append([NAMES[m], sn, f"{p0(c['repeated_S3']['cov']['mean'])}%",
                           f"{p0(c['repeated']['cov']['mean'])}% [{p0(c['repeated']['cov']['p5'])}, {p0(c['repeated']['cov']['p95'])}]",
                           f"{p0(c['repeated']['abstain']['mean'])}%", f"{a['S3']['auroc']:.2f}", f"{a['S4']['auroc']:.2f}",
                           f"{a['S4']['pair_rank']['auroc']:.2f} {ci1(a['S4']['pair_rank']['ci'], 1, 2)}"])
    tb17 = new_table(D, cap17._p, t16, ["Model", "Signal", "Coverage (S3)", "Coverage (in-dist.) [p5, p95]", "Abstain (in-dist.)",
                                        "AUROC (S3)", "AUROC (S4)", "Within-pair AUROC [CI]"], rows17, [14, 12, 12, 15, 11, 9, 9, 16])
    cap18 = insert_after(tb17._tbl, cap_tpl, lead="Table 18.", body=(
        " Hypothesis tests. McNemar: exact two-sided test of per-function or per-pair correctness on items scored by both models "
        "(unparsed counts as incorrect). Label swap: permutation test of within-pair AUROC = 0.5 on S4. AUROC differences (between "
        "signals of one model, or between models for one signal): permutation test swapping rank-normalized scores for whole commits. p-values are Holm-adjusted within each family; only "
        "tests with unadjusted p < 0.10 are listed, the full set is in reports/phase1.md."))
    fam_short = {"McNemar per-function S1": "McNemar, per function (S1)", "McNemar per-function S2": "McNemar, per function (S2)",
                 "McNemar pairwise-correct S2": "McNemar, per pair (S2)",
                 "AUROC difference between signals (S4)": "AUROC difference, signals (S4)",
                 "AUROC difference between models (S4)": "AUROC difference, models (S4)",
                 "AUROC vs 0.5, within-pair label swap (S4)": "Label swap vs chance (S4)",
                 "AUROC vs 0.5, within-pair label swap (S2)": "Label swap vs chance (S2)"}

    def nm(x):
        m, _, s = x.partition(":")
        return (NAMES.get(m, m) + (f" {dict(SIGS).get(s, s).lower()}" if s else "")).replace("chance", "chance")

    fp = lambda x: "< 0.0001" if x < 0.0001 else f"{x:.4f}"
    rows18 = []
    for t in tests:
        if t["p"] >= 0.10:
            continue
        eff = f"{t['a_only']} / {t['b_only']}" if "a_only" in t else f"{t['diff']:+.3f}".replace("-", "−")
        rows18.append([fam_short[t["family"]], nm(t["a"]), nm(t["b"]) if t["b"] != "chance" else "0.5", str(t["n"]), eff,
                       fp(t["p"]), fp(t["p_holm"])])
    tb18 = new_table(D, cap18._p, t16, ["Family", "A", "B", "n", "A-only / B-only, or Δ", "p", "p (Holm)"], rows18,
                     [20, 20, 18, 6, 12, 9, 9])
    cap19 = insert_after(tb18._tbl, cap_tpl, lead="Table 19.", body=" Status of the planned analyses.")
    rows19 = [
        ["In-distribution conformal control (one split, both directions; 1,000 repeated splits)", "Done", "Section 5.3, Table 17, Figure 3"],
        ["AUROC under pairing (all functions, discordant pairs, within pairs, non-paired slices)", "Done", "Finding 1, Table 17, reports/phase1.md"],
        ["Commit-clustered bootstrap, McNemar and permutation tests", "Done", "All tables; Table 18"],
        ["Reconciliation of pair counts (387 → 401) and unparsed verdicts", "Done", "Section 9"],
        ["Self-consistency (k = 5) for all four models on S3 and S4", "Done", "Table 15, Finding 13"],
        ["Logprob read from the verdict prompt itself", "Not done (requires new model calls)", "Section 11"],
        ["Calibration and evaluation slices of n ≥ 400 for the 3B model", "Not done (requires new model calls)", "Section 11"],
        ["Random re-draw of S1 and S3", "Not done (requires new model calls)", "Sections 4.1, 9, 11"],
        ["Weighted conformal prediction (length, complexity)", "Done; does not restore coverage", "Section 5.3"],
        ["Post-cutoff harvest from NVD; GitHub Security Advisories", "NVD done; GHSA not used", "Section 6.1"],
        ["Matching with balance diagnostics (SMD)", "Done", "Section 6.1"],
        ["Seen vs unseen detection, MIA, extraction, regression, TF-IDF control", "Done (probes on 4-bit weights via mlx-lm)", "Table 12, Findings 8–9"],
        ["Independent human label audit (30 pairs)", "Pending (authors)", "Section 6.3"],
    ]
    new_table(D, cap19._p, t16, ["Analysis", "Status", "Where reported"], rows19, [52, 24, 24])

    # ---------------- figures 2 and 3 (results unchanged, regenerated from the records)
    replace_figure(D, "Figure 2.", FIG / "fig_reliability.png")
    replace_figure(D, "Figure 3.", FIG / "fig_conformal.png")

    # ---------------- references
    ref44 = D.find("[44] M. Duan")
    r45 = insert_after(ref44, ref44, (
        "[45] A. Zibaeirad and M. Vieira, \"Calibration Without Comprehension: Diagnosing the Limits of Fine-Tuning LLMs for "
        "Vulnerability Detection in Systems Software,\" arXiv:2606.20502 (preprint), 2026."))
    r46 = insert_after(r45, ref44, (
        "[46] R. Rathnasuriya and W. Yang, \"Beyond Confidence: Rethinking Uncertainty Calibration in Deep Code Models,\" "
        "arXiv:2610.21248 (preprint), 2026."))
    insert_after(r46, ref44, (
        "[47] N. S. Szolnoki and G. Antal, \"Reassessing Dataset Quality and Fine-Tuning Practices for Vulnerability Detection on "
        "PrimeVul dataset,\" arXiv:2611.06373, Nov. 2026. Presented at EASE 2026 (AI Models/Data track)."))


LIT_REFS = [
    # replacements in place: preprints with no peer-reviewed version, or a published version that changes the description
    ("[1] ", "[1] A. Khare, S. Dutta, Z. Li, A. Solko-Breslin, R. Alur, and M. Naik, \"Understanding the Effectiveness of Large Language "
     "Models in Detecting Security Vulnerabilities,\" in Proc. IEEE Int. Conf. Software Testing, Verification and Validation (ICST), "
     "2025, pp. 103–114, doi: 10.1109/ICST62969.2025.10988968."),
    ("[2] ", "[2] K. Tamberg and H. Bahşi, \"Harnessing Large Language Models for Software Vulnerability Detection: A Comprehensive "
     "Benchmarking Study,\" IEEE Access, vol. 13, pp. 29698–29717, 2025, doi: 10.1109/ACCESS.2025.3541146."),
    ("[5] ", "[5] X. Du et al., \"Vul-RAG: Enhancing LLM-based Vulnerability Detection via Knowledge-level RAG,\" ACM Trans. Softw. "
     "Eng. Methodol., vol. 35, no. 10, pp. 1–25, 2026, doi: 10.1145/3797277."),
    ("[6] ", "[6] Y. Yang, B. Xu, X. Gao, and H. Sun, \"Context-Enhanced Vulnerability Detection Based on Large Language Models,\" "
     "ACM Trans. Softw. Eng. Methodol., vol. 35, no. 8, pp. 1–47, 2026, doi: 10.1145/3779222."),
    ("[8] ", "[8] D. Gnieciak and T. Szandała, \"Large Language Models Versus Static Code Analysis Tools: A Systematic Benchmark for "
     "Vulnerability Detection,\" IEEE Access, vol. 13, pp. 198410–198422, 2025, doi: 10.1109/ACCESS.2025.3635168."),
    ("[11] ", "[11] Y. Ding, Y. Fu, O. Ibrahim, C. Sitawarin, X. Chen, B. Alomair, D. Wagner, B. Ray, and Y. Chen, \"Vulnerability "
     "Detection with Code Language Models: How Far Are We?,\" in Proc. IEEE/ACM 47th Int. Conf. Software Engineering (ICSE), 2025, "
     "pp. 1729–1741, doi: 10.1109/ICSE55347.2025.00038."),
    ("[12] ", "[12] N. Risse, J. Liu, and M. Böhme, \"Top Score on the Wrong Exam: On Benchmarking in Machine Learning for "
     "Vulnerability Detection,\" Proc. ACM Softw. Eng., vol. 2, no. ISSTA, pp. 388–410, 2025, doi: 10.1145/3728887."),
    ("[26] ", "[26] A. N. Angelopoulos and S. Bates, \"Conformal Prediction: A Gentle Introduction,\" Foundations and Trends in "
     "Machine Learning, vol. 16, no. 4, pp. 494–591, 2023, doi: 10.1561/2200000101."),
    ("[27] ", "[27] C. Mohri and T. Hashimoto, \"Language Models with Conformal Factuality Guarantees,\" in Proc. 41st Int. Conf. "
     "Machine Learning (ICML), PMLR 235, 2024, pp. 36029–36047."),
    ("[34] ", "[34] N. Jain et al., \"LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code,\" "
     "in Proc. ICLR 2025."),
    # full titles as on arXiv
    ("[40] ", "[40] D. Guo et al., \"DeepSeek-Coder: When the Large Language Model Meets Programming -- The Rise of Code "
     "Intelligence,\" arXiv:2401.14196, 2024."),
    ("[41] ", "[41] Microsoft (A. Abouelenin et al.), \"Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language "
     "Models via Mixture-of-LoRAs,\" arXiv:2503.01743, 2025."),
]
NEW_REFS = [
    "X. Zhou, S. Cao, X. Sun, and D. Lo, \"Large Language Model for Vulnerability Detection and Repair: Literature Review and the "
    "Road Ahead,\" ACM Trans. Softw. Eng. Methodol., vol. 34, no. 5, pp. 1–31, 2025, doi: 10.1145/3708522.",
    "Z. Sheng, Z. Chen, S. Gu, H. Huang, G. Gu, and J. Huang, \"LLMs in Software Security: A Survey of Vulnerability Detection "
    "Techniques and Insights,\" ACM Comput. Surv., vol. 58, no. 5, pp. 1–35, 2025, doi: 10.1145/3769082.",
    "S. Kaniewski, F. Schmidt, M. Enzweiler, M. Menth, and T. Heer, \"A Systematic Literature Review on Detecting Software "
    "Vulnerabilities with Large Language Models,\" ACM Trans. Softw. Eng. Methodol., 2026, doi: 10.1145/3815425.",
    "N. Shiri Harzevili, A. B. Belle, J. Wang, S. Wang, Z. M. Jiang, and N. Nagappan, \"A Systematic Literature Review on Automated "
    "Software Vulnerability Detection Using Machine Learning,\" ACM Comput. Surv., vol. 57, no. 3, pp. 1–36, 2024, "
    "doi: 10.1145/3699711.",
    "X. Hou et al., \"Large Language Models for Software Engineering: A Systematic Literature Review,\" ACM Trans. Softw. Eng. "
    "Methodol., vol. 33, no. 8, pp. 1–79, 2024, doi: 10.1145/3695988.",
    "X. Yin, C. Ni, and S. Wang, \"Multitask-Based Evaluation of Open-Source LLM on Software Vulnerability,\" IEEE Trans. Softw. "
    "Eng., vol. 50, no. 11, pp. 3071–3087, 2024, doi: 10.1109/TSE.2024.3470333.",
    "Q. Mao, Z. Li, X. Hu, K. Liu, X. Xia, and J. Sun, \"Towards Explainable Vulnerability Detection With Large Language Models,\" "
    "IEEE Trans. Softw. Eng., vol. 51, no. 10, pp. 2957–2971, 2025, doi: 10.1109/TSE.2025.3605442.",
    "J. Zhang, C. Wang, A. Li, W. Sun, C. Zhang, W. Ma, and Y. Liu, \"Evaluating Large Language Models for Line-Level Vulnerability "
    "Localization,\" IEEE Trans. Softw. Eng., vol. 52, no. 3, pp. 770–785, 2026, doi: 10.1109/TSE.2025.3649250.",
    "A. Shestov et al., \"Finetuning Large Language Models for Vulnerability Detection,\" IEEE Access, vol. 13, pp. 38889–38900, "
    "2025, doi: 10.1109/ACCESS.2025.3546700.",
    "G. Lu, X. Ju, X. Chen, W. Pei, and Z. Cai, \"GRACE: Empowering LLM-based Software Vulnerability Detection with Graph Structure "
    "and In-Context Learning,\" J. Syst. Softw., vol. 212, Art. no. 112031, 2024, doi: 10.1016/j.jss.2024.112031.",
    "Y. Yang et al., \"DLAP: A Deep Learning Augmented Large Language Model Prompting Framework for Software Vulnerability "
    "Detection,\" J. Syst. Softw., vol. 219, Art. no. 112234, 2025, doi: 10.1016/j.jss.2024.112234.",
    "S. Chakraborty, R. Krishna, Y. Ding, and B. Ray, \"Deep Learning Based Vulnerability Detection: Are We There Yet?,\" IEEE Trans. "
    "Softw. Eng., vol. 48, no. 9, pp. 3280–3296, 2022, doi: 10.1109/TSE.2021.3087402.",
    "P. Chakraborty, K. K. Arumugam, M. Alfadel, M. Nagappan, and S. McIntosh, \"Revisiting the Performance of Deep Learning-Based "
    "Vulnerability Detection on Realistic Datasets,\" IEEE Trans. Softw. Eng., vol. 50, no. 8, pp. 2163–2177, 2024, "
    "doi: 10.1109/TSE.2024.3423712.",
    "N. Risse and M. Böhme, \"Uncovering the Limits of Machine Learning for Automatic Vulnerability Detection,\" in Proc. 33rd "
    "USENIX Security Symposium, 2024, pp. 4247–4264.",
    "C. Ni, X. Yin, K. Yang, D. Zhao, Z. Xing, and X. Xia, \"Distinguishing Look-Alike Innocent and Vulnerable Code by Subtle Semantic "
    "Representation Learning and Explanation,\" in Proc. 31st ACM Joint European Software Engineering Conf. and Symp. on the "
    "Foundations of Software Engineering (ESEC/FSE), 2023, pp. 1611–1622, doi: 10.1145/3611643.3616358.",
    "C. Lu and B. Lagaisse, \"From Lab to Reality: A Practical Evaluation of Deep Learning Models and LLMs for Vulnerability "
    "Detection,\" J. Syst. Softw., vol. 245, Art. no. 113185, 2027, doi: 10.1016/j.jss.2026.113185.",
    "R. Croft, Y. Xie, and M. A. Babar, \"Data Preparation for Software Vulnerability Prediction: A Systematic Literature Review,\" "
    "IEEE Trans. Softw. Eng., vol. 49, no. 3, pp. 1044–1063, 2023, doi: 10.1109/TSE.2022.3171202.",
    "M. Esposito and D. Falessi, \"VALIDATE: A Deep Dive into Vulnerability Prediction Datasets,\" Inf. Softw. Technol., vol. 170, "
    "Art. no. 107448, 2024, doi: 10.1016/j.infsof.2024.107448.",
    "C. Spiess et al., \"Calibration and Correctness of Language Models for Code,\" in Proc. IEEE/ACM 47th Int. Conf. Software "
    "Engineering (ICSE), 2025, pp. 540–552, doi: 10.1109/ICSE55347.2025.00040.",
    "Y. Virk, P. Devanbu, and T. Ahmed, \"Calibration of Large Language Models on Code Summarization,\" Proc. ACM Softw. Eng., "
    "vol. 2, no. FSE, pp. 2944–2964, 2025, doi: 10.1145/3729400.",
    "K. Zhou, J. D. Hwang, X. Ren, and M. Sap, \"Relying on the Unreliable: The Impact of Language Models' Reluctance to Express "
    "Uncertainty,\" in Proc. 62nd Annu. Meeting of the Association for Computational Linguistics (ACL), 2024, pp. 3623–3643, "
    "doi: 10.18653/v1/2024.acl-long.198.",
    "J. Geng, F. Cai, Y. Wang, H. Koeppl, P. Nakov, and I. Gurevych, \"A Survey of Confidence Estimation and Calibration in Large "
    "Language Models,\" in Proc. NAACL-HLT 2024, pp. 6577–6595, doi: 10.18653/v1/2024.naacl-long.366.",
    "S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, \"Detecting Hallucinations in Large Language Models Using Semantic Entropy,\" "
    "Nature, vol. 630, no. 8017, pp. 625–630, 2024, doi: 10.1038/s41586-024-07421-0.",
    "L. Huang et al., \"A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions,\" "
    "ACM Trans. Inf. Syst., vol. 43, no. 2, pp. 1–55, 2025, doi: 10.1145/3703155.",
    "R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, \"Conformal Prediction Beyond Exchangeability,\" Ann. Statist., "
    "vol. 51, no. 2, pp. 816–845, 2023, doi: 10.1214/23-AOS2276.",
    "I. Gibbs, J. J. Cherian, and E. J. Candès, \"Conformal Prediction with Conditional Guarantees,\" J. R. Stat. Soc. Ser. B Stat. "
    "Methodol., vol. 87, no. 4, pp. 1100–1126, 2025, doi: 10.1093/jrsssb/qkaf008.",
    "X. Zhou, B. Chen, Y. Gui, and L. Cheng, \"Conformal Prediction: A Data Perspective,\" ACM Comput. Surv., vol. 58, no. 2, "
    "pp. 1–37, 2025, doi: 10.1145/3736575.",
    "J. A. Hernández López, B. Chen, M. Saad, T. Sharma, and D. Varró, \"On Inter-Dataset Code Duplication and Data Leakage in Large "
    "Language Models,\" IEEE Trans. Softw. Eng., vol. 51, no. 1, pp. 192–205, 2025, doi: 10.1109/TSE.2024.3504286.",
    "Y. Dong et al., \"Generalization or Memorization: Data Contamination for Large Language Models in Code Generation,\" IEEE "
    "Trans. Softw. Eng., vol. 52, no. 11, pp. 3291–3302, 2026, doi: 10.1109/TSE.2026.3713834.",
    "S. Golchin and M. Surdeanu, \"Data Contamination Quiz: A Tool to Detect and Estimate Contamination in Large Language Models,\" "
    "Trans. Assoc. Comput. Linguist., vol. 13, pp. 809–830, 2025, doi: 10.1162/tacl.a.20.",
    "A. E. Djiré, A. K. Kaboré, J. Samhi, E. T. Barr, J. Klein, and T. F. Bissyandé, \"Quantifying Memorization Advantage in Code "
    "LLMs,\" in Proc. IEEE/ACM 48th Int. Conf. Software Engineering (ICSE), 2026, pp. 27–39, doi: 10.1145/3744916.3764554.",
]


def literature_pass(D: Doc):
    """Expanded related work (Dec 2026): peer-reviewed versions of earlier preprints, and refs [48]-[78] from Q1/Q2 journals
    and top conferences."""
    D.rewrite("Most work in this space", body=(
        "Most work in this space treats vulnerability detection as function-level binary classification. Khare et al. [1] evaluated "
        "16 pre-trained LLMs on 5,000 balanced samples drawn from five security datasets (Java and C/C++, 25 vulnerability classes) "
        "under several prompting strategies, including dataflow analysis with self-reflection. Average accuracy was 62.8% (F1 0.71), "
        "and the models did best on vulnerabilities that need only intra-procedural reasoning. Tamberg and Bahşi [2] benchmarked "
        "chain-of-thought, tree-of-thought and self-consistency prompting on Java code and found that LLMs reached higher recall and "
        "F1 than static analysis tools but produced more false positives. Yin et al. [53] evaluated open-source LLMs on four Big-Vul "
        "tasks and found that fine-tuned pre-trained language models still detected vulnerabilities better than LLMs, while some "
        "LLMs did better at vulnerability assessment and localization."))
    insert_after(D.find("Most work in this space"), D.find("Most work in this space"), (
        "Several recent surveys map this fast-growing literature. Hou et al. [52] review 395 papers on LLMs for software "
        "engineering. Zhou et al. [48] review 58 studies of LLM-based vulnerability detection and repair, Sheng et al. [49] organize "
        "LLM-based detection by problem formulation, model, dataset and metric, and Shiri Harzevili et al. [51] survey "
        "machine-learning detectors more broadly. Kaniewski et al. [50] analyze 263 LLM-based studies published between 2020 and "
        "2025 and conclude that differences in system design and dataset use make results hard to compare. These surveys "
        "concentrate on detection approaches and datasets rather than on the reliability of the confidence attached to a verdict, "
        "which RQ1 addresses."))
    D.rewrite("Fine-tuned, task-specialized models", (
        "dead-code insertion.",
        "dead-code insertion. Shestov et al. [56] fine-tuned WizardCoder for Java vulnerability detection and improved ROC AUC and F1 "
        "over a CodeBERT-style model on both balanced and imbalanced data. LLMVulExp [54] uses LoRA instruction tuning so that the "
        "model reports the vulnerability type, cause, location and a repair suggestion together with its verdict."))
    D.rewrite("RAG-augmented approaches", (
        "LProtector [6] pairs GPT-4o with RAG on Big-Vul and outperforms two state-of-the-art baselines in F1.",
        "Other methods add program structure to the prompt instead. GRACE [57] combines code graph structure with in-context "
        "learning, DLAP [58] uses a deep-learning detector to augment the LLM's prompts, and Yang et al. [6] feed contextual "
        "information extracted by program analysis at several abstraction levels to GPT, DeepSeek and CodeLlama and find that the "
        "abstracted context significantly improves detection."))
    D.rewrite("Two evaluation studies directly question", (
        "Our pairwise results in Section 6 agree with both studies.",
        "Our pairwise results in Section 6 agree with both studies. Localizing the flaw is also hard: in an evaluation of 19 LLMs, "
        "Zhang et al. [55] found that discriminative fine-tuning outperforms earlier learning-based localizers when enough training "
        "data is available, while prompting advanced LLMs works better when data is scarce."))

    insert_after(D.find("Early deep-learning benchmarks"), D.find("Early deep-learning benchmarks"), (
        "Several studies quantify how much these problems inflate reported accuracy. Chakraborty et al. [59] found that deep-learning "
        "detectors lose more than 50% of their reported performance in a realistic setting, because they learn dataset artifacts such "
        "as variable and function names rather than vulnerability causes. Evaluating detectors on whole codebases rather than only "
        "fixing commits, Chakraborty et al. [60] measured drops of up to 95 percentage points in precision and 91 in F1. Risse and "
        "Böhme [61] found that state-of-the-art models overfit to features unrelated to the vulnerability and cannot distinguish "
        "vulnerable functions from their patches, and SVulD [62] was designed for exactly this case: lexically similar functions "
        "with opposite labels. On VentiVul, a temporally separated set of 200 recent Linux and Chromium vulnerabilities, Lu and "
        "Lagaisse [63] found that both trained detectors and open-weight LLMs mostly failed to tell vulnerable functions from their "
        "patched versions. On the data side, Croft et al. [64] organize the data-preparation challenges reported in 61 "
        "vulnerability-prediction studies into a taxonomy, and Esposito and Falessi [65] found that only 22 of 50 primary studies "
        "provide a reachable dataset."))

    insert_after(D.find("Modern neural networks are systematically"), D.find("Modern neural networks are systematically"), (
        "Geng et al. [69] survey confidence estimation and calibration methods for LLMs. Zhou et al. [68] show that LLMs rarely "
        "express uncertainty unprompted and that, when asked for it, they are over-confident: on average 47% of their confident "
        "answers were wrong. Semantic entropy [70] measures uncertainty over the meanings of sampled answers rather than their "
        "wording and detects confabulations without task-specific data; Huang et al. [71] survey hallucination detection and "
        "mitigation more broadly. For code, Spiess et al. [66] found that code-generating models are generally not well calibrated "
        "out of the box and that Platt scaling helps only where correctness data are available, and Virk et al. [67] treat the "
        "question of whether an LLM-generated code summary resembles a human one as a calibration problem. We ask the same "
        "questions of a security classification task."))

    D.rewrite("Conformal prediction [25, 26]", (
        "Kumar et al. [27] applied split conformal prediction to LLM multiple-choice answers, and Quach et al. [28] extended it to "
        "open-ended generation.",
        "Mohri and Hashimoto [27] connected conformal prediction to language-model outputs, obtaining high-probability correctness "
        "guarantees by backing off to less specific answers, and Quach et al. [28] extended conformal methods to open-ended "
        "generation."), (
        "and we measure it explicitly.",
        "and we measure it explicitly. Barber et al. [72] generalize conformal prediction to non-exchangeable data with weighted "
        "quantiles that limit the loss of coverage under drift. Gibbs et al. [73] give finite-sample guarantees over chosen subgroups "
        "and classes of covariate shift, which generalizes the per-class (Mondrian) guarantee used here, and Zhou et al. [74] survey "
        "conformal methods for structured, unstructured and dynamic data."))

    insert_after(D.find("Carlini et al. [30] showed"), D.find("Carlini et al. [30] showed"), (
        "Recent work refines these tools and applies them to code. The Data Contamination Quiz [77] detects contamination by asking "
        "a model to pick the original instance among word-level perturbations of it, and CDD [76] detects it from the peakedness of "
        "the model's output distribution on code-generation benchmarks. Hernández López et al. [75] showed that code duplicated "
        "between pre-training and fine-tuning datasets is a threat to the evaluation of LLMs across several software-engineering "
        "tasks. Closest to RQ2, Djiré et al. [78] measured the memorization advantage (the performance gap between likely seen and "
        "unseen inputs) of eight open code LLMs on 19 benchmarks and found it below 0.1 on the vulnerability dataset CVEFixes, which "
        "agrees with the absence of a seen/unseen gap in our matched audit."))

    # model papers that were listed but never cited
    D.rewrite("Software vulnerability detection has increasingly", ("StarCoder2)", "StarCoder2 [36])"))
    D.rewrite("Round 1 used Qwen2.5-Coder-3B-Instruct [35].", ("Gemma-4-E4B was", "Gemma-4-E4B [43] was"),
              ("DeepSeek-Coder-6.7B was", "DeepSeek-Coder-6.7B [40] was"))
    D.rewrite("Extend the model set (", ("Llama-3.1-8B,", "Llama-3.1-8B [38],"))

    # Table 1: rows for the replaced references, and five new rows
    t1 = D.table_after("Table 1. Summary of related work.")
    by_ref = {r.cells[0].text.strip(): r for r in t1.rows}
    for ref, texts in {
        "[1]": ["Function-level detection", "Prompting strategies incl. dataflow + self-reflection", "5,000 samples, 5 datasets (Java, C/C++)",
                "16 pre-trained LLMs", "Mean accuracy 62.8%, F1 0.71", "Weak on inter-procedural flaws; no confidence analysis"],
        "[2]": ["LLM vs SAST benchmarking", "CoT, tree-of-thought, self-consistency prompting", "Java code",
                "Several state-of-the-art LLMs", "Higher recall and F1 than SAST tools", "More false positives; Java only"],
        "[6]": ["Context-aware detection", "Program-analysis context at several abstraction levels", "Code plus inter-procedural context",
                "GPT, DeepSeek, CodeLlama", "Abstracted context significantly improves detection", "No confidence or pairwise evaluation"],
        "[27]": ["LLM output guarantees", "Conformal back-off over entailment sets", "FActScore, NaturalQuestions, MATH",
                 "Black-box LMs", "80–90% correctness guarantees", "Assumes exchangeability; generation, not classification"],
    }.items():
        for c, txt in zip(cells(by_ref[ref])[1:], texts):
            set_cell(c, txt)
    this = by_ref["This work"]
    for texts in (
        ["[53]", "Multitask evaluation", "Prompting and fine-tuning on four vulnerability tasks", "Big-Vul",
         "Open-source LLMs (e.g., CodeLlama, WizardCoder)", "Pre-trained LMs better at detection", "Leaky benchmark; no confidence analysis"],
        ["[60]", "Realistic evaluation", "Whole-codebase evaluation", "Real-Vul", "DeepWukong, LineVul, ReVeal, IVDetect",
         "Precision down by up to 95 pts, F1 by up to 91 pts", "Pre-LLM detectors"],
        ["[63]", "Temporal out-of-distribution test", "Cross-dataset training; temporally separated test set",
         "Juliet, Devign, BigVul, ICVul; VentiVul (200)", "4 DL detectors, 4 open-weight LLMs", "Most fail on vulnerable vs patched",
         "No calibration analysis"],
        ["[66]", "Calibration for code", "Calibration framework; Platt scaling", "Code-generation tasks", "Code LLMs",
         "Not well calibrated out of the box", "Generation, not detection"],
        ["[78]", "Memorization in code LLMs", "Perturbation-based seen vs unseen gap", "19 benchmarks incl. CVEFixes",
         "8 open code LLMs", "Memorization advantage below 0.1 on CVEFixes", "No matched post-cutoff pairs"],
    ):
        add_row(t1, this, texts)

    # references: replace in place, then append [48]-[78] after [47]
    for prefix, text in LIT_REFS:
        set_par(D.find(prefix), text)
    last = D.find("[47] ")
    for i, text in enumerate(NEW_REFS, start=48):
        last = insert_after(last, last, f"[{i}] {text}")
    assert i == 78, i


def review_pass(D: Doc):
    """Pre-submission review (Dec 2026): remove course-report wording, fix the roster overclaim, drop Key Takeaways and the
    status table, add an AI-use statement."""
    D.rewrite("Our project started as a proposal", body=(
        "This paper does not propose another detector. It measures these two guarantees, and all experiments run locally on a "
        "laptop with 16 GB of memory and no discrete GPU, so the measurements do not depend on a large compute budget."))
    D.rewrite("Section 2 reviews related work", (
        "Sections 9 and 10 list threats to validity and key takeaways. Section 11 concludes with future scope.",
        "Section 9 lists threats to validity, and Section 10 concludes with future scope."))
    D.rewrite("The full roster lets us vary", body=(
        "The evaluated models vary scale within one family (Qwen2.5-Coder 3B → 7B) and model type at a similar size (the "
        "code-specialized Qwen2.5-Coder models versus the general Phi-4-mini and Qwen3-4B). The planned models in Table 4 "
        "(Qwen3-8B, CodeLlama-7B and the security-tuned CodeAstra-7B) were not run; they would add a second within-family "
        "comparison (Qwen3 4B → 8B) and a comparison of general, code and security-tuned 7B models. All four evaluated models "
        "are open-weight, which the membership-inference probes of RQ2 require."))

    # Key Takeaways repeats the abstract and conclusion; the conclusion becomes Section 10
    el = D.find("10. Key Takeaways")._p
    while not "".join(t.text or "" for t in el.iter(qn("w:t"))).startswith("11. Conclusion"):
        nxt = el.getnext()
        el.getparent().remove(el)
        el = nxt
    set_par(D.find("11. Conclusion and Future Scope"), "10. Conclusion and Future Scope")

    # the status table read as a course report; its open items are already in Future scope
    cap = D.find("Table 19. Status of the planned analyses.")._p
    tbl = cap.getnext()
    assert tbl.tag == qn("w:tbl")
    for el in (cap, tbl):
        el.getparent().remove(el)

    set_par(D.find("Poorab Sharma (23BCE259)"),
            "Poorab Sharma (23BCE259), poorab.05@gmail.com   ·   Prushti Patel (23BCE270), prushtip889@gmail.com")
    repo = "https://github.com/poorabsharma5/vulndetectcode"
    D.rewrite("A reusable, cached measurement pipeline", ("(35 unit tests).", f"(35 unit tests), released at {repo}."))
    D.rewrite("All model outputs are stored in the SQLite response cache", (
        "All model outputs are stored",
        f"The code, analysis scripts and the reports and documents named below are available at {repo}; datasets and model "
        "outputs are not redistributed, and PrimeVul is downloaded by the fetch-data command. All model outputs are stored"))

    head = D.find("Appendix")
    ack_h = copy.deepcopy(head._p)
    head._p.addprevious(ack_h)
    set_par(Paragraph(ack_h, head._parent), "Acknowledgment")
    insert_after(Paragraph(ack_h, head._parent), D.find("We reframed LLM vulnerability detection"), (
        "The authors used an AI assistant (Claude, Anthropic) to help write and debug the analysis code, to draft and edit parts "
        "of the manuscript, and to check references. "
        "All results come from the authors' pipeline and its saved model outputs. The 30-pair label check in Section 6.3 was done "
        "by hand by the authors, who reviewed all AI-assisted code, text and references and take full responsibility for the "
        "content of this paper."))


def append(D: Doc, prefix: str, text: str):
    """Append a sentence to the body of the paragraph starting with `prefix`."""
    p = D.find(prefix)
    lead, body = lead_and_body(p)
    set_par(p, body.rstrip() + text, lead or None)


def headline_pass(D: Doc, A, P1, C):
    """Lead with the paired-set drop and the in-distribution control; mark S3-based values illustrative."""
    S2 = {m: A[m]["S2_full"] for m in MODELS}
    SA = {m: A[m]["studyA"] for m in MODELS}
    PM, G = P1["models"], P1["contamination_gap"]
    n_pairs = S2[M3]["pairs"]
    pa = [S2[m]["pa"] for m in MODELS]
    acc = [S2[m]["acc"] for m in MODELS]
    s4_auroc = [SA[m][s]["auroc"] for m in MODELS for s, _ in SIGS]
    lp3, sc3 = PM[M3]["control"]["S4_logprob"], PM[M3]["control"]["S4_selfcons"]
    sh = [SA[M3][s][k] for s in ("logprob", "selfcons") for k in ("cov_marginal", "cov_mondrian")]
    sc7 = PM["qwen2.5-coder-7b"]["auroc"]["selfcons"]["S4"]
    gaps = [G[m]["acc"]["gap"] for m in MODELS]
    pf = lambda x: f"{100 * x:.1f}"
    p0 = lambda x: f"{100 * x:.0f}"
    f2 = lambda x: f"{x:.2f}"
    acc3, pa3 = pf(S2[M3]["acc"]), pf(S2[M3]["pa"])
    cov3, abs3 = p0(lp3["repeated"]["cov"]["mean"]), p0(lp3["repeated"]["abstain"]["mean"])
    s3rng = f"{p0(min(sh))}–{p0(max(sh))}%"
    ILL = " Values that depend on S3 (fitted temperatures, conformal thresholds and S3 accuracies) are illustrative, because S3's safe class is a single commit (Section 4.1)."

    D.rewrite("Large language models (LLMs) are increasingly proposed", body=(
        "Large language models (LLMs) are increasingly proposed as software vulnerability detectors. Whether such a detector can be "
        "deployed depends on two properties that headline F1 scores do not capture: whether its confidence supports a controlled error "
        "rate, and whether its score reflects localization of the defect rather than surface pattern matching or memorized training "
        "data. We present a cached, model-agnostic measurement pipeline and apply it to four instruction-tuned open models "
        "(Qwen2.5-Coder-3B and -7B, Phi-4-mini and Qwen3-4B-Instruct-2507, run locally with 4-bit weights) on "
        f"{n_pairs} vulnerable/patched function pairs from PrimeVul, with all inference clustered by fixing commit. Per-function accuracy "
        f"on these pairs is at chance ({rng(acc, pf)}%), yet only {rng(pa, pf)}% of pairs have both functions classified correctly "
        f"(Qwen2.5-Coder-3B: {acc3}% per function, {pa3}% pairwise). Every model classifies about as many pairs in reverse as correctly, "
        "and no two models differ significantly. None of three confidence signals (verbalized, first-token log-probability and "
        f"self-consistency) separates vulnerable from patched code (AUROC {rng(s4_auroc, f2)}); within pairs, the self-consistency of "
        f"Qwen2.5-Coder-7B ranks the patched version higher (within-pair AUROC {sc7['pair_rank']['auroc']:.2f}). An in-distribution "
        "control isolates what conformal prediction can deliver on such data: calibrated on held-out halves of the paired set over 1,000 "
        f"commit-grouped splits, split conformal prediction meets the 90% coverage target ({cov3}% mean coverage for the 3B log-probability "
        f"signal), but only by abstaining on {abs3}% of inputs, because the score carries no information about the defect. To test for "
        f"contamination, we harvested {C['n_unseen_pairs']:,} pairs from CVEs published after every model's public release and matched "
        f"{C['n_matched']} of them to PrimeVul pairs on CWE, length and complexity. Seen and unseen accuracy differ by "
        f"{signed(100 * min(gaps))} to {signed(100 * max(gaps))} points, with every 95% confidence interval including zero; a lexical "
        "baseline scores identically on both sets, and membership-inference and extraction probes do not distinguish them. The failure "
        "is therefore not memorization: the models do not locate the defect. Results that depend on our non-paired reference slices, "
        "whose safe class was drawn from a single commit, are reported as illustrative."))
    D.rewrite("A conformal wrapper with an honest failure analysis.", lead="A conformal wrapper with an in-distribution control.", body=(
        " Split and Mondrian conformal prediction turn any signal into a prediction set with a target coverage. Calibrating on held-out "
        "halves of the paired data over 1,000 commit-grouped splits shows that the guarantee can be met on paired code only through "
        "near-universal abstention, which separates the effect of distribution shift from the information content of the score."))
    D.rewrite("Pairwise evidence that benchmark scores overstate ability.", body=(
        f" On all {n_pairs} pairs and for four models, per-function accuracy is at chance ({rng(acc, pf)}%) and pairwise accuracy is "
        f"{rng(pa, pf)}%. Independently of PrimeVul's authors, we reproduce the finding that these detectors almost never distinguish a "
        "vulnerable function from its own patch."))
    t1 = D.table_after("Table 1. Summary of related work.")
    this = next(r for r in t1.rows if r.cells[0].text.strip() == "This work")
    set_cell(cells(this)[5], f"Per function {rng(acc, pf)}% → pairwise {rng(pa, pf)}%; in-distribution coverage {cov3}% at "
                             f"{abs3}% abstention; no seen/unseen gap")

    # Section 5
    for cap in ("Table 7.", "Table 8.", "Table 9.", "Table 15."):
        append(D, cap, ILL)
    append(D, "Table 17.", " Coverage (S3) and AUROC (S3) are illustrative.")
    t8 = D.table_after("Table 8.")
    set_cell(cells(t8.rows[0])[1], "S3 accuracy (n = 97; illustrative)")
    D.rewrite("Table 8 shows why the shift matters", body=(
        "Table 8 compares each signal's accuracy at a 0.5 threshold on S3 (66–79%; illustrative) with S4, where it is at chance."))
    D.rewrite("Table 9 and Figure 3 report the conformal results", body=(
        "Figure 3 compares calibration on held-out paired data with calibration on S3 at α = 0.10; Table 9 lists the S3-calibrated "
        "values, which are illustrative."))
    D.rewrite("Finding 1 - Confidence is uninformative", ("On S3 the same signals reach AUROC", "On S3 (illustrative) the same signals reach AUROC"))
    D.rewrite("Finding 3 - Re-calibration under shift is unreliable.", (
        "Temperature scaling fitted on S3 lowered", "Temperature scaling fitted on S3 (illustrative; Section 4.1) lowered"))
    D.rewrite("Finding 4 - The coverage guarantee breaks under shift.",
              lead="Finding 4 - Calibrated in-distribution, conformal prediction keeps its guarantee only by abstaining.", body=(
        " With thresholds fitted on one half of the paired slice and evaluated on the other (1,000 commit-grouped splits), mean coverage "
        f"is {pf(lp3['repeated']['cov']['mean'])}% for logprob (5th–95th percentile {p0(lp3['repeated']['cov']['p5'])}–"
        f"{p0(lp3['repeated']['cov']['p95'])}%) and {pf(sc3['repeated']['cov']['mean'])}% for self-consistency, meeting the 90% target. "
        f"The price is abstention on {p0(lp3['repeated']['abstain']['mean'])}% and {p0(sc3['repeated']['abstain']['mean'])}% of "
        "functions: on paired data the signals do not rank the classes, so prediction sets must contain both labels to remain valid. "
        "The verbalized signal takes only two values and abstains on every input under either calibration. Conformal prediction "
        "therefore behaves as designed; what it cannot do is create information that the score does not carry."))
    D.rewrite("In-distribution control. Calibrating on held-out paired data", lead="Calibration on S3 (illustrative).", body=(
        f" With thresholds fitted on S3, coverage on S4 falls {pf(0.9 - max(sh))}–{pf(0.9 - min(sh))} points short of the 90% target "
        f"for logprob and self-consistency (Table 9), and on the same test halves used above it is {pf(lp3['repeated_S3']['cov']['mean'])}% "
        f"and {pf(sc3['repeated_S3']['cov']['mean'])}%. Because S3's safe class is a single commit (Section 4.1), these values illustrate "
        "the effect of a shift between calibration and deployment data rather than measure it on a representative calibration set; "
        "Finding 4 does not depend on S3."))
    append(D, "Figure 2.", " The S3 curves are illustrative (Section 4.1).")
    D.rewrite("Figure 3.", ("Orange: thresholds fitted on S3 (Table 9).", "Orange: thresholds fitted on S3 (Table 9; illustrative)."))
    D.rewrite("Finding 3 - Re-calibration under shift is unreliable.", ("Logprob was under-confident on S3,", "Logprob was under-confident on S3 (illustrative),"))
    D.rewrite("Finding 12 - Calibration without information.", ("equally inaccurate on S3 and S4 (45–57% at a 0.5 threshold)",
                                                               "equally inaccurate on S3 (illustrative) and S4 (45–57% at a 0.5 threshold)"))
    D.rewrite("Weighted conformal prediction. Re-weighting", (
        "does not reliably restore coverage.", "does not reliably restore coverage (S3-based; illustrative)."))

    # Section 6 and 7
    t10 = D.table_after("Table 10. Detection performance")
    set_cell(cells(t10.rows[0])[1], "S1 - Balanced, first-n (n = 97; illustrative)")
    D.rewrite("Figure 4.", body=(
        f" The same model on the same task. On the paired slice, per-function accuracy is {acc3}% (chance) and pairwise accuracy is "
        f"{pa3}%. The hatched bar shows S1 accuracy ({pf(A[M3]['S1']['acc'])}%), which is illustrative because S1's safe class is a single "
        "commit."))
    append(D, "Table 14. Detection across models.", " The S1 columns are illustrative.")
    t13 = D.table_after("Table 13. Headline measurements")
    for r in t13.rows:
        c = cells(r)
        q = c[0].text
        if q.startswith("Is the score real?"):
            set_cell(c[1], f"{acc3}% per-function accuracy on the paired slice (chance)")
            set_cell(c[2], f"{pa3}% pairwise accuracy")
        elif q.startswith("Does confidence rank correctness?"):
            set_cell(c[1], "66–79% accuracy on S3 (illustrative)")
        elif q.startswith("Does the conformal guarantee hold?"):
            set_cell(c[1], f"Calibrated in-distribution: {cov3}% coverage")
            set_cell(c[2], f"Only at {abs3}% abstention; calibrated on S3: {s3rng} (illustrative)")
            set_cell(c[3], "Valid but uninformative: coverage is bought with abstention")
    D.rewrite("Three points come out of the joint analysis.", ("(Finding 3)", "(Finding 3; illustrative)"))
    D.rewrite("Finding 12 - Calibration without information.", (
        "In-distribution recalibration gives the same picture:",
        "The temperatures and conformal thresholds in this finding are fitted on S3 and are therefore illustrative; in-distribution "
        "recalibration, which does not depend on S3, gives the same picture:"))
    D.rewrite("Finding 13 - Self-consistency is no better", (
        "Temperature scaling again flattens the signal", "Temperature scaling fitted on S3 (illustrative) again flattens the signal"))
    D.rewrite("What the calibration and contamination results jointly imply", (
        "the S1 operating points correspond to", "the S1 operating points (illustrative) correspond to"))

    # Section 10
    take = [
        (f"{acc3}% → {pa3}%:", f" per-function accuracy on vulnerable/patched pairs is at chance, and only {pa3}% of pairs are "
                               f"classified correctly on both sides ({rng(pa, pf)}% across models)."),
        (f"{cov3}% coverage at {abs3}% abstention:", " calibrated in-distribution, conformal prediction keeps its guarantee only by "
                                                    f"escalating most inputs to a human; calibration on a shifted slice gives {s3rng} coverage (illustrative)."),
        ("AUROC ≈ 0.5:", " none of the three confidence signals separates a vulnerable function from its own patch."),
        ("\"95% sure\" ≈ 51% right:", " verbalized confidence is binary and badly over-confident (ECE 0.44)."),
        ("Scale is not the fix:", f" from 3B to 7B, pairwise accuracy stays at {rng(pa, p0)}%, reversed pairs are as common as correct "
                                  f"ones, and confidence AUROC stays at {rng(s4_auroc, f2)} for all three signals."),
        ("Low ECE is not useful confidence:", " temperature scaling (fitted on S3; illustrative) brings the newer models to ECE ≈ 0.04 "
                                              "only by predicting ≈ 0.5 for everything."),
        ("Δ ≈ 0:", f" the failure is not contamination. All four models are as accurate on post-cutoff CVEs as on PrimeVul (gaps "
                   f"{signed(100 * min(gaps))} to {signed(100 * max(gaps))} points), and membership probes are at chance."),
        ("Measure, don't assume:", " report pairwise accuracy, calibration and coverage alongside F1 for any LLM vulnerability detector."),
    ]
    heading = D.find("10. Key Takeaways")._p
    items, el = [], heading.getnext()
    while el is not None and len(items) < 8:
        if el.tag == qn("w:p") and Paragraph(el, D.find("10. Key Takeaways")._parent).text.strip():
            items.append(Paragraph(el, D.find("10. Key Takeaways")._parent))
        el = el.getnext()
    for p, (lead, body) in zip(items, take):
        set_par(p, body, lead)

    # Section 11
    D.rewrite("We reframed LLM vulnerability detection as a measurement problem", body=(
        "We reframed LLM vulnerability detection as a measurement problem: when a model reports a vulnerability, can the verdict and its "
        f"confidence be trusted? On {n_pairs} PrimeVul vulnerable/patched pairs, four open models of 3–7B parameters classify individual "
        f"functions at chance ({rng(acc, pf)}%) and both members of a pair correctly in only {rng(pa, pf)}% of cases, with as many "
        "reversed pairs as correct ones, and none of three confidence signals separates a function from its patch. An in-distribution "
        "control shows what this means for conformal prediction: calibrated on held-out paired data, the guarantee holds "
        f"({cov3}% mean coverage for the 3B log-probability signal) but only by abstaining on {abs3}% of inputs, so the limitation lies "
        "in the information carried by the score, not in the calibration procedure. Calibration on a separate validation slice, "
        f"reported as illustrative, reduces coverage to {s3rng}. A post-release audit on {C['n_unseen_pairs']:,} newly harvested CVE "
        "pairs showed that the failure is not contamination: on 200 matched pairs no model performed better on PrimeVul than on unseen "
        "code, and membership probes were at chance. Our contribution is the measurement methodology and a reusable evaluation "
        "procedure, not another detector; both carry over to any model or dataset."))


def label_pass(D: Doc, hc: dict):
    """Report the authors' hand check of the post-cutoff labels."""
    assert hc.get("complete"), "verify_sample.csv has unchecked rows"
    pf = lambda x: f"{100 * x:.1f}"
    gx = hc["gap_excluding_wrong"]
    lo = min(g["gap"] for g in gx.values())
    hi = max(g["gap"] for g in gx.values())
    all_zero = all(g["ci"][0] <= 0 <= g["ci"][1] for g in gx.values())
    rate = f"{hc['wrong']} of {hc['n']} ({pf(hc['rate'])}%; exact 95% CI {pf(hc['ci'][0])}–{pf(hc['ci'][1])}%)"
    D.rewrite("Label quality of the harvested set.", body=(
        f" The authors checked {hc['n']} randomly drawn matched pairs by hand against their CVE descriptions and fixing commits. "
        f"{rate} were mislabelled, in the sense that the patched function does not contain the fix for the CVE "
        f"({', '.join(hc['wrong_cves'])}); one of these is a test function rather than the vulnerable code, and it is the only matched "
        f"pair taken from a test file. {['No', 'One', 'Two', 'Three', 'Four'][min(4, hc['weak'])]} further pair ({', '.join(hc['weak_cves'])}) is correct but weak. Excluding the mislabelled pairs leaves the contamination result unchanged: the "
        f"seen − unseen accuracy gaps become {signed(100 * lo)} to {signed(100 * hi)} points"
        + (", and every 95% CI still includes zero." if all_zero else ".")
        + " The remaining matched pairs were not checked individually, so a label-error rate of this order should be assumed for the "
          "unseen set."))
    D.rewrite("A post-cutoff contamination audit.", (
        "An audit of 50 harvested pairs found no mislabelled pair.",
        f"A hand check of {hc['n']} matched pairs found {hc['wrong']} mislabelled; excluding them does not change the result."))
    D.rewrite("Freshly harvested labels are noisier.", lead="Freshly harvested labels are noisier.", body=(
        f" A hand check of {hc['n']} matched pairs found {hc['wrong']} mislabelled ({pf(hc['rate'])}%; exact 95% CI "
        f"{pf(hc['ci'][0])}–{pf(hc['ci'][1])}%), so roughly one unseen pair in ten may carry a "
        "wrong label; excluding the identified pairs does not change the seen − unseen comparison, but the unchecked pairs were kept. "
        "The harvest used NVD only and was de-duplicated within itself; two of the 400 matched unseen functions are identical to a "
        "PrimeVul function after normalization. The membership probes are reference-free and may simply be too weak to detect "
        "pre-training membership at this scale [44]."))
    t19 = D.table_after("Table 19.")
    for r in t19.rows:
        c = cells(r)
        if c[0].text.startswith("Independent human label audit"):
            set_cell(c[0], f"Hand check of post-cutoff labels ({hc['n']} pairs)")
            set_cell(c[1], f"Done: {hc['wrong']} mislabelled, {hc['weak']} weak")
    for p in D.paras:
        if p.text.startswith("Extend the post-cutoff audit:"):
            set_par(p, "Extend the post-cutoff audit: add GitHub Security Advisories as a source, extend the hand label check to all "
                       "matched pairs and filter test code at harvest time, re-run the comparison as newer models are released, and test "
                       "reference-based membership inference.")


def restart_numbering(D: Doc):
    """Give every run of consecutive list paragraphs its own numbering instance starting at 1."""
    numbering = D.d.part.numbering_part.element
    nums = {n.get(qn("w:numId")): n for n in numbering.findall(qn("w:num"))}
    next_id = max(int(k) for k in nums) + 1
    runs, cur, last_id = [], [], None
    for el in D.d.element.body.iterchildren():
        if el.tag != qn("w:p"):
            if cur:
                runs.append(cur)
                cur = []
            continue
        np_ = el.find(qn("w:pPr") + "/" + qn("w:numPr"))
        nid = np_.find(qn("w:numId")).get(qn("w:val")) if np_ is not None else None
        text = "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()
        if nid is None:
            if text and cur:  # a non-empty, non-list paragraph ends the run
                runs.append(cur)
                cur = []
            continue
        if cur and nid != last_id:
            runs.append(cur)
            cur = []
        cur.append(np_)
        last_id = nid
    if cur:
        runs.append(cur)
    seen = set()
    for run in runs:
        nid = run[0].find(qn("w:numId")).get(qn("w:val"))
        if nid not in seen:  # the first run of each list keeps its instance
            seen.add(nid)
            continue
        abstract = nums[nid].find(qn("w:abstractNumId")).get(qn("w:val"))
        num = OxmlElement("w:num")
        num.set(qn("w:numId"), str(next_id))
        an = OxmlElement("w:abstractNumId")
        an.set(qn("w:val"), abstract)
        num.append(an)
        ov = OxmlElement("w:lvlOverride")
        ov.set(qn("w:ilvl"), "0")
        so = OxmlElement("w:startOverride")
        so.set(qn("w:val"), "1")
        ov.append(so)
        num.append(ov)
        numbering.append(num)
        for np_ in run:
            np_.find(qn("w:numId")).set(qn("w:val"), str(next_id))
        next_id += 1


def fix_alt_text(D: Doc):
    """Alt text of each figure = its caption (number and text), so it never drifts from the caption."""
    for i, p in enumerate(D.paras[:-1]):
        doc_pr = p._p.find(".//" + qn("wp:docPr"))
        cap = D.paras[i + 1].text.strip()
        if doc_pr is not None and cap.startswith("Figure"):
            num, _, rest = cap.partition(".")
            doc_pr.set("name", num.strip())
            doc_pr.set("descr", rest.strip())


def main():
    if not BASE.exists():
        shutil.copy(CURRENT, BASE)
    A, P1, P2, P3, C, X = load_all()
    D = Doc(BASE)
    revise(D, A, P1, P2, P3, C, X)
    headline_pass(D, A, P1, C)
    label_pass(D, js("phase3_metrics.json")["human_check"])
    literature_pass(D)
    review_pass(D)
    restart_numbering(D)
    fix_alt_text(D)
    D.d.save(str(OUT))
    print("->", OUT)


if __name__ == "__main__":
    main()
