"""Rebuild "research paper (filled).docx" from the frozen v2 with the final results.

Stage 1: full paired set (S2) for all models, the post-cutoff contamination study (RQ2),
         the manual label check, refreshed figures.
Stage 2: self-consistency (k = 5) for the round-2 models, applied only once
         data/results/round2_analysis.json has it for every model.

Always starts from "research paper (filled) v2.docx", so it can be re-run safely.
Run with a Python that has python-docx (python3 here), after:
  .venv/bin/python scripts/analyze_round2.py
  .venv/bin/python scripts/contamination/analyze_contamination.py
  python3 scripts/paper/figures.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research paper (filled) v2.docx"
OUT = ROOT / "research paper (filled).docx"
R = ROOT / "data/results"
FIG = R / "figures"

MODELS = ["qwen2.5-coder-3b", "phi-4-mini", "qwen3-4b", "qwen2.5-coder-7b"]
NAMES = {"qwen2.5-coder-3b": "Qwen2.5-Coder-3B", "phi-4-mini": "Phi-4-mini",
         "qwen3-4b": "Qwen3-4B-2507", "qwen2.5-coder-7b": "Qwen2.5-Coder-7B"}


# ---------------------------------------------------------------- docx helpers
def _run(rpr, text: str):
    r = OxmlElement("w:r")
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    return r


def _is_bold(r) -> bool:
    rpr = r.find(qn("w:rPr"))
    return rpr is not None and rpr.find(qn("w:b")) is not None


def lead_and_body(p: Paragraph) -> tuple[str, str]:
    """Split a paragraph into its leading bold text and the rest."""
    lead, body, in_lead = [], [], True
    for r in p._p.iter(qn("w:r")):
        txt = "".join(t.text or "" for t in r.iter(qn("w:t")))
        if in_lead and _is_bold(r):
            lead.append(txt)
        else:
            in_lead = False
            body.append(txt)
    return "".join(lead), "".join(body)


def set_par(p: Paragraph, body: str, lead: str | None = None, keep_first_style: bool = False) -> Paragraph:
    """Replace a paragraph's text, keeping its paragraph and run formatting."""
    el = p._p
    runs = list(el.iter(qn("w:r")))
    assert not any(r.find(qn("w:drawing")) is not None for r in runs), "refusing to rewrite a figure"
    bold_rpr = next((r.find(qn("w:rPr")) for r in runs if _is_bold(r)), None)
    body_rpr = next((r.find(qn("w:rPr")) for r in runs if not _is_bold(r)), None)
    if keep_first_style and runs:
        body_rpr = runs[0].find(qn("w:rPr"))
    if body_rpr is None and bold_rpr is not None:
        body_rpr = copy.deepcopy(bold_rpr)
        for tag in ("w:b", "w:bCs"):
            for b in body_rpr.findall(qn(tag)):
                body_rpr.remove(b)
    if lead and bold_rpr is None:
        bold_rpr = copy.deepcopy(body_rpr) if body_rpr is not None else OxmlElement("w:rPr")
        bold_rpr.insert(0, OxmlElement("w:b"))
    body_rpr = copy.deepcopy(body_rpr) if body_rpr is not None else None
    bold_rpr = copy.deepcopy(bold_rpr) if bold_rpr is not None else None
    for ch in list(el):
        if ch.tag not in (qn("w:pPr"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            el.remove(ch)
    if lead:
        el.append(_run(bold_rpr, lead))
    if body:
        el.append(_run(body_rpr, body))
    return p


def insert_after(ref, template: Paragraph, body: str, lead: str | None = None) -> Paragraph:
    """Clone `template` after `ref` (a Paragraph, or a table/paragraph element) and set its text."""
    ref_el = ref._p if isinstance(ref, Paragraph) else ref
    new = copy.deepcopy(template._p)
    ref_el.addnext(new)
    return set_par(Paragraph(new, template._parent), body, lead)


class Doc:
    def __init__(self, path: Path):
        self.d = docx.Document(str(path))

    @property
    def paras(self):
        return self.d.paragraphs

    def find(self, prefix: str) -> Paragraph:
        hits = [p for p in self.paras if p.text.startswith(prefix)]
        assert len(hits) == 1, f"{len(hits)} paragraphs start with {prefix!r}"
        return hits[0]

    def rewrite(self, prefix: str, *subs: tuple[str, str], lead: str | None = None, body: str | None = None):
        """Rewrite a paragraph: either replace its body/lead outright or apply (old, new) substitutions."""
        p = self.find(prefix)
        old_lead, old_body = lead_and_body(p)
        if body is None:
            body = old_body
            for a, b in subs:
                assert a in body, f"{a!r} not in paragraph {prefix!r}"
                body = body.replace(a, b)
        return set_par(p, body, lead if lead is not None else (old_lead or None))

    def replace_everywhere(self, old: str, new: str) -> int:
        """Run-level text replacement across all body paragraphs (old must sit inside one run)."""
        n = 0
        for t in self.d.element.body.iter(qn("w:t")):
            if t.text and old in t.text:
                t.text = t.text.replace(old, new)
                n += 1
        return n

    def table_after(self, caption_prefix: str):
        """The table that follows a caption paragraph."""
        el = self.find(caption_prefix)._p.getnext()
        while el is not None and el.tag != qn("w:tbl"):
            el = el.getnext()
        return next(t for t in self.d.tables if t._tbl is el)


def set_cell(cell, *lines: str):
    ps = cell.paragraphs
    for i, line in enumerate(lines):
        if i < len(ps):
            set_par(ps[i], line, keep_first_style=True)
        else:
            new = copy.deepcopy(ps[-1]._p)
            cell.paragraphs[-1]._p.addnext(new)
            set_par(Paragraph(new, cell), line, keep_first_style=True)
    for p in cell.paragraphs[len(lines):]:
        p._p.getparent().remove(p._p)


def set_widths(tbl, fractions: list[float]):
    grid = tbl._tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol"))
    total = sum(int(c.get(qn("w:w"))) for c in cols)
    ws = [int(total * f / sum(fractions)) for f in fractions]
    for c, w in zip(cols, ws):
        c.set(qn("w:w"), str(w))
    for row in tbl.rows:
        for tc, w in zip(row._tr.findall(qn("w:tc")), ws):
            tcw = tc.find(qn("w:tcPr")).find(qn("w:tcW"))
            tcw.set(qn("w:w"), str(w))
            tcw.set(qn("w:type"), "dxa")


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def prange(lo: float, hi: float, nd: int = 1) -> str:
    return f"{100 * lo:.{nd}f}–{100 * hi:.{nd}f}%"


def ci(c, scale=100, nd=1) -> str:
    return f"[{scale * c[0]:.{nd}f}, {scale * c[1]:.{nd}f}]"


def signed(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}f}".replace("-", "−")


# ---------------------------------------------------------------- stage 1
def stage1(D: Doc, A: dict, C: dict):
    S2 = {m: A[m]["S2_full"] for m in MODELS}
    CM = C["models"]
    pa = {m: S2[m]["pa"] for m in MODELS}
    gaps = [CM[m]["gap_acc"]["gap"] for m in MODELS]
    mia = [CM[m]["memorization"][k] for m in MODELS
           for k in ("mia_auroc_min_k20", "mia_auroc_zlib_ratio", "mia_auroc_min_k20_patched", "mia_auroc_zlib_ratio_patched")]
    funnel = json.loads((ROOT / "data/processed/postcutoff/pairs.funnel.json").read_text())
    n_unseen, n_match = C["n_unseen_pairs"], C["n_matched"]
    tf = C["tfidf"]
    r2 = MODELS[1:]
    pa_lo, pa_hi = min(pa[m] for m in r2), max(pa[m] for m in r2)
    gap_lo, gap_hi = 100 * min(gaps), 100 * max(gaps)

    # Renumber first: a new Figure 6 and Findings 8-9 go into Section 6.3
    D.replace_everywhere("Figure 6", "Figure 7")
    for a, b in (("Finding 11", "Finding 13"), ("Finding 10", "Finding 12"), ("Finding 9", "Finding 11"), ("Finding 8", "Finding 10")):
        D.replace_everywhere(a, b)

    # Abstract
    D.rewrite("Large language models (LLMs) are increasingly proposed",
              ("and their pairwise accuracy on a common 184-pair subset stays between 5.4% and 11.4%.",
               f"and on all 387 pairs their pairwise accuracy stays between {pct(pa_lo)} and {pct(pa_hi)}."),
              ("The 90% conformal target is then met only by abstaining on 76–99% of inputs.",
               "The 90% conformal target is then met only by abstaining on 76–99% of inputs. "
               "Finally, we test whether benchmark scores are inflated by training-data contamination. We harvested "
               f"{n_unseen:,} vulnerable/patched function pairs from CVEs published after 1 September 2025, after every "
               f"model's training cutoff, and matched {n_match} of them to PrimeVul pairs on CWE, length and complexity. "
               "No model scores higher on the seen PrimeVul pairs than on the unseen ones (accuracy gaps "
               f"{signed(gap_lo)} to {signed(gap_hi)} points; every 95% CI includes zero), and a lexical TF-IDF baseline "
               "scores identically on both sets. Min-K% Prob, zlib and verbatim-extraction probes do not separate "
               f"PrimeVul code from unseen code (membership AUROC {min(mia):.2f}–{max(mia):.2f}). The pairwise failure "
               "is therefore not an artefact of memorized benchmarks."))

    # Contributions
    D.rewrite("A contamination protocol.", lead="A post-cutoff contamination audit.",
              body=f" We harvest {n_unseen:,} vulnerable/patched function pairs from CVEs published after the models' "
                   f"training cutoffs, match {n_match} of them to PrimeVul on CWE, length and complexity, and combine a "
                   "seen-versus-unseen detection comparison with Min-K% Prob, zlib and verbatim-extraction probes and a "
                   "TF-IDF control (RQ2). A manual check of 50 harvested pairs found no mislabelled pair.")

    # Section 4: dataset construction and slices
    D.rewrite("Dataset construction.", body=(
        " PrimeVul [11] is the primary benchmark. For the contamination audit, a post-cutoff CVE set is harvested "
        "from NVD together with the GitHub fixing commits. Each vulnerable/patched function pair is extracted with "
        "tree-sitter and matched to PrimeVul on CWE, code length and complexity (Section 6.1)."))
    D.rewrite("The round-2 models (Section 4.2) were run on S1, S3 and S4 in full.", body=(
        "The round-2 models (Section 4.2) were run on S1, S2, S3 and S4 in full, so every cross-model comparison in "
        "Section 7.1 uses the same 802 scored functions and 387 complete pairs of S2 for all four models."))

    # Section 6.1 method bullets
    D.rewrite("Seen (pre-cutoff) versus unseen (post-cutoff) matched evaluation",
              lead="Seen (pre-cutoff) versus unseen (post-cutoff) matched evaluation (done).",
              body=(f" We queried the NVD 2.0 API for every CVE published from 1 September 2025 to 16 November 2026 "
                    f"and kept the {funnel['nvd_cve_commit_refs']:,} that reference a GitHub commit. We kept commits in "
                    f"C/C++ repositories ({funnel['c_cpp_repo']:,}), commits that change one to three code files "
                    f"({funnel['commit_with_1_3_code_files']:,}), and commits whose diff changes exactly one function, "
                    f"which tree-sitter extracts before and after the fix ({funnel['single_function_pairs']:,}). After "
                    f"de-duplication, {n_unseen:,} vulnerable/patched pairs remain. All four models were released before "
                    "September 2025, so the fix, the patched version and the vulnerability label of these pairs cannot "
                    "be in their training data (the pre-fix code itself may have been public earlier). Each post-cutoff "
                    "pair is matched to a distinct PrimeVul paired-test pair with the same CWE and the nearest log length "
                    "and log branch count (greedy, caliper 0.5, exact-CWE matches first). We keep the "
                    f"{n_match} closest matches; all {n_match} share the CWE, and the median length (2,082 versus 2,159 "
                    "characters) and branch count (13 versus 14) agree. Every model is run on both matched sets with the "
                    "S2 prompt and decoding."))
    D.rewrite("Membership-inference and verbatim-extraction probes",
              lead="Membership-inference and verbatim-extraction probes (done).",
              body=(" Min-K% Prob (k = 20%) [31], mean token log-probability and the zlib ratio [30] are computed on "
                    "each function's raw text with the same 4-bit MLX weights, outside LM Studio. For extraction, the "
                    "first half of 150 functions per set is given as a prefix and the greedy continuation is compared "
                    "with the true suffix (character-level similarity). Membership AUROC measures how well a probe "
                    "separates seen from unseen functions."))
    D.rewrite("Memorization → correctness regression", lead="Memorization → correctness regression (done).",
              body=(" A logistic regression of a correct pair (P-C) on standardized Min-K% Prob of the vulnerable "
                    "function, controlling for log length, over the 387 PrimeVul pairs (Eq. 9), with a 500-resample "
                    "bootstrap CI for β1."))
    D.rewrite("Lexical baseline (planned).", lead="Lexical baseline (done).",
              body=(" A TF-IDF (word uni- and bigrams) + logistic-regression classifier trained on 9,862 balanced "
                    "PrimeVul training functions and scored on both matched sets [12]. It cannot have memorized "
                    "anything, so equal scores on both sets mean the sets are equally difficult."))

    # Section 6.3 results: replace the status table with the results table
    p = D.find("Seen versus unseen and the TF-IDF baseline.")
    set_par(p, lead="Seen versus unseen and the TF-IDF baseline.", body=(
        " Table 12 and Figure 6 compare every model on the 200 matched pairs. Unlike the rest of this section, they "
        "cover all four models."))
    cap = D.find("Table 12.")
    set_par(cap, lead="Table 12.", body=(
        f" Seen (PrimeVul) versus unseen (post-cutoff) detection and memorization probes on {n_match} matched pairs. "
        "Accuracy is per function over parsed replies; PA = pairwise accuracy; Δ = seen − unseen accuracy with a "
        "paired bootstrap 95% CI. MIA AUROC: 0.5 means the probe cannot tell seen from unseen; v = vulnerable versions, "
        "p = patched versions. Extraction = mean prefix-completion similarity. β = standardized effect of Min-K% Prob "
        "on a correct pair, controlling for length."))
    old = D.table_after("Table 12.")
    t15 = D.table_after("Table 15.")
    new = copy.deepcopy(t15._tbl)
    old._tbl.addnext(new)
    old._tbl.getparent().remove(old._tbl)
    tbl = next(t for t in D.d.tables if t._tbl is new)
    rows = tbl.rows
    for r in rows[6:]:
        r._tr.getparent().remove(r._tr)
    rows = tbl.rows
    hdr = ["Model", "Seen acc.", "Unseen acc.", "Δ acc. [95% CI]", "PA seen / unseen",
           "MIA AUROC Min-K (v / p)", "MIA AUROC zlib (v / p)", "Extraction seen / unseen", "β [95% CI]"]
    set_widths(tbl, [14, 7, 7, 14, 11, 10, 10, 10, 17])
    for c, h in zip(rows[0].cells, hdr):
        set_cell(c, h)
    for row, m in zip(rows[1:5], MODELS):
        e = CM[m]
        mm = e["memorization"]
        b = mm["mink_predicts_correct"]
        vals = [NAMES[m], pct(e["seen"]["acc"]), pct(e["unseen"]["acc"]),
                f"{signed(100 * e['gap_acc']['gap'])} {ci(e['gap_acc']['ci'])}".replace("-", "−"),
                f"{pct(e['seen']['pa'])} / {pct(e['unseen']['pa'])}",
                f"{mm['mia_auroc_min_k20']:.2f} / {mm['mia_auroc_min_k20_patched']:.2f}",
                f"{mm['mia_auroc_zlib_ratio']:.2f} / {mm['mia_auroc_zlib_ratio_patched']:.2f}",
                f"{mm['extract_ratio_seen']:.2f} / {mm['extract_ratio_unseen']:.2f}",
                f"{signed(b['beta_std'], 2)} {ci(b['ci'], 1, 2)}".replace("-", "−")]
        for c, v in zip(row.cells, vals):
            set_cell(c, v)
    for c, v in zip(rows[5].cells, ["TF-IDF + LR (control)", pct(tf["seen"]["acc"]), pct(tf["unseen"]["acc"]),
                                    signed(100 * (tf["seen"]["acc"] - tf["unseen"]["acc"])),
                                    f"{pct(tf['seen']['pa'])} / {pct(tf['unseen']['pa'])}", "—", "—", "—", "—"]):
        set_cell(c, v)

    # New Figure 6 after the table (the old Figure 6 is now Figure 7)
    fig7_cap = D.find("Figure 7.")
    fig7 = Paragraph(fig7_cap._p.getprevious(), fig7_cap._parent)
    assert fig7._p.find(".//" + qn("w:drawing")) is not None
    # refresh the cross-model figure's image in place
    blip = fig7._p.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
    D.d.part.related_parts[blip.get(qn("r:embed"))]._blob = (FIG / "fig_crossmodel.png").read_bytes()
    D.rewrite("Figure 7.", ("per function on the paired subset", "per function on the full paired set"))

    fig_el = copy.deepcopy(fig7._p)
    tbl._tbl.addnext(fig_el)
    rid, _ = D.d.part.get_or_add_image(str(FIG / "fig_contamination.png"))
    A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    fig_el.find(".//" + A_NS + "blip").set(qn("r:embed"), rid)
    docpr = fig_el.find(".//" + qn("wp:docPr"))
    ids = [int(x.get("id")) for x in D.d.element.body.iter(qn("wp:docPr"))]
    docpr.set("id", str(max(ids) + 1))
    docpr.set("name", "Figure 6")
    docpr.set("descr", "Seen versus unseen accuracy and membership-inference AUROC per model.")
    cap_new = insert_after(fig_el, fig7_cap, lead="Figure 6.", body=(
        " Contamination audit on 200 matched pairs. Left: per-function accuracy on seen (PrimeVul) and unseen "
        "(post-cutoff) pairs, with the seen − unseen gap and its 95% CI; the dotted line is the TF-IDF baseline, which "
        "scores the same on both sets. Right: membership-inference AUROC of three probes; 0.5 is chance."))
    fnd = insert_after(cap_new, D.find("Finding 7"), lead="Finding 8 - No contamination advantage.", body=(
        f" No model is more accurate on the seen pairs. The accuracy gaps are {signed(gap_lo)} to {signed(gap_hi)} "
        "points and every 95% CI includes zero; the pairwise gaps are likewise within noise. Two of the four models are "
        "slightly better on the unseen code. The TF-IDF baseline scores exactly the same on both sets "
        f"({pct(tf['seen']['acc'])}), so the matched sets are equally hard and a contamination advantage of more than "
        "about 4–6 points can be ruled out for every model. Unseen pairs reproduce the pairwise failure: "
        f"PA is {prange(min(CM[m]['unseen']['pa'] for m in MODELS), max(CM[m]['unseen']['pa'] for m in MODELS))} on "
        "functions the models cannot have seen labelled."))
    fnd2 = insert_after(fnd, D.find("Finding 7"), lead="Finding 9 - Probes find no memorization signal.", body=(
        f" Membership AUROC is {min(mia):.2f}–{max(mia):.2f} for every probe and model, also on the patched versions, "
        "where the unseen code postdates every cutoff. Verbatim extraction is no better on PrimeVul than on unseen code "
        "(similarity 0.12–0.23 versus 0.17–0.27), and Min-K% Prob does not predict a correct pair (β between −0.03 and "
        "+0.07, every CI includes zero). The slightly sub-0.5 AUROCs mean the unseen code is, if anything, a little "
        "more predictable, which points to recency or style rather than memorization. Reference-free membership "
        "inference is known to be weak on pre-training data [44], so the probes alone cannot prove that PrimeVul was "
        "never seen. The detection gap is the decisive test, because the labels and fixes of the unseen pairs are "
        "post-cutoff, and it is null."))
    insert_after(fnd2, D.find("Finding 7"), lead="Label quality of the harvested set.", body=(
        " Freshly harvested labels can be wrong; the authors' hand check of the matched pairs is reported with the "
        "contamination results."))

    # Section 7: headline table, cross-model text, Table 14
    D.rewrite("Three points come out of the joint analysis.",
              ("which motivates periodic re-calibration on fresh, in-distribution samples.",
               "which motivates periodic re-calibration on fresh, in-distribution samples. Finally, the contamination "
               "audit (Findings 8–9) rules out the obvious alternative explanation. The models fail just as badly on "
               "CVEs disclosed after their training, so the failure reflects missing defect localization, not "
               "memorized or mislearned benchmark labels."))
    t13 = D.table_after("Table 13.")
    row = copy.deepcopy(t13.rows[1]._tr)
    t13.rows[-1]._tr.addnext(row)
    e3 = CM["qwen2.5-coder-3b"]
    for c, v in zip(t13.rows[-1].cells, [
            "Is the score memorized? (RQ2)", f"Seen (PrimeVul) pairs: {pct(e3['seen']['acc'])} accuracy",
            f"Unseen (post-cutoff): {pct(e3['unseen']['acc'])}; MIA AUROC {e3['memorization']['mia_auroc_min_k20']:.2f}",
            "No contamination advantage"]):
        set_cell(c, v)

    D.rewrite("Tables 14 and 15 and Figure 7 compare",
              ("S2 uses the common subset of the first 400 paired functions (184 complete pairs) for every model, "
               "including the 3B model.", "S2 is the full paired set (802 scored functions, 387 complete pairs) for "
               "every model."))
    D.rewrite("Table 14. Detection across models.",
              ("S2 = first 400 paired functions (184 complete pairs).", "S2 = full paired set (387 complete pairs)."))
    t14 = D.table_after("Table 14.")
    for row, m in zip(t14.rows[1:5], MODELS):
        s = S2[m]
        c = s["cats"]
        cells = row.cells
        set_cell(cells[5], pct(s["acc"]))
        set_cell(cells[6], pct(s["pred_vuln"], 0))
        set_cell(cells[7], f"{pct(s['pa'])} ({c['P-C']}/{s['pairs']})", ci(s["pa_ci"]))
        set_cell(cells[8], str(c["P-R"]))
        set_cell(cells[9], pct(s["same_verdict"], 0))
        set_cell(cells[10], pct(s["footer"], 0))
        set_cell(cells[11], f"{s['med_tokens']:.0f}")

    acc2 = [S2[m]["acc"] for m in MODELS]
    pv = [S2[m]["pred_vuln"] for m in MODELS]
    D.rewrite("Finding 10 - Bigger or newer is not better",
              ("On the paired subset all four models are at chance per function (48.9–51.1%) and flag 55–73% of "
               "functions as vulnerable.",
               f"On the full paired set all four models are at chance per function ({prange(min(acc2), max(acc2))}) "
               f"and flag {prange(min(pv), max(pv), 0)} of functions as vulnerable."))
    pc = {m: S2[m]["cats"]["P-C"] for m in MODELS}
    pr = {m: S2[m]["cats"]["P-R"] for m in MODELS}
    same = [S2[m]["same_verdict"] for m in r2]
    rnd = [q * (1 - q) for q in pv]
    D.rewrite("Finding 11 - No model locates the defect.", body=(
        f" Pairwise accuracy on the full paired set ranges from {pct(min(pa.values()))} to {pct(max(pa.values()))}, "
        "with overlapping confidence intervals. More telling, every model produces about as many reversed pairs "
        f"(P-R, {min(pr.values())}–{max(pr.values())}) as correct pairs (P-C, {min(pc.values())}–{max(pc.values())}); "
        "the P-C : P-R ratio is " + ", ".join(f"{pc[m] / pr[m]:.2f}" for m in MODELS) + " from the 3B to the 7B model. "
        "A model that used the defect would have P-C much larger than P-R. The newer models give both versions the "
        f"same verdict less often ({prange(min(same), max(same), 0)} versus "
        f"{pct(S2['qwen2.5-coder-3b']['same_verdict'], 0)}) and vary their confidence more, but their deviations go the "
        "wrong way as often as the right way. Independent random guessing at the same "
        f"{prange(min(pv), max(pv), 0)} vulnerable rate would give a pairwise accuracy of about "
        f"{prange(min(rnd), max(rnd), 0)}. All four models do worse than that, because their verdicts on the two "
        "versions of a pair are strongly correlated: they respond to the shared code, not to the fix."))
    tok = [S2[m]["med_tokens"] for m in r2]
    D.rewrite("Finding 13 - Output style", ("median justifications of 128–276 tokens",
                                            f"median justifications of {min(tok):.0f}–{max(tok):.0f} tokens on S2"), ("(93–99% strict footers on S2, versus 100% for the 3B model and 98% for "
                                            "the 7B model)", "(92–99% strict footers on S2, versus 100% for the 3B model)"))

    # Discussion, threats, takeaways, conclusion, future scope
    D.rewrite("What the calibration and contamination results jointly imply",
              ("Benchmarks that do not report pairwise accuracy or calibration metrics are likely to overstate readiness.",
               "Benchmarks that do not report pairwise accuracy or calibration metrics are likely to overstate "
               "readiness. Contamination does not change this picture: the same models fail in the same way on CVEs "
               "disclosed after their training, so a fresh benchmark alone would not have rescued them."))
    D.rewrite("Four models, modest sample sizes.",
              ("Round-2 pairwise results use a 184-pair subset, and round-2 Study A", "Round-2 Study A"),
              ("Bootstrap intervals are wide (±4–10 points)", "The contamination audit uses 200 matched pairs, "
               "enough to rule out gaps above about 4–6 points but not smaller ones. Bootstrap intervals are wide "
               "(±3–10 points)"))
    D.rewrite("Closed-model cutoffs are approximate.", body=(
        " The audit therefore uses open models only, with release dates before the September 2025 harvest window."))
    D.rewrite("Post-cutoff data can still leak", body=(
        "Post-cutoff data can still leak through continued training or web retrieval, and the pre-fix code of an "
        "unseen pair may have been public before the cutoff. The label and the patched version cannot have been, "
        "which is what the detection gap tests."))
    D.rewrite("Freshly harvested labels are noisier.", body=(
        "Freshly harvested labels are noisier. The membership probes are reference-free and may simply be too weak to "
        "detect pre-training membership at this scale [44]."))
    D.rewrite("Scale is not the fix:", ("pairwise accuracy stays at 5–11%",
                                        f"pairwise accuracy stays at {prange(min(pa.values()), max(pa.values()), 0)}"))
    take = D.find("Low ECE is not useful confidence:")
    insert_after(take, take, lead="Δ ≈ 0:", body=(
        " the failure is not contamination. All four models are as accurate on post-cutoff CVEs as on PrimeVul "
        f"(gaps {signed(gap_lo)} to {signed(gap_hi)} points), and membership probes are at chance."))
    D.rewrite("We reframed LLM vulnerability detection as a measurement problem",
              ("pairwise accuracy stayed between 5% and 11% with as many reversed pairs as correct ones",
               f"pairwise accuracy on the full paired set stayed between {pct(min(pa.values()), 0)} and "
               f"{pct(max(pa.values()), 0)} with as many reversed pairs as correct ones"),
              ("Apparent calibration gains came from flattening confidence to 0.5 and abstaining on most inputs.",
               "Apparent calibration gains came from flattening confidence to 0.5 and abstaining on most inputs. A "
               f"post-cutoff audit on {n_unseen:,} newly harvested CVE pairs showed that the failure is not "
               "contamination: on 200 matched pairs no model did better on PrimeVul than on unseen code, and membership "
               "probes were at chance."))
    D.rewrite("Complete the remaining runs:", ("the full paired set and self-consistency (k = 5) for the round-2 models "
                                               "(in progress)", "self-consistency (k = 5) for the round-2 models"))
    D.rewrite("Build the post-cutoff CVE set and run", body=(
        "Extend the post-cutoff audit: re-run the seen/unseen comparison as newer models are released, add closed "
        "models with known cutoffs, and test reference-based membership inference, which is stronger than the "
        "reference-free probes used here."))

    # Related-work table, confusion matrices, references
    t1 = D.d.tables[0]
    cells = t1.rows[-1].cells
    set_cell(cells[4], "Qwen2.5-Coder-3B/7B, Phi-4-mini, Qwen3-4B")
    set_cell(cells[5], f"Pairwise {prange(min(pa.values()), max(pa.values()))}; AUROC ≈ 0.5; no seen/unseen gap")
    set_cell(cells[6], "Small open models; C/C++ only")
    D.rewrite("Table 16. Confusion matrices", ("(S2 on the 400-function subset)", "(S2 on the full paired set)"))
    t16 = D.table_after("Table 16.")
    by = {"Phi-4-mini": "phi-4-mini", "Qwen3-4B-2507": "qwen3-4b", "Qwen2.5-Coder-7B": "qwen2.5-coder-7b"}
    for row in t16.rows:
        c = row.cells
        if c[0].text.endswith("S2 subset"):
            name = c[0].text[: -len(" S2 subset")]
            s = S2[by[name]]
            set_cell(c[0], f"{name} S2 (full)")
            if c[1].text.startswith("Vulnerable"):
                set_cell(c[1], f"Vulnerable ({s['tp'] + s['fn']})")
                set_cell(c[2], f"TP = {s['tp']}")
                set_cell(c[3], f"FN = {s['fn']}")
            else:
                set_cell(c[1], f"Safe/patched ({s['fp'] + s['tn']})")
                set_cell(c[2], f"FP = {s['fp']}")
                set_cell(c[3], f"TN = {s['tn']}")
    last_ref = D.find("[43]")
    insert_after(last_ref, last_ref, body=(
        "[44] M. Duan, A. Suri, N. Mireshghallah, S. Min, W. Shi, L. Zettlemoyer, Y. Tsvetkov, Y. Choi, D. Evans, and "
        "H. Hajishirzi, \"Do Membership Inference Attacks Work on Large Language Models?\" in Proc. COLM 2024, "
        "arXiv:2402.07841."))


# ---------------------------------------------------------------- stage 2
def has_selfcons(A: dict) -> bool:
    return all("selfcons" in A[m].get("studyA", {}) for m in MODELS)


def stage2(D: Doc, A: dict):
    import update_paper_sc  # written once the self-consistency results are in

    update_paper_sc.apply(D, A)


def main():
    A = json.loads((R / "round2_analysis.json").read_text())
    C = json.loads((R / "contamination_analysis.json").read_text())
    D = Doc(BASE)
    stage1(D, A, C)
    if has_selfcons(A) and (Path(__file__).parent / "update_paper_sc.py").exists():
        sys.path.insert(0, str(Path(__file__).parent))
        stage2(D, A)
        print("stage 2 applied (self-consistency)")
    D.d.save(str(OUT))
    print("->", OUT)


if __name__ == "__main__":
    main()
