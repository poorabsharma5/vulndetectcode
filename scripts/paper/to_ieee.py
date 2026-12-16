"""Convert the final paper (research paper (filled).docx) to IEEE conference format (IEEEtran LaTeX) and PDF.

The docx stays the single source: this script reads it and writes paper_ieee/main.tex plus the embedded
figures, then compiles with latexmk. Cross-references are renumbered to IEEE style (Section IV-A,
Table XVII, Fig. 3); the nine equations are typeset in LaTeX.

Usage:  python3 scripts/paper/to_ieee.py      (needs python-docx and a TeX Live with IEEEtran)
Output: paper_ieee/main.pdf, copied to "research paper (IEEE).pdf"
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research paper (filled).docx"
OUT = ROOT / "paper_ieee"
PDF = ROOT / "research paper (IEEE).pdf"
M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

AFFIL = r"""Dept. of Computer Science and Engineering\\
Institute of Technology, Nirma University\\
Ahmedabad, India\\"""
AUTHORS = (r"\author{\IEEEauthorblockN{Poorab Sharma}" "\n" r"\IEEEauthorblockA{" + AFFIL + "\n" r"poorab.05@gmail.com}" "\n"
           r"\and" "\n" r"\IEEEauthorblockN{Prushti Patel}" "\n" r"\IEEEauthorblockA{" + AFFIL + "\n" r"prushtip889@gmail.com}}")
KEYWORDS = ("Vulnerability detection, large language models, calibration, conformal prediction, "
            "data contamination, PrimeVul")

EQUATIONS = {
    1: r"\mathcal{D}=\{(x_i,y_i,c_i)\}_{i=1}^{n},\qquad y_i\in\{0,1\}",
    2: r"\begin{gathered}f:\mathcal{X}\to\{0,1\},\quad s:\mathcal{X}\to[0,1],\\ s(x)\approx P(Y=1\mid X=x)\end{gathered}",
    3: r"\begin{aligned}\mathrm{ECE}&=\sum_{m=1}^{M}\frac{|B_m|}{n}\,\bigl|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\bigr|,\\"
       r"\mathrm{Brier}&=\frac{1}{n}\sum_{i=1}^{n}\bigl(s(x_i)-y_i\bigr)^2\end{aligned}",
    4: r"\begin{aligned}s_T(x)&=\sigma\!\left(\frac{\operatorname{logit} s(x)}{T}\right),\\"
       r"T^{*}&=\arg\max_{T>0}\sum_i\bigl[y_i\log s_T(x_i)\\&\qquad+(1-y_i)\log\bigl(1-s_T(x_i)\bigr)\bigr]\end{aligned}",
    5: r"\begin{aligned}\hat q&=\operatorname{Quantile}\Bigl(e_{1:n};\,\tfrac{\lceil (n+1)(1-\alpha)\rceil}{n}\Bigr),\\"
       r"C(x)&=\{\,y\in\{0,1\}: 1-\hat p_y(x)\le \hat q\,\}\end{aligned}",
    6: r"P\bigl(Y_{\mathrm{test}}\in C(X_{\mathrm{test}})\bigr)\ge 1-\alpha,\qquad \mathrm{abstain}(x)\Leftrightarrow |C(x)|\neq 1",
    7: r"\mathrm{PA}=\frac{1}{|\mathcal{P}|}\sum_{(x_v,x_p)\in\mathcal{P}}\mathbb{1}\bigl[f(x_v)=1\wedge f(x_p)=0\bigr]",
    8: r"\text{VD-S}=\min_{t:\,\mathrm{FPR}(t)\le 0.005}\mathrm{FNR}(t)",
    9: r"\begin{aligned}\Delta&=\mathrm{Acc}_{\mathrm{seen}}-\mathrm{Acc}_{\mathrm{unseen}},\\"
       r"\operatorname{logit}P(\mathrm{correct}_i=1)&=\beta_0+\beta_1 m_i+\beta_2^{\top}d_i\end{aligned}",
}

# unicode -> LaTeX (text mode)
UNI = {
    "−": "$-$", "→": "$\\rightarrow$", "≈": "$\\approx$", "≤": "$\\leq$", "≥": "$\\geq$", "≠": "$\\neq$",
    "α": "$\\alpha$", "β": "$\\beta$", "Δ": "$\\Delta$", "τ": "$\\tau$", "σ": "$\\sigma$", "∈": "$\\in$",
    "½": "$\\frac{1}{2}$", "±": "$\\pm$", "×": "$\\times$", "·": "$\\cdot$", "⊤": "$^{\\top}$", "⇔": "$\\Leftrightarrow$",
    "∧": "$\\wedge$", "𝒫": "$\\mathcal{P}$", "q̂": "$\\hat{q}$", "p̂": "$\\hat{p}$", "⌈": "$\\lceil$", "⌉": "$\\rceil$",
    "“": "``", "”": "''", "‘": "`", "’": "'", "…": "\\ldots{}", "—": "---", "–": "--", "\u00a0": "~", "≥": "$\\geq$",
    "✓": "$\\checkmark$", "≅": "$\\cong$", "∑": "$\\sum$",
}
SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}", "<": r"\textless{}",
           ">": r"\textgreater{}"}


def esc(text: str) -> str:
    text = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", text)  # straight quotes -> curly, then mapped to `` ''
    text = text.replace(" - ", " \u2013 ")
    out = []
    i = 0
    while i < len(text):
        two = text[i:i + 2]
        if two in UNI:
            out.append(UNI[two])
            i += 2
            continue
        ch = text[i]
        out.append(SPECIAL.get(ch) or UNI.get(ch) or ch)
        i += 1
    return "".join(out)


def roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


# ------------------------------------------------------------------ cross-references
def sec_ref(num: str) -> str:
    parts = num.split(".")
    s = roman(int(parts[0]))
    if len(parts) > 1 and parts[1]:
        s += "-" + chr(ord("A") + int(parts[1]) - 1)
    return s


def fix_refs(tex: str) -> str:
    num = r"\d+(?:\.\d+)?"
    tex = re.sub(rf"\b(Sections?) ((?:{num})(?:(?:, | and |--){num})*)",
                 lambda m: m.group(1) + " " + re.sub(num, lambda n: sec_ref(n.group(0)), m.group(2)), tex)
    tex = re.sub(r"\b(Tables?) ((?:\d+)(?:(?:, | and |--)\d+)*)",
                 lambda m: m.group(1) + " " + re.sub(r"\d+", lambda n: roman(int(n.group(0))), m.group(2)), tex)
    tex = re.sub(r"\bFigures (\d+)", r"Figs.~\1", tex)
    tex = re.sub(r"\bFigure (\d+)", r"Fig.~\1", tex)
    return tex


# ------------------------------------------------------------------ runs and paragraphs
def runs_tex(p_el) -> str:
    out = []
    for r in p_el.iter(qn("w:r")):
        txt = "".join(t.text or "" for t in r.iter(qn("w:t")))
        if not txt:
            continue
        rpr = r.find(qn("w:rPr"))
        bold = italic = mono = False
        va = None
        if rpr is not None:
            b = rpr.find(qn("w:b"))
            bold = b is not None and b.get(qn("w:val")) not in ("0", "false")
            it = rpr.find(qn("w:i"))
            italic = it is not None and it.get(qn("w:val")) not in ("0", "false")
            f = rpr.find(qn("w:rFonts"))
            mono = f is not None and "Courier" in (f.get(qn("w:ascii")) or "")
            v = rpr.find(qn("w:vertAlign"))
            va = v.get(qn("w:val")) if v is not None else None
        t = esc(txt)
        if mono:
            t = r"\texttt{" + t + "}"
        if italic:
            t = r"\textit{" + t + "}"
        if bold:
            t = r"\textbf{" + t + "}"
        if va == "subscript":
            t = r"\textsubscript{" + t + "}"
        elif va == "superscript":
            t = r"\textsuperscript{" + t + "}"
        out.append(t)
    s = "".join(out)
    return re.sub(r"\\textbf\{([^{}]*)\}\\textbf\{", r"\\textbf{\1", s)


def is_list(p_el) -> bool:
    return p_el.find(qn("w:pPr") + "/" + qn("w:numPr")) is not None


# ------------------------------------------------------------------ tables
def table_tex(tbl: Table, caption: str, appendix: bool = False) -> str:
    rows = tbl._tbl.findall(qn("w:tr"))
    grid = []
    for tr in rows:
        cells = []
        for tc in tr.findall(qn("w:tc")):
            span = tc.find(qn("w:tcPr") + "/" + qn("w:gridSpan"))
            n = int(span.get(qn("w:val"))) if span is not None else 1
            cell = _Cell(tc, tbl)
            txt = fix_refs(" ".join(esc(p.text.strip()) for p in cell.paragraphs if p.text.strip()))
            cells.append((txt, n))
        grid.append(cells)
    ncols = max(sum(n for _, n in r) for r in grid)
    longest = max(len(" ".join(t for t, _ in r)) for r in grid)
    wide = not (ncols <= 4 and longest < 75)
    tall = len(grid) > 20  # e.g. Table 1: shrink so the float still fits on one page
    size = r"\scriptsize" if tall or ncols >= 8 or (not wide and ncols >= 4) else r"\footnotesize"
    stretch = "1.0" if tall else "1.15"
    width = r"\textwidth" if wide else r"\columnwidth"
    # column widths proportional to content (longest word sets a floor), via tabularx \hsize ratios
    import math
    col_len = [0.0] * ncols
    col_word = [0] * ncols
    for k, r in enumerate(grid):
        j = 0
        for txt, n in r:
            if n == 1 and j < ncols:
                if k > 0:
                    col_len[j] = max(col_len[j], len(txt))
                # bold header words are wider than body text
                col_word[j] = max(col_word[j], max((len(w) for w in txt.split()), default=1) * (1.5 if k == 0 else 1))
            j += n
    w = [max(math.sqrt(max(l, 1)), cw * 0.45, min(l, 14) * 0.45) for l, cw in zip(col_len, col_word)]
    w[0] = max(w[0], col_word[0] * 0.6)  # row labels (model names) should not wrap or touch the next column
    tot = sum(w)
    ratios = [ncols * x / tot for x in w]
    spec = "".join(rf">{{\raggedright\arraybackslash\hsize={r:.3f}\hsize}}X" for r in ratios)
    lines = []
    for i, r in enumerate(grid):
        cells = []
        for txt, n in r:
            t = r"\textbf{" + txt + "}" if i == 0 and txt else ("{}" + txt if txt.startswith("[") else txt)
            cells.extend([t] * n)  # Word merged identical neighbouring values; repeat them per column
        lines.append(" & ".join(cells) + r" \\" + (r" \midrule" if i == 0 else ""))
    env = "table*" if wide else "table"
    pos = "!t"
    if appendix:  # one-column appendix: keep each table where its appendix places it
        env, pos = "table", "H"
        width = r"\textwidth" if wide else r"0.62\textwidth"
    return (f"\\begin{{{env}}}[{pos}]\n\\centering\n{size}\n\\renewcommand{{\\arraystretch}}{{{stretch}}}\n"
            f"\\caption{{{fix_refs(caption)}}}\n\\begin{{tabularx}}{{{width}}}{{{spec}}}\n\\toprule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n" + f"\\end{{{env}}}\n")


# ------------------------------------------------------------------ main conversion
def convert() -> str:
    d = docx.Document(str(SRC))
    OUT.mkdir(exist_ok=True)
    body = list(d.element.body.iterchildren())
    out, i = [], 0
    pending_table_caption = None
    in_list = False
    title = abstract = None
    fig_no = 0
    wide_figs = {2, 3, 6, 7}
    in_refs = False
    in_appendix = False
    refs: list[str] = []

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("\\end{enumerate}\n")
            in_list = False

    while i < len(body):
        el = body[i]
        tag = el.tag.split("}")[1]
        if tag == "tbl":
            close_list()
            out.append(table_tex(Table(el, d), pending_table_caption or "", appendix=in_appendix))
            pending_table_caption = None
            i += 1
            continue
        if tag != "p":
            i += 1
            continue
        p = Paragraph(el, d)
        text = p.text.strip()
        style = p.style.name
        blip = el.find(".//" + A_NS + "blip")
        if blip is not None:  # figure: the caption is the next paragraph
            close_list()
            fig_no += 1
            img = d.part.related_parts[blip.get(qn("r:embed"))]
            name = f"fig{fig_no}.png"
            (OUT / name).write_bytes(img.blob)
            cap_el = body[i + 1]
            cap = runs_tex(cap_el)
            cap = re.sub(r"^\\textbf\{Figure \d+\.\}\s*", "", cap).strip()
            cap = re.sub(r"^Figure \d+\.\s*", "", cap).strip()
            env = "figure*" if fig_no in wide_figs else "figure"
            w = r"\textwidth" if fig_no in wide_figs else r"\columnwidth"
            out.append(f"\\begin{{{env}}}[!t]\n\\centering\n\\includegraphics[width={w}]{{{name}}}\n"
                       f"\\caption{{{fix_refs(cap)}}}\n\\end{{{env}}}\n")
            i += 2
            continue
        if el.find(".//" + M_NS + "oMath") is not None:
            close_list()
            n = int(re.search(r"\((\d+)\)", text).group(1))
            out.append(f"\\begin{{equation}}\n{EQUATIONS[n]}\n\\label{{eq:{n}}}\n\\end{{equation}}\n")
            i += 1
            continue
        if not text:
            i += 1
            continue
        if style == "Heading 1":
            title = esc(text)
            i += 1
            continue
        if title and not abstract and text.startswith("Poorab Sharma"):
            i += 1
            continue
        if text == "Abstract":
            abstract = esc(Paragraph(body[i + 1], d).text.strip())
            i += 2
            continue
        if in_refs:
            m = re.match(r"\[(\d+)\]\s*(.*)", text)
            ref = esc(m.group(2))
            ref = re.sub(r"(https?://\S+?)(?=\s|\)|$)", lambda u: r"\url{" + u.group(1).replace(r"\_", "_") + "}", ref)
            refs.append(f"\\bibitem{{b{m.group(1)}}} {ref}")
            i += 1
            continue
        if style.startswith("Heading"):
            close_list()
            if text == "References":
                in_refs = True
            elif text == "Acknowledgment":
                out.append("\\section*{Acknowledgment}\n")
            elif text == "Appendix":
                in_appendix = True
                out.append("\\onecolumn\n\\appendices\n")
            elif style == "Heading 2":
                out.append(f"\\section{{{esc(re.sub(r'^\d+\.\s*', '', text))}}}\n")
            elif style == "Heading 3":
                if re.match(r"^\d+\.\d+ ", text):
                    out.append(f"\\subsection{{{esc(re.sub(r'^\d+\.\d+\s*', '', text))}}}\n")
                elif re.match(r"^[A-D]\. ", text):
                    out.append(f"\\section{{{esc(text[3:])}}}\n")
                else:
                    out.append(f"\\subsection*{{{esc(text)}}}\n")
            else:
                out.append(f"\\subsubsection*{{{esc(text)}}}\n")
            i += 1
            continue
        if re.match(r"^Table \d+\.", text):
            cap = runs_tex(el)
            cap = re.sub(r"^\\textbf\{Table \d+\.\}\s*", "", cap)
            cap = re.sub(r"^Table \d+\.\s*", "", cap).strip()
            pending_table_caption = cap.replace("Shaded rows were evaluated.", "").strip()
            i += 1
            continue
        tex = fix_refs(runs_tex(el))
        if is_list(el):
            if not in_list:
                out.append("\\begin{enumerate}\n")
                in_list = True
            out.append(f"\\item {tex}\n")
        else:
            close_list()
            out.append(tex + "\n\n")
        i += 1
    close_list()

    preamble = r"""\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,amsfonts,bbm}
\usepackage{graphicx}
\usepackage{booktabs,tabularx,array,float}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{url}
\renewcommand{\mathbb}[1]{\mathbbm{#1}}
\begin{document}
"""
    tex = (preamble + f"\\title{{{title}}}\n" + AUTHORS + "\n\\maketitle\n"
           + f"\\begin{{abstract}}\n{fix_refs(abstract)}\n\\end{{abstract}}\n"
           + f"\\begin{{IEEEkeywords}}\n{KEYWORDS}\n\\end{{IEEEkeywords}}\n\n"
           + "".join(out)
           + "\\twocolumn\n"  # appendices are one-column; references return to two columns
           + "\\begin{thebibliography}{99}\n" + "\n".join(refs) + "\n\\end{thebibliography}\n\\end{document}\n")
    (OUT / "main.tex").write_text(tex)
    return tex


def main():
    convert()
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit("LaTeX failed")
    shutil.copy(OUT / "main.pdf", PDF)
    print("->", PDF)


if __name__ == "__main__":
    main()
