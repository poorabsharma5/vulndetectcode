"""Parse a model reply into a binary verdict + verbalized confidence.

Robust to models that ramble: scans for the last ``VERDICT:`` / ``CONFIDENCE:``
markers, with keyword fallbacks. Confidence is always expressed as P(vulnerable)
in [0, 1]; if the model gave confidence in its *own* verdict we flip it to the
vulnerable-probability convention so downstream calibration is consistent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_VERDICT_RE = re.compile(r"VERDICT:\s*(VULNERABLE|SAFE|VULN|NOT\s+VULNERABLE)", re.IGNORECASE)
_CONF_RE = re.compile(r"CONFIDENCE:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


@dataclass
class Verdict:
    """Parsed detection outcome.

    pred        : 1 vulnerable, 0 safe, None if unparseable.
    p_vuln      : verbalized P(vulnerable) in [0,1], None if absent.
    parsed_ok   : whether a verdict marker was found.
    raw_text    : the original reply (for auditing failures).
    """

    pred: int | None
    p_vuln: float | None
    parsed_ok: bool
    raw_text: str


def _verdict_to_label(token: str) -> int:
    t = token.strip().upper()
    if t in {"VULNERABLE", "VULN"}:
        return 1
    return 0  # SAFE / NOT VULNERABLE


def parse_verdict(text: str) -> Verdict:
    if not text:
        return Verdict(pred=None, p_vuln=None, parsed_ok=False, raw_text=text)

    verdict_matches = list(_VERDICT_RE.finditer(text))
    conf_matches = list(_CONF_RE.finditer(text))

    pred: int | None = None
    parsed_ok = False
    if verdict_matches:
        pred = _verdict_to_label(verdict_matches[-1].group(1))
        parsed_ok = True
    else:
        # Fallback: keyword scan when the strict footer is missing.
        low = text.lower()
        has_vuln = "vulnerable" in low and "not vulnerable" not in low
        has_safe = "not vulnerable" in low or "no vulnerability" in low or " safe" in low
        if has_vuln and not has_safe:
            pred = 1
        elif has_safe and not has_vuln:
            pred = 0

    p_vuln: float | None = None
    if conf_matches:
        try:
            val = float(conf_matches[-1].group(1))
            if 0.0 <= val <= 1.0:
                p_vuln = val
        except ValueError:
            p_vuln = None

    # Keep confidence consistent with a parsed verdict when the number is clearly
    # confidence-in-verdict (e.g. SAFE with 0.95 -> P(vuln)=0.05).
    if p_vuln is not None and pred is not None:
        if pred == 0 and p_vuln > 0.5:
            p_vuln = 1.0 - p_vuln

    return Verdict(pred=pred, p_vuln=p_vuln, parsed_ok=parsed_ok, raw_text=text)
