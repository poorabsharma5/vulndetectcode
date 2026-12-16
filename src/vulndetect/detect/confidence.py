"""Confidence elicitation — three signals per sample (Study A).

Each turns a detector's answer into a probability that the function is
vulnerable, P(vuln) in [0, 1]:

  verbalized      : the CONFIDENCE number the model states (from the main prompt)
  logprob         : P(Yes) at the first answer token of a constrained Yes/No
                    prompt, computed from the token's alternatives
  self_consistency: fraction of k sampled answers (temperature>0) that say VULNERABLE

Verbalized rides on the main detection call (free). Logprob and self-consistency
are separate cached calls. All three feed calibration + conformal downstream.
"""

from __future__ import annotations

import math
from typing import Sequence

from ..data.schema import Sample
from ..models.base import Response

# Token stems that count as "yes, vulnerable" vs "no, safe" at the first token.
_YES = ("yes", "vul", "true", "y")
_NO = ("no", "saf", "false", "n")


def yesno_prompt(sample: Sample, few_shot: int = 0) -> str:
    """Constrained prompt whose first token is Yes/No — clean for logprobs."""
    lang = sample.lang or "c"
    shots = ""
    if few_shot > 0:
        # Minimal Yes/No exemplars (kept separate from eval data).
        pool = [
            ("void c(char*s){char b[8];strcpy(b,s);}", "Yes"),
            ("int add(int a,int b){return a+b;}", "No"),
            ("void r(char*c){system(c);}", "Yes"),
            ("size_t l(const char*s){size_t n=0;while(s[n])n++;return n;}", "No"),
            ("char*d(char*s){return malloc(strlen(s));}", "Yes"),
        ]
        for code, ans in pool[:few_shot]:
            shots += f"Function:\n```c\n{code}\n```\nAnswer: {ans}\n\n"
    return (
        "You are a security auditor. Decide if the function has a security "
        "vulnerability.\n\n"
        f"{shots}"
        "Answer with exactly one word: Yes (vulnerable) or No (not vulnerable).\n\n"
        f"Function:\n```{lang}\n{sample.code}\n```\nAnswer:"
    )


def p_vuln_from_logprobs(resp: Response) -> float | None:
    """Read P(vulnerable) from the first answer token's alternatives.

    Sums probability mass over yes-like vs no-like tokens and normalizes.
    Returns None if the backend gave no usable logprobs.
    """
    if not resp.token_logprobs:
        return None
    first = resp.token_logprobs[0]
    alts = first.get("top") or [{"token": first["token"], "logprob": first["logprob"]}]
    yes_mass = 0.0
    no_mass = 0.0
    for a in alts:
        tok = a["token"].strip().lower()
        p = math.exp(a["logprob"])
        if any(tok.startswith(s) for s in _YES) or (tok and "vulnerable".startswith(tok)):
            yes_mass += p
        elif any(tok.startswith(s) for s in _NO) or (tok and "safe".startswith(tok)):
            no_mass += p
    total = yes_mass + no_mass
    if total <= 0:
        return None
    return yes_mass / total


def self_consistency_score(preds: Sequence[int | None]) -> tuple[float | None, int]:
    """Fraction of parsed predictions that say VULNERABLE, and the count used."""
    valid = [p for p in preds if p is not None]
    if not valid:
        return None, 0
    return sum(valid) / len(valid), len(valid)
