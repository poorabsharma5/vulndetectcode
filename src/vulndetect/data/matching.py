"""Matched-set construction for the seen (PrimeVul) vs unseen (post-cutoff) comparison.

To make the comparison fair, every unseen pair is matched to a distinct seen pair
on the confounders that drive difficulty, so a score gap reflects contamination
rather than one split simply being easier:

  * CWE type (exact when a candidate exists, otherwise any CWE: flagged in the output),
  * code length (log of character count),
  * a complexity proxy (branch/loop keyword count, log-scaled).

Matching is greedy nearest-neighbour without replacement, hardest-to-match first, with
a caliper on the combined distance. The TF-IDF / word-count baseline from *Top Score on
the Wrong Exam* is then run on both matched sets (see scripts/contamination/) to check
that they are equally "easy" for a model that cannot have memorized anything.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .schema import Sample, paired_view

_KW = re.compile(r"\b(if|for|while|case|switch|goto)\b|&&|\|\||\?")


def complexity_proxy(code: str) -> float:
    """Cheap complexity proxy: branch/loop keyword and boolean-operator count."""
    return float(len(_KW.findall(code)))


def _features(vuln: Sample) -> tuple[float, float]:
    return math.log1p(len(vuln.code)), math.log1p(complexity_proxy(vuln.code))


@dataclass
class MatchedPair:
    seen_pair_id: str
    unseen_pair_id: str
    cwe_exact: bool
    distance: float


def build_matched_set(
    seen: list[Sample],
    unseen: list[Sample],
    caliper: float = 0.5,
) -> list[MatchedPair]:
    """Match each unseen vulnerable/patched pair to a distinct seen pair.

    Distance = Euclidean distance on (log length, log complexity) of the vulnerable
    version. Exact-CWE candidates are preferred; pairs with no candidate within the
    caliper are dropped (reported by the caller as unmatched).
    """
    seen_pairs = {v.pair_id: v for v, _ in paired_view(seen)}
    unseen_pairs = [v for v, _ in paired_view(unseen)]
    feats = {pid: _features(v) for pid, v in seen_pairs.items()}
    used: set[str] = set()

    def candidates(u: Sample):
        fu = _features(u)
        out = []
        for pid, v in seen_pairs.items():
            if pid in used:
                continue
            d = math.dist(fu, feats[pid])
            out.append((0 if v.cwe == u.cwe else 1, d, pid))
        return sorted(out)

    # Hardest to match first: unseen pairs whose CWE is rare among seen pairs.
    cwe_counts: dict[str | None, int] = {}
    for v in seen_pairs.values():
        cwe_counts[v.cwe] = cwe_counts.get(v.cwe, 0) + 1
    order = sorted(unseen_pairs, key=lambda u: cwe_counts.get(u.cwe, 0))

    # Two passes: exact-CWE matches first, then any-CWE for the rest. A single pass lets
    # unseen pairs with CWEs absent from the seen set consume the seen pairs that
    # exact-CWE matches needed (this happens when unseen far outnumbers seen).
    matches: list[MatchedPair] = []
    pending = order
    for allow_mismatch in (False, True):
        left = []
        for u in pending:
            best = None
            for mismatch, d, pid in candidates(u):
                if mismatch and not allow_mismatch:
                    break
                if d <= caliper:
                    best = (mismatch, d, pid)
                    break
            if best is None:
                left.append(u)
                continue
            used.add(best[2])
            matches.append(MatchedPair(best[2], u.pair_id, cwe_exact=best[0] == 0, distance=best[1]))
        pending = left
    return matches
