"""Canonical sample schema shared by every dataset.

Decouples all downstream code (runner, metrics, contamination probes) from the
quirks of PrimeVul, harvested CVEs, or hand-made smoke data. Anything that can
be turned into ``Sample`` objects flows through the same pipeline.

Pairwise accuracy (the hardest metric to fake) needs the vulnerable/patched
pairing, so pair linkage lives in ``pair_id`` + ``variant``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal

Variant = Literal["vulnerable", "patched"]


@dataclass
class Sample:
    """One code unit to classify.

    id       : globally unique within a dataset split.
    code     : the source to analyze (a function, usually).
    label    : 1 = vulnerable, 0 = not vulnerable.
    cwe      : CWE id like "CWE-89" when known, else None.
    lang     : "c", "cpp", ... (lowercased).
    project  : originating project/repo when known.
    pair_id  : shared id linking a vulnerable sample to its patched twin.
    variant  : which half of the pair this is.
    source   : dataset name ("primevul", "cve_postcutoff", "smoke", ...).
    meta     : anything else (commit hash, func name, length, complexity, ...).
    """

    id: str
    code: str
    label: int
    cwe: str | None = None
    lang: str = "c"
    project: str | None = None
    pair_id: str | None = None
    variant: Variant | None = None
    source: str = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


def save_jsonl(samples: Iterable[Sample], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path) -> list[Sample]:
    out: list[Sample] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Sample.from_dict(json.loads(line)))
    return out


def paired_view(samples: Iterable[Sample]) -> Iterator[tuple[Sample, Sample]]:
    """Yield (vulnerable, patched) tuples for complete pairs, keyed by pair_id."""
    by_pair: dict[str, dict[str, Sample]] = {}
    for s in samples:
        if s.pair_id is None or s.variant is None:
            continue
        by_pair.setdefault(s.pair_id, {})[s.variant] = s
    for pid, halves in by_pair.items():
        if "vulnerable" in halves and "patched" in halves:
            yield halves["vulnerable"], halves["patched"]
