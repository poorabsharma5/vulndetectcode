"""PrimeVul loader + normalizer (primary benchmark).

PrimeVul (Ding et al., ICSE 2025) is the de-duplicated, leakage-controlled
benchmark the studies rest on. Its splits ship as JSONL. Because the official
distribution is a gated download (Google Drive via the DLVul/PrimeVul repo) that
cannot be fetched blindly, this loader:

  1. Reads raw split files from ``data/raw/primevul/`` if present, OR
  2. Downloads them when ``VULNDETECT_PRIMEVUL_URL`` (a base URL serving the
     split files) is set, OR
  3. Prints exact placement instructions and exits.

Each PrimeVul row (typical keys: ``idx``, ``func``, ``target``, ``cwe``,
``project``, ``commit_id``) is normalized into a :class:`Sample`. Vulnerable and
benign rows sharing a ``commit_id`` are linked as a pair for pairwise accuracy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import httpx

from ..config import get_settings
from .schema import Sample, save_jsonl

# Split file names as released by PrimeVul.
_SPLIT_FILES = {
    "train": "primevul_train.jsonl",
    "valid": "primevul_valid.jsonl",
    "test": "primevul_test.jsonl",
}


def _raw_dir() -> Path:
    return get_settings().raw_dir / "primevul"


def _ensure_split(split: str, fname: str) -> Path:
    """Return path to a raw split file, downloading it if a base URL is set."""
    raw = _raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / fname
    if dest.exists():
        return dest

    base = os.environ.get("VULNDETECT_PRIMEVUL_URL")
    if base:
        url = base.rstrip("/") + "/" + fname
        with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return dest

    raise FileNotFoundError(
        f"PrimeVul split {split!r} not found at {dest}.\n"
        "Obtain PrimeVul from the official ICSE-2025 release (DLVul/PrimeVul repo) "
        f"and place '{fname}' in {raw}/ ,\n"
        "or set VULNDETECT_PRIMEVUL_URL to a base URL serving the split files."
    )


def _guess_lang(code: str) -> str:
    cpp_markers = ("::", "std::", "template<", "template <", "class ", "namespace ", "->")
    return "cpp" if any(m in code for m in cpp_markers) else "c"


def _norm_cwe(raw) -> str | None:
    if not raw:
        return None
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not raw:
        return None
    s = str(raw).strip()
    if s.upper().startswith("CWE"):
        return s.upper().replace("CWE_", "CWE-").replace("CWE ", "CWE-")
    return f"CWE-{s}" if s.isdigit() else s


def _row_to_sample(row: dict, split: str) -> Sample | None:
    code = row.get("func") or row.get("code")
    if not code:
        return None
    label = int(row.get("target", row.get("label", 0)))
    idx = str(row.get("idx", row.get("hash", "")))
    commit = row.get("commit_id") or row.get("commit")
    return Sample(
        id=f"primevul-{split}-{idx}",
        code=code,
        label=label,
        cwe=_norm_cwe(row.get("cwe")),
        lang=_guess_lang(code),
        project=row.get("project"),
        pair_id=str(commit) if commit else None,
        variant="vulnerable" if label == 1 else "patched",
        source="primevul",
        meta={"split": split, "commit_id": commit, "idx": idx},
    )


def _load_split(split: str) -> list[Sample]:
    path = _ensure_split(split, _SPLIT_FILES[split])
    out: list[Sample] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = _row_to_sample(json.loads(line), split)
            if s is not None:
                out.append(s)
    return out


def _filter_lang(samples: Iterable[Sample], languages: set[str]) -> list[Sample]:
    return [s for s in samples if s.lang in languages]


def _verify_dedup(samples: list[Sample]) -> int:
    """Return count of exact-duplicate code bodies (PrimeVul should be ~0)."""
    seen: set[str] = set()
    dups = 0
    for s in samples:
        h = s.code.strip()
        if h in seen:
            dups += 1
        seen.add(h)
    return dups


def fetch_primevul_paired(
    languages: set[str] | None = None,
    limit: int | None = None,
    splits: tuple[str, ...] = ("test",),
) -> Path:
    """Normalize PrimeVul *paired* splits: every vulnerable function with its

    patched twin (consecutive rows sharing a commit_id). Yields a balanced,
    matched eval set where every pair is complete -> pairwise accuracy works.
    Output: data/processed/primevul/{split}_paired.jsonl
    """
    languages = languages or {"c", "cpp"}
    settings = get_settings()
    out_dir = settings.processed_dir / "primevul"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        fname = f"primevul_{split}_paired.jsonl"
        path = _ensure_split(split, fname)
        samples: list[Sample] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    s = _row_to_sample(json.loads(line), split)
                    if s is not None and s.lang in languages:
                        samples.append(s)
        if limit is not None:
            samples = samples[:limit]
        # Keep only complete pairs (both variants present for a commit).
        by_commit: dict[str, list[Sample]] = {}
        for s in samples:
            by_commit.setdefault(s.pair_id or s.id, []).append(s)
        paired = [s for grp in by_commit.values()
                  if {x.variant for x in grp} >= {"vulnerable", "patched"} for s in grp]
        n_pairs = len({s.pair_id for s in paired})
        out_path = out_dir / f"{split}_paired.jsonl"
        save_jsonl(paired, out_path)
        print(f"[primevul:{split}_paired] {len(paired)} samples in {n_pairs} complete pairs -> {out_path}")

    return out_dir


def fetch_primevul(
    languages: set[str] | None = None,
    limit: int | None = None,
    splits: tuple[str, ...] = ("train", "valid", "test"),
) -> Path:
    """Normalize PrimeVul splits into processed JSONL; return the output dir."""
    languages = languages or {"c", "cpp"}
    settings = get_settings()
    out_dir = settings.processed_dir / "primevul"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        samples = _filter_lang(_load_split(split), languages)
        if limit is not None:
            samples = samples[:limit]
        n_vuln = sum(s.label for s in samples)
        dups = _verify_dedup(samples)
        out_path = out_dir / f"{split}.jsonl"
        save_jsonl(samples, out_path)
        print(
            f"[primevul:{split}] {len(samples)} samples "
            f"(vuln={n_vuln}, safe={len(samples) - n_vuln}, exact-dups={dups}) -> {out_path}"
        )
        if samples:
            print(f"  example id={samples[0].id} cwe={samples[0].cwe} lang={samples[0].lang}")

    return out_dir
