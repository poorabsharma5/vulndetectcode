"""Freeze the seen/unseen matched set and write the unseen subset that gets scored.

The harvest yields far more post-cutoff pairs than there are seen PrimeVul pairs to
match against, and scoring all of them costs hours per model. We match once, keep the
best `--max-pairs` matches (exact CWE first, then smallest distance), and write:

  data/processed/postcutoff/matches.json        the frozen matches (read by the analysis)
  data/processed/postcutoff/pairs.matched.jsonl the unseen functions to score

Usage:  .venv/bin/python scripts/contamination/select_matched.py [--max-pairs 200]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vulndetect.data.matching import build_matched_set  # noqa: E402
from vulndetect.data.schema import load_jsonl  # noqa: E402

SEEN = ROOT / "data/processed/primevul/test_paired.jsonl"
POST = ROOT / "data/processed/postcutoff"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs", type=int, default=200)
    args = ap.parse_args()

    seen, unseen = load_jsonl(SEEN), load_jsonl(POST / "pairs.jsonl")
    matches = build_matched_set(seen, unseen)
    matches.sort(key=lambda m: (not m.cwe_exact, m.distance))
    kept = matches[: args.max_pairs]
    (POST / "matches.json").write_text(json.dumps([asdict(m) for m in kept], indent=1))
    keep = {m.unseen_pair_id for m in kept}
    with open(POST / "pairs.matched.jsonl", "w") as f:
        for line in open(POST / "pairs.jsonl"):
            if json.loads(line).get("pair_id") in keep:
                f.write(line)
    exact = sum(m.cwe_exact for m in kept)
    print(f"{len(unseen) // 2} unseen pairs, {len(matches)} matched, kept {len(kept)} ({exact} exact CWE)")


if __name__ == "__main__":
    main()
