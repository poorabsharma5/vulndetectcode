"""Clean cache replay of the headline detection numbers (no model client is ever built).

For every model, rebuild each S2 prompt exactly as `vulndetect run --few-shot 3` does,
compute its cache key, read the cached response from SQLite, re-parse the verdict, and
recompute per-function accuracy and pairwise accuracy. A missing key is reported, never
fetched. The replayed numbers must equal the saved result files.

Usage:  .venv/bin/python scripts/replay_headline.py
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from vulndetect.cache.store import cache_key, default_store
from vulndetect.config import get_settings
from vulndetect.data.schema import load_jsonl
from vulndetect.detect.parse import parse_verdict
from vulndetect.detect.prompts import build_prompt, estimate_tokens
from vulndetect.eval.stats import pair_up
from vulndetect.models.base import GenerationParams

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "data/results"
RUNS = {"pilot-local": "eval_qwencoder3b_paired.jsonl", "phi-4-mini": "r2_phi-4-mini_S2.jsonl",
        "qwen3-4b": "r2_qwen3-4b_S2.jsonl", "qwen2.5-coder-7b": "r2_qwen2.5-coder-7b_S2.jsonl"}


def main():
    roster = {m["name"]: m["model"] for m in tomllib.loads((ROOT / "models.toml").read_text())["model"]}
    s = get_settings()
    params = GenerationParams(temperature=s.default_temperature, max_tokens=s.default_max_tokens)
    store = default_store()
    samples = load_jsonl(ROOT / "data/processed/primevul/test_paired.jsonl")
    ok = True
    for name, saved_file in RUNS.items():
        saved = {r["sample_id"]: r for r in map(json.loads, open(R / saved_file))}
        rows, missing, mismatch = [], 0, 0
        for smp in samples:
            prompt = build_prompt(smp, few_shot=3)
            if estimate_tokens(prompt) > 6000:
                rows.append({"pair_id": smp.pair_id, "variant": smp.variant, "label": smp.label, "pred": None, "skipped": True})
                continue
            hit = store.get(cache_key(roster[name], prompt, params))
            if hit is None:
                missing += 1
                rows.append({"pair_id": smp.pair_id, "variant": smp.variant, "label": smp.label, "pred": None, "skipped": True})
                continue
            pred = parse_verdict(hit.text).pred
            mismatch += pred != saved[smp.id]["pred"]
            rows.append({"pair_id": smp.pair_id, "variant": smp.variant, "label": smp.label, "pred": pred, "skipped": False})
        parsed = [r for r in rows if not r["skipped"] and r["pred"] is not None]
        acc = sum(r["pred"] == r["label"] for r in parsed) / len(parsed)
        pairs = [(v, q) for v, q in pair_up(rows) if not v["skipped"] and not q["skipped"]]
        pa = sum(v["pred"] == 1 and q["pred"] == 0 for v, q in pairs) / len(pairs)
        ok &= missing == 0 and mismatch == 0
        print(f"{name:17s} scored {sum(not r['skipped'] for r in rows)}  cache misses {missing}  verdict mismatches vs saved {mismatch}  "
              f"acc {100 * acc:.1f}%  pairs {len(pairs)}  PA {100 * pa:.1f}%")
    print("REPLAY OK" if ok else "REPLAY MISMATCH")


if __name__ == "__main__":
    main()
