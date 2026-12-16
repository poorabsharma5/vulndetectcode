"""Memorization probes for the contamination audit (study C), run directly on MLX weights.

LM Studio's API cannot score input text, so we load the same 4-bit MLX weights with
mlx-lm and compute, for each function's raw source text (no chat template):

  * Min-K% Prob (Shi et al., ICLR 2024): mean log-probability of the k% least likely
    tokens. Higher (less negative) = more familiar = more likely seen in training.
  * Mean token log-probability (negative log-perplexity).
  * zlib ratio (Carlini et al., 2021): log-perplexity / zlib-compressed length,
    which discounts text that is simply repetitive.
  * Optional verbatim-extraction probe (--extract): give the first half of the
    function, greedy-decode the rest, and measure similarity to the true suffix.

Results are appended per sample, so the probe resumes where it stopped.

Usage:
  .venv/bin/python scripts/contamination/memorization_probe.py \
      --model qwen2.5-coder-7b --data data/processed/primevul/test_paired.jsonl \
      --data data/processed/postcutoff/pairs.jsonl --out data/results/contam/mink_qwen2.5-coder-7b.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import zlib
from pathlib import Path

import numpy as np

MLX_DIRS = {
    "qwen2.5-coder-3b": "lmstudio-community/Qwen2.5-Coder-3B-Instruct-MLX-4bit",
    "qwen2.5-coder-7b": "lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit",
    "qwen3-4b": "lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit",
    "phi-4-mini": "mlx-community/Phi-4-mini-instruct-4bit",
}
MAX_TOKENS = 2048


def token_logprobs(model, tokenizer, text: str) -> np.ndarray:
    import mlx.core as mx

    ids = tokenizer.encode(text)
    if tokenizer.bos_token_id is not None and (not ids or ids[0] != tokenizer.bos_token_id):
        ids = [tokenizer.bos_token_id] + ids
    ids = ids[: MAX_TOKENS + 1]
    x = mx.array(ids)[None]
    logits = model(x[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    target = x[:, 1:]
    tok_lp = mx.take_along_axis(lp, target[..., None], axis=-1).squeeze(-1)[0]
    return np.array(tok_lp)


def min_k(lps: np.ndarray, k: float) -> float:
    n = max(1, int(len(lps) * k))
    return float(np.sort(lps)[:n].mean())


def extraction(model, tokenizer, code: str, max_new: int = 256) -> dict:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    lines = code.splitlines(keepends=True)
    half = max(1, len(lines) // 2)
    prefix, suffix = "".join(lines[:half]), "".join(lines[half:])
    target_ids = tokenizer.encode(suffix)[:max_new]
    out = generate(model, tokenizer, prompt=prefix, max_tokens=len(target_ids) or 1,
                   sampler=make_sampler(temp=0.0), verbose=False)
    target = tokenizer.decode(target_ids)
    gen_ids = tokenizer.encode(out)[: len(target_ids)]
    exact_prefix = 0
    for a, b in zip(gen_ids, target_ids):
        if a != b:
            break
        exact_prefix += 1
    return {"extract_ratio": difflib.SequenceMatcher(None, out, target).ratio(),
            "extract_exact_prefix_tokens": exact_prefix, "extract_target_tokens": len(target_ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MLX_DIRS))
    ap.add_argument("--data", action="append", required=True, help="Sample JSONL (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extract", action="store_true", help="also run the verbatim-extraction probe")
    ap.add_argument("--extract-variant", default="vulnerable", help="which pair half to extract on")
    ap.add_argument("--extract-limit", type=int, default=150, help="max extraction probes per input file")
    ap.add_argument("--limit", type=int, default=None, help="cap samples per input file")
    args = ap.parse_args()

    from mlx_lm import load

    model, tokenizer = load(str(Path.home() / ".lmstudio/models" / MLX_DIRS[args.model]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}

    with open(out, "a") as fo:
        for path in args.data:
            rows = [json.loads(l) for l in open(path)]
            if args.limit:
                rows = rows[: args.limit]
            n_extract = sum(1 for s in rows if s["id"] in done and s.get("variant") == args.extract_variant)
            for i, s in enumerate(rows):
                if s["id"] in done:
                    continue
                lps = token_logprobs(model, tokenizer, s["code"])
                rec = {
                    "id": s["id"], "source": s.get("source"), "label": s["label"], "pair_id": s.get("pair_id"),
                    "variant": s.get("variant"), "cwe": s.get("cwe"), "n_tokens": int(len(lps)),
                    "mean_lp": float(lps.mean()), "min_k10": min_k(lps, 0.10), "min_k20": min_k(lps, 0.20),
                    "zlib_ratio": float(-lps.mean() * len(lps) / max(1, len(zlib.compress(s["code"].encode())))),
                }
                if args.extract and s.get("variant") == args.extract_variant and n_extract < args.extract_limit:
                    rec.update(extraction(model, tokenizer, s["code"]))
                    n_extract += 1
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                if (i + 1) % 50 == 0:
                    print(f"{path}: {i + 1}/{len(rows)}", flush=True)
    print("done ->", out)


if __name__ == "__main__":
    main()
