"""Collect the three confidence signals per sample for Study A."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..data.schema import Sample
from ..detect.confidence import (
    p_vuln_from_logprobs,
    self_consistency_score,
    yesno_prompt,
)
from ..detect.parse import parse_verdict
from ..detect.prompts import build_prompt, estimate_tokens
from ..models.base import GenerationParams
from ..models.registry import get_client


@dataclass
class ConfidenceRecord:
    sample_id: str
    label: int
    pair_id: str | None
    variant: str | None
    pred_verbalized: int | None
    p_verbalized: float | None
    p_logprob: float | None
    p_selfcons: float | None
    sc_n: int
    skipped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    # --- adapters so the live dashboard can render collection progress ---
    @property
    def pred(self) -> int | None:
        return self.pred_verbalized

    @property
    def p_vuln(self) -> float | None:
        # Prefer the highest-resolution signal available for the feed.
        for v in (self.p_logprob, self.p_selfcons, self.p_verbalized):
            if v is not None:
                return v
        return None

    @property
    def cached(self) -> bool:
        return False

    @property
    def correct(self) -> bool | None:
        if self.pred_verbalized is None:
            return None
        return self.pred_verbalized == self.label


def collect_confidence(
    samples: Sequence[Sample],
    model: str,
    few_shot: int = 3,
    k: int = 5,
    sc_temperature: float = 0.7,
    max_input_tokens: int = 6000,
    max_tokens: int = 256,
    progress=None,
    listener=None,
    done_offset: int = 0,
    grand_total: int | None = None,
) -> list[ConfidenceRecord]:
    """For each sample gather verbalized, logprob, and self-consistency P(vuln).

    Calls per sample: 1 (verbalized) + 1 (logprob Yes/No) + k (self-consistency).
    All cached, so k=10 reuses the first calls of k=5.
    """
    client = get_client(model, use_cache=True)
    records: list[ConfidenceRecord] = []
    n = len(samples)
    gt = grand_total if grand_total is not None else n

    for i, s in enumerate(samples):
        main_prompt = build_prompt(s, few_shot=few_shot)
        yn_prompt = yesno_prompt(s, few_shot=few_shot)

        if estimate_tokens(main_prompt) > max_input_tokens:
            rec = ConfidenceRecord(
                s.id, s.label, s.pair_id, s.variant,
                None, None, None, None, 0, skipped=True)
            records.append(rec)
            if progress:
                progress(model, i + 1, n)
            if listener:
                listener(rec, done_offset + i + 1, gt)
            continue

        # 1) Verbalized (deterministic main call)
        try:
            r_main = client.complete(main_prompt, GenerationParams(temperature=0.0, max_tokens=max_tokens))
            v = parse_verdict(r_main.text)
        except Exception:
            # One failed call must never kill the run; record as unparsed + move on.
            v = parse_verdict("")

        # 2) Logprob via constrained Yes/No first token
        try:
            r_yn = client.complete(yn_prompt, GenerationParams(
                temperature=0.0, max_tokens=2, logprobs=True, top_logprobs=10))
            p_lp = p_vuln_from_logprobs(r_yn)
        except Exception:
            p_lp = None

        # 3) Self-consistency: k stochastic samples, fraction saying VULNERABLE
        preds = []
        for j in range(k):
            try:
                r = client.complete(main_prompt, GenerationParams(
                    temperature=sc_temperature, max_tokens=max_tokens, sample_idx=j, seed=1000 + j))
                preds.append(parse_verdict(r.text).pred)
            except Exception:
                preds.append(None)
        p_sc, sc_n = self_consistency_score(preds)

        rec = ConfidenceRecord(
            s.id, s.label, s.pair_id, s.variant,
            v.pred, v.p_vuln, p_lp, p_sc, sc_n)
        records.append(rec)
        if progress:
            progress(model, i + 1, n)
        if listener:
            listener(rec, done_offset + i + 1, gt)

    return records


def save_records(records: Sequence[ConfidenceRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def load_records(path: str | Path) -> list[ConfidenceRecord]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(ConfidenceRecord(**json.loads(line)))
    return out
