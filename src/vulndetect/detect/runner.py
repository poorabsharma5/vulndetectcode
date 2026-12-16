"""Detection runner: samples x models -> cached calls -> parsed verdicts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..config import get_settings
from ..data.schema import Sample
from ..models.base import GenerationParams
from ..models.registry import get_client
from .parse import parse_verdict
from .prompts import build_prompt, estimate_tokens


@dataclass
class DetectionResult:
    sample_id: str
    model: str
    label: int
    pred: int | None
    p_vuln: float | None
    parsed_ok: bool
    cached: bool
    few_shot: int
    text: str
    skipped: bool = False        # True when input exceeded the token budget
    est_tokens: int = 0          # estimated prompt tokens
    pair_id: str | None = None   # links vulnerable/patched twins (for pairwise acc)
    variant: str | None = None   # "vulnerable" | "patched"
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def correct(self) -> bool | None:
        if self.pred is None:
            return None
        return self.pred == self.label


def run_detection(
    samples: Sequence[Sample],
    model_names: Iterable[str],
    few_shot: int = 0,
    params: GenerationParams | None = None,
    use_cache: bool = True,
    max_input_tokens: int | None = None,
    progress=None,
    listener=None,
) -> list[DetectionResult]:
    """Run every model over every sample; return flat result list.

    ``max_input_tokens``: if set, prompts whose estimated size exceeds it are
    skipped (recorded with ``skipped=True``, ``pred=None``) instead of sent — so
    an over-length function never overflows the model's context; the count of
    skips becomes a reported number rather than a silent truncation.

    ``progress`` : callable(model_name, done, total) for terminal spinners.
    ``listener`` : callable(result, done, total) for live dashboards.
    """
    settings = get_settings()
    if params is None:
        params = GenerationParams(
            temperature=settings.default_temperature,
            max_tokens=settings.default_max_tokens,
        )

    results: list[DetectionResult] = []
    for name in model_names:
        client = get_client(name, use_cache=use_cache)
        n = len(samples)
        for i, s in enumerate(samples):
            prompt = build_prompt(s, few_shot=few_shot)
            est = estimate_tokens(prompt)

            if max_input_tokens is not None and est > max_input_tokens:
                result = DetectionResult(
                    sample_id=s.id, model=name, label=s.label, pred=None,
                    p_vuln=None, parsed_ok=False, cached=False, few_shot=few_shot,
                    text=f"[skipped: ~{est} tokens > budget {max_input_tokens}]",
                    skipped=True, est_tokens=est, pair_id=s.pair_id, variant=s.variant,
                )
            else:
                try:
                    resp = client.complete(prompt, params)
                    v = parse_verdict(resp.text)
                    result = DetectionResult(
                        sample_id=s.id, model=name, label=s.label, pred=v.pred,
                        p_vuln=v.p_vuln, parsed_ok=v.parsed_ok, cached=resp.cached,
                        few_shot=few_shot, text=resp.text, est_tokens=est,
                        pair_id=s.pair_id, variant=s.variant, usage=resp.usage,
                    )
                except Exception as e:
                    # One bad sample must never kill the whole run; record + move on.
                    result = DetectionResult(
                        sample_id=s.id, model=name, label=s.label, pred=None,
                        p_vuln=None, parsed_ok=False, cached=False, few_shot=few_shot,
                        text=f"[error: {type(e).__name__}: {str(e)[:200]}]",
                        skipped=True, est_tokens=est, pair_id=s.pair_id, variant=s.variant,
                    )

            results.append(result)
            if progress is not None:
                progress(name, i + 1, n)
            if listener is not None:
                listener(result, i + 1, n)
    return results
