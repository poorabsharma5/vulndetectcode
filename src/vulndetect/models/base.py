"""Unified model interface: one shape for local and API models.

Every backend returns a :class:`Response`. ``logprobs`` is first-class even
when a backend omits it (Claude) — it is simply ``None`` there, so calibration
code (study A) can branch on availability without special-casing call sites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class GenerationParams:
    """Request knobs that also form part of the cache key.

    ``sample_idx`` distinguishes repeated draws for self-consistency so k=5 and
    k=10 share the first 5 cached samples. It does not change the request sent;
    it only participates in the cache key (and forces a distinct seed when the
    backend supports seeding).
    """

    temperature: float = 0.0
    max_tokens: int = 512
    top_p: float = 1.0
    seed: int | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    sample_idx: int = 0
    stop: tuple[str, ...] | None = None

    def cache_dict(self) -> dict[str, Any]:
        """Deterministic dict used to build the cache key."""
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "seed": self.seed,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
            "sample_idx": self.sample_idx,
            "stop": list(self.stop) if self.stop else None,
        }


@dataclass
class Response:
    """Normalized model output.

    ``token_logprobs`` : list of {token, logprob} for the sampled tokens, or None.
    ``raw``            : the backend's full response payload (dict) for auditing.
    ``cached``         : set by the cache layer on a hit; not persisted.
    """

    text: str
    model: str
    token_logprobs: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    cached: bool = False

    def to_record(self) -> dict[str, Any]:
        """Serializable form for the cache (excludes transient ``cached``)."""
        return {
            "text": self.text,
            "model": self.model,
            "token_logprobs": self.token_logprobs,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "raw": self.raw,
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "Response":
        r = cls(
            text=rec["text"],
            model=rec["model"],
            token_logprobs=rec.get("token_logprobs"),
            finish_reason=rec.get("finish_reason"),
            usage=rec.get("usage", {}),
            raw=rec.get("raw", {}),
        )
        r.cached = True
        return r


@runtime_checkable
class ModelClient(Protocol):
    """What every backend adapter implements."""

    name: str
    model: str
    has_logprobs: bool

    def complete(self, prompt: str, params: GenerationParams) -> Response:
        """Single completion for ``prompt`` under ``params``."""
        ...
