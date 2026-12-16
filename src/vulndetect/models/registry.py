"""Model registry: name -> ModelClient, optionally cache-wrapped.

``get_client("qwen2.5-coder-3b")`` returns a ready client. By default it is
wrapped so identical (model, prompt, params) calls hit the SQLite cache instead
of the network — the budget guard. Pass ``use_cache=False`` for a raw backend.
"""

from __future__ import annotations

from ..config import ModelSpec, get_model_spec
from .anthropic_stub import AnthropicClient
from .base import ModelClient
from .openai_compat import OpenAICompatClient

_BACKENDS = {
    "openai_compat": OpenAICompatClient,
    "anthropic": AnthropicClient,
}


def build_backend(spec: ModelSpec) -> ModelClient:
    try:
        cls = _BACKENDS[spec.backend]
    except KeyError:
        raise ValueError(
            f"Unknown backend {spec.backend!r} for model {spec.name!r}. "
            f"Known: {', '.join(_BACKENDS)}"
        ) from None
    return cls(spec)


def get_client(name: str, use_cache: bool = True) -> ModelClient:
    spec = get_model_spec(name)
    backend = build_backend(spec)
    if not use_cache:
        return backend
    # Imported lazily to avoid a hard import cycle (cache -> models.base).
    from ..cache.store import CachingClient

    return CachingClient(backend)
