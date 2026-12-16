"""Anthropic (Claude) backend — STUB.

Claude is the "no-logprobs" case in the roster (study A relies on it to test
verbalized + self-consistency confidence where token logprobs are unavailable).
Deferred to a later build; wiring it means implementing ``complete`` against the
Messages API and mapping the reply into a :class:`Response` with
``token_logprobs=None``. Kept here so the registry can name it today.
"""

from __future__ import annotations

from ..config import ModelSpec
from .base import GenerationParams, Response


class AnthropicClient:
    def __init__(self, spec: ModelSpec):
        self.name = spec.name
        self.model = spec.model
        self.has_logprobs = False  # Messages API exposes no token logprobs
        self._spec = spec

    def complete(self, prompt: str, params: GenerationParams) -> Response:  # noqa: ARG002
        raise NotImplementedError(
            "Anthropic backend is stubbed. Implement against the Messages API "
            "(anthropic SDK) and return Response(token_logprobs=None). "
            "Deferred to the cloud-backend build."
        )
