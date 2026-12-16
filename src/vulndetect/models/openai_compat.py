"""OpenAI-compatible backend.

Serves LM Studio today (``base_url=http://localhost:1234/v1``) and, unchanged,
OpenAI / DeepSeek / remote vLLM later — only ``base_url`` + key differ. Uses the
Chat Completions API. LM Studio ignores the API key but the SDK requires a
non-empty string, so we fall back to ``"lm-studio"``.
"""

from __future__ import annotations

import os
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from ..config import ModelSpec, get_settings
from .base import GenerationParams, Response


class OpenAICompatClient:
    """ModelClient for any OpenAI-compatible /v1 endpoint."""

    def __init__(self, spec: ModelSpec):
        self.name = spec.name
        self.model = spec.model
        self.has_logprobs = spec.has_logprobs
        self._spec = spec

        api_key = None
        if spec.api_key_env:
            api_key = os.environ.get(spec.api_key_env)
        # LM Studio (and other local servers) accept any key; the SDK needs one.
        if not api_key:
            api_key = "lm-studio"

        settings = get_settings()
        self._client = OpenAI(
            base_url=spec.base_url,
            api_key=api_key,
            timeout=settings.request_timeout,
            max_retries=0,  # we retry ourselves via tenacity
        )

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, max=20))
    def _call(self, prompt: str, params: GenerationParams) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=params.temperature,
            max_tokens=params.max_tokens,
            top_p=params.top_p,
        )
        if params.seed is not None:
            kwargs["seed"] = params.seed
        if params.stop:
            kwargs["stop"] = list(params.stop)
        if params.logprobs and self.has_logprobs:
            kwargs["logprobs"] = True
            if params.top_logprobs is not None:
                kwargs["top_logprobs"] = params.top_logprobs
        # Per-model server-specific passthrough (e.g. disabling reasoning):
        #   [model.extra_body] in models.toml -> spec.extra
        if self._spec.extra:
            kwargs["extra_body"] = self._spec.extra
        return self._client.chat.completions.create(**kwargs)

    def complete(self, prompt: str, params: GenerationParams) -> Response:
        completion = self._call(prompt, params)
        choice = completion.choices[0]
        text = choice.message.content or ""

        token_logprobs = None
        if getattr(choice, "logprobs", None) and choice.logprobs.content:
            token_logprobs = [
                {
                    "token": t.token,
                    "logprob": t.logprob,
                    # Alternatives at this position — needed to read P(Yes) vs P(No).
                    "top": [{"token": a.token, "logprob": a.logprob}
                            for a in (t.top_logprobs or [])],
                }
                for t in choice.logprobs.content
            ]

        usage = {}
        if completion.usage:
            usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }

        return Response(
            text=text,
            model=self.model,
            token_logprobs=token_logprobs,
            finish_reason=choice.finish_reason,
            usage=usage,
            raw=completion.model_dump(),
        )
