"""Settings, paths, and model-roster loading.

Central place for filesystem layout and the roster parsed from ``models.toml``.
Downstream code reads models via :func:`load_roster` so adding a model never
touches call sites — only the TOML file.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (src/vulndetect/config.py -> repo/).
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Filesystem + runtime settings. Override via env (prefix ``VULNDETECT_``) or .env."""

    model_config = SettingsConfigDict(
        env_prefix="VULNDETECT_",
        env_file=".env",
        extra="ignore",
    )

    data_dir: Path = REPO_ROOT / "data"
    roster_file: Path = REPO_ROOT / "models.toml"

    # Default generation params (a detector wants determinism unless sampling for
    # self-consistency, which overrides temperature + n explicitly).
    default_temperature: float = 0.0
    default_max_tokens: int = 512
    request_timeout: float = 120.0

    @property
    def cache_db(self) -> Path:
        return self.data_dir / "cache.sqlite"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.raw_dir, self.processed_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


class ModelSpec(BaseModel):
    """One roster entry from models.toml."""

    name: str
    backend: str = "openai_compat"
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    has_logprobs: bool = True
    enabled: bool = True
    extra: dict = Field(default_factory=dict)


def load_roster(path: Path | None = None) -> list[ModelSpec]:
    """Parse models.toml into ModelSpec list (all entries, incl. disabled)."""
    path = path or get_settings().roster_file
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    specs = []
    for entry in raw.get("model", []):
        entry = dict(entry)
        # TOML sub-table [model.extra_body] -> spec.extra (server passthrough).
        if "extra_body" in entry:
            entry["extra"] = entry.pop("extra_body")
        specs.append(ModelSpec(**entry))
    return specs


def enabled_models(path: Path | None = None) -> list[ModelSpec]:
    return [m for m in load_roster(path) if m.enabled]


def get_model_spec(name: str, path: Path | None = None) -> ModelSpec:
    for m in load_roster(path):
        if m.name == name:
            return m
    known = ", ".join(m.name for m in load_roster(path)) or "(none)"
    raise KeyError(f"Model {name!r} not in roster. Known: {known}")
