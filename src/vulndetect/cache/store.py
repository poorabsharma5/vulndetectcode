"""SQLite response cache — the budget guard.

Key = sha256 over (model_id, prompt, generation params incl. sample_idx). A hit
returns the stored :class:`Response` with ``cached=True`` and never touches the
network, so nothing is ever computed or paid for twice, and analysis runs
replay deterministically.

The store is process-safe enough for our single-box use: WAL mode + a short
busy-timeout. Each :class:`CachingClient` opens its own connection lazily.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any

from ..config import get_settings
from ..models.base import GenerationParams, ModelClient, Response

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key         TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    params      TEXT NOT NULL,
    response    TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_responses_model ON responses(model);
"""


def cache_key(model_id: str, prompt: str, params: GenerationParams) -> str:
    """Stable sha256 over model, prompt, and canonicalized params."""
    payload = json.dumps(
        {"model": model_id, "prompt": prompt, "params": params.cache_dict()},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CacheStore:
    """Thin SQLite wrapper. One instance per DB path, thread-local connections."""

    def __init__(self, db_path: str | None = None):
        settings = get_settings()
        settings.ensure_dirs()
        self.db_path = str(db_path or settings.cache_db)
        self._local = threading.local()
        # Initialize schema once against a throwaway connection.
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def get(self, key: str) -> Response | None:
        row = self._connect().execute(
            "SELECT response FROM responses WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return Response.from_record(json.loads(row["response"]))

    def put(
        self, key: str, model_id: str, prompt: str, params: GenerationParams, resp: Response
    ) -> None:
        conn = self._connect()
        conn.execute(
            "INSERT OR REPLACE INTO responses "
            "(key, model, prompt, params, response, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                key,
                model_id,
                prompt,
                json.dumps(params.cache_dict(), sort_keys=True),
                json.dumps(resp.to_record(), ensure_ascii=False),
                time.time(),
            ),
        )
        conn.commit()

    def stats(self) -> dict[str, Any]:
        cur = self._connect().execute(
            "SELECT model, COUNT(*) AS n FROM responses GROUP BY model"
        )
        by_model = {r["model"]: r["n"] for r in cur.fetchall()}
        return {"total": sum(by_model.values()), "by_model": by_model}


# Shared default store so every CachingClient reuses one DB file + WAL.
_default_store: CacheStore | None = None


def default_store() -> CacheStore:
    global _default_store
    if _default_store is None:
        _default_store = CacheStore()
    return _default_store


class CachingClient:
    """Wraps a ModelClient so identical calls resolve from the cache.

    Presents the same :class:`ModelClient` surface, so callers cannot tell a
    cached client from a raw one.
    """

    def __init__(self, backend: ModelClient, store: CacheStore | None = None):
        self._backend = backend
        self._store = store or default_store()
        self.name = backend.name
        self.model = backend.model
        self.has_logprobs = backend.has_logprobs

    def complete(self, prompt: str, params: GenerationParams) -> Response:
        key = cache_key(self.model, prompt, params)
        hit = self._store.get(key)
        if hit is not None:
            return hit
        resp = self._backend.complete(prompt, params)
        self._store.put(key, self.model, prompt, params, resp)
        return resp
