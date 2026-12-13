from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def cache_key(model: str, params: dict[str, Any], prompt: str, input_text: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "params": params,
            "prompt": prompt,
            "input": input_text,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Content-addressed response cache.

    The key covers model, parameters, prompt and input, so a prompt edit is a
    guaranteed miss and an unchanged rerun is a guaranteed hit. The file backend
    is a sharded directory of JSON documents; no database is required.
    """

    def __init__(self, directory: str | Path | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.directory = Path(directory) if directory else None
        self._memory: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.stores = 0
        if self.enabled and self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)

    def key(self, model: str, params: dict[str, Any], prompt: str, input_text: str) -> str:
        return cache_key(model, params, prompt, input_text)

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        if key in self._memory:
            self.hits += 1
            return self._memory[key]
        if self.directory:
            path = self._path(key)
            if path.exists():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload = None
                if payload is not None:
                    self._memory[key] = payload
                    self.hits += 1
                    return payload
        self.misses += 1
        return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._memory[key] = payload
        self.stores += 1
        if self.directory:
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            handle, temp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump(payload, stream, sort_keys=True)
                os.replace(temp_name, path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)

    def stats(self) -> dict[str, int | bool]:
        return {
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
            "stores": self.stores,
            "entries": len(self._memory),
        }

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        return self.directory / key[:2] / f"{key}.json"
