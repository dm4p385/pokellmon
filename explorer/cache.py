"""JSON cache for verified timelines and other slow results.

Keys are path parts; values land in states/explorer/cache/<parts>.json.
Bump CACHE_VERSION when the schema or an adapter's output changes.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from typing import Callable

from .paths import CACHE

CACHE_VERSION = 1
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _path(parts: tuple[str, ...]):
    safe = [str(p).replace("/", "_") for p in parts]
    return CACHE / f"v{CACHE_VERSION}" / os.path.join(*safe[:-1]) / f"{safe[-1]}.json" if len(safe) > 1 \
        else CACHE / f"v{CACHE_VERSION}" / f"{safe[0]}.json"


def cached(parts: tuple[str, ...], build: Callable[[], dict], refresh: bool = False) -> dict:
    """Return the cached JSON for ``parts``, building and storing it once."""
    path = _path(parts)
    key = str(path)
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        if path.exists() and not refresh:
            with open(path) as fh:
                return json.load(fh)
        value = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(value, fh, separators=(",", ":"))
        os.replace(tmp, path)
        return value
