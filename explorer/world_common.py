"""Shared helpers for the world adapters: stats, wording, doc quotes."""
from __future__ import annotations

import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from . import paths

DOC = paths.ROOT / "docs" / "eval-v3.md"


@lru_cache(maxsize=1)
def head_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def rel(path) -> str:
    """Repo-relative path without following symlinks (states/ is a symlink in
    worktrees, so Path.resolve() would leave the repo)."""
    text = str(Path(path).absolute())
    root = str(paths.ROOT) + "/"
    return text[len(root):] if text.startswith(root) else text


def ref(file, rows: str | None = None, rule: str | None = None,
        commit: str | None = None, note: str | None = None) -> dict:
    out = {"file": rel(file) if not isinstance(file, str) else file}
    for key, value in (("rows", rows), ("rule", rule), ("commit", commit),
                       ("note", note)):
        if value:
            out[key] = value
    return out


def stat(value: float, n: int, unit: str, source: dict, lo: float | None = None,
         hi: float | None = None) -> dict:
    out = {"value": value, "n": n, "unit": unit, "source": source}
    if lo is not None:
        out["lo"] = lo
    if hi is not None:
        out["hi"] = hi
    return out


def wilson(k: int, n: int) -> tuple[float, float, float]:
    """(rate, lo, hi): Wilson 95% interval for a count k of n."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p, z = k / n, 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def doc_section(start: str, end: str) -> str:
    """Verbatim text of docs/eval-v3.md from ``start`` up to (not including) ``end``."""
    text = DOC.read_text()
    a = text.index(start)
    b = text.index(end, a + len(start)) if end else len(text)
    return text[a:b].strip()


def verdict(name_a: str, name_b: str, diff: float, lo: float, hi: float,
            what: str, fmt: str = "{:+.3f}") -> str:
    span = f"({fmt.format(lo)} to {fmt.format(hi)})"
    if lo > 0:
        return (f"{name_a} is ahead of {name_b} on {what}: the 95% interval "
                f"{span} excludes 0.")
    if hi < 0:
        return (f"{name_b} is ahead of {name_a} on {what}: the 95% interval "
                f"{span} excludes 0.")
    return (f"No clear difference between {name_a} and {name_b} on {what}: "
            f"the 95% interval {span} includes 0.")


def short(text: str, limit: int = 90) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit - 1] + "..."


# Bumped when this backend's output changes; part of every cache key it writes.
CV = "w3"


def signature(files) -> str:
    """A short hash of file names, sizes and mtimes (cache invalidation)."""
    import hashlib
    h = hashlib.sha1()
    for f in sorted(files, key=str):
        st = Path(f).stat()
        h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:10]


def cached_if(parts, build, keep, memory: dict | None = None, ttl: float = 120.0):
    """Like ``cache.cached`` but only writes ``build()``'s value when
    ``keep(value)``. A value that is not kept (a replay that failed
    verification, perhaps from load-dependent drift) is held in ``memory`` for
    ``ttl`` seconds so a refresh retries it instead of serving it for good."""
    import json
    import time
    from . import cache
    path = cache._path(parts)
    if path.exists():
        with open(path) as fh:
            return json.load(fh)
    key = str(path)
    if memory is not None:
        hit = memory.get(key)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
    value = build()
    if keep(value):
        cache.cached(parts, lambda: value)
    elif memory is not None:
        memory[key] = (time.monotonic(), value)
    return value


def read_cached(parts):
    """The cached JSON for ``parts`` or None."""
    import json
    from . import cache
    path = cache._path(parts)
    if path.exists():
        with open(path) as fh:
            return json.load(fh)
    return None
