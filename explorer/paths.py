"""Repo paths and import setup shared by the server and adapters."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATES = ROOT / "states"
CACHE = STATES / "explorer" / "cache"
PRECOMPUTED = STATES / "explorer" / "precomputed"
WEB_DIST = ROOT / "explorer" / "web" / "dist"

# The adapters replay through the existing spike/ code and the package.
for extra in (ROOT / "src", ROOT / "spike"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def rel(path: Path | str) -> str:
    """Repo-relative path for SourceRef.file."""
    p = Path(path)
    for candidate in (p, p.resolve()):  # states/ may be a symlink to another checkout
        try:
            return str(candidate.relative_to(ROOT))
        except ValueError:
            continue
    return str(path)
