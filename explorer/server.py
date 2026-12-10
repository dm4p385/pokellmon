"""The explorer's HTTP server: JSON API plus the built web app.

    .venv/bin/python -m explorer.server [--port 8771] [--host 127.0.0.1]

Routes (all GET, all static-export friendly):
  /api/overview.json
  /api/source/<sid>.json
  /api/case/<sid>/<case_id>.json
  /api/timeline/<sid>/<case_id>/<arm>.json
  /api/compare/<sid>/<case_id>/<a>/<b>.json
  /api/world/<sid>/<version>/<seed>.json
anything else: explorer/web/dist (index.html fallback).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

from . import paths
from .adapters import NotFound, load
from .compare import compare

PROJECT = {
    "title": "pokellmon explorer",
    "blurb": [
        "A small open LLM (Qwen 3.5 9B) plays the early game of a Pokemon-style RPG through a text harness: "
        "it reads the game state as text and answers with tool calls.",
        "Training and most evals use synthetic worlds and battles that a Python simulator reproduces exactly "
        "(checked against the real game); a few evals run on Pokemon FireRed itself.",
        "Every model is compared on the same cases with reference players: a search solver (ceiling), "
        "scripted rules, a teacher LLM (SubQ) and random play. This explorer lets you replay any case step "
        "by step and check how it was scored.",
    ],
}

ADAPTERS = {}


def route(path: str):
    parts = [unquote(p) for p in path.strip("/").split("/")]
    if parts[-1].endswith(".json"):
        parts[-1] = parts[-1][:-5]
    head, rest = parts[1], parts[2:]

    def adapter(sid: str):
        if sid not in ADAPTERS:
            raise NotFound(f"unknown source {sid}")
        return ADAPTERS[sid]

    if head == "overview" and not rest:
        sources = []
        for a in ADAPTERS.values():
            try:
                sources.append(a.summary())
            except Exception as exc:  # show the broken source, do not hide it
                traceback.print_exc()
                sources.append({"id": a.sid, "title": a.title, "group": a.group, "kind": a.kind,
                                "question": f"(failed to load: {exc})", "public": a.public,
                                "n_cases": 0, "arms": []})
        return {"project": PROJECT, "sources": sources}
    if head == "source" and len(rest) == 1:
        return adapter(rest[0]).page()
    if head == "case" and len(rest) == 2:
        return adapter(rest[0]).case(rest[1])
    if head == "timeline" and len(rest) == 3:
        return adapter(rest[0]).timeline(rest[1], rest[2])
    if head == "compare" and len(rest) == 4:
        a = adapter(rest[0])
        return compare(a, rest[1], rest[2], rest[3])
    if head == "writeup" and len(rest) == 3:
        sid, case, arm = rest
        folder = paths.STATES / "writeups" / sid / arm
        md, meta = folder / f"{case}.md", folder / f"{case}.json"
        if "/" in sid + case + arm or ".." in sid + case + arm or not md.is_file():
            raise NotFound(f"no write-up for {sid}/{case}/{arm}")
        return {"markdown": md.read_text(),
                "meta": json.loads(meta.read_text()) if meta.is_file() else {}}
    if head == "world" and len(rest) == 3:
        return adapter(rest[0]).world(int(rest[1]), int(rest[2]))
    raise NotFound(path)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            try:
                body = json.dumps(route(path), separators=(",", ":")).encode()
                self._send(200, body, "application/json")
            except NotFound as exc:
                self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
            except Exception as exc:
                traceback.print_exc()
                self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(),
                           "application/json")
            return
        rel = path.lstrip("/") or "index.html"
        file = (paths.WEB_DIST / rel).resolve()
        if not str(file).startswith(str(paths.WEB_DIST.resolve())) or not file.is_file():
            file = paths.WEB_DIST / "index.html"
        if not file.is_file():
            self._send(404, b"web app not built: cd explorer/web && npm run build", "text/plain")
            return
        ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
        self._send(200, file.read_bytes(), ctype)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    ADAPTERS.update(load())
    print(f"explorer: {len(ADAPTERS)} sources: {', '.join(ADAPTERS)}")
    print(f"explorer: http://{args.host}:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
