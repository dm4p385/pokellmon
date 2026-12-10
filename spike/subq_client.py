"""SubQ over HTTP: one keep-alive connection per thread to the local opencode
server's raw generate endpoint, a disk cache, and rate-limit waits.

Replaces eval_decisions.opencode_reply for data generation. That one started
an ``opencode run`` process per call (an agent session, a system prompt, a
title call and a hedged second process after a delay); this sends one request
with only our prompt:

    POST /api/experimental/generate/text?directory=<empty folder>
    {"prompt": ..., "model": {"providerID": "opencode-go", "id": ...}}
    -> {"data": {"text": ...}}

The server runs in screen ``oc-serve`` (port 8770, Basic auth, password in
scratch/serving/oc_password, never printed). A reply is cached under
SUBQ_CACHE by sha256(model, prompt), so a rerun or a crash costs no second
call for a prompt already answered; only non-empty replies are cached. Every
reply says how it was made (``transport``), to be recorded on its row.

    .venv/bin/python spike/subq_client.py "Say OK."
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SERVER = os.environ.get("SUBQ_SERVER", "127.0.0.1:8770")
PASSWORD_FILE = Path(os.environ.get(
    "SUBQ_PASSWORD_FILE", ROOT / "scratch/serving/oc_password"))
# An empty folder: the server reads project notes (AGENTS.md) from it.
DIRECTORY = os.environ.get("SUBQ_DIRECTORY", "/private/tmp/pokellmon_oc")
MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
CACHE = Path(os.environ.get("SUBQ_CACHE", ROOT / "states/sft/subq_cache"))
TRANSPORT = "opencode-http generate/text"
REQUEST_TIMEOUT_S = 300
GIVE_UP_AFTER_S = 3600
EMPTY_RETRIES = 2
BACKOFF_S = (2, 5, 15, 30, 60)


class SubqError(RuntimeError):
    pass


def retry_after_ms(value) -> int | None:
    """The first ``retryAfterMs`` anywhere in a decoded error body."""
    if isinstance(value, dict):
        if isinstance(value.get("retryAfterMs"), (int, float)):
            return int(value["retryAfterMs"])
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = retry_after_ms(item)
            if found is not None:
                return found
    return None


class SubqClient:
    def __init__(self, cache: Path | None = CACHE, model: dict = MODEL) -> None:
        self.model = model
        self.cache = cache
        password = PASSWORD_FILE.read_text().strip()
        token = base64.b64encode(f"opencode:{password}".encode()).decode()
        self.headers = {"Authorization": f"Basic {token}",
                        "Content-Type": "application/json"}
        self.path = ("/api/experimental/generate/text?directory="
                     + quote(DIRECTORY, safe=""))
        Path(DIRECTORY).mkdir(parents=True, exist_ok=True)
        self.local = threading.local()
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "cached": 0, "rate_waits": 0,
                      "retries": 0, "seconds": 0.0}

    def key(self, prompt: str) -> str:
        return hashlib.sha256(
            f"{self.model['providerID']}/{self.model['id']}\0{prompt}"
            .encode()).hexdigest()

    def _cache_file(self, key: str) -> Path | None:
        return self.cache / key[:2] / f"{key}.json" if self.cache else None

    def _connection(self, fresh: bool = False) -> http.client.HTTPConnection:
        conn = getattr(self.local, "conn", None)
        if fresh and conn is not None:
            conn.close()
            conn = None
        if conn is None:
            host, port = SERVER.rsplit(":", 1)
            conn = http.client.HTTPConnection(host, int(port),
                                              timeout=REQUEST_TIMEOUT_S)
            self.local.conn = conn
        return conn

    def _post(self, prompt: str) -> tuple[int, dict | str]:
        body = json.dumps({"prompt": prompt, "model": self.model})
        for fresh in (False, True):
            try:
                conn = self._connection(fresh)
                conn.request("POST", self.path, body=body, headers=self.headers)
                response = conn.getresponse()
                raw = response.read().decode("utf-8", "replace")
                try:
                    return response.status, json.loads(raw)
                except ValueError:
                    return response.status, raw
            except (http.client.HTTPException, OSError):
                if fresh:
                    raise
        raise AssertionError("unreachable")

    def reply(self, prompt: str) -> dict:
        """{"text", "cached", "transport", "model", "key", "seconds",
        "attempts"}. Raises SubqError after GIVE_UP_AFTER_S of failures."""
        key = self.key(prompt)
        path = self._cache_file(key)
        model = f"{self.model['providerID']}/{self.model['id']}"
        if path is not None and path.is_file():
            record = json.loads(path.read_text())
            with self.lock:
                self.stats["cached"] += 1
            return record | {"cached": True}
        started = time.monotonic()
        attempts = empties = failures = 0
        while True:
            attempts += 1
            status, body = None, None
            try:
                status, body = self._post(prompt)
            except (http.client.HTTPException, OSError) as exc:
                body = f"{type(exc).__name__}: {exc}"
            text = (body.get("data") or {}).get("text") \
                if isinstance(body, dict) and status == 200 else None
            if isinstance(text, str) and (text.strip()
                                          or empties >= EMPTY_RETRIES):
                break
            if isinstance(text, str):
                empties += 1
                continue
            wait = retry_after_ms(body) if isinstance(body, dict) else None
            if wait is not None:
                with self.lock:
                    self.stats["rate_waits"] += 1
                pause = wait / 1000 + 1
            else:
                pause = BACKOFF_S[min(failures, len(BACKOFF_S) - 1)]
                failures += 1
                with self.lock:
                    self.stats["retries"] += 1
            if time.monotonic() - started + pause > GIVE_UP_AFTER_S:
                raise SubqError(f"no reply after {attempts} attempts: "
                                f"status {status} {str(body)[:200]}")
            time.sleep(pause)
        seconds = round(time.monotonic() - started, 2)
        record = {"text": text, "transport": TRANSPORT, "model": model,
                  "key": key, "seconds": seconds, "attempts": attempts}
        with self.lock:
            self.stats["calls"] += 1
            self.stats["seconds"] += seconds
        if path is not None and text.strip():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(record))
            os.replace(tmp, path)
        return record | {"cached": False}


def transport_of(prompt: str, client: "SubqClient | None" = None) -> str:
    """How the cached reply to ``prompt`` was made ("" = not cached): this
    client's transport, or a reply recorded from an earlier run
    (subq_cache_seed)."""
    client = client or SubqClient()
    path = client._cache_file(client.key(prompt))
    if path is None or not path.is_file():
        return ""
    return json.loads(path.read_text()).get("transport", "")


if __name__ == "__main__":
    client = SubqClient(cache=None)
    out = client.reply(sys.argv[1] if len(sys.argv) > 1 else "Say OK.")
    print(json.dumps({k: v for k, v in out.items() if k != "key"}))
