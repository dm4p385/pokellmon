"""SubQ over HTTP: pooled keep-alive connections to the local opencode server's
raw generate endpoint, a disk cache, rate-limit waits, and one hedged request
when a call is slow (SUBQ_HEDGE_S).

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

Paid route (SUBQ_BACKEND): ``opencode`` (default, the free route above),
``api`` (the paid SubQ API, OpenAI-compatible chat/completions, key in
scratch/serving/subq_api_key, base URL in scratch/serving/subq_base_url,
model id without ``-free``) or ``both`` (each call takes a free slot if one
is open, else a paid slot: SUBQ_FREE_SLOTS, SUBQ_API_SLOTS). Paid calls are
never hedged, and stop at SUBQ_API_BUDGET_USD of estimated spend, summed
across processes in scratch/serving/subq_api_spend.json (list prices,
unverified: $0.10/M input, $0.50/M output incl. reasoning, $0.01/M cached).
The cache key is the same for both routes (a rerun hits the cache whichever
route answered); each record names the route and model that made it.
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import ssl
import urllib.error
import urllib.request
import http.client
import json
import os
import queue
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
# One more identical request when none has answered in this time (0 = off).
HEDGE_S = float(os.environ.get("SUBQ_HEDGE_S", "45"))

BACKEND = os.environ.get("SUBQ_BACKEND", "opencode").strip().lower()
SERVING = ROOT / "scratch/serving"
API_TRANSPORT = "subq-api chat/completions"
API_BUDGET_USD = float(os.environ.get("SUBQ_API_BUDGET_USD", "3.0"))
API_SPEND_FILE = SERVING / "subq_api_spend.json"
FREE_SLOTS = int(os.environ.get("SUBQ_FREE_SLOTS", "6"))
API_SLOTS = int(os.environ.get("SUBQ_API_SLOTS", "8"))
USD_PER_M = {"input": 0.10, "cached": 0.01, "output": 0.50}


class SubqError(RuntimeError):
    pass


class BudgetSpent(SubqError):
    pass


def api_spend() -> dict:
    try:
        return json.loads(API_SPEND_FILE.read_text())
    except (OSError, ValueError):
        return {"usd": 0.0, "calls": 0, "input": 0, "cached": 0, "output": 0}


def _add_api_spend(usage: dict) -> float:
    """Add one call's usage to the shared spend file; returns the new total."""
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    fresh = max(0, (usage.get("prompt_tokens") or 0) - cached)
    output = usage.get("completion_tokens") or 0
    usd = (fresh * USD_PER_M["input"] + cached * USD_PER_M["cached"]
           + output * USD_PER_M["output"]) / 1e6
    API_SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(API_SPEND_FILE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        total = api_spend()
        total["usd"] = round(total["usd"] + usd, 6)
        total["calls"] += 1
        total["input"] += fresh
        total["cached"] += cached
        total["output"] += output
        tmp = API_SPEND_FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(total))
        os.replace(tmp, API_SPEND_FILE)
    return total["usd"]


def _ssl_context() -> ssl.SSLContext:
    ca = SERVING / "ca-bundle.crt"  # the proxy CA bundle (TLS proxy)
    return ssl.create_default_context(cafile=str(ca) if ca.is_file() else None)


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
        self.pool: queue.LifoQueue = queue.LifoQueue()
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "cached": 0, "rate_waits": 0,
                      "retries": 0, "hedges": 0, "seconds": 0.0,
                      "api_calls": 0}
        if BACKEND not in ("opencode", "api", "both"):
            raise SubqError(f"SUBQ_BACKEND={BACKEND!r}: opencode, api or both")
        self.free_slots = threading.Semaphore(FREE_SLOTS)
        self.api_slots = threading.Semaphore(API_SLOTS)
        if BACKEND != "opencode":
            self.api_key = (SERVING / "subq_api_key").read_text().strip()
            self.api_url = ((SERVING / "subq_base_url").read_text().strip()
                            .rstrip("/") + "/chat/completions")
            self.api_model = self.model["id"].removesuffix("-free")
            self.ssl = _ssl_context()

    def key(self, prompt: str) -> str:
        return hashlib.sha256(
            f"{self.model['providerID']}/{self.model['id']}\0{prompt}"
            .encode()).hexdigest()

    def _cache_file(self, key: str) -> Path | None:
        return self.cache / key[:2] / f"{key}.json" if self.cache else None

    def _connection(self) -> http.client.HTTPConnection:
        try:
            return self.pool.get_nowait()
        except queue.Empty:
            host, port = SERVER.rsplit(":", 1)
            return http.client.HTTPConnection(host, int(port),
                                              timeout=REQUEST_TIMEOUT_S)

    def _post_once(self, body: str) -> tuple[int, dict | str]:
        """One request on a pooled keep-alive connection (a fresh one if
        the pooled one was closed by the server)."""
        conn = self._connection()
        for fresh in (False, True):
            try:
                if fresh:
                    conn.close()
                conn.request("POST", self.path, body=body, headers=self.headers)
                response = conn.getresponse()
                raw = response.read().decode("utf-8", "replace")
                self.pool.put(conn)
                try:
                    return response.status, json.loads(raw)
                except ValueError:
                    return response.status, raw
            except (http.client.HTTPException, OSError):
                if fresh:
                    conn.close()
                    raise
        raise AssertionError("unreachable")

    def _post(self, prompt: str) -> tuple[int, dict | str]:
        """The request, hedged: if no answer comes in HEDGE_S, one more
        identical request is sent and the first answer wins. Planner calls
        have a long tail (median 13 s, 11% over 60 s taking half of all
        teacher time), not a slow average."""
        body = json.dumps({"prompt": prompt, "model": self.model})
        if not HEDGE_S:
            return self._post_once(body)
        results: queue.Queue = queue.Queue()

        def send() -> None:
            try:
                results.put((True, self._post_once(body)))
            except Exception as exc:  # noqa: BLE001 - handed to the caller
                results.put((False, exc))

        threading.Thread(target=send, daemon=True).start()
        try:
            ok, value = results.get(timeout=HEDGE_S)
        except queue.Empty:
            with self.lock:
                self.stats["hedges"] += 1
            threading.Thread(target=send, daemon=True).start()
            ok, value = results.get()
        if not ok:
            raise value
        return value

    def _post_api(self, prompt: str) -> tuple[int, dict | str]:
        """One paid call, answered in the free route's shape
        ({"data": {"text"}}). Not hedged: a second request is paid twice."""
        if api_spend()["usd"] >= API_BUDGET_USD:
            raise BudgetSpent(f"paid SubQ budget ${API_BUDGET_USD} spent")
        body = json.dumps({"model": self.api_model, "messages": [
            {"role": "user", "content": prompt}]}).encode()
        request = urllib.request.Request(self.api_url, data=body, headers={
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S,
                                        context=self.ssl) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            retry = exc.headers.get("Retry-After")
            if exc.code == 429 and retry and retry.replace(".", "").isdigit():
                return exc.code, {"retryAfterMs": float(retry) * 1000}
            return exc.code, raw
        data = json.loads(raw)
        _add_api_spend(data.get("usage") or {})
        with self.lock:
            self.stats["api_calls"] += 1
        text = ((data.get("choices") or [{}])[0].get("message") or {}) \
            .get("content")
        return status, {"data": {"text": text if isinstance(text, str) else ""}}

    def _dispatch(self, prompt: str) -> tuple[int, dict | str, str]:
        """(status, body, route) from the configured route; with ``both``,
        a free slot if one is open, else a paid one, else wait for either."""
        if BACKEND == "opencode":
            return (*self._post(prompt), "opencode")
        if BACKEND == "api":
            with self.api_slots:
                return (*self._post_api(prompt), "api")
        while True:
            if self.free_slots.acquire(blocking=False):
                try:
                    return (*self._post(prompt), "opencode")
                finally:
                    self.free_slots.release()
            if (api_spend()["usd"] < API_BUDGET_USD
                    and self.api_slots.acquire(blocking=False)):
                try:
                    return (*self._post_api(prompt), "api")
                finally:
                    self.api_slots.release()
            time.sleep(0.2)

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
            status, body, route = None, None, BACKEND
            try:
                status, body, route = self._dispatch(prompt)
            except (http.client.HTTPException, OSError, ValueError) as exc:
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
        if route == "api":
            model = f"subq-api/{self.api_model}"
        record = {"text": text,
                  "transport": API_TRANSPORT if route == "api" else TRANSPORT,
                  "model": model, "key": key, "seconds": seconds,
                  "attempts": attempts}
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
