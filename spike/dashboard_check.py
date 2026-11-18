"""Check the persistent dashboard: index, iframe replay, live registry, cleanup.

Starts `spike/dashboard.py` on a free port against the real pilot directory
(read-only) and a temporary live registry, then proves:

- the index lists a known run;
- `/play/<tag>` returns an iframe and its replay child answers `/status`;
- `/live` says "no live run" with an empty registry, shows an entry when one
  is registered, and goes back to "no live run" when it is removed;
- stopping the dashboard kills the replay child and frees its port.

    .venv/bin/python spike/dashboard_check.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states/pilot"
DASHBOARD = ROOT / "spike/dashboard.py"


def free_port(start: int = 15000) -> int:
    for port in range(start, start + 400):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError("no free port")


def get(url: str, timeout: float = 3.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, OSError):
        return 0, b""


def wait_up(url: str, seconds: float = 15.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if get(url, timeout=0.5)[0] == 200:
            return True
        time.sleep(0.15)
    return False


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pick_tag(minimum_rows: int = 10) -> str | None:
    """A small run that actually has rows to replay."""
    tags = []
    for log in PILOT.glob("*.jsonl"):
        manifest = PILOT / f"{log.stem}_manifest.json"
        if not manifest.exists():
            continue
        try:
            rows = sum(1 for line in log.open() if line.strip())
        except OSError:
            continue
        if rows >= minimum_rows:
            tags.append((log.stat().st_size, log.stem))
    return min(tags)[1] if tags else None


def main() -> None:
    tag = pick_tag()
    if tag is None:
        print("dashboard: no saved runs with logs and manifests")
        raise SystemExit(1)
    live_dir = Path(tempfile.mkdtemp(prefix="dashboard-live-"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, str(DASHBOARD), "--port", str(port),
         "--pilot", str(PILOT), "--live", str(live_dir)],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok = True
    child_pid = 0
    child_port = 0

    def add(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:28} {'PASS' if good else 'FAIL'} {detail}")

    try:
        up = wait_up(base + "/")
        add("index up", up, base)
        status, body = get(base + "/")
        index_html = body.decode("utf-8", "replace")
        add("index lists a run", status == 200 and tag in index_html,
            f"status={status} tag={tag}")
        add("empty live section", status == 200
            and "no live run" in index_html, "")

        status, body = get(base + f"/play/{tag}", timeout=40)
        play_html = body.decode("utf-8", "replace")
        match = re.search(r'<iframe src="(http://127\.0\.0\.1:(\d+)/)"',
                          play_html)
        iframe_ok = status == 200 and match is not None
        add("play iframe", iframe_ok,
            f"status={status} src={match.group(1) if match else 'none'}")
        if match:
            child_port = int(match.group(2))
        child_status, child_body = (get(f"http://127.0.0.1:{child_port}/status")
                                    if child_port else (0, b""))
        child_json = {}
        try:
            child_json = json.loads(child_body)
        except ValueError:
            pass
        add("replay child /status", child_status == 200
            and isinstance(child_json.get("status"), dict),
            f"status={child_status} keys={sorted(child_json)[:4]}")
        _, state_body = get(base + "/api/state")
        state = json.loads(state_body or b"{}")
        child = (state.get("children") or {}).get(tag) or {}
        child_pid = int(child.get("pid", 0) or 0)
        add("dashboard tracks child", bool(child_pid)
            and bool(child.get("alive")), f"pid={child_pid}")

        status, body = get(base + "/live")
        add("live with empty registry", status == 200
            and "no live run" in body.decode("utf-8", "replace"), "")
        entry = live_dir / f"{tag}.json"
        entry.write_text(json.dumps({
            "tag": tag, "port": child_port, "started": time.time(),
            "pid": os.getpid(), "endpoint": "http://example.invalid/v1",
            "prompt_version": "0.0-check"}))
        status, body = get(base + "/live")
        live_html = body.decode("utf-8", "replace")
        add("live registered", status == 200
            and f"127.0.0.1:{child_port}" in live_html and "<iframe" in live_html,
            f"port={child_port}")
        entry.write_text(json.dumps({
            "tag": tag, "port": child_port, "started": time.time(),
            "pid": 99999999, "endpoint": "http://example.invalid/v1",
            "prompt_version": "0.0-check"}))
        status, body = get(base + "/live")
        add("dead pid hidden", status == 200
            and "no live run" in body.decode("utf-8", "replace"), "")
        entry.unlink(missing_ok=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if child_pid:
            deadline = time.time() + 5
            while pid_alive(child_pid) and time.time() < deadline:
                time.sleep(0.1)
            add("child process stopped", not pid_alive(child_pid),
                f"pid={child_pid}")
        if child_port:
            add("child port closed", get(
                f"http://127.0.0.1:{child_port}/status", timeout=0.5)[0] == 0,
                f"port={child_port}")
        add("dashboard port closed", get(base + "/", timeout=0.5)[0] == 0,
            f"port={port}")
        shutil.rmtree(live_dir, ignore_errors=True)
    print("H9 dashboard:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
