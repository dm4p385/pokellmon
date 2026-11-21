"""Persistent run dashboard: index every saved run and play it in place.

The dashboard is an independent process, not a child of a live run, so it
survives when a run ends. It serves:

    /              index of states/pilot runs plus the LIVE section
    /play/<tag>    an iframe with a spike/live_replay.py child for that run
    /live          an iframe with the registered live view, or "no live run"
    /api/state     the dashboard's own children and live entries, for checks

Replay children are spawned on demand, cached by tag, and never leave the
dashboard's process group on SIGINT/SIGTERM. Nothing here writes to a run: the
pilot directory is read-only to the dashboard.

    .venv/bin/python spike/dashboard.py --port 8790
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states/pilot"
LIVE = ROOT / "states/live"
REPLAY = ROOT / "spike/live_replay.py"
TAG = re.compile(r"^[A-Za-z0-9_.-]+$")
CHILDREN: dict[str, dict] = {}
LOCK = threading.Lock()


# -- run index -------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_entries(live_dir: Path = LIVE) -> list[dict]:
    entries = []
    if not live_dir.exists():
        return entries
    for path in sorted(live_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        data.setdefault("tag", path.stem)
        if data.get("finished"):
            continue
        if not _pid_alive(int(data.get("pid", 0) or 0)):
            continue
        entries.append(data)
    entries.sort(key=lambda item: item.get("started", 0), reverse=True)
    return entries


def _count_calls(rows: list[dict]) -> int:
    return sum(1 for row in rows
               if not row.get("auto") and row.get("policy") != "scripted")


def run_row(pilot: Path, tag: str) -> dict | None:
    log = pilot / f"{tag}.jsonl"
    manifest_path = pilot / f"{tag}_manifest.json"
    if not log.exists() or not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return None
    stats = {}
    stats_path = pilot / f"{tag}_stats.json"
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text())
        except (OSError, ValueError):
            stats = {}
    start_map = ""
    steps = stats.get("steps", 0)
    calls = stats.get("executor_model_calls", 0)
    highest = stats.get("highest_checkpoint", "")
    stop = stats.get("stop_reason", "")
    rows: list[dict] = []
    if not stats or not start_map:
        try:
            with log.open() as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        except (OSError, ValueError):
            rows = []
        if rows:
            start_map = rows[0].get("map", "")
            if not stats:
                steps = len(rows)
                calls = _count_calls(rows)
                highest = rows[-1].get("checkpoints", {}).get("highest", "")
                stop = ""
    if not start_map:
        start = Path(str(manifest.get("start_state", ""))).stem
        start_map = start or ""
    return {
        "tag": tag,
        "start_map": start_map,
        "prompt_version": manifest.get("prompt_version", ""),
        "steps": steps,
        "calls": calls,
        "highest": highest,
        "stop": stop,
        "mtime": log.stat().st_mtime,
        "manifest": str(manifest_path),
        "log": str(log),
        "run_seconds": stats.get("run_seconds", 0),
    }


def index_rows(pilot: Path = PILOT) -> list[dict]:
    rows = []
    if not pilot.exists():
        return rows
    for log in pilot.glob("*.jsonl"):
        row = run_row(pilot, log.stem)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda item: item["mtime"], reverse=True)
    return rows


# -- replay children -------------------------------------------------------

def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_port(start: int = 8791, limit: int = 240) -> int:
    for port in range(start, start + limit):
        if _port_free(port):
            return port
    raise RuntimeError("no free port for the replay child")


def _status(port: int, timeout: float = 1.0) -> dict | None:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/status", timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _replay_ready(port: int, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/replay/info", timeout=timeout) as reply:
            data = json.loads(reply.read().decode())
        return isinstance(data.get("steps"), int)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _wait_ready(proc: subprocess.Popen, port: int, seconds: float = 25.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        if _status(port, timeout=0.5) is not None and _replay_ready(port):
            return True
        time.sleep(0.2)
    return False


def child_for(pilot: Path, tag: str) -> dict | None:
    """Return a live replay child for the tag, spawning or respawning it."""
    with LOCK:
        entry = CHILDREN.get(tag)
        if entry is not None and entry["proc"].poll() is None:
            return entry
        row = run_row(pilot, tag)
        if row is None:
            CHILDREN.pop(tag, None)
            return None
        port = free_port()
        log_dir = LIVE if LIVE.exists() else pilot
        log_path = log_dir / f"replay-{tag}.log"
        try:
            log_file = log_path.open("ab")
        except OSError:
            log_file = subprocess.DEVNULL
        proc = subprocess.Popen(
            [sys.executable, str(REPLAY),
             "--run", str(pilot / f"{tag}.jsonl"),
             "--manifest", str(pilot / f"{tag}_manifest.json"),
             "--port", str(port), "--hold", "86400"],
            cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT)
        entry = {"proc": proc, "port": port, "tag": tag,
                 "started": time.time()}
        CHILDREN[tag] = entry
        if not _wait_ready(proc, port):
            proc.terminate()
            CHILDREN.pop(tag, None)
            return None
        return entry


def stop_children() -> None:
    with LOCK:
        for tag, entry in list(CHILDREN.items()):
            proc = entry.get("proc")
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        CHILDREN.clear()


def _shutdown(signum, frame) -> None:  # noqa: ARG001
    stop_children()
    raise SystemExit(0)


# -- pages -----------------------------------------------------------------

def page(title: str, body: str) -> bytes:
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{title}</title>
<style>
:root{{color-scheme:dark}}
body{{background:#12151a;color:#d8dee9;font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:20px}}
h1{{font-size:20px;margin:0 0 12px}} h2{{font-size:15px;margin:22px 0 8px;color:#9aa7b8}}
a{{color:#7dd3fc;text-decoration:none}} a:hover{{text-decoration:underline}}
table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #232936}}
th{{color:#8b97a8;font-weight:600;font-size:12px;text-transform:uppercase}}
tr:hover td{{background:#171b22}}
.live{{background:#18241c;border:1px solid #2c4a35;border-radius:8px;padding:10px 14px;margin-bottom:8px}}
.muted{{color:#7d8898}} code{{color:#e5c07b}}
iframe{{border:1px solid #232936;border-radius:8px;width:100%;height:calc(100vh - 110px);background:#000}}
</style></head><body>{body}</body></html>""".encode()


def index_body(pilot: Path, live_dir: Path) -> str:
    entries = live_entries(live_dir)
    if entries:
        live_html = []
        for item in entries:
            tag = item.get("tag", "?")
            port = item.get("port", "?")
            started = item.get("started", 0)
            when = time.strftime("%H:%M:%S", time.localtime(started)) if started else "?"
            live_html.append(
                f'<div class="live">LIVE <b>{tag}</b> on port {port} '
                f'(started {when}) · <a href="/live">open</a></div>')
        live = "".join(live_html)
    else:
        live = '<div class="live muted">no live run</div>'
    rows = index_rows(pilot)
    head = ("<tr><th>tag</th><th>start map</th><th>prompt</th>"
            "<th>steps</th><th>calls</th><th>checkpoint</th>"
            "<th>stop</th><th>date</th></tr>")
    body = []
    for row in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(row["mtime"]))
        stop = (row.get("stop") or "").replace("<", "&lt;")[:48]
        body.append(
            f'<tr><td><a href="/play/{row["tag"]}">{row["tag"]}</a></td>'
            f'<td>{row.get("start_map", "")}</td>'
            f'<td>{row.get("prompt_version", "")}</td>'
            f'<td>{row.get("steps", "")}</td><td>{row.get("calls", "")}</td>'
            f'<td>{row.get("highest", "")}</td><td class="muted">{stop}</td>'
            f'<td class="muted">{when}</td></tr>')
    return (f"<h1>Pokellmon runs</h1>"
            f"<h2>LIVE</h2>{live}"
            f"<h2>Saved runs ({len(rows)})</h2>"
            f"<table>{head}{''.join(body) or '<tr><td colspan=8 class=muted>no runs</td></tr>'}</table>")


def play_body(pilot: Path, tag: str) -> tuple[int, bytes]:
    if not TAG.match(tag):
        return 404, page("not found", "<h1>not found</h1>")
    entry = child_for(pilot, tag)
    if entry is None:
        return 404, page("no run", f"<h1>no playable run {tag}</h1>"
                                  '<p><a href="/">back</a></p>')
    url = f"http://127.0.0.1:{entry['port']}/"
    body = (f'<h1>replay: {tag}</h1>'
            f'<p><a href="/">&larr; all runs</a> · '
            f'<a href="{url}" target="_blank">open standalone</a></p>'
            f'<iframe src="{url}" title="replay {tag}"></iframe>')
    return 200, page(f"replay {tag}", body)


def live_body(live_dir: Path) -> tuple[int, bytes]:
    entries = live_entries(live_dir)
    if not entries:
        return 200, page("live", '<h1>live run</h1>'
                                 '<div class="live muted">no live run</div>'
                                 '<p><a href="/">&larr; all runs</a></p>')
    item = entries[0]
    url = f"http://127.0.0.1:{item.get('port')}/"
    body = (f'<h1>live: {item.get("tag", "")}</h1>'
            f'<p><a href="/">&larr; all runs</a> · '
            f'<a href="{url}" target="_blank">open standalone</a></p>'
            f'<iframe src="{url}" title="live"></iframe>')
    return 200, page("live", body)


# -- server ----------------------------------------------------------------

class Dashboard:
    def __init__(self, host: str, port: int, pilot: Path,
                 live_dir: Path) -> None:
        self.pilot = pilot
        self.live_dir = live_dir
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    status, body = 200, page(
                        "Pokellmon runs",
                        index_body(dashboard.pilot, dashboard.live_dir))
                elif path.startswith("/play/"):
                    status, body = play_body(dashboard.pilot,
                                             path[len("/play/"):])
                elif path == "/live":
                    status, body = live_body(dashboard.live_dir)
                elif path == "/api/state":
                    status, body = 200, json.dumps({
                        "children": {tag: {"pid": entry["proc"].pid,
                                           "port": entry["port"],
                                           "alive": entry["proc"].poll() is None}
                                     for tag, entry in CHILDREN.items()},
                        "live": [{k: v for k, v in item.items()
                                  if k != "endpoint"}
                                 for item in live_entries(dashboard.live_dir)],
                    }).encode()
                    self._send(status, body, "application/json")
                    return
                else:
                    status, body = 404, page("not found", "<h1>not found</h1>")
                self._send(status, body, "text/html; charset=utf-8")

            def _send(self, status: int, body: bytes, kind: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def serve(self) -> None:
        self.server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--pilot", default=str(PILOT))
    parser.add_argument("--live", default=str(LIVE))
    parser.add_argument("--port-echo", action="store_true")
    args = parser.parse_args()
    pilot = Path(args.pilot)
    live_dir = Path(args.live)
    dashboard = Dashboard(args.host, args.port, pilot, live_dir)
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    atexit.register(stop_children)
    print(f"DASHBOARD http://{args.host}:{dashboard.port}/", flush=True)
    try:
        dashboard.serve()
    finally:
        stop_children()


if __name__ == "__main__":
    main()
