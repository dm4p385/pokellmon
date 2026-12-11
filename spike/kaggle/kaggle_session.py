"""Serve the model from a Kaggle *interactive* GPU session.

Batch runs (``kaggle kernels push``, "Save & Run All") of GPU T4 x2 can sit in
Kaggle's queue for hours while interactive sessions start (Kaggle product
feedback 750694). This script opens an interactive session instead, through
the session calls in Kaggle's own SDK (``CreateKernelSession``; undocumented,
used the same way by the open-source gputty tool), then:

1. checks the session has two GPUs and the attached inputs,
2. uploads a filled ``serve_qwen.py`` and starts it in the background,
3. mirrors its log here, writes ``model_url`` once ``TUNNEL_OK`` shows,
4. runs a small command every ``--poll`` seconds so the session is never
   idle,
5. cancels the session when the stop file appears, the ``--until-screen``
   screen ends, ``--max-hours`` pass, the server dies, or on SIGTERM.

The session belongs to an existing kernel (``--kernel``), whose dataset and
kernel sources are attached. Use a CPU "holder" kernel with the same sources
(pushed with no GPU, so no batch GPU run is queued alongside).

    uv run --offline --with websocket-client python spike/kaggle/kaggle_session.py \
        --kernel <kaggle-user>/pokellmon-qwen-holder1 \
        --code scratch/serving/kaggle_boot/serve_qwen.py \
        --state scratch/serving/kaggle_boot

Secrets: the Kaggle token is read from ``~/.kaggle/access_token``; the
Jupyter URL (a credential) only goes to the 0600 state file. Nothing secret is
printed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import websocket  # websocket-client

API = "https://api.kaggle.com/v1"
REMOTE_CODE = "/kaggle/working/serve_qwen.py"
REMOTE_LOG = "/kaggle/working/serve.log"
DEFAULT_CA = Path(__file__).resolve().parents[2] / "scratch" / "serving" / "ca-bundle.crt"


def stamp(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


class Kaggle:
    def __init__(self, ca: Path):
        self.token = (Path.home() / ".kaggle" / "access_token").read_text().strip()
        self.ctx = ssl.create_default_context(cafile=str(ca))

    def call(self, service: str, method: str, body: dict) -> dict:
        request = urllib.request.Request(
            f"{API}/{service}/{method}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.token}"}, method="POST")
        with urllib.request.urlopen(request, timeout=60, context=self.ctx) as reply:
            return json.loads(reply.read() or b"{}")

    def create_session(self, slug: str, shape: str, internet: bool) -> dict:
        body = {"slug": slug, "language": "python", "kernelType": "script",
                "enableInternet": internet, "machineShape": shape}
        for attempt in range(6):
            try:
                return self.call("kernels.KernelsApiService",
                                 "CreateKernelSession", body)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:300]
                stamp(f"CreateKernelSession HTTP {error.code}: {detail}")
                if error.code not in (404, 409, 429, 503) or attempt == 5:
                    raise
                time.sleep(10)
        raise RuntimeError("unreachable")

    def wait_operation(self, op: dict, deadline_s: float) -> dict:
        started = time.time()
        while not op.get("done"):
            if time.time() - started > deadline_s:
                raise TimeoutError(f"session not ready after {deadline_s:.0f} s")
            time.sleep(5)
            op = self.call("common.OperationsService", "GetOperation",
                           {"name": op["name"]})
        if op.get("error"):
            raise RuntimeError(f"session failed: {op['error']}")
        return op

    def cancel(self, session_id: int) -> None:
        self.call("kernels.KernelsApiService", "CancelKernelSession",
                  {"kernelSessionId": session_id})


class Jupyter:
    """One kernel of the session's Jupyter server, over its websocket."""

    def __init__(self, url: str, ca: Path):
        parts = urllib.parse.urlsplit(url)
        self.base = urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))
        self.query = parts.query
        self.ctx = ssl.create_default_context(cafile=str(ca))
        self.ca = ca
        self.kernel = self._kernel()
        self.ws = None

    def _url(self, path: str) -> str:
        return f"{self.base}{path}" + (f"?{self.query}" if self.query else "")

    def _rest(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            self._url(path), method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60, context=self.ctx) as reply:
            return json.loads(reply.read() or b"{}")

    def _kernel(self) -> str:
        for attempt in range(30):
            try:
                kernels = self._rest("GET", "/api/kernels")
                if kernels:
                    return kernels[0]["id"]
                return self._rest("POST", "/api/kernels", {"name": "python3"})["id"]
            except (urllib.error.URLError, OSError) as error:
                if attempt == 29:
                    raise
                stamp("jupyter not up yet:", type(error).__name__)
                time.sleep(10)
        raise RuntimeError("unreachable")

    def _connect(self) -> None:
        ws_base = self.base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        path = f"/api/kernels/{self.kernel}/channels"
        query = "&".join(q for q in (self.query, f"session_id={uuid.uuid4().hex}") if q)
        self.ws = websocket.create_connection(
            f"{ws_base}{path}?{query}", timeout=60,
            sslopt={"ca_certs": str(self.ca)})

    def run(self, code: str, timeout: float = 120) -> tuple[str, str]:
        """Execute code in the kernel; return (stdout+stderr, error text)."""
        for attempt in range(3):
            try:
                if self.ws is None:
                    self._connect()
                return self._run(code, timeout)
            except (websocket.WebSocketException, OSError) as error:
                stamp("websocket dropped, reconnecting:", type(error).__name__)
                self.ws = None
                if attempt == 2:
                    raise
                time.sleep(5)
        raise RuntimeError("unreachable")

    def _run(self, code: str, timeout: float) -> tuple[str, str]:
        msg_id = uuid.uuid4().hex
        self.ws.send(json.dumps({
            "header": {"msg_id": msg_id, "username": "pokellmon",
                       "session": uuid.uuid4().hex, "msg_type": "execute_request",
                       "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell",
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False,
                        "stop_on_error": True}}))
        out, err, idle, replied = [], "", False, False
        started = time.time()
        while not (idle and replied):
            if time.time() - started > timeout:
                raise TimeoutError("execute timed out")
            message = json.loads(self.ws.recv())
            if message.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind = message.get("msg_type") or message["header"]["msg_type"]
            content = message.get("content", {})
            if kind == "stream":
                out.append(content.get("text", ""))
            elif kind == "error":
                err = f"{content.get('ename')}: {content.get('evalue')}"
            elif kind == "status" and content.get("execution_state") == "idle":
                idle = True
            elif kind == "execute_reply":
                replied = True
        return "".join(out), err


CHECK = """
import os, subprocess
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
print("GPUS", len([l for l in gpus.splitlines() if l.startswith("GPU ")]))
print("INPUTS", sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else [])
"""

START = """
import base64, subprocess, sys
open({code!r}, "wb").write(base64.b64decode({blob!r}))
log = open({log!r}, "ab")
proc = subprocess.Popen([sys.executable, "-u", {code!r}], stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
print("STARTED", proc.pid)
"""

TAIL = """
import os
size = os.path.getsize({log!r}) if os.path.exists({log!r}) else 0
with open({log!r}, "rb") as f:
    f.seek({offset})
    data = f.read(200000)
print("OFFSET", {offset} + len(data))
print(data.decode(errors="replace"), end="")
"""


def screen_alive(name: str) -> bool:
    listing = subprocess.run(["screen", "-ls"], capture_output=True, text=True).stdout
    return any(line.split()[0].endswith(f".{name}")
               for line in listing.splitlines() if line.strip() and "\t" in line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kernel", required=True, help="owner/slug to attach the session to")
    parser.add_argument("--code", required=True, type=Path, help="filled serve_qwen.py")
    parser.add_argument("--state", required=True, type=Path,
                        help="folder for model_url, session.json, session.log")
    parser.add_argument("--shape", default="NvidiaTeslaT4x2")
    parser.add_argument("--gpus", type=int, default=2, help="GPUs the session must have")
    parser.add_argument("--poll", type=float, default=30)
    parser.add_argument("--max-hours", type=float, default=11.5)
    parser.add_argument("--wait-hours", type=float, default=4,
                        help="how long to wait for a machine before giving up")
    parser.add_argument("--until-screen", default="",
                        help="cancel once this screen has run and ended")
    parser.add_argument("--ca", type=Path, default=DEFAULT_CA)
    args = parser.parse_args()

    kaggle = Kaggle(args.ca)
    state = args.state
    stop_file = state / "session.stop"
    (state / "model_url").unlink(missing_ok=True)
    session_id = None

    def cancel(code: int = 1) -> None:
        if session_id is not None:
            try:
                kaggle.cancel(session_id)
                stamp("session cancelled", session_id)
            except Exception as error:  # noqa: BLE001 - report and exit anyway
                stamp("CANCEL FAILED, cancel it on kaggle.com:", error)
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda *_: cancel(1))
    signal.signal(signal.SIGINT, lambda *_: cancel(1))

    stamp(f"creating interactive session on {args.kernel} ({args.shape})")
    op = kaggle.create_session(args.kernel, args.shape, internet=True)
    session_id = (op.get("metadata") or {}).get("kernelSessionId")
    stamp("session id", session_id, "- waiting for the machine")
    try:
        op = kaggle.wait_operation(op, deadline_s=args.wait_hours * 3600)
    except TimeoutError as error:
        stamp("FATAL=", error)
        cancel(1)
    session_id = session_id or (op.get("metadata") or {}).get("kernelSessionId")
    url = (op.get("response") or {}).get("jupyterUrl")
    if not url:
        stamp("FATAL=no jupyterUrl in", sorted((op.get("response") or {}).keys()))
        cancel(1)
    old = os.umask(0o077)
    (state / "session.json").write_text(json.dumps(
        {"kernel": args.kernel, "session_id": session_id, "jupyter_url": url}))
    os.umask(old)
    stamp("SESSION_UP", session_id)

    try:
        jupyter = Jupyter(url, args.ca)
        out, err = jupyter.run(CHECK)
        stamp(out.strip().replace("\n", " | "), err)
        gpus = int(next((l.split()[1] for l in out.splitlines() if l.startswith("GPUS")), 0))
        if err or gpus < args.gpus:
            stamp(f"FATAL=session has {gpus} GPUs, need {args.gpus}")
            cancel(1)
        blob = base64.b64encode(args.code.read_bytes()).decode()
        out, err = jupyter.run(START.format(code=REMOTE_CODE, blob=blob, log=REMOTE_LOG))
        stamp(out.strip(), err)
        if err:
            stamp("FATAL=could not start the server")
            cancel(1)

        offset, ready, saw_screen = 0, False, False
        started = time.time()
        while True:
            out, err = jupyter.run(TAIL.format(log=REMOTE_LOG, offset=offset))
            if err:
                stamp("tail error:", err)
            else:
                head, _, text = out.partition("\n")
                offset = int(head.split()[1])
                for line in text.splitlines():
                    print("  |", line, flush=True)
                    if line.startswith("FATAL="):
                        stamp("server reported", line)
                        cancel(1)
                    if line.startswith("MODEL_URL="):
                        model_url = line.split("=", 1)[1].strip()
                    if line.strip() == "TUNNEL_OK" and not ready:
                        old = os.umask(0o077)
                        (state / "model_url").write_text(model_url)
                        os.umask(old)
                        ready = True
                        stamp("READY", model_url)
            if stop_file.exists():
                stamp("stop file found")
                cancel(0)
            if args.until_screen:
                alive = screen_alive(args.until_screen)
                saw_screen = saw_screen or alive
                if saw_screen and not alive:
                    stamp(f"screen {args.until_screen} ended")
                    cancel(0)
            if time.time() - started > args.max_hours * 3600:
                stamp("max hours reached")
                cancel(0)
            time.sleep(args.poll)
    except SystemExit:
        raise
    except Exception as error:  # noqa: BLE001 - never leave a GPU session running
        stamp("FATAL=", type(error).__name__, str(error)[:300])
        cancel(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
