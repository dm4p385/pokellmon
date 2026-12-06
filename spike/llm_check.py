"""H8 checks: LLMPolicy client, validators and retry-free error handling.

A local fake OpenAI-compatible server records each request and replies from a
queue. The checks cover one request per decision, real token usage, malformed
and unoffered replies, the planner prompt reuse, and the runner path where a
rejection becomes the next observation's result.

    .venv/bin/python spike/llm_check.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.llm import LLMPolicy, ModelRequestError  # noqa: E402
from pokellmon.plan import Plan  # noqa: E402
from pokellmon.prompts import GOAL, PROMPT_VERSION  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
RUN_DIR = STATES / "llm"
OUT = ROOT / "spike/llm_check.txt"
KEY = "test-key-not-a-secret"

VALID_PLAN = 'set_target("D1")'
BAD_PLAN = 'set_target("ZZ9")'


class FakeServer:
    """Queue-backed stand-in for vLLM's /v1/chat/completions."""

    def __init__(self) -> None:
        self.replies: list[str] = []
        # When set, planner prompts (and their repair turns) take replies
        # from here, so a scenario need not know how many executor calls
        # the game's timing needs.
        self.planner_replies: list[str] = []
        self.statuses: list[int] = []
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                server.requests.append(body)
                server.headers.append(dict(self.headers))
                status = server.statuses.pop(0) if server.statuses else 200
                if status != 200:
                    raw = b"temporary failure"
                    self.send_response(status)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if server.planner_replies and "Trigger: " in json.dumps(body):
                    text = server.planner_replies.pop(0)
                else:
                    text = (server.replies.pop(0) if server.replies
                            else "advance()")
                payload = {
                    "choices": [{"message": {"role": "assistant",
                                             "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1234, "completion_tokens": 7},
                }
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class Check:
    def __init__(self) -> None:
        self.ok = True
        self.lines: list[str] = []

    def add(self, case: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        line = f"{case:34} {'PASS' if good else 'FAIL'} {detail}"
        print(line)
        self.lines.append(line)


def fake_obs(situation: str = "free", tools=None):
    return SimpleNamespace(
        goal=GOAL, situation=situation,
        tools=tools if tools is not None else
        ["walk_to", "walk_to_map", "interact", "face"],
        render=lambda: SimpleNamespace(text="== GOAL ==\n" + GOAL),
        render_planner=lambda trigger="start": SimpleNamespace(
            text=f"prompt_version {PROMPT_VERSION}\n\nTrigger: {trigger}"),
        known=["Visited: Pallet Town"], location="Pallet Town", journal=[],
        plan_obj=None, named=[], point_items=[
            {"label": "D1", "kind": "door", "tile": (10, 2),
             "frontier": []}])


def policy_checks(server: FakeServer, check: Check) -> None:
    policy = LLMPolicy(server.base_url, KEY, "Qwen/Qwen3.5-4B",
                       max_new_tokens=64)
    obs = fake_obs()
    server.replies = ["walk_to(12, 27)"]
    call = policy.act(obs)
    request = server.requests[-1]
    body_ok = (request["model"] == "Qwen/Qwen3.5-4B"
               and request["temperature"] == 0.0
               and request["top_p"] == 1.0
               and request["max_tokens"] == 64
               and request["messages"] == [
                   {"role": "user", "content": obs.render().text}]
               and request.get("chat_template_kwargs")
               == {"enable_thinking": False})
    auth_ok = server.headers[-1].get("Authorization") == f"Bearer {KEY}"
    sent = {key.lower(): value for key, value in server.headers[-1].items()}
    tunnel_ok = sent.get("ngrok-skip-browser-warning") == "true"
    check.add("valid call and request body",
              call.render() == "walk_to(12, 27)" and body_ok and auth_ok
              and tunnel_ok,
              f"call={call.render()} body={body_ok} auth={auth_ok} "
              f"ngrok={tunnel_ok}")
    sampler = LLMPolicy(server.base_url, KEY, "Qwen/Qwen3.5-4B",
                        temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
                        presence_penalty=1.5, repetition_penalty=1.0,
                        seed=3, max_new_tokens=64)
    server.replies = ["walk_to(12, 27)"]
    sampler.act(obs)
    sampler_body = server.requests[-1]
    wanted = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
              "presence_penalty": 1.5, "repetition_penalty": 1.0, "seed": 3}
    sampler_ok = all(sampler_body.get(name) == value
                     for name, value in wanted.items())
    check.add("sampler params in body", sampler_ok,
              f"body={ {name: sampler_body.get(name) for name in wanted} }")
    check.add("real usage tokens", policy.last_tokens_in == 1234
              and policy.last_tokens_out == 7,
              f"in={policy.last_tokens_in} out={policy.last_tokens_out}")
    check.add("one request per decision", policy.requests_made == 1,
              f"requests={policy.requests_made}")

    server.replies = ["I will walk north to the exit."]
    call = policy.act(obs)
    check.add("malformed reply rejected without retry",
              call.name == "invalid" and policy.rejected.startswith("error:")
              and policy.requests_made == 2
              and policy.last_raw == "I will walk north to the exit.",
              f"call={call.render()} rejected={policy.rejected!r} "
              f"requests={policy.requests_made}")

    server.replies = ["fight(1)"]
    call = policy.act(obs)
    check.add("unoffered tool rejected",
              call.name == "invalid" and "not offered" in policy.rejected,
              f"rejected={policy.rejected!r}")

    server.replies = ['walk_to_map("Player\'s house 1F")']
    call = policy.act(obs)
    hidden_ok = (call.name == "invalid"
                 and "has not been named" in policy.rejected)
    obs.known = ["Visited: Pallet Town, Player's house 1F"]
    server.replies = ['walk_to_map("Player\'s house 1F")']
    call = policy.act(obs)
    named_ok = (call.render() == 'walk_to_map("Player\'s house 1F")'
                and policy.rejected == "")
    check.add("walk_to_map name gate", hidden_ok and named_ok,
              f"hidden={hidden_ok} rejected={policy.rejected!r} "
              f"named={named_ok} call={call.render()}")

    server.replies = [VALID_PLAN]
    target = policy.plan(fake_obs())
    check.add("valid planner reply",
              isinstance(target, dict)
              and target.get("target", {}).get("label") == "D1"
              and policy.rejected == "", f"target={target}")

    server.replies = [BAD_PLAN, BAD_PLAN]
    target = policy.plan(fake_obs())
    check.add("invalid planner adopts no target",
              target is None and policy.rejected.startswith("error:")
              and policy.last_raw == BAD_PLAN,
              f"target={target} rejected={policy.rejected!r}")

    server.replies = [BAD_PLAN, VALID_PLAN]
    repaired = policy.plan(fake_obs())
    check.add("planner repair turn",
              isinstance(repaired, dict) and policy.rejected == ""
              and getattr(policy, "last_repaired", False),
              f"repaired={getattr(policy, 'last_repaired', False)} "
              f"target={repaired}")

    bad = LLMPolicy("http://127.0.0.1:1/v1", KEY, "m", timeout=2)
    try:
        bad.act(fake_obs())
    except ModelRequestError as exc:
        error_ok = "failed" in str(exc) or "HTTP" in str(exc)
    else:
        error_ok = False
    check.add("transport error is not retried", error_ok
              and bad.requests_made == 1,
              f"requests={bad.requests_made}")


def transport_retry(server: FakeServer, check: Check) -> None:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from live_llm import TunnelPolicy
    server.statuses = [503]
    policy = TunnelPolicy(server.base_url, KEY, "m", timeout=5)
    reply = policy._chat("Reply with the single word: ready.")
    check.add("503 is retried once", reply.strip() != ""
              and policy.last_attempts == 2,
              f"attempts={policy.last_attempts}")


def runner_check(server: FakeServer, check: Check) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy = LLMPolicy(server.base_url, KEY, "Qwen/Qwen3.5-4B",
                       max_new_tokens=64)
    # Planner sets D1, the executor enters it (target done), then the next
    # planner reply is rejected twice. The walk may stop at the stairs'
    # notice first (game timing), so the executor may need a second go_to.
    server.planner_replies = [VALID_PLAN, "definitely not a tool call",
                              "advance()"]
    server.replies = ['go_to("D1")', 'go_to("D1")']
    runner = Runner(
        emu, policy,
        RunConfig(policy_name="llm", store_prompts=True, max_steps=4,
                  model="Qwen/Qwen3.5-4B", max_seconds=120,
                  endpoint=server.base_url,
                  sampling={"temperature": 0.0, "top_p": 1.0,
                            "max_new_tokens": 64}),
        log_path=RUN_DIR / "fake_run.jsonl",
        manifest_path=RUN_DIR / "fake_run_manifest.json")
    runner.load_start("bedroom")
    summary = runner.run()
    rows = [json.loads(line) for line in
            (RUN_DIR / "fake_run.jsonl").read_text().splitlines() if line]
    first = rows[0] if rows else {}
    second = next((row for row in rows[1:] if row.get("planner_called")), {})
    check.add("runner logs a rejected planner reply",
              second.get("planner_called") is True
              and str(second.get("planner_rejected", "")).startswith("error:")
              and second.get("planner_first_raw")
              == "definitely not a tool call"
              and second.get("planner_raw") == "advance()",
              f"rejected={second.get('planner_rejected')!r} "
              f"raw={second.get('planner_raw')!r}")
    check.add("runner uses server token usage",
              summary["tokens_in"] == 1234 * summary["model_calls"]
              and summary["tokens_out"] == 7 * summary["model_calls"],
              f"tokens_in={summary['tokens_in']} "
              f"tokens_out={summary['tokens_out']}")
    check.add("runner replays the rendered planner prompt",
              bool(first.get("planner_prompt", "").startswith(
                  "prompt_version " + PROMPT_VERSION))
              and "Trigger: start" in first.get("planner_prompt", "")
              and first.get("planner_tokens_in") == 1234,
              f"tokens_in={first.get('planner_tokens_in')}")
    manifest = json.loads((RUN_DIR / "fake_run_manifest.json").read_text())
    check.add("manifest endpoint and safety cap",
              manifest.get("endpoint") == server.base_url
              and manifest["budget"].get("max_seconds") == 120
              and manifest.get("model") == "Qwen/Qwen3.5-4B",
              f"budget={manifest['budget']}")
    check.add("step log carries idle frames and clock",
              "idle_frames" in first and manifest.get("game_clock") == "run",
              f"idle_frames={first.get('idle_frames')} "
              f"clock={manifest.get('game_clock')}")


def main() -> None:
    server = FakeServer()
    check = Check()
    buffer = io.StringIO()

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for stream in self.streams:
                stream.write(text)
            return len(text)

        def flush(self):
            for stream in self.streams:
                stream.flush()

    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        try:
            policy_checks(server, check)
            transport_retry(server, check)
            runner_check(server, check)
        finally:
            server.close()
        print(f"\nH8 llm: {'PASS' if check.ok else 'FAIL'}")
    lines = ["H8 LLM check", ""] + check.lines + [
        "", f"H8 llm: {'PASS' if check.ok else 'FAIL'}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
