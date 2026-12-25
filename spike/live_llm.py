"""Step 6 pilot: run one prompted model through LLMPolicy with the live view.

The endpoint and key come from the environment, never from the repo:

    POKELLMON_LLM_URL=http://127.0.0.1:8000/v1 \
    POKELLMON_LLM_KEY=... \
    POKELLMON_LLM_MODEL=Qwen/Qwen3.5-4B \
    .venv/bin/python -u spike/live_llm.py --smoke

Then drop ``--smoke`` for the pilot. The live view runs at 1x with the game
clock running while the model thinks (D16/D17). The run is buttons-only and
uses ``Emu(strict=True)``.

    .venv/bin/python -u spike/live_llm.py --smoke
    .venv/bin/python -u spike/live_llm.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.liveview import LiveView  # noqa: E402
from pokellmon.llm import LLMPolicy, ModelRequestError  # noqa: E402
from pokellmon.prompts import PROMPT_VERSION  # noqa: E402
from pokellmon.runner import Runner, RunConfig, npc_names_enabled  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT_DIR = STATES / "pilot"
LIVE_DIR = STATES / "live"


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def smoke(url: str, key: str, model: str) -> dict:
    policy = TunnelPolicy(url, key, model, max_new_tokens=16, timeout=90)
    started = time.perf_counter()
    reply = policy._chat("Reply with the single word: ready.")
    elapsed = time.perf_counter() - started
    return {"reply": reply.strip(), "latency_ms": round(elapsed * 1000, 1),
            "tokens_in": policy.last_tokens_in,
            "tokens_out": policy.last_tokens_out, "usage": policy.last_usage}


def stats(rows: list[dict], summary: dict) -> dict:
    model_rows = [row for row in rows if not row.get("auto")]
    invalid = [row for row in model_rows if row.get("call") == "invalid()"]
    latencies = [row["latency_ms"] for row in model_rows]
    planner = [row for row in rows if row.get("planner_called")]
    planner_latency = [row["planner_latency_ms"] for row in planner]
    idle = [row.get("idle_frames", 0) for row in model_rows]
    tool_errors = [row for row in model_rows
                   if str(row.get("result", "")).startswith("error:")]
    return {
        "steps": summary["steps"],
        "executor_model_calls": len(model_rows),
        "planner_calls": len(planner),
        "invalid_calls": len(invalid),
        "valid_call_rate": round(1 - len(invalid) / len(model_rows), 4)
        if model_rows else None,
        "tool_error_rate": round(len(tool_errors) / len(model_rows), 4)
        if model_rows else None,
        "latency_ms_mean": round(statistics.mean(latencies), 1)
        if latencies else None,
        "latency_ms_median": round(statistics.median(latencies), 1)
        if latencies else None,
        "latency_ms_p95": round(sorted(latencies)[
            max(0, int(0.95 * len(latencies)) - 1)], 1) if latencies else None,
        "latency_ms_max": round(max(latencies), 1) if latencies else None,
        "planner_latency_ms_mean": round(statistics.mean(planner_latency), 1)
        if planner_latency else None,
        "tokens_in": summary["tokens_in"],
        "tokens_out": summary["tokens_out"],
        "tokens_in_per_call": round(summary["tokens_in"]
                                    / max(1, len(model_rows) + len(planner)), 1),
        "tokens_out_per_call": round(summary["tokens_out"]
                                     / max(1, len(model_rows) + len(planner)), 2),
        "idle_frames_total": sum(idle),
        "idle_frames_mean": round(statistics.mean(idle), 1) if idle else 0,
        "idle_seconds_total": round(sum(idle) / 60, 1),
        "highest_checkpoint": summary["checkpoints"].get("highest"),
        "checkpoints": summary["checkpoints"],
        "game_clock": summary.get("game_clock"),
        "final_map": summary["final_map"],
        "final_position": summary["final_position"],
        "stop_reason": summary["stop_reason"],
        "run_seconds": summary["run_seconds"],
        "model": summary["model"],
        "endpoint": summary.get("endpoint"),
        "budget": summary.get("budget"),
    }


HTTP_SEE_OTHER = 303
COLD_WAIT_SECONDS = 20
COLD_WAITS = 18  # about six minutes, longer than a cold boot


class OpencodePolicy(LLMPolicy):
    """LLMPolicy whose replies come from a tool-free opencode agent.

    Each call runs `opencode run` in an empty folder (so no AGENTS.md or
    CLAUDE.md reaches the model) with an agent that has no tools and a
    one-line prompt; the harness prompt goes in as the user message, exactly
    as it does to vLLM. Validation is unchanged.
    """

    attempts = 3
    folder = Path(os.environ.get("POKELLMON_OPENCODE_DIR", "/tmp/pokellmon_oc"))
    config = {"$schema": "https://opencode.ai/config.json", "instructions": [],
              "agent": {"player": {
                  "mode": "primary",
                  "description": "Answers one game prompt, no tools",
                  "prompt": "Follow the user's message exactly.",
                  "tools": {"*": False}, "permission": {"*": "deny"}}}}

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        self.folder.mkdir(parents=True, exist_ok=True)
        # The small model (titles, summaries) is the run's own model, so a
        # free model never spends on another one (as in eval_decisions).
        (self.folder / "opencode.json").write_text(
            json.dumps(self.config | {"small_model": self.model}))
        self.requests_made += 1
        error = ""
        for _ in range(self.attempts):
            try:
                done = subprocess.run(
                    ["opencode", "run", "--standalone", "--archived",
                     "--agent", "player", "-m", self.model,
                     "--format", "json", prompt],
                    cwd=self.folder, capture_output=True, text=True,
                    timeout=self.timeout)
            except subprocess.TimeoutExpired:
                error = f"opencode timed out after {self.timeout:.0f}s"
                continue
            texts, tokens = [], {}
            for line in done.stdout.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "text":
                    texts.append(event["part"]["text"])
                elif event.get("type") == "step_finish":
                    tokens = event["part"].get("tokens") or {}
                elif event.get("type") == "error":
                    error = str(event.get("error"))[:300]
            if texts:
                self.last_tokens_in = int(tokens.get("input") or 0)
                self.last_tokens_out = int((tokens.get("output") or 0)
                                           + (tokens.get("reasoning") or 0))
                self.last_usage = tokens
                return "".join(texts)
            error = error or f"opencode gave no text: {done.stderr[-300:]}"
        raise ModelRequestError(error)


class SubqPolicy(LLMPolicy):
    """LLMPolicy answered by free SubQ over the local opencode server
    (spike/subq_client.py), uncached: the test pilot that shows what the
    harness itself allows. Never the player being measured."""

    attempts = 6

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        from subq_client import SubqClient
        if not hasattr(self, "client"):
            self.client = SubqClient(cache=None)
        self.requests_made += 1
        error = ""
        for attempt in range(self.attempts):
            try:
                text = (self.client.reply(prompt).get("text") or "").strip()
                if text:
                    return text
                error = "empty reply"
            except (OSError, http.client.HTTPException, RuntimeError) as exc:
                error = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(min(5 * 2 ** attempt, 60))
        raise ModelRequestError(f"SubQ: {error}")


class TunnelPolicy(LLMPolicy):
    """LLMPolicy with a pooled connection and retries for the free tunnel.

    Each urllib request would open a new TLS connection; the proxy in front of
    this network starts resetting that host after roughly a minute of that
    churn. One keep-alive connection avoids it. Validation is unchanged.
    """

    attempts = 8

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parts = urllib.parse.urlsplit(self.base_url)
        self._host = parts.hostname or ""
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._scheme = parts.scheme
        self._path = (parts.path.rstrip("/") or "") + "/chat/completions"
        self._conn: http.client.HTTPSConnection | None = None
        self.last_attempts = 0

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def _post(self, body: dict) -> dict:
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "ngrok-skip-browser-warning": "true",
        }
        last: Exception | None = None
        self.last_attempts = 0
        cold_waits = 0
        attempt = -1
        while attempt < self.attempts - 1:
            attempt += 1
            self.last_attempts = attempt + 1
            try:
                if self._conn is None:
                    factory = (http.client.HTTPSConnection
                               if self._scheme == "https"
                               else http.client.HTTPConnection)
                    self._conn = factory(self._host, self._port,
                                         timeout=self.timeout)
                self._conn.request("POST", self._path, body=payload,
                                   headers=headers)
                reply = self._conn.getresponse()
                data = reply.read()
                if reply.status == HTTP_SEE_OTHER and cold_waits < COLD_WAITS:
                    # Modal answers 303 while a container starts (it had
                    # scaled down or was replaced): wait for it, not a crash.
                    cold_waits += 1
                    attempt -= 1
                    self._close()
                    time.sleep(COLD_WAIT_SECONDS)
                    continue
                if reply.status >= 500:
                    raise OSError(f"HTTP {reply.status}: {data[:200]!r}")
                if reply.status != 200:
                    raise ModelRequestError(
                        f"HTTP {reply.status} from {self.base_url}: "
                        f"{data.decode('utf-8', 'replace')[:400]}")
                return json.loads(data.decode("utf-8"))
            except ModelRequestError:
                raise
            except (OSError, http.client.HTTPException, ValueError) as exc:
                last = exc
                self._close()
                if attempt == self.attempts - 1:
                    break
                time.sleep(min(2 ** attempt, 30))
        raise ModelRequestError(
            f"request to {self.base_url} failed: {last}") from last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=env("POKELLMON_LLM_URL"))
    parser.add_argument("--key", default=env("POKELLMON_LLM_KEY"))
    parser.add_argument("--model", default=env("POKELLMON_LLM_MODEL",
                                               "Qwen/Qwen3.5-4B"))
    parser.add_argument("--start", default="bedroom")
    parser.add_argument("--resume", default="",
                        help="states/resume/<name>, from save_resume_point.py")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-live", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-model-calls", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--max-tokens", type=int, default=200000)
    parser.add_argument("--max-stale-steps", type=int, default=None,
                        help="stop after this many steps with no progress")
    parser.add_argument("--loop-guard", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="press B on out-of-battle text stuck repeating "
                             "(on by default; --no-loop-guard replays old runs)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--planner-max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default="qwen_base")
    parser.add_argument("--target-fixes", action="store_true",
                        help="RunConfig.target_fixes (the final harness)")
    parser.add_argument("--facts-not-verdicts", action="store_true",
                        help="RunConfig.facts_not_verdicts")
    parser.add_argument("--show-status", action="store_true",
                        help="RunConfig.show_status")
    parser.add_argument("--field-items", action="store_true",
                        help="RunConfig.field_items (use_item planner line)")
    parser.add_argument("--show-move-types", action="store_true",
                        help="RunConfig.show_move_types")
    parser.add_argument("--fast-actions", action="store_true",
                        help="RunConfig.fast_actions (unpaced frames outside "
                             "model thinking)")
    parser.add_argument("--game-primer", action="store_true",
                        help="RunConfig.game_primer (general goal and game "
                             "knowledge block)")
    parser.add_argument("--battle-balls", action="store_true",
                        help="RunConfig.battle_balls (throw balls in wild "
                             "battles)")
    parser.add_argument("--show-catch-info", action="store_true",
                        help="RunConfig.show_catch_info (catch info lines)")
    parser.add_argument("--npc-names", action="store_true",
                        default=npc_names_enabled(),
                        help="RunConfig.npc_names (names the game has shown)")
    parser.add_argument("--talk-fixes", action="store_true",
                        help="RunConfig.talk_fixes (a finished talk ends its "
                             "target; talk_to follows a moving person)")
    parser.add_argument("--lift-on-party", action="store_true",
                        help="RunConfig.lift_on_party (a new POKeMON lifts "
                             "earlier target failures on that map)")
    parser.add_argument("--travel-memory", action="store_true",
                        help="RunConfig.travel_memory (the planner sees the "
                             "map joins the player has walked)")
    parser.add_argument("--travel", action="store_true",
                        help="RunConfig.travel (a visited place can be a "
                             "target; the harness walks the known way)")
    parser.add_argument("--own-plan", action="store_true",
                        help="RunConfig.own_plan and travel: one player with "
                             "its own plan and thinking turns")
    parser.add_argument("--shop", action="store_true",
                        help="RunConfig.shop (buy and sell at Poke Marts)")
    parser.add_argument("--think-max-new-tokens", type=int, default=12000)
    parser.add_argument("--autosave", action="store_true",
                        help="save to states/resume/<tag>_auto every 50 steps "
                             "(go on with --resume <tag>_auto)")
    parser.add_argument("--opencode", action="store_true",
                        help="--model is an opencode model, e.g. "
                             "opencode-go/deepseek-v4.1-flash")
    parser.add_argument("--subq", action="store_true",
                        help="free SubQ plays, to test the harness")
    args = parser.parse_args()
    if args.subq:
        args.url, args.model = "subq:free", "subq"
    if not args.url and not args.opencode:
        raise SystemExit("set POKELLMON_LLM_URL or pass --url")
    if args.smoke:
        print(json.dumps(smoke(args.url, args.key, args.model), indent=2))
        return

    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = PILOT_DIR / f"{args.tag}.jsonl"
    manifest_path = PILOT_DIR / f"{args.tag}_manifest.json"
    stats_path = PILOT_DIR / f"{args.tag}_stats.json"

    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy_class = (SubqPolicy if args.subq else
                    OpencodePolicy if args.opencode else TunnelPolicy)
    if args.opencode:
        args.url = args.url or f"opencode:{args.model}"
    policy = policy_class(args.url, args.key, args.model,
                       temperature=args.temperature, top_p=args.top_p,
                       top_k=args.top_k, min_p=args.min_p,
                       presence_penalty=args.presence_penalty,
                       repetition_penalty=args.repetition_penalty,
                       seed=args.seed,
                       max_new_tokens=args.max_new_tokens,
                       planner_max_new_tokens=args.planner_max_new_tokens,
                       think_max_new_tokens=args.think_max_new_tokens,
                       timeout=(600 if args.opencode else
                                900 if args.own_plan else 180))
    live = None
    live_file = LIVE_DIR / f"{args.tag}.json"
    if not args.no_live:
        live = LiveView(host="127.0.0.1", port=args.port).start()
        print(f"live view: http://127.0.0.1:{live.port}")
        try:
            LIVE_DIR.mkdir(parents=True, exist_ok=True)
            live_file.write_text(json.dumps({
                "tag": args.tag, "port": live.port, "started": time.time(),
                "pid": os.getpid(), "endpoint": args.url,
                "prompt_version": PROMPT_VERSION}))
        except OSError:
            live_file = None
    config = RunConfig(
        policy_name="llm", model=args.model,
        sampling={"temperature": args.temperature, "top_p": args.top_p,
                  "top_k": args.top_k, "min_p": args.min_p,
                  "presence_penalty": args.presence_penalty,
                  "repetition_penalty": args.repetition_penalty,
                  "seed": args.seed,
                  "max_new_tokens": args.max_new_tokens,
                  "planner_max_new_tokens": args.planner_max_new_tokens,
                  "thinking": False,
                  "chat_template_kwargs": {"enable_thinking": False}},
        max_model_calls=args.max_model_calls, max_steps=args.max_steps,
        max_seconds=args.max_seconds, max_tokens=args.max_tokens,
        store_prompts=True,
        game_clock="run", fps=60, endpoint=args.url,
        target_fixes=args.target_fixes,
        facts_not_verdicts=args.facts_not_verdicts,
        show_status=args.show_status,
        field_items=args.field_items,
        show_move_types=args.show_move_types,
        game_primer=args.game_primer,
        battle_balls=args.battle_balls,
        show_catch_info=args.show_catch_info,
        npc_names=args.npc_names,
        lift_on_party=args.lift_on_party,
        travel_memory=args.travel_memory,
        travel=args.travel or args.own_plan, own_plan=args.own_plan, shop=args.shop,
        autosave=(str(STATES / "resume" / f"{args.tag}_auto")
                  if args.autosave else ""),
        talk_fixes=args.talk_fixes,
        fast_actions=args.fast_actions,
        loop_guard=args.loop_guard, max_stale_steps=args.max_stale_steps)
    runner = Runner(emu, policy, config, log_path=log_path,
                    manifest_path=manifest_path, live=live)
    if args.resume:
        runner.load_memory(STATES / "resume" / args.resume)
        runner.config.max_steps += runner.step
    else:
        runner.load_start(args.start)
    error = None
    try:
        summary = runner.run()
    except Exception as exc:  # keep the evidence of a failed endpoint
        error = f"{type(exc).__name__}: {exc}"
        summary = runner.summary()
    finally:
        if live_file is not None:
            try:
                live_file.unlink(missing_ok=True)
            except OSError:
                pass
        if live is not None:
            live.close()
    rows = [json.loads(line) for line in log_path.read_text().splitlines()
            if line]
    summary.update({"model": args.model, "endpoint": args.url,
                    "game_clock": config.game_clock,
                    "budget": {"max_model_calls": config.max_model_calls,
                               "max_steps": config.max_steps,
                               "max_seconds": config.max_seconds,
                               "max_tokens": config.max_tokens}})
    report = stats(rows, summary)
    report["error"] = error
    report["log"] = str(log_path)
    report["manifest"] = str(manifest_path)
    stats_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"PILOT {args.tag} steps={report['steps']} "
          f"model_calls={report['executor_model_calls']} "
          f"valid={report['valid_call_rate']} "
          f"highest={report['highest_checkpoint']} "
          f"stop={report['stop_reason']} error={error}")


if __name__ == "__main__":
    main()
