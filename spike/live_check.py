"""Verify H5 live view: server, audio, read-only view pair and replay seek.

The browser measurements (displayed FPS, dropped frames, audio latency over two
minutes) are separate evidence; this check covers the repeatable parts.

    .venv/bin/python spike/live_check.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from live_replay import ReplayControl  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.liveview import LiveView  # noqa: E402
from pokellmon.plan import Plan  # noqa: E402
from pokellmon.policy import Policy  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.policy import ExplodingPolicy  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
LIVE_DIR = STATES / "live"
OUT = ROOT / "spike/live_check.txt"
SCENARIO = STATES / "runner_check/scenario.jsonl"
MANIFEST = STATES / "runner_check/scenario_manifest.json"


def sse_first(base: str, path: str, timeout: float = 5.0) -> str:
    response = urllib.request.urlopen(base + path, timeout=timeout)
    data = b""
    while b"\n\n" not in data:
        chunk = response.read(1)
        if not chunk:
            break
        data += chunk
    response.close()
    return data.decode("utf-8", "replace")


def check_server() -> bool:
    live = LiveView(port=0).start()
    base = f"http://127.0.0.1:{live.port}"
    html = urllib.request.urlopen(base + "/", timeout=5).read()
    status = json.loads(urllib.request.urlopen(base + "/status", timeout=5).read())
    live.push_frame(7, b"\x89PNG\r\n\x1a\nlive")
    live.push_audio(7, b"\x00\x00" * 1606, 48000, 2)
    live.push_event({"step": 1, "call": "walk_to(1, 2)", "result": "ok",
                     "subgoals": [], "recent": [], "counters": {}})
    time.sleep(0.1)
    frames = sse_first(base, "/frames")
    events = sse_first(base, "/events")
    audio = sse_first(base, "/audio")
    request = urllib.request.Request(
        base + "/telemetry", data=b'{"fps": 60, "dropped": 2}',
        headers={"content-type": "application/json"}, method="POST")
    posted = urllib.request.urlopen(request, timeout=5).status
    telemetry = json.loads(
        urllib.request.urlopen(base + "/status", timeout=5).read())["telemetry"]
    ok = (b"1920px" in html and b"poke" in html
          and status["status"]["state"] == "starting"
          and '"frame": 7' in frames and '"step": 1' in events
          and '"rate": 48000' in audio and posted == 204
          and telemetry.get("fps") == 60)
    print(f"server: html={len(html)}B status={status['status']['state']} "
          f"frames={frames[:24]!r} events={events[:24]!r} "
          f"audio={audio[:24]!r} telemetry={telemetry} ok={ok}")
    live.close()
    return ok


def check_audio() -> bool:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    emu.load_state("route_00_bedroom")
    emu.step(30)
    emu.enable_audio(48000)
    chunks = []
    frames = 0
    for _ in range(60):
        emu.step(1)
        chunks.append(emu.read_audio())
        frames += 1
    pcm = b"".join(chunks)
    nonzero = any(byte for byte in pcm)
    stereo_samples = len(pcm) // 4
    measured = stereo_samples / (frames / 60)
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = LIVE_DIR / "audio_probe.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(pcm)
    ok = (nonzero and 46_000 <= measured <= 50_000
          and stereo_samples > 0 and wav_path.stat().st_size > 1000)
    print(f"audio: frames={frames} stereo_samples={stereo_samples} "
          f"measured_rate={measured:.0f} requested=48000 nonzero={nonzero} "
          f"wav={wav_path} bytes={wav_path.stat().st_size} ok={ok}")
    return ok


def run_auto(live=None) -> tuple[dict, LiveView | None]:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    runner = Runner(emu, ExplodingPolicy(),
                    RunConfig(policy_name="exploding", max_steps=1,
                              store_prompts=False),
                    initial_plan=Plan(), live=live)
    runner.load_start("sign_open")
    summary = runner.run()
    return summary, live


class SleepyPolicy(Policy):
    """A fake model policy that thinks for a moment."""

    name = "sleepy"
    is_model = True

    def act(self, obs) -> ToolCall:
        time.sleep(0.2)
        return ToolCall("walk_to", [6, 6])

    def plan(self, obs) -> Plan:
        return Plan()


def check_thinking() -> bool:
    results = {}
    for clock in ("run", "pause"):
        live = LiveView(port=0).start()
        emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
        runner = Runner(emu, SleepyPolicy(),
                        RunConfig(policy_name="sleepy", max_steps=1,
                                  store_prompts=False, game_clock=clock),
                        initial_plan=Plan(), live=live)
        runner.load_start("route_00_bedroom")
        summary = runner.run()
        row = runner.rows[0]
        results[clock] = {"idle": row.get("idle_frames", 0),
                          "frames": live.stats["frames"],
                          "audio": live.stats["audio_chunks"],
                          "thinking": live.status.get("thinking", None),
                          "model_calls": summary["model_calls"]}
        live.close()
    ok = (results["run"]["idle"] > 0 and results["run"]["frames"] > 0
          and results["run"]["audio"] > 0
          and results["pause"]["idle"] == 0
          and results["pause"]["frames"] == 0
          and results["run"]["thinking"] is False
          and results["pause"]["thinking"] is False
          and results["run"]["model_calls"] == 1)
    print(f"thinking clock: {results} ok={ok}")
    return ok


def check_view_pair() -> bool:
    headless, _ = run_auto()
    live = LiveView(port=0).start()
    viewed, _ = run_auto(live)
    stats = dict(live.stats)
    live.close()
    ok = (headless["final_ram_hash"] == viewed["final_ram_hash"]
          and stats["frames"] > 0 and stats["audio_chunks"] > 0)
    print(f"view pair: headless={headless['final_ram_hash'][:16]} "
          f"live={viewed['final_ram_hash'][:16]} frames={stats['frames']} "
          f"audio={stats['audio_chunks']} ok={ok}")
    return ok


def check_replay() -> bool:
    if not SCENARIO.exists() or not MANIFEST.exists():
        print("replay: missing scenario log or manifest")
        return False
    rows = [json.loads(line) for line in SCENARIO.read_text().splitlines()
            if line]
    manifest = json.loads(MANIFEST.read_text())
    live = LiveView(port=0).start()
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    control = ReplayControl(emu, rows, manifest, live)
    live.control = control
    info = control.info()

    target = next((index for index, row in enumerate(rows)
                   if not row.get("auto") and row.get("prompt")), 0)
    event = control.seek(target)
    prompt_ok = bool(event["prompt"]) and bool(event["raw"])
    control.seek(len(rows) - 1)
    final_hash = emu.ram_hash()
    expected = manifest.get("summary", {}).get("final_ram_hash")
    info_ok = info["steps"] == len(rows) and "errors" in info["filters"]
    hash_ok = final_hash == expected
    ok = prompt_ok and info_ok and hash_ok
    print(f"replay: steps={info['steps']} target={target} "
          f"call={rows[target]['call']} prompt={len(event['prompt'])}B "
          f"raw={event['raw']!r} final_hash={final_hash[:16]} "
          f"expected={str(expected)[:16]} filters="
          f"{ {k: len(v) for k, v in info['filters'].items()} } "
          f"prompt_ok={prompt_ok} hash_ok={hash_ok} ok={ok}")
    live.close()
    return ok


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        server_ok = check_server()
        audio_ok = check_audio()
        pair_ok = check_view_pair()
        thinking_ok = check_thinking()
        replay_ok = check_replay()
        ok = server_ok and audio_ok and pair_ok and thinking_ok and replay_ok
        print(f"\nH5 live: {'PASS' if ok else 'FAIL'}")
    OUT.write_text(buffer.getvalue())
    print(f"wrote {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
