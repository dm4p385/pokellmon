"""Verify H5: AUTO, runner log, manifest, replay, memory save/load and hooks.

All emulator work uses ``Emu(strict=True)``. Every run and its log live under
the gitignored ``states/runner_check/``. The summary is written to
``spike/runner_check.txt`` and the last line is ``H5 runner: PASS``.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.plan import ADVISORY, Plan, Subgoal  # noqa: E402
from pokellmon.policy import (ExplodingPolicy, ReplayPolicy,  # noqa: E402
                              ScriptedPolicy)
from pokellmon.progress import progress_events  # noqa: E402
from pokellmon.prompts import GOAL, PROMPT_VERSION  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
RUN_DIR = STATES / "runner_check"
OUT = ROOT / "spike/runner_check.txt"
SCENARIO_CALLS = (
    ["walk_to_map('Viridian City Mart')"]
    + ["advance()"] * 13
    + ["walk_to_map('Viridian City')", "walk_to_map('Route 1')",
       "walk_to(13, 35)", "walk_to_map('Viridian City')"]
)
SCENARIO_SPLIT = 6
STEP_FIELDS = {"step", "frame", "situation", "auto", "policy", "prompt_version",
               "prompt_tokens", "obs_hash", "call", "result", "latency_ms",
               "tokens_out", "planner_called", "planner_trigger",
               "planner_reasons", "stalled", "plan_hash"}
COMPARE_FIELDS = ("step", "frame", "situation", "auto", "call", "result",
                  "prompt_version", "stalled", "tokens_out", "raw")


def scenario_plan() -> Plan:
    return Plan(
        goal=GOAL,
        strategy="Deliver OAK'S PARCEL in PALLET TOWN and keep the party healthy.",
        subgoals=[Subgoal("Get OAK'S PARCEL", "have_item", "OAK'S PARCEL"),
                  Subgoal("Catch a Pidgey", ADVISORY)],
        steps=["Enter the Mart.", "Deliver the parcel.",
               "Explore north."])


def config(name: str, max_steps: int | None = None) -> RunConfig:
    # 0.10 runs free movement through the harness executor, so a scripted call
    # list is never consumed; bound the scenario or it never stops.
    return RunConfig(policy_name=name,
                     max_steps=max_steps if max_steps is not None else 60,
                     store_prompts=True, max_model_calls=50,
                     max_tokens=500_000)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def base_state(**overrides) -> dict:
    state = {
        "map_group": 3, "map_num": 19, "map_name": "Route 1",
        "x": 13, "y": 39, "in_battle": False,
        "badges": [False] * 8,
        "bag": {"items": [], "key_items": [], "poke_balls": [],
                "tm_hm": [], "berries": []},
        "party": [{"name": "BULBASAUR", "level": 6, "hp": 23, "max_hp": 23}],
    }
    state.update(overrides)
    return state


class TargetPolicy(ScriptedPolicy):
    """Old scripted calls with the 0.9 single-target planner replies."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__(calls)
        self.specs = [
            {"label": "Route 1", "kind": "place", "tile": None,
             "direction": None, "frontier": [], "place": "Route 1",
             "intent": "leave Viridian and head north"},
            # The "new text" call after the parcel keeps the same target.
            {"label": "Route 1", "kind": "place", "tile": None,
             "direction": None, "frontier": [], "place": "Route 1",
             "intent": "leave Viridian and head north"},
            {"label": "Viridian City", "kind": "place", "tile": None,
             "direction": None, "frontier": [], "place": "Viridian City",
             "intent": "return to Viridian"},
        ]

    def plan(self, obs):
        return self.specs.pop(0) if self.specs else None


def run_scenario(emu: Emu, name: str, max_steps: int | None = None,
                 hook=None) -> tuple[Runner, dict]:
    policy = TargetPolicy(SCENARIO_CALLS)
    runner = Runner(emu, policy, config(name, max_steps=max_steps),
                    log_path=RUN_DIR / f"{name}.jsonl",
                    manifest_path=RUN_DIR / f"{name}_manifest.json",
                    events_path=RUN_DIR / f"{name}_events.jsonl",
                    frame_hook=hook)
    runner.load_start("route_06_viridian")
    summary = runner.run()
    return runner, summary


def check_auto(emu: Emu) -> bool:
    runner = Runner(emu, ExplodingPolicy(),
                    RunConfig(policy_name="exploding", max_steps=1,
                              store_prompts=False),
                    log_path=RUN_DIR / "auto.jsonl",
                    initial_plan=Plan())
    runner.load_start("sign_open")
    summary = runner.run()
    row = runner.rows[0]
    ok = (summary["steps"] == 1 and summary["auto_steps"] == 1
          and summary["model_calls"] == 0 and row["auto"] is True
          and row["situation"] == "dialogue" and row["call"] == "advance()"
          and "advanced dialogue -> free" in row["result"])
    print(f"auto: steps={summary['steps']} auto={summary['auto_steps']} "
          f"model_calls={summary['model_calls']} row={row['situation']}/"
          f"{row['call']}/{row['result']!r} ok={ok}")
    return ok


def check_run(emu: Emu) -> tuple[bool, dict, list[dict]]:
    runner, summary = run_scenario(emu, "scenario")
    rows = read_rows(RUN_DIR / "scenario.jsonl")
    events = read_rows(RUN_DIR / "scenario_events.jsonl")
    manifest = json.loads((RUN_DIR / "scenario_manifest.json").read_text())
    missing = [field for row in rows for field in STEP_FIELDS if field not in row]
    progress_types = {event["type"] for row in rows for event in row["progress"]}
    parcel = any(event["type"] == "new_item"
                 and event["item"] == "OAK'S PARCEL"
                 for row in rows for event in row["progress"])
    auto_rows = sum(1 for row in rows if row["auto"])
    planner_calls = sum(1 for row in rows if row["planner_called"])
    trigger_rows = {row["step"]: row for row in rows
                    if row["planner_called"]}
    manifest_ok = (
        manifest["prompt_version"] == PROMPT_VERSION
        and manifest["harness_commit"] not in ("", "unknown")
        and manifest["seed"] == 0
        and manifest["start_ram_hash"] == runner.start_ram_hash
        and len(manifest["start_state_sha256"]) == 64
        and set(manifest["budget"]) == {"max_model_calls", "max_tokens",
                                        "max_steps", "max_seconds"}
        and manifest["endpoint"] == ""
        and manifest["prompt_version"] == PROMPT_VERSION
        and "loop_check" in manifest)
    manifest_ok = manifest_ok and manifest.get("initial_plan") is None
    events_ok = bool(len(events) == len(rows) and events[-1]["world_grid"]
                     and events[-1]["journal"])
    triggers_ok = (
        planner_calls == summary["replans"]
        and planner_calls >= 1
        and any(row["planner_trigger"] == "start" for row in
                trigger_rows.values())
        and any(row["planner_trigger"] == "target done"
                for row in trigger_rows.values())
        and not summary["stalled"])
    ok = (summary["steps"] == 18 and auto_rows == 13
          and summary["model_calls"] == 0
          and summary["model_calls_needed"] == 5 + summary["planner_calls"]
          and summary["tokens_in"] == 0 and summary["tokens_out"] == 0
          and summary["rendered_prompts"] == 5 + summary["planner_calls"]
          and summary["rendered_prompt_tokens"] > 0
          and triggers_ok
          and summary["final_map"] == "Viridian City"
          and summary["final_position"] == [25, 39]
          and not missing and parcel
          and {"new_map", "new_item", "new_journal"} <= progress_types
          and manifest_ok and events_ok)
    print(f"run: steps={summary['steps']} auto={auto_rows} "
          f"model_calls={summary['model_calls']} "
          f"needed={summary['model_calls_needed']} "
          f"model_tokens={summary['tokens_in']}/{summary['tokens_out']} "
          f"rendered_prompts={summary['rendered_prompts']} "
          f"rendered_tokens={summary['rendered_prompt_tokens']} "
          f"replans={summary['replans']} stalled={summary['stalled']} "
          f"map={summary['final_map']} pos={summary['final_position']} "
          f"hash={summary['final_ram_hash'][:16]}")
    print(f"run fields missing={missing} progress={sorted(progress_types)} "
          f"manifest={manifest_ok} events={events_ok} triggers={triggers_ok} "
          f"ok={ok}")
    return ok, summary, rows


def compare(left: list[dict], right: list[dict]) -> tuple[int, list[str]]:
    if len(left) != len(right):
        return 0, [f"row count {len(left)} != {len(right)}"]
    mismatches = []
    for first, second in zip(left, right):
        for field in COMPARE_FIELDS:
            if first.get(field) != second.get(field):
                mismatches.append(f"step {first['step']} {field}")
    return len(left), mismatches[:10]


def check_replay(emu: Emu, summary: dict, rows: list[dict]) -> bool:
    manifest = json.loads((RUN_DIR / "scenario_manifest.json").read_text())
    plan = (Plan.from_dict(manifest["initial_plan"])
            if manifest.get("initial_plan") else Plan())
    runner = Runner(emu, ReplayPolicy(rows, plan), config("replay"),
                    log_path=RUN_DIR / "replay.jsonl",
                    manifest_path=RUN_DIR / "replay_manifest.json",
                    initial_plan=plan)
    runner.load_start("route_06_viridian")
    replay_summary = runner.run()
    replay_rows = read_rows(RUN_DIR / "replay.jsonl")
    compared, mismatches = compare(replay_rows, rows)
    ok = (replay_summary["final_ram_hash"] == summary["final_ram_hash"]
          and not mismatches and compared == len(rows))
    print(f"replay: rows={compared} hash={replay_summary['final_ram_hash'][:16]} "
          f"match={replay_summary['final_ram_hash'] == summary['final_ram_hash']} "
          f"mismatches={mismatches} ok={ok}")
    return ok


def check_memory(emu: Emu, full_rows: list[dict], summary: dict) -> bool:
    part, part_summary = run_scenario(emu, "part", max_steps=SCENARIO_SPLIT)
    saved = part.save_memory(RUN_DIR / "memory")
    # 0.9 runs carry targets, not plans; seed a plan to test the legacy loader.
    memory_path = RUN_DIR / "memory.json"
    memory_json = json.loads(memory_path.read_text())
    if not memory_json.get("plan"):
        memory_json["plan"] = scenario_plan().to_dict()
        memory_path.write_text(json.dumps(memory_json, indent=2,
                                          sort_keys=True))
    plan = scenario_plan()
    resumed = Runner(emu, ScriptedPolicy(SCENARIO_CALLS, plan),
                     config("resume"),
                     log_path=RUN_DIR / "resume.jsonl",
                     manifest_path=RUN_DIR / "resume_manifest.json",
                     initial_plan=plan)
    memory = resumed.load_memory(RUN_DIR / "memory")
    resume_summary = resumed.run()
    resume_rows = read_rows(RUN_DIR / "resume.jsonl")
    continued = full_rows[SCENARIO_SPLIT:]
    compared, mismatches = compare(resume_rows, continued)
    advisory = next(subgoal for subgoal in resumed.plan.subgoals
                    if subgoal.check == ADVISORY)
    load_ok = (memory["step"] == SCENARIO_SPLIT
               and resumed.plan.strategy.startswith("Deliver OAK'S PARCEL")
               and len(resumed.plan.steps) == 3
               and advisory.done is False
               and not advisory.render().startswith("[done]"))
    ok = (part_summary["stop_reason"] == "max steps"
          and resume_summary["final_ram_hash"] == summary["final_ram_hash"]
          and not mismatches and compared == len(continued) and load_ok)
    print(f"memory: saved={saved['memory_sha256'][:16]} step={memory['step']} "
          f"continued={compared} mismatches={mismatches} "
          f"hash={resume_summary['final_ram_hash'][:16]} load={load_ok} ok={ok}")

    # Status survival and advisory-on-load on the finished memory.
    end, _ = run_scenario(emu, "end_state")
    end.save_memory(RUN_DIR / "memory_end")
    memory_json = json.loads((RUN_DIR / "memory_end.json").read_text())
    if not memory_json.get("plan"):
        memory_json["plan"] = scenario_plan().to_dict()
        for item in memory_json["plan"]["subgoals"]:
            if item.get("check") == "have_item":
                item["done"] = True
    memory_json["plan"]["subgoals"].append(
        {"text": "Try the west exit", "check": ADVISORY, "done": True})
    (RUN_DIR / "memory_end.json").write_text(json.dumps(memory_json, indent=2,
                                                        sort_keys=True))
    check = Runner(emu, ScriptedPolicy([], scenario_plan()), config("load"),
                   initial_plan=scenario_plan())
    check.load_memory(RUN_DIR / "memory_end")
    hard = next(subgoal for subgoal in check.plan.subgoals
                if subgoal.check == "have_item")
    loaded_advisory = next(subgoal for subgoal in check.plan.subgoals
                           if subgoal.text == "Try the west exit")
    status_ok = (hard.done is True
                 and loaded_advisory.done is False
                 and loaded_advisory.render().startswith("[advisory]"))
    ok = ok and status_ok
    print(f"memory status: hard done={hard.done} advisory "
          f"done={loaded_advisory.done} ok={status_ok}")
    return ok


def check_progress_events() -> bool:
    print("progress events (unit):")
    cases = []
    before = base_state()
    after = base_state(map_group=2, map_num=0, map_name="Viridian City")
    events = progress_events(before, after, visited_before={(3, 19)},
                             visited_after={(3, 19), (2, 0)})
    cases.append(("new map", "new_map", events))
    events = progress_events(before, base_state(badges=[True] + [False] * 7))
    cases.append(("new badge", "new_badge", events))
    bag = {"items": [{"item": 1, "name": "POTION", "quantity": 1}],
           "key_items": [], "poke_balls": [], "tm_hm": [], "berries": []}
    events = progress_events(before, base_state(bag=bag))
    cases.append(("new item", "new_item", events))
    events = progress_events(before, before,
                             new_entries=[{"map": "Route 1", "text": "Hello"}])
    cases.append(("new journal", "new_journal", events))
    fight_before = base_state(in_battle=True,
                              battle={"enemy": {"name": "PIDGEY"}})
    events = progress_events(fight_before, base_state())
    cases.append(("battle won", "battle_result", events))
    lost = base_state(party=[{"name": "BULBASAUR", "level": 6, "hp": 0,
                              "max_hp": 23}])
    events = progress_events(fight_before, lost)
    cases.append(("battle lost", "battle_result", events))
    damaged = base_state(party=[{"name": "BULBASAUR", "level": 6, "hp": 15,
                                 "max_hp": 23}])
    events = progress_events(before, damaged)
    cases.append(("hp change", "hp_change", events))
    levelled = base_state(party=[{"name": "BULBASAUR", "level": 7, "hp": 23,
                                  "max_hp": 25}])
    events = progress_events(before, levelled)
    cases.append(("level change", "level_change", events))
    ok = True
    for label, wanted, events in cases:
        found = next((event for event in events if event["type"] == wanted), None)
        good = found is not None
        ok = ok and good
        print(f"  {label:16} -> {found} ok={good}")
    # The game's own outcome wins over HP: the rival battle in Oak's lab heals
    # the party after a loss (deepseek_flash_v030 step 243 logged "won").
    for label, code, wanted in (("healed loss", 2, "lost"), ("won", 1, "won"),
                                ("ran", 4, "ran"), ("caught", 7, "caught")):
        events = progress_events(fight_before, base_state(battle_outcome=code))
        found = next((event["result"] for event in events
                      if event["type"] == "battle_result"), None)
        good = found == wanted
        ok = ok and good
        print(f"  outcome {label:11} -> {found} ok={good}")
    return ok


def check_frame_hook(emu: Emu, summary: dict) -> bool:
    calls = []
    _, hooked = run_scenario(emu, "hooked",
                             hook=lambda frame: calls.append(frame))
    emu.frame_hook = None
    consecutive = bool(calls) and calls[-1] - calls[0] + 1 == len(calls)
    hook_ok = hooked["final_ram_hash"] == summary["final_ram_hash"]
    ok = hook_ok and consecutive and len(calls) > 1000
    print(f"frame hook: calls={len(calls)} consecutive={consecutive} "
          f"hash_match={hook_ok} ok={ok}")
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
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        print(f"prompt_version {PROMPT_VERSION}")
        auto_ok = check_auto(emu)
        run_ok, summary, rows = check_run(emu)
        replay_ok = check_replay(emu, summary, rows)
        memory_ok = check_memory(emu, rows, summary)
        progress_ok = check_progress_events()
        hook_ok = check_frame_hook(emu, summary)
        ok = auto_ok and run_ok and replay_ok and memory_ok and progress_ok \
            and hook_ok
        print(f"summary: {summary}")
        print(f"\nH5 runner: {'PASS' if ok else 'FAIL'}")
    OUT.write_text(buffer.getvalue())
    print(f"wrote {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
