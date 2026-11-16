"""Verify H6: oracle field lists, Gate 1 and replay.

The oracle starts from states/bedroom.state through the runner. The gate run
stops when the observation reaches Viridian City. The same log is replayed and
must reach the same RAM hash. Generic rules are checked against the rendered
prompt fields; D7 scripted and no-cue raw steps are marked.

    .venv/bin/python spike/oracle_check.py
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from types import SimpleNamespace  # noqa: E402
from observation_check import RECENT, SAMPLES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.oracle import (FREE_RULES, RULES, OraclePolicy,  # noqa: E402
                              parse_party)
from pokellmon.plan import Plan  # noqa: E402
from pokellmon.policy import ReplayPolicy  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
RUN_DIR = STATES / "oracle"
OUT = ROOT / "spike/oracle_check.txt"
RENDERED_FIELDS = {
    "goal": "== GOAL ==",
    "strategy": "== STRATEGY",
    "subgoals": "== SUBGOALS ==",
    "plan": "== PLAN",
    "situation": "Situation:",
    "tools": "== TOOLS NOW ==",
    "location": "Location:",
    "position": "Location:",
    "party": "Party:",
    "bag": "Bag:",
    "badges": "Badges:",
    "local_map": "map ",
    "known": "== KNOWN ==",
    "journal": "== TEXT READ ==",
    "recent": "== RECENT ==",
    "enemy": "Enemy:",
}
COMPARE = ("step", "frame", "situation", "auto", "call", "result",
           "prompt_tokens", "obs_hash", "plan_hash", "planner_called",
           "planner_trigger", "planner_reasons", "stalled", "progress")


class Check:
    def __init__(self) -> None:
        self.ok = True
        self.lines: list[str] = []

    def add(self, case: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        line = f"{case:34} {'PASS' if good else 'FAIL'} {detail}"
        print(line)
        self.lines.append(line)


def field_check(emu: Emu, check: Check) -> None:
    prompts = []
    for name, _kind in SAMPLES:
        emu.load_state(name)
        emu.step(4)
        state = read_state(emu)
        journal = Journal()
        journal.add(state, 0)
        obs = Observation.from_state(state, WorldMemory().update(state),
                                     journal, 0, recent=RECENT)
        prompts.append(obs.render().text)
    for name, function in sorted(RULES.items()):
        fields = set(getattr(function, "fields", ()))
        source = inspect.getsource(function)
        accessed = set(re.findall(r"obs\.([a-z_]+)", source))
        declared_ok = accessed <= fields
        rendered_ok = fields <= set(RENDERED_FIELDS)
        markers_ok = all(any(RENDERED_FIELDS[field] in prompt
                             for prompt in prompts)
                         for field in fields)
        good = declared_ok and rendered_ok and markers_ok
        check.add(f"field list: {name}", good,
                  f"fields={sorted(fields)} accessed={sorted(accessed)} "
                  f"rendered={rendered_ok} markers={markers_ok}")
    plan_source = inspect.getsource(OraclePolicy.plan)
    plan_accessed = set(re.findall(r"obs\.([a-z_]+)", plan_source))
    plan_ok = plan_accessed <= {"goal"} and "== GOAL ==" in prompts[0]
    check.add("field list: plan", plan_ok,
              f"accessed={sorted(plan_accessed)} rendered={plan_ok}")
    scripted = [name for name, function in RULES.items()
                if getattr(function, "scripted", False)]
    check.add("scripted rule marks", bool(scripted),
              f"scripted={scripted}; D7 scripts are marked in the log")


def run_gate(emu: Emu) -> tuple[Runner, dict, list[dict]]:
    policy = OraclePolicy(script_intro=True, script_parcel=False,
                          stop_at_viridian=True)
    runner = Runner(
        emu, policy,
        RunConfig(policy_name="oracle", store_prompts=False,
                  max_steps=400),
        log_path=RUN_DIR / "gate.jsonl",
        manifest_path=RUN_DIR / "gate_manifest.json")
    runner.load_start("bedroom")
    plan = policy.plan(SimpleNamespace(goal=GOAL))
    plan.maps_at_plan = {MAPS[key]["name"] for key in runner.world.visited
                         if key in MAPS}
    runner.plan = plan
    runner.initial_plan = Plan.from_dict(plan.to_dict())
    summary = runner.run()
    rows = [json.loads(line) for line in
            (RUN_DIR / "gate.jsonl").read_text().splitlines() if line]
    return runner, summary, rows


def gate_check(emu: Emu, check: Check) -> tuple[dict, list[dict]]:
    runner, summary, rows = run_gate(emu)
    cp = summary["checkpoints"]
    scripted = [row for row in rows if row.get("oracle_scripted")]
    no_cue = [row for row in rows if row.get("oracle_no_cue")]
    generic = [row for row in rows if row.get("oracle_rule")
               and not row.get("oracle_scripted")]
    gate_ok = (cp["H3"] and cp["C8"] and summary["final_map"] == "Viridian City"
               and not summary["stalled"] and summary["model_calls"] == 0)
    check.add("Gate 1 Viridian through runner", gate_ok,
              f"steps={summary['steps']} final={summary['final_map']} "
              f"H3={cp['H3']} C8={cp['C8']} stalled={summary['stalled']} "
              f"hash={summary['final_ram_hash'][:16]}")
    check.add("D7 scripted steps marked", len(scripted) > 0,
              f"scripted_rows={len(scripted)} first="
              f"{scripted[0]['call'] if scripted else None}")
    check.add("no-cue steps marked", len(no_cue) >= 2,
              f"no_cue_rows={len(no_cue)} "
              f"examples={[row['call'] for row in no_cue[:3]]}")
    check.add("generic rule provenance", len(generic) > 0,
              f"generic_rows={len(generic)} rules="
              f"{sorted({row['oracle_rule'] for row in generic})}")
    return summary, rows


def replay_check(emu: Emu, summary: dict, rows: list[dict], check: Check) -> None:
    manifest = json.loads((RUN_DIR / "gate_manifest.json").read_text())
    plan = Plan.from_dict(manifest["initial_plan"])
    runner = Runner(emu, ReplayPolicy(rows, plan),
                    RunConfig(policy_name="replay", store_prompts=False),
                    log_path=RUN_DIR / "gate_replay.jsonl",
                    initial_plan=plan)
    runner.load_start("bedroom")
    replayed = runner.run()
    replay_rows = [json.loads(line) for line in
                   (RUN_DIR / "gate_replay.jsonl").read_text().splitlines()
                   if line]
    mismatches = []
    if len(replay_rows) != len(rows):
        mismatches.append(f"row count {len(replay_rows)} != {len(rows)}")
    else:
        for first, second in zip(replay_rows, rows):
            for field in COMPARE:
                if first.get(field) != second.get(field):
                    mismatches.append(f"step {first['step']} {field}")
    hash_ok = replayed["final_ram_hash"] == summary["final_ram_hash"]
    check.add("Gate 1 replay same RAM hash", hash_ok and not mismatches,
              f"rows={len(replay_rows)} hash={replayed['final_ram_hash'][:16]} "
              f"mismatches={mismatches[:5]}")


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
    check = Check()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        print(f"rules={sorted(RULES)}")
        field_check(emu, check)
        summary, rows = gate_check(emu, check)
        replay_check(emu, summary, rows, check)
        print(f"\nH6 oracle: {'PASS' if check.ok else 'FAIL'}")
    lines = ["H6 oracle check", ""] + check.lines + [
        "", f"H6 oracle: {'PASS' if check.ok else 'FAIL'}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    if not check.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
