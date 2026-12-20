"""Save a resume point from a finished live run: game state plus harness memory.

Replays the run's recorded model replies through the real runner, with the
recorded frames the game ran while the model thought, so the game and the
harness memory (world, clues, notes, objective, target history) rebuild as
they were. Every replayed step is compared with the log; any drift stops the
replay. Stops before step `--step` and writes `states/resume/<name>.state` and
`.json`, which `spike/live_llm.py --resume <name>` loads. Then it resumes from
the saved files and replays `--verify` more steps against the log, to prove
the saved memory is complete. No GPU, no network.

    .venv/bin/python spike/save_resume_point.py \
        --run qwen35_9b_v023_seed1 --step 126 --name lab_first_entry
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
PILOT = STATES / "pilot"
RESUME = STATES / "resume"
SCRATCH = STATES / "resume_replay"


class RecordedPolicy(LLMPolicy):
    """The run's own replies, in order; the game runs the recorded think frames."""

    def __init__(self, rows: list[dict], emu: Emu) -> None:
        super().__init__("recorded", "", "recorded")
        self.emu = emu
        self.plans = [(row["planner_raw"], int(row.get("planner_idle_frames") or 0))
                      for row in rows if row.get("planner_called")]
        self.acts = [(row["raw"], int(row.get("idle_frames") or 0))
                     for row in rows if not row.get("auto") and row.get("raw")]
        self.reply = ("", 0)
        self.think_frames = 0

    def plan(self, obs):
        self.reply = self.plans.pop(0)
        self.emu.step(self.reply[1])
        self.think_frames = self.reply[1]
        return super().plan(obs)

    def act(self, obs):
        self.reply = self.acts.pop(0)
        self.emu.step(self.reply[1])
        self.think_frames = self.reply[1]
        return super().act(obs)

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        # A repair retry gets the same recorded reply: the log keeps the last.
        return self.reply[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--verify", type=int, default=20)
    args = parser.parse_args()
    rows = [json.loads(line) for line in
            (PILOT / f"{args.run}.jsonl").read_text().splitlines() if line]
    manifest = json.loads((PILOT / f"{args.run}_manifest.json").read_text())
    SCRATCH.mkdir(parents=True, exist_ok=True)
    RESUME.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    config = RunConfig(policy_name="llm", max_steps=args.step,
                       max_model_calls=10_000, max_tokens=10**9,
                       max_seconds=10**6, store_prompts=False,
                       game_clock="pause", fps=60,
                       # The run's own switches, or the replay drifts.
                       target_fixes=bool(manifest.get("target_fixes")),
                       **{name: bool(value) for name, value
                          in (manifest.get("switches") or {}).items()})
    log = SCRATCH / f"{args.name}.jsonl"
    runner = Runner(emu, RecordedPolicy(rows, emu), config, log_path=log,
                    manifest_path=SCRATCH / f"{args.name}_manifest.json")
    # A run that itself resumed replays from its own resume point.
    if manifest.get("resumed_from"):
        runner.load_memory(manifest["resumed_from"])
    else:
        runner.load_start(Path(manifest["start_state"]).stem)
    runner.run()
    replayed = [json.loads(line) for line in log.read_text().splitlines()
                if line]
    before = [row for row in rows if row["step"] < args.step]
    compare(replayed, before)
    if len(replayed) != len(before):
        raise SystemExit(f"replayed {len(replayed)} steps, wanted {len(before)}")
    runner.save_memory(RESUME / args.name)
    print(f"saved {RESUME / args.name}.state/.json before step {args.step}: "
          f"{replayed[-1]['map']} {replayed[-1]['position']}; next logged "
          f"call {rows[len(before)]['call']}")

    later = rows[len(before):len(before) + args.verify]
    config.max_steps = args.step + len(later)
    log = SCRATCH / f"{args.name}_verify.jsonl"
    resumed = Runner(emu, RecordedPolicy(later, emu), config, log_path=log,
                     manifest_path=SCRATCH / f"{args.name}_verify_manifest.json")
    resumed.load_memory(RESUME / args.name)
    resumed.run()
    compare([json.loads(line) for line in log.read_text().splitlines()
             if line], later)
    print(f"verified: resuming replays the next {len(later)} logged steps")


def compare(replayed: list[dict], logged: list[dict]) -> None:
    if len(replayed) < len(logged):
        raise SystemExit(f"replayed {len(replayed)} of {len(logged)} steps")
    for new, old in zip(replayed, logged):
        same = (new["call"], new["map"], new["position"], new["result"]) == \
               (old["call"], old["map"], old["position"], old["result"])
        if not same:
            raise SystemExit(f"drift at step {old['step']}: replayed "
                             f"{new['call']} -> {new['result'][:60]} at "
                             f"{new['map']} {new['position']}; logged "
                             f"{old['call']} -> {old['result'][:60]} at "
                             f"{old['map']} {old['position']}")


if __name__ == "__main__":
    main()
