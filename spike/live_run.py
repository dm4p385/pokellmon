"""Run a live-view session for the browser: the continuous route or a script.

At 1x with audio, frames and audio are pushed from the emulator's frame hook.
The page is read-only; stopping the process ends the session. Run logs go under
the gitignored `states/live/`.

    .venv/bin/python spike/live_run.py --mode route --port 8765 --hold 600
    .venv/bin/python spike/live_run.py --mode scenario --port 8765 --hold 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.liveview import LiveView  # noqa: E402
from pokellmon.plan import ADVISORY, Plan, Subgoal  # noqa: E402
from pokellmon.policy import ReplayPolicy, ScriptedPolicy  # noqa: E402
from pokellmon.prompts import GOAL  # noqa: E402
from pokellmon.runner import WARP_SETTLE, Runner, RunConfig  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
ROUTES = ROOT / "spike/routes/route_to_brock.jsonl"
LIVE_DIR = STATES / "live"
META = {"load_state", "checkpoint", "route_end"}
SCENARIO_CALLS = (
    ["walk_to_map('Viridian City Mart')"]
    + ["advance()"] * 13
    + ["walk_to_map('Viridian City')", "walk_to_map('Route 1')",
       "walk_to(13, 35)", "walk_to_map('Viridian City')"]
)


def plan_for(mode: str) -> Plan:
    if mode == "scenario":
        return Plan(
            goal=GOAL,
            strategy="Deliver OAK'S PARCEL and keep the party healthy.",
            subgoals=[Subgoal("Get OAK'S PARCEL", "have_item", "OAK'S PARCEL"),
                      Subgoal("Catch a Pidgey", ADVISORY)],
            steps=["Enter the Mart.", "Deliver the parcel.", "Explore north."])
    return Plan(
        goal=GOAL,
        strategy="Follow the recorded route and keep the party able to fight.",
        subgoals=[Subgoal("Reach a place you have not visited", "reach_new_map")],
        steps=["Follow the recorded calls.", "Heal when HP is low."])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("route", "scenario", "auto"),
                        default="route")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hold", type=float, default=60.0,
                        help="seconds to keep the page up after the run")
    parser.add_argument("--log", default=None)
    args = parser.parse_args()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    live = LiveView(port=args.port).start()
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    plan = plan_for(args.mode)
    if args.mode == "route":
        rows = [json.loads(line) for line in ROUTES.read_text().splitlines()
                if line]
        rows = [row for row in rows
                if row["call"].split("(", 1)[0] not in META]
        policy = ReplayPolicy(rows, plan)
        start = "bedroom"
        store_prompts = False
    elif args.mode == "scenario":
        policy = ScriptedPolicy(SCENARIO_CALLS, plan)
        start = "route_06_viridian"
        store_prompts = True
    else:
        from pokellmon.policy import ExplodingPolicy
        policy = ExplodingPolicy()
        start = "sign_open"
        store_prompts = False
    log = Path(args.log) if args.log else LIVE_DIR / f"{args.mode}.jsonl"
    runner = Runner(
        emu, policy,
        # The recorded route replays with the settle it was recorded with.
        RunConfig(policy_name=args.mode, store_prompts=store_prompts,
                  max_model_calls=10_000, max_tokens=10_000_000,
                  warp_settle="" if args.mode == "route" else WARP_SETTLE),
        log_path=log,
        manifest_path=LIVE_DIR / f"{args.mode}_manifest.json",
        initial_plan=plan, live=live)
    runner.load_start(start)
    print(f"LIVE http://127.0.0.1:{live.port}/", flush=True)
    started = time.time()
    summary = runner.run()
    print(json.dumps(summary, indent=1), flush=True)
    print(f"finished in {time.time() - started:.1f}s; holding "
          f"{args.hold:.0f}s", flush=True)
    time.sleep(max(0.0, args.hold))
    live.close()


if __name__ == "__main__":
    main()
