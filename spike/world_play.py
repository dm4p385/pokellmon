"""Play made-up worlds with a model, in the new loop or the old one.

    .venv/bin/python spike/world_play.py --seeds 900200-900203 --loop plan \
        --opencode --model opencode-go/deepseek-v4.1-flash --tag ds_plan
    ... --url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.5-9B --loop old

The same harness, prompts and switches as a live run (spike/live_llm.py). The
model plans and answers dialogue; code plays the battles with a fixed rule, so
the score is about the quest. A world counts as won when its badge is earned.
A blackout goes on from the last Pokemon Center, as in the real game.

Seeds from 900000 up are held out: a run on them is an eval and its rows are
never trained on. Lower seeds are for training data. Output, git-ignored:
states/worlds/<tag>/<seed>.jsonl (the runner's rows) and <seed>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]
SWITCHES = ("TARGET_FIXES", "FACTS_NOT_VERDICTS", "SHOW_STATUS", "FIELD_ITEMS",
            "SHOW_MOVE_TYPES", "BATTLE_BALLS", "SHOW_CATCH_INFO", "NPC_NAMES")
OUT = ROOT / "states" / "worlds"
BATTLE_SITUATIONS = ("battle_menu", "battle_moves", "party_menu")


NURSE_SPRITE = 64
# Ordinary people's sprites (OBJ_EVENT_GFX_*; words in world.PERSON_WORDS).
PEOPLE_SPRITES = (16, 17, 18, 19, 22, 23, 25, 27, 28, 30, 32, 35, 39, 40, 47,
                  56, 57, 61, 62)


def give_looks(game, seed: int) -> None:
    """Made-up people have no sprite of their own: give each one, so the page
    tells them apart as it does in the real game."""
    looks = random.Random(f"looks:{seed}")
    for item in game.objects:
        if item.person is not None and item.person.graphics is None:
            item.graphics = (NURSE_SPRITE if item.person.role == "nurse"
                             else looks.choice(PEOPLE_SPRITES))


def play(seed: int, args) -> dict:
    os.environ.update({f"POKELLMON_{name}": "1" for name in SWITCHES})
    os.environ["POKELLMON_OPENCODE_DIR"] = f"/tmp/pokellmon_oc_w{seed}"
    from gen_sft_planner import world_setting
    from live_llm import OpencodePolicy
    from pokellmon.llm import LLMPolicy
    from pokellmon.sim.battle import Refused
    from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported
    from pokellmon.sim.quest import BADGE
    from pokellmon.sim.rng import Rng
    from pokellmon.sim.runner import (ScriptedExecutor, SimRunner,
                                      SnapshotInBattle, sim_config)
    from pokellmon.sim.worldgen import (generate_world, register, unregister)

    folder = OUT / args.tag
    done = folder / f"{seed}.json"
    if done.exists():
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)

    class Player(OpencodePolicy if args.opencode else LLMPolicy):
        runner = None
        script = ScriptedExecutor("")

        def act(self, obs):
            if obs.situation in BATTLE_SITUATIONS:
                self.script.runner = self.runner
                self.last_raw = ""
                self.last_tokens_in = self.last_tokens_out = 0
                return self.script.act(obs)
            return super().act(obs)

    policy = Player(args.url, os.environ.get("POKELLMON_LLM_KEY", ""),
                    args.model, temperature=args.temperature, seed=seed,
                    planner_max_new_tokens=600, timeout=900)
    config = sim_config(args.max_steps)
    config.store_prompts = True
    config.max_model_calls = args.max_calls
    config.max_seconds = args.max_seconds
    config.game_primer = config.talk_fixes = config.lift_on_party = True
    config.loop_guard = config.fast_actions = config.travel = True
    config.own_plan = args.loop == "plan"
    world = generate_world(seed, battle_gates=world_setting(seed))
    register(world)
    started, stop = time.time(), ""
    try:
        game = SimGame(world, Rng(world.seed))
        game.play_on = True
        give_looks(game, seed)
        sim = SimRunner(game, policy=policy, config=config)
        harness = sim.harness
        harness._log_file = (folder / f"{seed}.jsonl").open("w")
        sim.start()
        try:
            harness.run()
        except (SimEpisodeEnd, SnapshotInBattle, SimUnsupported, Refused) as exc:
            stop = f"{type(exc).__name__}: {exc}"
        plans = [row for row in harness.rows if row.get("planner_called")]
        steps = world.quest.steps
        result = {
            "seed": seed, "loop": args.loop, "model": args.model,
            "won": BADGE in game.quest_flags,
            "quest": sum(flag in steps for flag in game.quest_flags),
            "of": len(steps), "blackouts": game.blackouts, "flags": sorted(game.quest_flags),
            "stop": game.episode_end or stop or harness.stop_reason,
            "steps": harness.step, "planner_turns": len(plans),
            "turns": dict(Counter(row.get("planner_turn", "") for row in plans)),
            "refused": sum(bool(row.get("planner_rejected")) for row in plans),
            "calls": harness.counters.model_calls,
            "tokens_in": harness.counters.tokens_in,
            "tokens_out": harness.counters.tokens_out,
            "seconds": round(time.time() - started)}
    finally:
        unregister(world)
    done.write_text(json.dumps(result, indent=1))
    return result


def seeds_of(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--loop", choices=("plan", "old"), default="plan")
    parser.add_argument("--url", default="")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--opencode", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--max-calls", type=int, default=300)
    parser.add_argument("--max-seconds", type=float, default=5400)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = seeds_of(args.seeds)
    with ProcessPoolExecutor(args.workers) as pool:
        for job in [pool.submit(play, seed, args) for seed in seeds]:
            try:
                r = job.result()
            except Exception as exc:  # one world's bug must not stop the rest
                print(f"FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            print(f"{r['seed']} {'WON ' if r['won'] else 'lost'} quest "
                  f"{r['quest']}/{r['of']} plans {r['planner_turns']} "
                  f"{r['turns']} refused {r['refused']} steps {r['steps']} "
                  f"blackouts {r['blackouts']} calls {r['calls']} {r['seconds']}s · {r['stop']}",
                  flush=True)


if __name__ == "__main__":
    main()
