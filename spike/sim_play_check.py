"""Play generated worlds end to end with the scripted executor (Task I1).

    .venv/bin/python spike/sim_play_check.py [--seeds N]

Each world is played by ``sim.runner.play_world``: the harness Runner on a
``SimGame``, a planner that names the best label by the quest's exact scores
(the outcome-table labels, ties broken by label) and the outcome tables'
scripted executor, whose battle policy is the oracle's ``rule_battle``
through the harness's own battle tools. A world stops at the badge, the step
cap, a whiteout or a refusal.

Checks:

- plays_worlds: seeds 0..N-1 without and with battle gates. PASS needs no
  "error: runner exception" result and no uncaught exception. Prints the
  stop cause distribution and the refusal rate per cause (mechanic
  refusals only: a run that stops mid-battle keeps its real cause, and its
  refused end-of-run ``final_ram_hash`` is counted apart).
- episode_ends_recorded: every world stopped by the badge or a whiteout
  keeps the tool call that ended the battle as its last row ("battle ended:
  you won" / "you lost"). A world whose battle ends inside a call that then
  fails to report it (a switch whose send-out text finishes the winning
  battle) is accepted only when the last row is an error and the final
  gBattleOutcome is the stop cause's, and is counted apart. A whiteout from
  the field poison script is applied inside an ordinary successful call, and
  the next input ends the episode, so that call being the last row is
  accepted too, counted apart.
- controls: a ``battle.Refused`` raised at a battle start is recorded as a
  refusal by cause, and a plain exception there is seen, as an "error:
  runner exception" row or as an exception out of the Runner.
- model_run_ends: a SimRunner model run (BridgePolicy) whose game has a
  pending episode end raises SimEpisodeEnd before the model is asked.
- gift_paths: a world's mon gift answered NO to the nickname joins the
  party and ends the talk; YES (the naming screen) and a full party (the
  PC) are refused.
- run_tool: the harness's own ``Tools.run`` on ``SimEmu``: refused in a
  trainer battle (gBattleTypeFlags' trainer bit), selected in a wild one.
- determinism: the same seed gives the same trajectory (calls, results,
  situations) in this process and under PYTHONHASHSEED 1 and 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.sim import battle as battle_module  # noqa: E402
from pokellmon.sim.game import (PARTY_SIZE, SimEpisodeEnd, SimGame,  # noqa: E402
                                SimUnsupported, person_pages,
                                start_wild_battle)
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (RUNNER_EXCEPTION, SimEmu, SimRunner,  # noqa: E402
                                  play_world)
from pokellmon.sim.worldgen import register, unregister  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402
from pokellmon.sim.worldgen import generate_world  # noqa: E402

DETERMINISM_SEEDS = range(10)
# Frames enough for a page to type, or the received text and its fanfare.
GIFT_WAIT_FRAMES = 1000
LAST_RESULT = {"quest done": "battle ended: you won",
               "whiteout": "battle ended: you lost"}
# gBattleOutcome of the last battle for each stop cause (1 won, 2 lost).
LAST_OUTCOME = {"quest done": 1, "whiteout": 2}
# Refusal messages name a mon, a move or an item; the cause keeps the part
# that says what is not ported.
CAUSE_PATTERNS = (
    (r"ability (\w+) is not ported", "ability {0}"),
    (r"would learn .* \((EFFECT_\w+)\)", "level-up move {0}"),
    (r"move .* \((EFFECT_\w+)\) is not ported", "move {0}"),
    (r"holds item", "wild held item"),
    (r"is held out", "held-out species"),
)


def cause_of(stop: str, last_situation: str = "") -> str:
    """The stop cause without the mon, map or tile it names. A scripted
    policy that runs dry at the party screen stopped there (the harness
    offers switch and close_menu on it)."""
    if stop == "stopped: policy exhausted" and last_situation == "party_menu":
        return "stopped: policy exhausted at the party screen"
    if not stop.startswith("refused: "):
        return stop
    message = stop.removeprefix("refused: ")
    for pattern, cause in CAUSE_PATTERNS:
        match = re.search(pattern, message)
        if match:
            return "refused: " + cause.format(*match.groups())
    message = re.sub(r"\(\d+, \d+\)", "(x, y)", message)
    message = re.sub(r"\b[A-Z][A-Z']{2,}\b", "X", message)
    return "refused: " + re.sub(r"\d+", "N", message)


def trajectories() -> list[str]:
    """A digest of every determinism seed's play (stop, calls, results,
    situations), without and with battle gates."""
    digests = []
    for seed in DETERMINISM_SEEDS:
        for gates in (False, True):
            result = play_world(generate_world(seed, battle_gates=gates))
            rows = [(row["step"], row["situation"], row["call"], row["result"])
                    for row in result["rows"]]
            blob = json.dumps([result["stop"], rows], default=str)
            digests.append(hashlib.sha256(blob.encode()).hexdigest())
    return digests


def controls() -> dict[str, bool]:
    """Faults injected inside a tool call: the driver must see them."""
    caught = {}
    classes = (battle_module.WildBattle, battle_module.TrainerBattle)
    real = [cls.__init__ for cls in classes]

    def refuse(self, *args, **kwargs):
        raise battle_module.Refused("injected control refusal")

    def crash(self, *args, **kwargs):
        raise KeyError("injected control bug")

    def play_with(fault):
        for cls in classes:
            cls.__init__ = fault
        # The first world whose play reaches a battle.
        return next(result for seed in range(50)
                    if (result := play_world(generate_world(seed)))["battles"])

    try:
        result = play_with(refuse)
        caught["Refused at a battle start recorded by cause"] = (
            result["stop"] == "refused: battle: injected control refusal"
            and not result["runner_exceptions"])
        # Inside a model's tool call the Runner turns it into an "error: runner
        # exception" row; inside the Runner's own auto-advance it propagates.
        # plays_worlds fails on either.
        try:
            seen = bool(play_with(crash)["runner_exceptions"])
        except KeyError as exc:
            seen = exc.args == ("injected control bug",)
        caught["plain exception in a battle start seen"] = seen
    finally:
        for cls, init in zip(classes, real):
            cls.__init__ = init
    return caught


def run_results() -> dict[str, str]:
    """Tools.run at the action menu of the first trainer battle and the first
    wild battle the simulator supports in seeds 0-49 (battle gates on)."""
    results = {}
    for seed in range(50):
        world = generate_world(seed, battle_gates=True)
        register(world)
        try:
            starts = {"trainer": [person for person in world.people.values()
                                  if person.role == "trainer"],
                      "wild": [entry[0] for table in world.encounters.values()
                               for entry in table]}
            for kind, options in starts.items():
                for option in options:
                    if kind in results:
                        break
                    game = SimGame(world, Rng(world.seed))
                    tools = Tools(SimEmu(game))
                    try:
                        if kind == "trainer":
                            game._start_trainer_battle(option)
                        else:
                            mon = battle_module.make_wild(option, 3, game.rng)
                            start_wild_battle(game, mon, 0)
                        while game.state()["situation"] == "battle":
                            tools.advance()
                    except (SimUnsupported, battle_module.Refused):
                        continue
                    if game.state()["situation"] == "battle_menu":
                        try:
                            results[kind] = tools.run()
                        except SimUnsupported as exc:
                            results[kind] = f"refused: {exc}"
        finally:
            unregister(world)
        if len(results) == len(starts):
            break
    return results


def gift_paths() -> dict[str, str]:
    """A world's mon gift through SimGame.press, from its yes/no ask: NO to
    the nickname adds the mon and ends the talk, YES opens the naming screen
    (refused), and a full party (the PC) is refused."""
    for seed in range(50):
        world = generate_world(seed)
        givers = [person for person in world.people.values()
                  if person.gives and person.gives.startswith("mon:")]
        if givers:
            break
    giver = givers[0]
    outcomes = {}
    register(world)
    try:
        for case in ("no", "yes", "full party"):
            game = SimGame(world, Rng(world.seed))
            if case == "full party":
                game.mons = game.mons * PARTY_SIZE
            game.page = person_pages(giver, set(), game.player_name)[-1]
            game.page.started = game.frames
            try:
                for key in ("a", "a"):  # YES to the ask, A on the next page
                    game.advance(GIFT_WAIT_FRAMES)
                    game.press(key)
                game.advance(GIFT_WAIT_FRAMES)  # received text, fanfare, question
                if case != "yes":
                    game.press("down")
                game.press("a")
                outcomes[case] = f"{game.situation}, party {len(game.party)}"
            except SimUnsupported as exc:
                outcomes[case] = f"refused: {exc}"
    finally:
        unregister(world)
    return outcomes


def model_run_end() -> str:
    """The first model turn of a SimRunner whose game whited out."""
    world = generate_world(0)
    register(world)
    sim = None
    try:
        game = SimGame(world, Rng(world.seed))
        game.episode_end = "whiteout"
        sim = SimRunner(game)
        sim.start()
        try:
            return f"turn {sim.next_turn()['kind']}"
        except SimEpisodeEnd as end:
            return f"SimEpisodeEnd({end.cause})"
    finally:
        if sim is not None:
            sim.close()
        unregister(world)


def battle_player_setting() -> dict:
    """A world played twice: the default battle player is the rule and is
    recorded, a custom one is called at battle menus and recorded, one that
    decides as the rule does gives the same trajectory, and the recorded
    battle start replays to the same choices and party."""
    from pokellmon.oracle import rule_battle
    seed = next(seed for seed in range(50)
                if play_world(generate_world(seed))["battles"])
    default = play_world(generate_world(seed))
    calls = []
    exact = []

    def custom(policy, obs):
        calls.append(obs.situation)
        if obs.situation in ("battle_menu", "battle_moves"):
            game = policy.runner.emu.sim_game
            replay = game.battle_start.factory()
            for choice in game.battle_start.prefix:
                replay.act(choice)
            exact.append(
                sorted(game.battle.choices()) == sorted(replay.choices())
                and [mon.hp for mon in game.battle.party]
                == [mon.hp for mon in replay.party])
        return rule_battle(policy, obs)

    custom.battle_name = "check-rule"
    other = play_world(generate_world(seed), battle_player=custom)
    same = ([row["call"] for row in default["rows"]]
            == [row["call"] for row in other["rows"]]
            and default["stop"] == other["stop"])
    return {"seed": seed, "default": default["battle_player"],
            "custom": other["battle_player"], "calls": len(calls),
            "replay_exact": bool(exact) and all(exact),
            "same_trajectory": same}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--trajectories", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trajectories:
        print(json.dumps(trajectories()))
        return 0

    ok = True
    started = time.monotonic()
    stops: dict[bool, Counter] = {False: Counter(), True: Counter()}
    exceptions, uncaught, unrecorded = [], [], []
    ended_in_error, ended_in_field = [], []
    ended = 0
    steps, battles, in_battle = Counter(), Counter(), Counter()
    for gates in (False, True):
        for seed in range(args.seeds):
            try:
                result = play_world(generate_world(seed, battle_gates=gates))
            except BaseException as exc:  # anything the driver does not name
                uncaught.append((seed, gates, f"{type(exc).__name__}: {exc}"))
                continue
            stops[gates][cause_of(result["stop"], result["final_situation"])] += 1
            steps[gates] += result["steps"]
            battles[gates] += result["battles"]
            in_battle[gates] += result["snapshot_in_battle"]
            if result["runner_exceptions"]:
                exceptions.append((seed, gates, result["runner_exceptions"][0]))
            if result["stop"] in LAST_RESULT:
                ended += 1
                last = str(result["rows"][-1]["result"]) if result["rows"] else ""
                if LAST_RESULT[result["stop"]] not in last:
                    # The battle can end inside a call that then fails to
                    # report it (a switch whose send-out text finishes the
                    # winning battle): the outcome is in the game state, but
                    # no tool row says it. Accepted only when the final
                    # gBattleOutcome is the stop cause's and the last row is
                    # an error, and counted apart.
                    if (last.startswith("error:") and
                            result.get("battle_outcome") ==
                            LAST_OUTCOME[result["stop"]]):
                        ended_in_error.append((seed, gates, result["stop"],
                                                last))
                    elif result.get("field_whiteout") and last.startswith("ok:"):
                        # The field poison script applies the whiteout inside
                        # an ordinary call; the next input ends the episode,
                        # so that call is the last row (counted apart).
                        ended_in_field.append((seed, gates, last))
                    else:
                        unrecorded.append((seed, gates, result["stop"], last))
    good = not exceptions and not uncaught
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} plays_worlds: {args.seeds} seeds x "
          f"(no gates, battle gates) in {time.monotonic() - started:.0f} s; "
          f"{len(exceptions)} worlds with \"{RUNNER_EXCEPTION}\", "
          f"{len(uncaught)} uncaught"
          + (f"; {exceptions[:2]}" if exceptions else "")
          + (f"; {uncaught[:2]}" if uncaught else ""))
    for gates in (False, True):
        total = sum(stops[gates].values())
        print(f"    battle_gates={gates}: {total} worlds, {steps[gates]} runner "
              f"steps, {battles[gates]} battles, {in_battle[gates]} "
              f"stopped mid-battle (final_ram_hash refused, cause kept)")
        for cause, count in stops[gates].most_common():
            print(f"      {count:4d}  {count / total:6.1%}  {cause}")
    refused = Counter()
    for gates in (False, True):
        for cause, count in stops[gates].items():
            if cause.startswith("refused: "):
                refused[cause] += count
    total = sum(sum(counter.values()) for counter in stops.values())
    print(f"    refusal rate per cause, both settings ({total} worlds; "
          f"{sum(refused.values()) / total:.1%} refused):")
    for cause, count in refused.most_common():
        print(f"      {count / total:6.1%}  {cause.removeprefix('refused: ')}")

    good = not unrecorded
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} episode_ends_recorded: {ended} worlds "
          f"ended by the badge or a whiteout, {len(unrecorded)} without the "
          "battle's last tool call as their last row"
          f"; {len(ended_in_field)} field-poison whiteouts whose applying call "
          "is the last row"
          + (f"; {unrecorded[:2]}" if unrecorded else ""))

    caught = controls()
    good = all(caught.values())
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} controls: {caught}")

    ended = model_run_end()
    good = ended == "SimEpisodeEnd(whiteout)"
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} model_run_ends: {ended}")

    outcomes = gift_paths()
    good = (outcomes["no"] == "free, party 2"
            and "naming screen" in outcomes["yes"]
            and "full party" in outcomes["full party"])
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} gift_paths: {outcomes}")

    results = run_results()
    good = (results.get("trainer") == "error: cannot run from a trainer battle"
            and results.get("wild", "").startswith("ok: selected RUN"))
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} run_tool: {results}")

    setting = battle_player_setting()
    good = (setting["default"] == "rule_battle"
            and setting["custom"] == "check-rule" and setting["calls"] > 0
            and setting["replay_exact"] and setting["same_trajectory"])
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} battle_player_setting: {setting}")

    local = trajectories()
    remote = []
    for hash_seed in ("1", "2"):
        run = subprocess.run(
            [sys.executable, __file__, "--trajectories"], cwd=ROOT,
            capture_output=True, text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed})
        remote.append(json.loads(run.stdout or "null"))
    good = all(digests == local for digests in remote)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} determinism: seeds "
          f"{DETERMINISM_SEEDS.start}-{DETERMINISM_SEEDS.stop - 1} with and "
          "without battle gates give the same trajectory here and under "
          "PYTHONHASHSEED 1 and 2")
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
