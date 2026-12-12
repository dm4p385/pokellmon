"""Hand-built battles where the solver's expected line is known from the
game's mechanics, written before the solver was tuned on them.

Every battle is built in the simulator from species and moves it ports
(``sim.learnable_moves``): Leech Seed, Substitute, Protect, Rest and weather
are not ported and are not used.  A trainer battle (no run, no SHIFT
question) keeps the menu to moves, items and switches.  Each case asserts the
solver's best action, and the red controls check that a solver with no search
cannot pass the strategy cases:

  i.  Sleep Powder then attack against a stronger foe: sleeping the foe
      cancels its turns, which the direct damage race loses.
  ii. Growl against a physical attacker that outlasts you: two Attack drops
      cut its damage enough to win the war of attrition.
  iii. Thunder Wave against a faster foe: paralysis quarters its Speed (and
      can cost it a turn), so you strike first.
  iv. Switching to a type advantage beats staying: the foe's Fire move is
      resisted and the switch's Water move is super effective.
  v.  A potion that does not change the winner is not best: every action
      wins all draws and the potion ends with more HP, so the ungated rank
      puts it first; the potion gate must still pick a non-item.
  vi. When greedy attacking wins every draw, the solver picks an attack.
  vii. The run rule on hand-built paired draws: run is chosen when its
      survival rate clearly beats the best fight's win rate; not in a trainer
      battle, not under the gap, not without significance (the old verdict,
      which never runs, is the red control).

    .venv/bin/python spike/battle_solver_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battle_solver import (DEPTH, PORTFOLIO, judge, rank_of,  # noqa: E402
                           run_rule, solve_battle)

from pokellmon.data import ITEMS, MOVES, SPECIES  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402

DRAWS = 50          # offsets per action; the cases hold at 50 and 100
DEPTH_USED = 2      # the solver's default
POTION = next(key for key, name in ITEMS.items() if name == "POTION")
SPECIES_BY_NAME = {info["name"]: key for key, info in SPECIES.items()}
MOVE_IDS = {info["name"]: key for key, info in MOVES.items()}
RESULTS: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}",
          flush=True)
    return ok


# -- battles -----------------------------------------------------------------

def mon(name: str, level: int, moves: list[str], hp: int | None = None,
        ivs: tuple = (31,) * 6, personality: int = 0):
    """A party mon with the given moves (any ported move: check_supported only
    asks that the ported set contains it) and full HP unless ``hp``."""
    species = SPECIES_BY_NAME[name]
    stats = sim.calc_stats(species, level, ivs, (0,) * 6, personality)
    move_ids = [MOVE_IDS[move] for move in moves]
    return sim.Mon(species=species, level=level, personality=personality,
                   ivs=ivs, evs=(0,) * 6, moves=move_ids,
                   pp=[MOVES[move]["pp"] for move in move_ids],
                   hp=stats["max_hp"] if hp is None else hp, stats=stats,
                   exp=sim.exp_for_level(species, level))


def trainer(player: list[tuple], enemy: list[tuple], bag: dict | None = None,
            seed: int = 1):
    """A battle factory: fresh mons and a fresh RNG every call (a battle
    mutates its mons, so a factory must rebuild them)."""
    return lambda: sim.TrainerBattle(
        [mon(*args) for args in player], [mon(*args) for args in enemy], 0,
        dict(bag or {}), Rng(seed), trainer_class="YOUNGSTER",
        trainer_name="VELA", class_name="TRAINER", items=(), shift=False)


# -- solver helpers ----------------------------------------------------------

def solve(factory, draws: int | None = None, depth: int = DEPTH_USED,
          policies=PORTFOLIO) -> dict:
    draws = DRAWS if draws is None else draws
    return solve_battle(factory, (), draws=draws, depth=depth,
                        policies=policies)


def table(result: dict) -> str:
    if "best" not in result:
        return f"unsupported: {result.get('unsupported')}"
    return "best " + result["best"] + "; " + ", ".join(
        f"{action} {result['scores'][action]['wins']}/"
        f"{result['scores'][action]['draws']} wins hp "
        f"{result['scores'][action]['hp']:.2f}"
        for action in result["rank"])


def expect(name: str, factory, expected: str, extra=None) -> bool:
    """Assert the solver's best action (and an optional extra condition)."""
    result = solve(factory)
    got = result.get("best")
    ok = got == expected
    if ok and extra is not None:
        ok, why = extra(result)
        if not ok:
            return report(name, False, f"expected {expected}, got {got}; {why}")
    return report(name, ok, f"expected {expected}, got {got} "
                           f"({table(result)})")


def control(name: str, factory, expected: str, depth: int = 0,
            policies=("greedy",)) -> bool:
    """The red control must FAIL the case (its best action is not the
    expected one), or the case proves nothing."""
    result = solve(factory, depth=depth, policies=policies)
    got = result.get("best")
    return report(name, got != expected,
                  f"control must miss {expected}, got {got} ({table(result)})")


# -- the cases ---------------------------------------------------------------

def case_sleep():
    # Stronger foe (Lv12 vs Lv10): the damage race loses; sleeping it first
    # cancels its turns.  Tackle is slot 1 and Sleep Powder slot 2, so the
    # expected action is not the menu's first.
    factory = trainer([("SQUIRTLE", 10, ["TACKLE", "SLEEP POWDER"])],
                      [("SPEAROW", 12, ["PECK"])])
    expect("i sleep then attack", factory, "fight:2",
           extra=lambda r: (r["scores"]["fight:2"]["wins"]
                            > r["scores"]["fight:1"]["wins"],
                            "sleep must win more draws than attacking"))
    control("  red control (depth 0, greedy)", factory, "fight:2")


def case_growl():
    # The foe is physical and outlasts us: two Growls halve its Attack.
    factory = trainer([("SQUIRTLE", 9, ["TACKLE", "GROWL"])],
                      [("MACHOP", 10, ["TACKLE"])])
    expect("ii stat drop vs physical attacker", factory, "fight:2",
           extra=lambda r: (r["scores"]["fight:2"]["wins"]
                            > r["scores"]["fight:1"]["wins"],
                            "Growl must win more draws than attacking"))
    control("  red control (depth 0, greedy)", factory, "fight:2")


def case_paralysis():
    # The foe is faster: paralysis quarters its Speed.
    factory = trainer([("RATTATA", 8, ["TACKLE", "THUNDER WAVE"])],
                      [("SPEAROW", 10, ["PECK"])])
    expect("iii paralysis vs faster foe", factory, "fight:2",
           extra=lambda r: (r["scores"]["fight:2"]["wins"]
                            > r["scores"]["fight:1"]["wins"],
                            "Thunder Wave must win more draws than attacking"))
    control("  red control (depth 0, greedy)", factory, "fight:2")


def case_switch():
    # Bulbasaur (Grass) takes Fire super effectively; Squirtle renders Fire
    # harmless and its Water Gun is super effective.  Staying is a losing
    # race, so switch (party slot 2 -> "switch:2").
    factory = trainer([("BULBASAUR", 8, ["TACKLE"]),
                       ("SQUIRTLE", 8, ["WATER GUN"])],
                      [("CHARMANDER", 10, ["EMBER"])])
    expect("iv switch to type advantage", factory, "switch:2",
           extra=lambda r: (r["scores"]["switch:2"]["hp"]
                            > r["scores"]["fight:1"]["hp"],
                            "the switch must end with more fought HP"))
    # The one-step key misses it: the switch costs a turn.
    control("  red control (depth 1, greedy)", factory, "switch:2", depth=1)


def case_potion():
    # Every action wins all draws, and the potion ends with more HP, so
    # battle key v2's rank puts it first; the potion gate must not.
    factory = trainer([("SQUIRTLE", 14, ["TACKLE"], 20)],
                      [("RATTATA", 10, ["TACKLE"])], bag={POTION: 2})
    result = solve(factory)
    actions = result.get("actions") or []
    scores = result.get("scores") or {}
    if not actions:
        return report("v needless potion is not best", False, table(result))
    position = {action: index for index, action in enumerate(actions)}
    ungated = sorted(actions, key=lambda a: rank_of(scores[a], position[a]),
                     reverse=True)
    item = next((a for a in ungated if a.startswith("item:")), None)
    ok = (result.get("best", "").startswith("item:") is False
          and item is not None and ungated[0] == item
          and scores[item]["wins"] == max(s["wins"] for s in scores.values()))
    return report("v needless potion is not best", ok,
                  f"ungated rank starts {ungated[0] if ungated else None}, "
                  f"gated best {result.get('best')} ({table(result)})")


def case_all_wins():
    # Greedy attacking wins every draw; a damaging move must be picked.
    factory = trainer([("MACHOP", 20, ["KARATE CHOP", "TACKLE"])],
                      [("RATTATA", 3, ["TACKLE"])])
    result = solve(factory)
    best = result.get("best", "")
    draws = (result.get("draws_by_action") or {}).get(best, [])
    ok = (best.startswith("fight:") and draws
          and all(draw["outcome"] == "won" for draw in draws))
    return report("vi attack when it wins every draw", ok,
                  f"best {best} ({table(result)})")


# -- the run rule, on hand-built paired draws --------------------------------

def _pair(win: bool) -> dict:
    return {"outcome": "won" if win else "lost", "fought_hp": 0.5,
            "turns": 3, "items": 0}


def _run(survived: bool) -> dict:
    return {"outcome": "ran" if survived else "lost", "fought_hp": 0.0,
            "turns": 1, "items": 0}


def paired_run(both: int, run_only: int, ref_only: int,
               draws: int = 100) -> dict[str, list[dict]]:
    """Paired draws by category: ``both`` draws the reference wins and run
    survives, ``run_only`` run survives and the reference loses, ``ref_only``
    the reference wins and run does not survive, the rest both lose."""
    reference, running = [], []
    for index in range(draws):
        if index < both:
            reference.append(_pair(True))
            running.append(_run(True))
        elif index < both + run_only:
            reference.append(_pair(False))
            running.append(_run(True))
        elif index < both + run_only + ref_only:
            reference.append(_pair(True))
            running.append(_run(False))
        else:
            reference.append(_pair(False))
            running.append(_run(False))
    return {"fight:1": reference, "run": running}


def case_run_rule():
    """Green: run survives far more often than the best fight wins.
    Red controls: a trainer battle never flees, a gap under WIN_GAP does not
    fire, and a 10-point gap with balanced discordance is not significant."""
    draws = paired_run(both=10, run_only=70, ref_only=0)
    test = run_rule("run", "fight:1", draws, wild=True)
    report("vii run when survival clearly beats winning",
           test is not None and test["p"] < 0.05,
           f"test {test}")
    report("  red control (trainer battle)",
           run_rule("run", "fight:1", draws, wild=False) is None)
    report("  red control (the old verdict never runs)",
           judge(["fight:1", "run"], draws)["best"] == "fight:1")
    report("  red control (margin under the gap)",
           run_rule("run", "fight:1", paired_run(both=25, run_only=5,
                                                ref_only=0), wild=True) is None)
    report("  red control (gap but not significant)",
           run_rule("run", "fight:1", paired_run(both=10, run_only=25,
                                                ref_only=15), wild=True) is None)


CASES = (case_sleep, case_growl, case_paralysis, case_switch, case_potion,
         case_all_wins, case_run_rule)


if __name__ == "__main__":
    for case in CASES:
        case()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed "
          f"({DRAWS} draws, depth {DEPTH_USED}, portfolio {PORTFOLIO})")
    sys.exit(1 if failed else 0)
