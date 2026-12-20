"""Correctness checks and red controls for the catch-aware solver (step 5).

    POKELLMON_SIM_CATCH=1 POKELLMON_SOLVER_CATCH=1 .venv/bin/python \\
        spike/solver_catch_check.py

Sections:

1. Exact P_catch: sim.catch_probability equals the ported formula and agrees
   with 10,000 simulated throws (sim.ball_shakes) inside the Monte Carlo CI;
   red control: a one-shake formula is outside the CI.
2. Ball action valued by U: a wild battle with POKé BALLs offers the ball;
   the solver chooses throw when catching is worth it; the analytic Q(b)
   equals P_catch*U_success + (1-P_catch)*U_fail - costs; red control: a
   solver ignoring the team value (v=0) does not throw.
3. Weaken then throw: at depth 2 the solver weakens a full-HP common wild mon
   first (fight beats throw now); red control: depth 1 does not see the
   follow-up throw.
4. Margin filter: an informative decision needs an action at least the
   utility margin worse; a larger margin drops it; a tiny default gap drops.
5. Trainer and potion gates: balls are never labelled in trainer battles and
   healing items are not the label; the ball keeps its own U rank.
6. Rule oracle easy cases: throw at low HP with party < 3 and a ball reserve,
   status/weaken otherwise, Great Ball when P_catch is low, and red controls
   for duplicate type, party 3, one ball only, rare species at 45% HP and
   trainer battles.
7. Calibration evidence: the recorded team value (calibration.json) is
   positive, matches CATCH_TEAM_VALUE and its bootstrap CI excludes 0;
   red control: v=0 collapses the throw case.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

import battle_solver as bs  # noqa: E402
import catch_rule as cr  # noqa: E402
from gen_sft_battle import _catch_bucket  # noqa: E402
from pokellmon.data import ITEMS, MOVES, SPECIES  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402

POKE = 4
GREAT = 3
POTION = next(k for k, name in ITEMS.items() if name == "POTION")
SPECIES_BY_NAME = {info["name"]: key for key, info in SPECIES.items()}
MOVE_IDS = {info["name"]: key for key, info in MOVES.items()}
RESULTS: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}",
          flush=True)
    return ok


def mon(name: str, level: int, moves: list[str], hp: int | None = None,
        personality: int = 0):
    species = SPECIES_BY_NAME[name]
    stats = sim.calc_stats(species, level, (31,) * 6, (0,) * 6, personality)
    move_ids = [MOVE_IDS[move] for move in moves]
    return sim.Mon(species=species, level=level, personality=personality,
                   ivs=(31,) * 6, evs=(0,) * 6, moves=move_ids,
                   pp=[MOVES[move]["pp"] for move in move_ids],
                   hp=stats["max_hp"] if hp is None else hp, stats=stats,
                   exp=sim.exp_for_level(species, level))


def wild(player: list[tuple], enemy: tuple, bag: dict, seed: int = 1):
    return lambda: sim.WildBattle(
        [mon(*args) for args in player], mon(*enemy), dict(bag), Rng(seed))


def trainer(player: list[tuple], enemy: tuple, bag: dict, seed: int = 1):
    return lambda: sim.TrainerBattle(
        [mon(*args) for args in player], [mon(*enemy)], 0, dict(bag),
        Rng(seed), trainer_class="YOUNGSTER", trainer_name="VELA",
        class_name="TRAINER", items=(), shift=False)


def solve(factory, **kwargs) -> dict:
    kwargs.setdefault("draws", 30)
    kwargs.setdefault("depth", 2)
    return bs.solve_battle(factory, (), **kwargs)


# -- 1. exact catch probability ----------------------------------------------

def section_probability() -> None:
    rate, ball, max_hp, hp, status = 190, 10, 20, 10, 0
    analytic = sim.catch_probability(rate, ball, max_hp, hp, status)
    odds = sim.catch_odds(rate, ball, max_hp, hp, status)
    threshold = sim.shake_threshold(odds)
    expected = (threshold / 65536.0) ** 4
    report("1.1 catch_probability uses the ported odds/threshold",
           abs(analytic - expected) < 1e-15,
           f"p={analytic:.6f}, odds={odds}, threshold={threshold}")
    throws = 10_000
    rng = Rng(12345)
    hits = sum(sim.ball_shakes(odds, rng) == sim.BALL_3_SHAKES_SUCCESS
               for _ in range(throws))
    empirical = hits / throws
    se = math.sqrt(analytic * (1 - analytic) / throws)
    inside = abs(empirical - analytic) <= 1.96 * se
    report("1.2 10,000 simulated throws inside the MC CI",
           inside, f"empirical {empirical:.4f} vs analytic "
                   f"{analytic:.4f} (95% +/- {1.96 * se:.4f})")
    wrong = threshold / 65536.0  # the red control: one shake, not four
    report("1.3 red control (one-shake formula outside MC CI)",
           abs(empirical - wrong) > 1.96 * se,
           f"wrong {wrong:.4f} vs empirical {empirical:.4f}")
    report("1.4 odds > 254 catches outright",
           sim.catch_probability(255, 20, 20, 1, 0) == 1.0)
    report("1.5 red control (odds 0 never catches)",
           sim.catch_probability(0, 10, 20, 20, 0) == 0.0)


# -- 2. ball action and analytic Q -------------------------------------------

LOW_FOE = ([("CHARMANDER", 5, ["SCRATCH"])],
           ("CATERPIE", 8, ["TACKLE"], 8), {POKE: 3}, 3)
FULL_FOE = ([("CHARMANDER", 5, ["SCRATCH"])],
            ("CATERPIE", 3, ["TACKLE"]), {POKE: 3}, 3)


def section_ball_value() -> None:
    result = solve(wild(*LOW_FOE))
    actions = result.get("actions") or []
    report("2.1 wild battle with a ball offers item:POKE BALL",
           "item:POKE BALL" in actions, f"actions {actions}")
    best = result.get("best")
    report("2.2 solver throws the ball at 1/3 HP when catch value is on",
           best == "item:POKE BALL",
           f"best {best}; utility {result.get('utility')}")
    root = wild(*LOW_FOE)()
    enemy = root.active[1]
    p = sim.catch_probability(
        SPECIES[enemy.mon.species]["catch_rate"], sim.BALL_CATCH_BONUSES[POKE],
        enemy.mon.stats["max_hp"], enemy.mon.hp, enemy.status1)
    info = (result.get("balls") or {}).get("item:POKE BALL") or {}
    report("2.3 analytic ball Q uses sim.catch_probability",
           abs(info.get("p_catch", -1) - p) < 1e-6
           and abs(info.get("utility", -9) - (
               p * info.get("u_success", 0)
               + (1 - p) * info.get("u_fail", 0))) < 1e-5,
           f"p_catch {info.get('p_catch')} vs sim {p:.6f}, "
           f"Q={info.get('utility')}")
    report("2.4 ball score matches its analytic utility",
           abs(result["scores"]["item:POKE BALL"]["utility"]
               - info.get("utility", -9)) < 1e-9)
    ignored = solve(wild(*LOW_FOE), team_value=0.0)
    report("2.5 red control (solver ignoring catch value does not throw)",
           ignored.get("best") != "item:POKE BALL",
           f"v=0 best {ignored.get('best')}, utility "
           f"{ignored.get('utility')}")


# -- 3. weaken then throw -----------------------------------------------------

def section_weaken_then_throw() -> None:
    # At the step-5 value 0.18 weakening first paid; at the step-5b
    # calibrated value 0.08 the solver may throw now or fight instead, so
    # this tests the depth-2 mechanics at the value where weaken-then-throw
    # is the right tactical line.
    result = solve(wild(*FULL_FOE), team_value=0.18)
    utility = result.get("utility") or {}
    best = result.get("best")
    report("3.1 depth-2 solver weakens a full-HP mon before throwing",
           best == "fight:1"
           and utility.get("fight:1", -9) > utility.get("item:POKE BALL", 9),
           f"best {best}; fight {utility.get('fight:1')} vs ball "
           f"{utility.get('item:POKE BALL')}")
    root = wild(*FULL_FOE)()
    report("3.2 the weakening label classifies as weaken",
           _catch_bucket(best, root) == "weaken",
           f"bucket {_catch_bucket(best, root)}")
    shallow = solve(wild(*FULL_FOE), depth=1, team_value=0.18)
    report("3.3 red control (depth 1 does not see the follow-up throw)",
           shallow.get("best") != "fight:1"
           or shallow["utility"].get("item:POKE BALL", -9)
           >= shallow["utility"].get("fight:1", 9),
           f"depth-1 best {shallow.get('best')}")


# -- 4. margin filter ---------------------------------------------------------

def section_margin() -> None:
    # At the step-5c calibrated value (0.406) the LOW_FOE fixture's ball gap
    # is 0.108, just above the 0.10 margin, so the tiny-gap case pins an
    # explicit lower team value (the old step-5b value 0.08) where the same
    # fixture is under the margin; the margin filter itself is unchanged.
    default_ = solve(wild(*LOW_FOE), team_value=0.08)
    report("4.1 a tiny best-vs-second gap is not informative",
           not default_["informative"]
           and default_["utility_gap"] < bs.CATCH_MARGIN,
           f"gap {default_['utility_gap']} < {bs.CATCH_MARGIN}")
    high = solve(wild(*LOW_FOE), team_value=1.0)
    report("4.2 a clear gap is informative at the default margin",
           high["informative"]
           and high["utility_gap"] >= bs.CATCH_MARGIN - 1e-12,
           f"best {high['best']}, gap {high['utility_gap']}")
    root = wild(*LOW_FOE)()
    judged = bs.judge_catch(high["actions"], high["draws_by_action"], root,
                            margin=0.5, team_value=1.0)
    report("4.3 red control (a larger margin drops the label)",
           not judged["informative"],
           f"gap {judged['utility_gap']} vs margin 0.5")
    wide = bs.judge_catch(high["actions"], high["draws_by_action"], root,
                          margin=0.001, team_value=1.0)
    report("4.4 margin is genuinely applied (0.001 keeps it)",
           wide["informative"] and wide["margin"] == 0.001)


# -- 5. trainer and potion gates ---------------------------------------------

def section_gates() -> None:
    result = solve(trainer(*LOW_FOE), team_value=1.0)
    report("5.1 balls are never labelled in a trainer battle",
           "item:POKE BALL" not in result.get("rank", [])
           and not (result.get("best") or "").startswith("item:"),
           f"best {result.get('best')}, rank {result.get('rank')}")
    battle = wild([("CHARMANDER", 5, ["SCRATCH"], 1)],
                  ("CATERPIE", 3, ["TACKLE"]), {POKE: 3, POTION: 1}, 3)
    result = solve(battle)
    scores = result.get("scores") or {}
    potion_u = scores.get("item:POTION", {}).get("utility", -9)
    best_u = scores.get(result.get("best"), {}).get("utility", 9)
    report("5.2 a potion is not the label (healing-item gate stays)",
           result.get("best") != "item:POTION"
           and "item:POTION" not in result.get("rank", [])
           and potion_u > best_u,
           f"best {result.get('best')} ({best_u}), potion {potion_u}")
    report("5.3 the ball keeps its own U rank next to a potion",
           "item:POKE BALL" in result.get("rank", [])
           and (result.get("balls") or {}).get("item:POKE BALL"),
           f"rank {result.get('rank')}")


# -- 6. rule oracle -----------------------------------------------------------

def section_rule() -> None:
    def label(factory):
        return cr.catch_rule_label(factory())

    out = label(wild([("CHARMANDER", 5, ["SCRATCH"])],
                     ("CATERPIE", 3, ["TACKLE"], 3), {POKE: 3}, 3))
    report("6.1 rule throws at low HP, party < 3, non-duplicate, reserve ball",
           out["confident"] and out["action"] == "item:POKE BALL",
           f"{out}")
    out = label(wild([("PIDGEY", 5, ["TACKLE"])],
                     ("PIDGEY", 3, ["TACKLE"], 3), {POKE: 3}, 3))
    report("6.2 red control (duplicate type is not a confident catch)",
           not out["confident"], f"{out}")
    out = label(wild([("CHARMANDER", 5, ["SCRATCH"]),
                      ("PIDGEY", 5, ["TACKLE"]),
                      ("RATTATA", 4, ["TACKLE"])],
                     ("CATERPIE", 3, ["TACKLE"], 3), {POKE: 3}, 3))
    report("6.3 red control (party of 3 is not a confident catch)",
           not out["confident"], f"{out}")
    out = label(wild([("CHARMANDER", 5, ["SCRATCH"])],
                     ("CATERPIE", 3, ["TACKLE"], 3), {POKE: 1}, 3))
    report("6.4 red control (last ball kept in reserve)",
           not out["confident"], f"{out}")
    out = label(wild([("CHARMANDER", 5, ["SCRATCH"])],
                     ("CATERPIE", 3, ["TACKLE"], 3), {POKE: 3}, 3))
    trainer_out = cr.catch_rule_label(
        trainer([("CHARMANDER", 5, ["SCRATCH"])],
                ("CATERPIE", 3, ["TACKLE"]), {POKE: 3}, 3)())
    report("6.5 red control (never a ball in a trainer battle)",
           not trainer_out["confident"]
           and not (trainer_out["action"] or "").startswith("item:"),
           f"{trainer_out}")
    high_hp = wild([("CHARMANDER", 5, ["SCRATCH"])],
                   ("CATERPIE", 3, ["TACKLE"], 7), {POKE: 3}, 3)
    out = label(high_hp)
    report("6.6 high catch-rate species at 45% HP is a confident throw",
           out["confident"] and out["action"] == "item:POKE BALL",
           f"{out}")
    rare = wild([("CHARMANDER", 5, ["SCRATCH"])],
                ("ONIX", 8, ["TACKLE"], 14), {POKE: 3}, 3)
    out = label(rare)
    report("6.7 red control (rare species above 1/3 HP is weaken, not throw)",
           out["confident"] and out["action"].startswith("fight:"),
           f"{out}")
    great = label(wild([("CHARMANDER", 5, ["SCRATCH"])],
                       ("ONIX", 8, ["TACKLE"], 5), {POKE: 3, GREAT: 1}, 3))
    report("6.8 Great Ball chosen when Poke Ball P_catch is low",
           great["confident"] and great["action"] == "item:GREAT BALL",
           f"{great}")
    status = label(wild([("CHARMANDER", 5, ["GROWL", "SCRATCH"])],
                        ("ONIX", 8, ["TACKLE"]), {POKE: 3}, 3))
    report("6.9 healthy rare foe with no status move weakens",
           status["confident"] and status["action"].startswith("fight:"),
           f"{status}")


# -- 7. calibration evidence --------------------------------------------------

def section_calibration() -> None:
    value = bs.CATCH_TEAM_VALUE
    report("7.1 team value is positive",
           0 < value < 1, f"CATCH_TEAM_VALUE={value}")
    path = ROOT / "states" / "sft" / "battle_catch_pilot" / "calibration.json"
    if path.exists():
        data = json.loads(path.read_text())
        summary = data["summary"]
        same = abs(summary["team_value"] - value) <= 0.05
        report("7.2 calibration.json matches CATCH_TEAM_VALUE",
               same and summary["n_pairs"] >= 50
               and summary["ci95_bootstrap"][0] > 0,
               f"v={summary['team_value']} CI {summary['ci95_bootstrap']} "
               f"n={summary['n_pairs']} caught={summary['n_caught']}")
        report("7.3 red control (v=0 loses the throw at 1/3 HP)",
               solve(wild(*LOW_FOE), team_value=0.0).get("best")
               != "item:POKE BALL",
               "v=0 best "
               + str(solve(wild(*LOW_FOE), team_value=0.0).get("best")))
    else:
        report("7.2 calibration evidence file present", False,
               f"missing {path}")


def main() -> int:
    if os.environ.get("POKELLMON_SIM_CATCH") != "1" or \
            os.environ.get("POKELLMON_SOLVER_CATCH") != "1":
        print("FAIL set POKELLMON_SIM_CATCH=1 and POKELLMON_SOLVER_CATCH=1")
        return 1
    section_probability()
    section_ball_value()
    section_weaken_then_throw()
    section_margin()
    section_gates()
    section_rule()
    section_calibration()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
