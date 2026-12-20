"""Battle solver: depth-limited search over the player's own choices.

One decision of a battle is valued as follows (docs/eval-v3.md, Amendment 1):

- The chance is the paired RNG offsets of battle key v2: each offset is one
  determinized future (idle draws burnt before the first action, then the
  simulator's own RNG stream).  The same offsets are used for every offered
  action, so actions are compared draw by draw.
- At a node the player controls every choice, so the search maximizes over
  the offered actions (the opponent is the simulator's own AI).  ``depth``
  is the number of player decisions expanded, the root's action included:
  depth 1 is one forced action then a leaf playout (the old one-step key),
  depth 0 expands nothing (every action gets the same value, the menu order
  decides), the default is 2.
- At a leaf each policy of a fixed PORTFOLIO is played out, and the best of
  its draws is kept for that offset (a draw = one offset's determinized
  future): greedy damage (``oracle.rule_battle``); the heal rule; status
  first then attack; set up then attack.  Policies never see a hidden field
  beyond what the simulator itself exposes to both sides.

A draw records the outcome, the fought-HP fraction (the mons that were on
the field at any point, their HP at the end over their HP at the decision,
capped at 1: eval v3's E2 objective), the turns and the items used.

The root action's draws are ranked by battle key v2's order (most wins, then
fought-HP on won draws, fewest turns, fewest losses, menu order) with the
potion gate: an item is never best, and never makes another action wrong
through the HP tie-break, only through the wins test.

    solve_state(scenario, prefix, draws=100, depth=2)      # gen_sft_battle state
    solve_battle(battle_factory, prefix=(), ...)           # any Battle
    judge(actions, draws_by_action)                        # eval v3's E1 rules
    play_solver(scenario, ...) / play_policy(scenario, ...) # whole battles

An episode can use the solver as its battle player: ``live_choice(battle,
start)`` values a live menu from the battle's ``BattleStart`` record (the
factory plus the choices so far), under the named ``FAST_CONFIGS`` setting (few
paired draws, depth 1, a per-decision time cap and a per-battle budget with the
heal rule as fallback); ``battle_call`` is that player for the harness. The
accepted default (DRAWS, DEPTH) is unchanged.

    .venv/bin/python spike/battle_solver.py time [N] [DEPTH]
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gen_sft_battle import (KEY_DRAWS, action_id, build_battle, key_margin,  # noqa: E402
                            key_offsets, make_scenario, rule_choice)

from pokellmon.data import MOVES, SPECIES, type_multiplier  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.game import SimUnsupported  # noqa: E402

# ``check_supported`` rebuilds the ported-move set on every battle build, which
# is most of ``build_battle``'s cost.  It is pure over static data, so the
# solver caches it in its own process: no game logic changes.
sim.learnable_moves = functools.cache(sim.learnable_moves)

DRAWS = KEY_DRAWS       # 100 paired offsets, as battle key v2
DEPTH = 2               # player decisions expanded, the root action included
MAX_TURNS = 400         # acts in one draw before it is unfinished
MAX_PROMPT_STEPS = 60   # send-out / shift answers before a draw is abandoned
WIN_OUTCOMES = ("won", "caught")

# A named fast setting for use inside an episode (docs/whiteout-diagnosis.md):
# fewer paired offsets, one player decision expanded, a per-decision time cap
# after which the caller falls back to the heal rule, and a shorter per-draw
# turn cap so one long draw cannot dominate. The accepted default above
# (DRAWS, DEPTH) is unchanged; solve_battle's defaults still read them.
FAST_CONFIGS = {
    "fast": {"draws": 10, "depth": 1, "policies": ("greedy", "heal"),
             "time_cap": 0.3, "battle_cap": 30.0, "max_turns": 150},
}

# -- catch-aware utility (step 5, docs/catching-labels-design.md) -------------
#
# Behind POKELLMON_SOLVER_CATCH=1 (off by default, so the old solver outputs
# and labels stay byte-identical). A wild battle with balls in the bag gets
# the ported ball actions (sim/battle.py adds them behind POKELLMON_SIM_CATCH);
# here they are valued by the design's utility instead of the win rank:
#
#   U(end) = P_badge(party, bag) - BALL_PRICE * balls_used
#            - HP_WEIGHT * hp_lost
#
# and a ball action analytically:
#
#   Q(b) = P_catch * U(party + caught) + (1 - P_catch) * E[U(after failed ball)]
#
# where P_catch is the exact ported probability (sim.catch_probability, never
# re-derived here) and the failure branch is the mean utility of the paired
# draws in which that throw failed. P_badge is the observable team-value
# heuristic: TEAM_VALUE (calibrated by paired rollouts,
# spike/calibrate_catch_value.py) per unit of warm-body quality (HP fraction
# times level factor up to CATCH_LEVEL_REF), plus a small fixed potion bonus.
# The design forbids hidden leader data and a type-coverage term until worlds
# expose the gym type in-game, so neither is in P_badge.
SOLVER_CATCH_ENV = "POKELLMON_SOLVER_CATCH"


def solver_catch_enabled() -> bool:
    """Whether the catch-aware utility and ball labels are switched on."""
    return os.environ.get(SOLVER_CATCH_ENV) == "1"


CATCH_MARGIN = 0.10          # utility margin kept (badge-probability units)
CATCH_BALL_PRICE = 0.02      # one ball's cost in badge-probability units
CATCH_HP_WEIGHT = 0.10       # weight on the HP fraction lost this battle
CATCH_POTION_BONUS = 0.02    # fixed bonus per usable potion, capped at two
CATCH_LEVEL_REF = 8          # world max level: a level-8 body is full quality
# Calibrated by spike/calibrate_catch_value.py on paired episode rollouts
# (catch-aware rule oracle until one wild mon is caught vs never catch, same
# world seed, fast solver player, badge rate to the gym; 3,000 paired worlds
# on rebalanced v3 catch worlds, step 5c); see docs/catching-labels-design.md
# section 5c. The step-5b value was 0.08.
CATCH_TEAM_VALUE = 0.406
HP_ITEM_IDS = frozenset(key for name, key in sim.ITEM_ID.items()
                        if name in sim.HP_ITEMS)


def mon_quality(mon) -> float:
    """A party mon's warm-body quality: HP fraction times its level factor
    (0.5 at level 0 rising to 1 at CATCH_LEVEL_REF)."""
    if mon.hp <= 0:
        return 0.0
    max_hp = mon.stats["max_hp"]
    hp_part = min(1.0, max(0.0, mon.hp / max_hp)) if max_hp else 0.0
    level_part = 0.5 + 0.5 * min(1.0, max(0.0, mon.level / CATCH_LEVEL_REF))
    return hp_part * level_part


def badge_probability(party, bag, team_value: float | None = None) -> float:
    """P_badge(party, bag): team value in badge-probability units, clipped to
    [0, 1]. Only observable fields: alive mons' HP and level, and potions in
    the bag (no hidden leader data, no type coverage)."""
    value = CATCH_TEAM_VALUE if team_value is None else team_value
    strength = sum(mon_quality(mon) for mon in party)
    potions = sum(count for item, count in bag.items()
                  if item in HP_ITEM_IDS and count > 0)
    total = value * strength + CATCH_POTION_BONUS * min(2, potions)
    return max(0.0, min(1.0, total))


def _ball_item(choice: str) -> int | None:
    """The item id of a ball ``item:<BALL>`` choice, else None."""
    if not choice.startswith("item:"):
        return None
    name = choice[len("item:"):].partition(":")[0]
    return sim.BALL_IDS.get(name)


def catch_success_utility(battle, action: str,
                          team_value: float | None = None) -> float:
    """U of the catch-success branch: the caught wild mon joins the party at
    its current HP/status (a full party sends it to the PC, so no party gain),
    one ball is spent, no HP is lost (the throw ends the battle)."""
    item = _ball_item(action)
    enemy = battle.active[1]
    party = list(battle.party)
    if len([mon for mon in party if True]) < sim.PARTY_SIZE:
        party.append(enemy.mon)
    bag = dict(battle.bag)
    bag[item] = bag.get(item, 0) - 1
    if bag[item] <= 0:
        del bag[item]
    return (badge_probability(party, bag, team_value)
            - CATCH_BALL_PRICE)


def ball_catch_probability(battle, action: str) -> float:
    """The exact P_catch of ``action`` against the battle's active foe, from
    the ported sim formula (sim.catch_probability)."""
    item = _ball_item(action)
    if item is None:
        raise ValueError(f"not a ball action: {action!r}")
    enemy = battle.active[1]
    return sim.catch_probability(
        sim.SPECIES[enemy.mon.species]["catch_rate"],
        sim.BALL_CATCH_BONUSES[item], enemy.mon.stats["max_hp"],
        enemy.mon.hp, enemy.status1)
# Counters of the in-episode player's last runs (a spike tool reads them to
# report how often the deadline cut a decision).
LIVE_STATS = {"calls": 0, "timeouts": 0, "cached": 0, "different": 0,
              "seconds": 0.0}
# The actions the harness can actually carry out inside an episode: the
# battle BAG screen is not ported, so an item can never be played there.
HARNESS_ACTIONS = ("fight", "switch", "run")


class SolverTimeout(Exception):
    """The deadline passed; the caller falls back to the heal rule."""

# The fixed portfolio of leaf policies.
PORTFOLIO = ("greedy", "heal", "status", "setup")
HEAL_FRACTION = 1 / 3   # the heal rule: a potion at a third of HP or less
SETUP_USES = 2          # the set-up rule: at most two boosting moves
SETUP_HP = 0.5          # ... while above half HP

# The moves the status-first policy treats as a status move (the task's list:
# sleep / paralysis / poison / toxic / confusion).  Confusion is not ported
# (EFFECT_CONFUSE is not in PORTED_EFFECTS), so it can never be offered.
STATUS_EFFECTS = {"EFFECT_SLEEP": 5, "EFFECT_PARALYZE": 4, "EFFECT_TOXIC": 3,
                  "EFFECT_POISON": 2, "EFFECT_CONFUSE": 1}

# eval v3's E1 pre-registered constants (spike/eval_battle_sim.py).
ALPHA = 0.05
WIN_GAP = 0.10
HP_GAP = 0.15


# -- draws and the wrong-action rule ----------------------------------------
#
# A draw is a dict with "outcome" (won / caught / lost / ran / ...), "fought_hp"
# (0..1), "turns" and "items".  draws[action][i] is the same RNG offset for
# every action (paired).  This mirrors spike/eval_battle_sim.py, with the
# potion gate added; it is kept here so battle_solver imports nothing back.

def is_win(draw: dict) -> bool:
    return draw["outcome"] in WIN_OUTCOMES


def _compensated_sum(values) -> float:
    """CPython 3.12+'s ``sum`` of floats (bltinmodule.c: Neumaier
    compensation, the compensation added once at the end), spelled out so a
    runtime whose ``sum`` adds plainly (PyPy 3.11) gives the same bits."""
    total = comp = 0.0
    for value in values:
        step = total + value
        if abs(total) >= abs(value):
            comp += (total - step) + value
        else:
            comp += (value - step) + total
        total = step
    if comp and math.isfinite(comp):
        total += comp
    return total


# fought-HP is a rank key (rank_of), so its mean must match across runtimes.
_float_sum = (sum if sys.implementation.name == "cpython"
              and sys.version_info >= (3, 12) else _compensated_sum)


def draw_stats(taken: list[dict]) -> dict:
    """One action's draws: wins, losses, runs, errors, fought-HP and turns on
    won draws, items used per draw and per win."""
    won = [draw for draw in taken if is_win(draw)]
    errors = sum(draw["outcome"] == "error" for draw in taken)
    return {"draws": len(taken), "wins": len(won),
            "losses": sum(draw["outcome"] == "lost" for draw in taken),
            "runs": len(taken) - len(won)
            - sum(draw["outcome"] == "lost" for draw in taken) - errors,
            "errors": errors,
            "hp": (_float_sum(draw["fought_hp"] for draw in won) / len(won)
                   if won else 0.0),
            "turns": (sum(draw["turns"] for draw in won) / len(won)
                      if won else 0.0),
            "items": sum(draw["items"] for draw in taken) / max(1, len(taken)),
            "items_per_win": (sum(draw["items"] for draw in won) / len(won)
                              if won else 0.0)}


def rank_of(stats: dict, position: int) -> tuple:
    """Battle key v2's order: most wins; then fought-HP on won draws; then
    fewest turns per win; then fewest losses; then the menu's own order."""
    return (stats["wins"], stats["hp"], -stats["turns"], -stats["losses"],
            -position)


def sign_test_p(worse: int, better: int) -> float:
    """Exact one-sided sign test: P(X >= worse) under Bin(n, 1/2)."""
    n = worse + better
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(worse, n + 1))
    return min(1.0, tail / 2 ** n)


def win_rule(candidate: str, best: str, draws: dict[str, list[dict]],
             alpha: float = ALPHA, gap: float = WIN_GAP) -> dict | None:
    """E1 rule 1: the candidate's win rate is at least ``gap`` below the
    best's, and an exact sign test on the draws where exactly one won
    rejects "equal" at ``alpha`` (one-sided)."""
    n = len(draws[best])
    wins = {name: sum(is_win(draw) for draw in draws[name])
            for name in (candidate, best)}
    if (wins[best] - wins[candidate]) / n < gap - 1e-12:
        return None
    best_only = sum(is_win(db) and not is_win(dc) for dc, db in
                    zip(draws[candidate], draws[best]))
    cand_only = sum(is_win(dc) and not is_win(db) for dc, db in
                    zip(draws[candidate], draws[best]))
    p = sign_test_p(best_only, cand_only)
    if p >= alpha:
        return None
    return {"gap": round((wins[best] - wins[candidate]) / n, 4), "p": p,
            "discordant": {"candidate_won": cand_only, "best_won": best_only}}


def is_survival(draw: dict) -> bool:
    """A draw the player came out of alive: a win (won / caught) or a run
    (``draw_stats`` counts a flee and an unfinished draw as ``runs``; a loss
    and an error are not survival)."""
    return draw["outcome"] not in ("lost", "error")


def run_rule(run: str, reference: str, draws: dict[str, list[dict]],
             wild: bool, alpha: float = ALPHA, gap: float = WIN_GAP) -> dict | None:
    """The run rule for wild battles: flee when fleeing survives better than
    the best non-run action wins.

    ``run`` is the label when it is offered, the battle is wild, its survival
    rate (won or ran: not lost) is at least ``gap`` above the best non-run
    action's win rate, and an exact one-sided sign test on the paired draws
    rejects "equal" at ``alpha`` (discordant draws where exactly one of the
    two survived or won, counted in run's favour). Trainer battles cannot be
    fled (the game refuses), so ``wild`` False always returns None.

    The potion gate is unchanged: an item is still only the best action
    through the wins test, and ``reference`` is the best non-run action under
    that gate. Returns the test's numbers, or None when the rule does not
    fire (so the caller keeps the existing verdict).
    """
    if not wild or run not in draws or reference not in draws or reference == run:
        return None
    n = len(draws[reference])
    if not n or len(draws[run]) != n:
        return None
    run_stats = draw_stats(draws[run])
    ref_stats = draw_stats(draws[reference])
    survival = (run_stats["wins"] + run_stats["runs"]) / n
    win_rate = ref_stats["wins"] / n
    if survival - win_rate < gap - 1e-12:
        return None
    run_better = sum(is_survival(dr) and not is_win(db)
                     for dr, db in zip(draws[run], draws[reference]))
    ref_better = sum(is_win(db) and not is_survival(dr)
                     for dr, db in zip(draws[run], draws[reference]))
    p = sign_test_p(run_better, ref_better)
    if p >= alpha:
        return None
    return {"survival": round(survival, 4),
            "reference_win_rate": round(win_rate, 4),
            "gap": round(survival - win_rate, 4), "p": p,
            "discordant": {"run_survived": run_better,
                           "reference_won": ref_better}}


def hp_rule(candidate: str, reference: str, draws: dict[str, list[dict]],
            alpha: float = ALPHA, gap: float = HP_GAP) -> dict | None:
    """E1 rule 2, judged against ``reference`` (the best non-item when the
    best is an item, so an item never makes another action wrong by HP):
    both win at least half their draws, the candidate's mean fought-HP on
    draws both won is at least ``gap`` below the reference's, and a paired
    sign test rejects at ``alpha``."""
    n = len(draws[reference])
    wins = {name: sum(is_win(draw) for draw in draws[name])
            for name in (candidate, reference)}
    if wins[candidate] < n / 2 or wins[reference] < n / 2:
        return None
    both = [(dc, dr) for dc, dr in zip(draws[candidate], draws[reference])
            if is_win(dc) and is_win(dr)]
    if not both:
        return None
    mean = {name: sum(draw["fought_hp"] for draw in taken) / len(taken)
            for name, taken in (("candidate", [dc for dc, _ in both]),
                                ("reference", [dr for _, dr in both]))}
    if mean["candidate"] > mean["reference"] - gap:
        return None
    ref_higher = sum(dr["fought_hp"] > dc["fought_hp"] for dc, dr in both)
    cand_higher = sum(dc["fought_hp"] > dr["fought_hp"] for dc, dr in both)
    p = sign_test_p(ref_higher, cand_higher)
    if p >= alpha:
        return None
    return {"hp": round(mean["candidate"], 4),
            "reference_hp": round(mean["reference"], 4), "p": p,
            "pairs": len(both)}


def gated_rank(actions: list[str], scores: dict[str, dict]) -> list[str]:
    """Battle key v2's rank with the potion gate folded in: an item is ranked
    below every non-item it does not beat strictly on wins (never ahead of one
    through the HP tie-break)."""
    position = {action: index for index, action in enumerate(actions)}
    ranked = sorted(actions, key=lambda a: rank_of(scores[a], position[a]),
                    reverse=True)
    if not ranked or not ranked[0].startswith("item:"):
        return ranked
    item = ranked[0]
    non_items = [action for action in ranked if not action.startswith("item:")]
    if not non_items or scores[item]["wins"] > scores[non_items[0]]["wins"]:
        return ranked
    # Put the item after the last non-item that ties or beats it on wins.
    rest = ranked[1:]
    cut = len(rest)
    for index, action in enumerate(rest):
        if action.startswith("item:"):
            continue
        if scores[action]["wins"] < scores[item]["wins"]:
            cut = index
            break
    return rest[:cut] + [item] + rest[cut:]


def judge(actions: list[str], draws: dict[str, list[dict]],
          alpha: float = ALPHA, win_gap: float = WIN_GAP,
          hp_gap: float = HP_GAP) -> dict:
    """E1's pre-registered judgement of one state from paired draws, with the
    potion gate: an item is never best, and never makes another action wrong,
    through the HP tie-break (only through the wins test)."""
    if not actions:
        raise ValueError("a state needs at least one action")
    lengths = {len(draws[action]) for action in actions}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("actions must be paired draw by draw, got "
                         f"{sorted(lengths)}")
    n = lengths.pop()
    scores = {action: draw_stats(draws[action]) for action in actions}
    rank = gated_rank(actions, scores)
    best = rank[0]
    non_items = [action for action in rank if not action.startswith("item:")]
    hp_reference = best if not best.startswith("item:") else (
        non_items[0] if non_items else None)
    wrong = {}
    for action in actions:
        if action == best:
            continue
        found = {}
        by_wins = win_rule(action, best, draws, alpha, win_gap)
        if by_wins is not None:
            found["wins"] = by_wins
        if (hp_reference is not None and action != hp_reference
                and not action.startswith("item:")):
            by_hp = hp_rule(action, hp_reference, draws, alpha, hp_gap)
            if by_hp is not None:
                found["hp"] = by_hp
        if found:
            wrong[action] = found
    return {"scores": scores, "rank": rank, "best": best, "wrong": wrong,
            "informative": bool(wrong), "margin": key_margin(n)}


# -- the battle walk --------------------------------------------------------

@dataclass
class _Walk:
    """One determinized line: the battle, the party indexes that fought since
    the decision, and the acts and items spent."""
    battle: object
    fought: set = field(default_factory=set)
    acts: int = 0
    items: int = 0
    balls: int = 0
    error: str = ""


@dataclass
class _Ctx:
    hp_at_decision: list
    policies: tuple
    max_turns: int = MAX_TURNS
    team_value: float | None = None


def _is_menu(battle) -> bool:
    """A normal action menu: no send-out / shift prompt and a fight choice."""
    return (battle.outcome is None and battle.prompt is None
            and any(choice.startswith("fight:") for choice in battle.choices()))


def _act(walk: _Walk, choice: str) -> None:
    if choice.startswith("item:"):
        walk.items += 1
    if _ball_item(choice) is not None:
        walk.balls += 1
    walk.fought.add(walk.battle.active_index[0])
    walk.battle.act(choice)
    walk.acts += 1
    walk.fought.add(walk.battle.active_index[0])


def _to_menu(walk: _Walk, max_steps: int = MAX_PROMPT_STEPS,
            log: list | None = None) -> None:
    """Answer send-out / shift / learn prompts with the rule until the battle
    reaches a menu, ends, or waits on something the rule cannot answer.
    ``log`` (when given) records every choice, so a whole battle's prefix can
    be replayed exactly."""
    steps = 0
    while (walk.battle.outcome is None and walk.battle.prompt is not None
           and steps < max_steps):
        choice = rule_choice(walk.battle)
        if choice is None:
            break
        _act(walk, choice)
        if log is not None:
            log.append(choice)
        steps += 1


def _open(factory, prefix, offset: int, path: tuple) -> _Walk:
    """A fresh battle at ``prefix``, after ``offset`` idle draws, then
    ``path`` acted (prompts answered).  The only way to fork a battle: the
    simulator is a generator and cannot be copied, so every rollout replays.
    """
    try:
        battle = factory()
        for choice in prefix:
            battle.act(choice)
        for _ in range(offset):
            battle.rng.next()
        walk = _Walk(battle)
        walk.fought.add(battle.active_index[0])
        for choice in path:
            _to_menu(walk)
            if battle.outcome is not None:
                break
            if choice not in battle.choices():
                walk.error = f"{choice!r} is not one of {battle.choices()}"
                return walk
            _act(walk, choice)
        return walk
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        return _Walk(None, error=f"{type(exc).__name__}: {str(exc)[:120]}")


def _draw(walk: _Walk, ctx: _Ctx) -> dict:
    """The walk's draw: outcome, fought-HP fraction (HP at the decision as
    the base, capped at 1), turns and items; or the error."""
    if walk.error or walk.battle is None:
        return {"outcome": "error", "fought_hp": 0.0, "turns": 0, "items": 0,
                "error": walk.error or "no battle"}
    battle = walk.battle
    hp = sum(battle.party[index].hp for index in walk.fought)
    base = sum(ctx.hp_at_decision[index] for index in walk.fought)
    draw = {"outcome": battle.outcome or "unfinished",
            "fought_hp": min(1.0, hp / base) if base else 0.0,
            "turns": walk.acts, "items": walk.items}
    if ctx.team_value is not None:
        team = badge_probability(battle.party, battle.bag, ctx.team_value)
        draw["utility"] = (team - CATCH_BALL_PRICE * walk.balls
                           - CATCH_HP_WEIGHT * (1.0 - draw["fought_hp"]))
        draw["balls"] = walk.balls
    return draw


def _draw_key(draw: dict) -> tuple:
    """The search's order over draws: win, then fought-HP, then the faster and
    the cheaper win (an error ranks below a loss). In catch mode the draw's
    utility is the primary key."""
    if draw.get("error"):
        return (-1, 0.0, 0, 0)
    if "utility" in draw:
        return (draw["utility"], draw["fought_hp"], -draw["turns"],
                -draw["items"])
    return (1 if is_win(draw) else 0, draw["fought_hp"], -draw["turns"],
            -draw["items"])


def _better(a: dict | None, b: dict | None) -> dict | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if _draw_key(a) >= _draw_key(b) else b


# -- the portfolio of leaf policies -----------------------------------------

@dataclass
class _PolicyState:
    status_used: bool = False
    setup_uses: int = 0


def _best_damaging_kind(battle) -> str:
    """Whether the player's best damaging move is physical or special."""
    best, kind = -1.0, "physical"
    me = battle.active[0].mon
    foe = battle.active[1].mon
    for slot, move in enumerate(me.moves):
        data = MOVES[move]
        if me.pp[slot] <= 0 or data["power"] <= 0:
            continue
        score = (data["power"]
                 * type_multiplier(data["type"],
                                   SPECIES[foe.species]["battle_types"]))
        if score > best:
            best, kind = score, ("physical" if sim.is_type_physical(
                data["type_id"]) else "special")
    return kind


def _foe_physical(battle) -> bool:
    """Whether the foe's best damaging move is physical."""
    best, physical = -1.0, True
    foe = battle.active[1].mon
    me = battle.active[0].mon
    for slot, move in enumerate(foe.moves):
        data = MOVES[move]
        if foe.pp[slot] <= 0 or data["power"] <= 0:
            continue
        score = (data["power"]
                 * type_multiplier(data["type"], SPECIES[me.species]["battle_types"]))
        if score > best:
            best, physical = score, sim.is_type_physical(data["type_id"])
    return physical


def _heal_choice(battle) -> str | None:
    """The best potion on the active mon, when it is at a third of HP or
    less: most HP actually restored, the cheaper item on a tie."""
    active = battle.active[0].mon
    if active.hp * 3 > active.stats["max_hp"]:
        return None
    best = None
    for choice in battle.choices():
        if not choice.startswith("item:"):
            continue
        name, _, index = choice[len("item:"):].partition(":")
        if index and int(index) != battle.active_index[0]:
            continue
        if name not in sim.HP_ITEMS:
            continue  # a ball is not a healing item (the BAG lists both)
        amount = sim.HP_ITEMS[name]
        missing = active.stats["max_hp"] - active.hp
        healed = missing if amount == 255 else min(amount, missing)
        if healed <= 0:
            continue
        key = (healed, -amount)
        if best is None or key > best[0]:
            best = (key, choice)
    return best[1] if best else None


def _status_slot(battle) -> int | None:
    """The best usable status move (sleep, then paralysis, toxic, poison,
    confusion), skipping a move the foe is immune to."""
    foe = battle.active[1].mon
    best = None
    for choice in battle.choices():
        if not choice.startswith("fight:") or choice == "fight:struggle":
            continue
        slot = int(choice.partition(":")[2])
        move = battle.active[0].mon.moves[slot]
        effect = MOVES[move]["effect"]
        score = STATUS_EFFECTS.get(effect)
        if score is None:
            continue
        if type_multiplier(MOVES[move]["type"],
                           SPECIES[foe.species]["battle_types"]) == 0:
            continue
        if best is None or score > best[0]:
            best = (score, slot)
    return best[1] if best else None


def _setup_slot(battle) -> int | None:
    """The best usable own stat-raising / foe stat-lowering move that can
    still move a stage, scored by amount and by what this battle uses:
    attack for our damage, defence against the foe's."""
    me, foe = battle.active[0], battle.active[1]
    our_kind = _best_damaging_kind(battle)
    foe_physical = _foe_physical(battle)
    best = None
    for choice in battle.choices():
        if not choice.startswith("fight:") or choice == "fight:struggle":
            continue
        slot = int(choice.partition(":")[2])
        move = me.mon.moves[slot]
        kind = sim.PORTED_EFFECTS.get(MOVES[move]["effect"])
        if not kind or kind[0] != "stat":
            continue
        stat, amount = kind[1], kind[2]
        if amount > 0:
            if me.stages[stat] >= 6:
                continue
            relevance = {sim.STAT_ATK: 5 if our_kind == "physical" else 1,
                         sim.STAT_SPATK: 5 if our_kind == "special" else 1,
                         sim.STAT_DEF: 5 if foe_physical else 1,
                         sim.STAT_SPDEF: 1 if foe_physical else 5,
                         sim.STAT_SPEED: 3}.get(stat, 0)
        else:
            if foe.stages[stat] <= 0:
                continue
            relevance = {sim.STAT_ATK: 5 if foe_physical else 1,
                         sim.STAT_SPATK: 1 if foe_physical else 5,
                         sim.STAT_DEF: 5 if our_kind == "physical" else 1,
                         sim.STAT_SPDEF: 1 if our_kind == "special" else 5,
                         sim.STAT_SPEED: 3}.get(stat, 0)
        score = abs(amount) * 10 + relevance
        if best is None or score > best[0]:
            best = (score, slot)
    return best[1] if best else None


_UNSET = object()


class _StepMemo:
    """``rule_choice`` and ``_is_menu`` of the battle at one ``_playout``
    step, shared by the playing policy and its shadows (both are pure in the
    battle state, which changes only when the battle acts).  ``battle`` is
    None outside a step, so every other caller computes afresh."""
    battle = None
    rule = _UNSET
    menu = _UNSET


def _rule(battle) -> str | None:
    if _StepMemo.battle is not battle:
        return rule_choice(battle)
    if _StepMemo.rule is _UNSET:
        _StepMemo.rule = rule_choice(battle)
    return _StepMemo.rule


def _menu(battle) -> bool:
    if _StepMemo.battle is not battle:
        return _is_menu(battle)
    if _StepMemo.menu is _UNSET:
        _StepMemo.menu = _is_menu(battle)
    return _StepMemo.menu


def _greedy(battle, state: _PolicyState) -> str | None:
    return _rule(battle)


def _heal(battle, state: _PolicyState) -> str | None:
    if _menu(battle):
        item = _heal_choice(battle)
        if item:
            return item
    return _rule(battle)


def _heal_run(battle, state: _PolicyState) -> str | None:
    """The heal rule, and in a wild battle flee at a third of HP or less when
    no healing item is usable (the E5 calibration arm for the survived rate)."""
    if _menu(battle):
        item = _heal_choice(battle)
        if item:
            return item
        active = battle.active[0].mon
        if (not battle.trainer and "run" in battle.choices()
                and active.hp * 3 <= active.stats["max_hp"]):
            return "run"
    return _rule(battle)


def _status(battle, state: _PolicyState) -> str | None:
    if not state.status_used and _menu(battle) \
            and battle.active[1].status1 == 0:
        slot = _status_slot(battle)
        if slot is not None:
            state.status_used = True
            return f"fight:{slot}"
    return _heal(battle, state)


def _setup(battle, state: _PolicyState) -> str | None:
    if state.setup_uses < SETUP_USES and _menu(battle) \
            and battle.active[0].mon.hp * 2 > battle.active[0].mon.stats["max_hp"]:
        slot = _setup_slot(battle)
        if slot is not None:
            state.setup_uses += 1
            return f"fight:{slot}"
    return _heal(battle, state)


POLICIES = {"greedy": _greedy, "heal": _heal, "status": _status,
            "setup": _setup, "heal_run": _heal_run}


def _shadow_choice(name: str, battle, state: _PolicyState) -> str | None:
    choice = POLICIES[name](battle, state)
    return _rule(battle) if choice is None else choice


def _playout(walk: _Walk, choose, ctx: _Ctx,
             shadows: dict | None = None) -> dict:
    """Play the walk's battle to its end (or the cap) with one policy.

    ``shadows`` (policy name -> its own ``_PolicyState``) are other policies
    checked at every step: one that would pick a different choice (or raises
    while picking) is dropped.  The sim is deterministic given the choices, so
    a shadow still in the dict at the end would have played exactly this
    battle and has exactly this draw."""
    battle = walk.battle
    state = _PolicyState()
    turns = walk.acts
    items = walk.items
    shadows = {} if shadows is None else shadows
    try:
        while battle.outcome is None and turns < ctx.max_turns:
            _StepMemo.battle, _StepMemo.rule, _StepMemo.menu = battle, _UNSET, _UNSET
            try:
                choice = choose(battle, state)
                if choice is None:
                    choice = _rule(battle)
            except Exception:
                shadows.clear()
                raise
            for name in list(shadows):
                try:
                    same = _shadow_choice(name, battle, shadows[name]) == choice
                except Exception:
                    same = False
                if not same:
                    del shadows[name]
            if choice is None:
                break
            if choice not in battle.choices():
                return {"outcome": "error", "fought_hp": 0.0, "turns": turns,
                        "items": items,
                        "error": f"{choice!r} is not one of "
                                 f"{battle.choices()}"}
            if choice.startswith("item:"):
                items += 1
            if _ball_item(choice) is not None:
                walk.balls += 1
            walk.fought.add(battle.active_index[0])
            _StepMemo.battle = None
            battle.act(choice)
            turns += 1
            walk.fought.add(battle.active_index[0])
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        return {"outcome": "error", "fought_hp": 0.0, "turns": turns,
                "items": items,
                "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    finally:
        _StepMemo.battle = None
    walk.acts, walk.items = turns, items
    return _draw(walk, ctx)


def _policy_draws(factory, prefix, offset: int, path: tuple,
                  ctx: _Ctx, walk: _Walk | None = None) -> dict[str, dict]:
    """Every portfolio policy's draw played from the end of ``path``.
    ``walk`` (when given) is an already-opened walk at the menu at the end of
    ``path``: the first policy reuses it instead of replaying the battle.
    A policy that would play exactly the same choices as one already played
    takes its draw without replaying (``_playout``'s shadows)."""
    draws: dict[str, dict] = {}
    for name in ctx.policies:
        if name in draws:
            continue
        if walk is not None:
            opened, walk = walk, None
        else:
            opened = _open(factory, prefix, offset, path)
        pending = [other for other in ctx.policies
                   if other not in draws and other != name]
        if opened.battle is None:
            draw, same = _draw(opened, ctx), pending
        else:
            _to_menu(opened)
            if opened.battle.outcome is not None:
                draw, same = _draw(opened, ctx), pending
            else:
                shadows = {other: _PolicyState() for other in pending}
                draw = _playout(opened, POLICIES[name], ctx, shadows)
                same = list(shadows)
        draws[name] = draw
        for other in same:
            draws[other] = dict(draw)
    return draws


def _portfolio(factory, prefix, offset: int, path: tuple,
               ctx: _Ctx, walk: _Walk | None = None) -> dict:
    """The best draw of the portfolio played from the end of ``path``, the
    draws folded in portfolio order so ties resolve as before."""
    draws = _policy_draws(factory, prefix, offset, path, ctx, walk)
    best = None
    for name in ctx.policies:
        best = _better(best, draws[name])
    return best


def _node(factory, prefix, offset: int, path: tuple, depth_left: int,
          ctx: _Ctx) -> dict:
    """One offset's best draw from the end of ``path``, with ``depth_left``
    player decisions still to expand."""
    walk = _open(factory, prefix, offset, path)
    if walk.battle is None:
        return _draw(walk, ctx)
    _to_menu(walk)
    if walk.battle.outcome is not None:
        return _draw(walk, ctx)
    if depth_left <= 0 or not _is_menu(walk.battle):
        return _portfolio(factory, prefix, offset, path, ctx, walk)
    best = None
    for choice in list(walk.battle.choices()):
        draw = _node(factory, prefix, offset, path + (choice,),
                     depth_left - 1, ctx)
        best = _better(best, draw)
    return best


# -- the solver ------------------------------------------------------------

def _can_stop(taken: dict[str, list[dict]], total: int, done: int,
              min_draws: int) -> bool:
    """Whether the label can no longer change in the remaining ``total - done``
    draws (the adaptive-draw study's rule, used by ``solve_battle``).

    The best action's win count leads every other action's by more than the
    draws left: even if it loses all of them and one rival wins all of them, no
    rival can reach it on wins, so the win-first rank (and the potion gate,
    which only reorders on wins) keeps the same best. Every remaining draw can
    add at most one win to an action, so the bound is deterministic, not
    statistical. No stop while any prefix draw is an error (an all-error action
    is unsupported in the full run, which a prefix must not decide early).
    """
    if done < min_draws or done >= total:
        return False
    wins = {}
    for name, rows in taken.items():
        prefix = rows[:done]
        if any(row.get("error") for row in prefix):
            return False
        wins[name] = sum(is_win(draw) for draw in prefix)
    ordered = sorted(wins.values(), reverse=True)
    leader = ordered[0]
    second = ordered[1] if len(ordered) > 1 else -1
    return leader - second > total - done


def judge_catch(actions: list[str], taken: dict[str, list[dict]],
                root_battle, margin: float | None = None,
                team_value: float | None = None) -> dict:
    """The catch-mode judgement of one state: every action's expected utility
    under U, ball actions valued analytically from sim.catch_probability and
    the failure draws, and a label only when the best beats the second by at
    least ``margin`` (docs/catching-labels-design.md)."""
    margin = CATCH_MARGIN if margin is None else margin
    value = CATCH_TEAM_VALUE if team_value is None else team_value
    scores, balls = {}, {}
    for action in actions:
        rows = taken[action]
        stats = draw_stats(rows)
        if _ball_item(action) is not None:
            # A trainer blocks the ball: it can never catch there, so its
            # value is the failure branch only (and it is not a label).
            p_catch = (0.0 if root_battle.trainer
                       else ball_catch_probability(root_battle, action))
            u_success = catch_success_utility(root_battle, action, value)
            failures = [row["utility"] for row in rows
                        if not row.get("error")
                        and row.get("outcome") != "caught"
                        and "utility" in row]
            u_fail = (sum(failures) / len(failures) if failures
                      else u_success)
            utility = p_catch * u_success + (1.0 - p_catch) * u_fail
            balls[action] = {"p_catch": round(p_catch, 6),
                             "u_success": round(u_success, 6),
                             "u_fail": round(u_fail, 6),
                             "utility": round(utility, 6)}
        else:
            values = [row["utility"] for row in rows
                      if not row.get("error") and "utility" in row]
            utility = (sum(values) / len(values) if values else -1.0)
        stats["utility"] = round(utility, 6)
        scores[action] = stats
    position = {action: index for index, action in enumerate(actions)}
    # The potion gate for healing items stays: a non-ball item is never the
    # label (its utility is still scored, but it cannot decide the pick); ball
    # actions are ranked directly by the utility U, as the design requires.
    candidates = [action for action in actions
                  if not (action.startswith("item:")
                          and (_ball_item(action) is None
                               or root_battle.trainer))]
    if not candidates:
        candidates = list(actions)
    ranked = sorted(candidates, key=lambda a: (scores[a]["utility"],
                                               -position[a]), reverse=True)
    best = ranked[0]
    best_utility = scores[best]["utility"]
    gap = (best_utility - scores[ranked[1]]["utility"]
           if len(ranked) > 1 else 0.0)
    wrong = {}
    for action in ranked[1:]:
        delta = best_utility - scores[action]["utility"]
        if delta >= margin - 1e-12:
            wrong[action] = {"utility_gap": round(delta, 6),
                             "utility": scores[action]["utility"],
                             "best_utility": best_utility}
    return {"scores": scores, "rank": ranked, "best": best, "wrong": wrong,
            "informative": bool(wrong), "margin": margin,
            "catch_mode": True, "catch_value": value,
            "utility": {a: scores[a]["utility"] for a in actions},
            "utility_gap": round(gap, 6), "balls": balls}


def solve_battle(battle_factory, prefix=(), draws: int = DRAWS,
                 depth: int = DEPTH, policies=PORTFOLIO,
                 offsets=None, workers: int = 1,
                 deadline: float | None = None,
                 max_turns: int = MAX_TURNS,
                 adaptive: int | None = None,
                 adaptive_min: int = 50,
                 team_value: float | None = None) -> dict:
    """Value every offered action of the state at ``prefix``.

    Returns ``unsupported`` when the prefix cannot be replayed, or when some
    offered action has no finishable draw at all.  Otherwise ``draws`` maps
    each action (key v2's spelling) to its N draws and ``judge``'s fields
    (scores, rank, best, wrong, informative) rank them.  ``deadline`` (a
    ``time.monotonic`` instant) raises ``SolverTimeout`` between offsets
    instead of finishing: the partial draws are discarded.  ``max_turns`` is
    the act cap of one draw.  ``adaptive`` (a batch size, default off) draws
    the offsets in batches and stops once ``_can_stop`` proves the label can
    no longer change; ``adaptive_min`` is the smallest draw count it may stop
    at.  With it on, ``draws`` in the result is still the planned count and
    ``adaptive`` records where it stopped; the draws kept are the leading
    offsets, exactly the full run's prefix.
    """
    offsets = tuple(key_offsets(draws)) if offsets is None else tuple(offsets)
    policies = tuple(policies)
    root = _open(battle_factory, prefix, 0, ())
    if root.battle is None:
        return {"unsupported": f"replay: {root.error}"}
    _to_menu(root)
    if root.battle.outcome is not None:
        return {"unsupported": "the battle is over at the decision"}
    raw = list(root.battle.choices())
    if not raw:
        return {"unsupported": "the battle waits on nothing"}
    catch_mode = solver_catch_enabled()
    tv = ((CATCH_TEAM_VALUE if team_value is None else team_value)
          if catch_mode else None)
    ctx = _Ctx(hp_at_decision=[mon.hp for mon in root.battle.party],
               policies=policies, max_turns=max_turns, team_value=tv)

    def expire() -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise SolverTimeout("the decision's time cap passed")

    names = [action_id(choice) for choice in raw]
    taken: dict[str, list[dict]] = {}
    stopped_at = None
    if depth <= 0:
        # Depth 0 expands no decision: every action gets the same draws (the
        # portfolio on the state itself), so only the menu order decides.
        rows = []
        for offset in offsets:
            expire()
            rows.append(_portfolio(battle_factory, prefix, offset, (), ctx))
        taken = {name: list(rows) for name in names}
        judged = (judge_catch(names, taken, root.battle, team_value=tv)
                  if catch_mode else judge(names, taken))
        result = {"draws": len(offsets), "depth": depth,
                  "policies": list(policies), "actions": names,
                  **judged, "draws_by_action": taken}
        if adaptive:
            result["adaptive"] = {"batch": adaptive, "stopped_at": len(offsets)}
        return result
    if adaptive and workers > 1:
        # The batch decision is sequential; a process pool cannot be stopped
        # between batches, so adaptive draws run on this process.
        workers = 1
    if adaptive:
        rows_by = {name: [] for name in names}
        done = 0
        while done < len(offsets):
            piece = offsets[done:done + adaptive]
            for choice, name in zip(raw, names):
                expire()
                for offset in piece:
                    rows_by[name].append(
                        _node(battle_factory, prefix, offset, (choice,),
                              depth - 1, ctx))
            done += len(piece)
            if _can_stop(rows_by, len(offsets), done, adaptive_min):
                stopped_at = done
                break
        for name in names:
            errors = [row for row in rows_by[name] if row.get("error")]
            if len(errors) == len(rows_by[name]):
                return {"unsupported": f"{name}: {errors[0]['error']}"}
        taken = {name: rows for name, rows in rows_by.items()}
    else:
        for choice, name in zip(raw, names):
            expire()
            if workers > 1 and offsets:
                chunk = max(1, len(offsets) // workers)
                pieces = [offsets[i:i + chunk] for i in range(0, len(offsets), chunk)]
                with cf.ProcessPoolExecutor(min(workers, len(pieces))) as pool:
                    jobs = [pool.submit(_offset_job, battle_factory, prefix,
                                        piece, depth, policies, ctx.hp_at_decision,
                                        (choice,), tv) for piece in pieces]
                    rows = [draw for job in jobs for draw in job.result()]
            else:
                rows = []
                for offset in offsets:
                    expire()
                    rows.append(_node(battle_factory, prefix, offset, (choice,),
                                      depth - 1, ctx))
            errors = [row for row in rows if row.get("error")]
            if len(errors) == len(rows):
                return {"unsupported": f"{name}: {errors[0]['error']}"}
            taken[name] = rows
    judged = (judge_catch(names, taken, root.battle, team_value=tv)
              if catch_mode else judge(names, taken))
    result = {"draws": len(offsets), "depth": depth,
              "policies": list(policies), "actions": names,
              **judged, "draws_by_action": taken}
    if adaptive:
        result["adaptive"] = {"batch": adaptive,
                              "stopped_at": stopped_at or len(offsets)}
    return result


def _offset_job(factory, prefix, offsets, depth, policies, hp_at_decision,
                path, team_value=None) -> list[dict]:
    """One worker: the draws of one action over a slice of offsets."""
    ctx = _Ctx(hp_at_decision=hp_at_decision, policies=tuple(policies),
               team_value=team_value)
    return [_node(factory, prefix, offset, path, depth - 1, ctx)
            for offset in offsets]


class _ScenarioFactory:
    """``build_battle(scenario)`` as a picklable factory, so solve_state can
    hand it to worker processes (a lambda cannot be pickled)."""

    def __init__(self, scenario: dict) -> None:
        self.scenario = scenario

    def __call__(self):
        return build_battle(self.scenario)


def solve_state(scenario: dict, prefix=(), draws: int = DRAWS,
                depth: int = DEPTH, policies=PORTFOLIO, offsets=None,
                workers: int = 1, adaptive: int | None = None,
                adaptive_min: int = 50, team_value: float | None = None) -> dict:
    """The solver on a gen_sft_battle scenario at ``prefix`` (the choices
    logged so far).  Each worker rebuilds the battle from the scenario, so
    the pool needs nothing live."""
    return solve_battle(_ScenarioFactory(scenario), tuple(prefix),
                        draws=draws, depth=depth, policies=policies,
                        offsets=offsets, workers=workers, adaptive=adaptive,
                        adaptive_min=adaptive_min, team_value=team_value)


# -- whole battles ---------------------------------------------------------

def _finish_draw(walk: _Walk, ctx: _Ctx) -> dict:
    """The walk's draw after prompts are answered: outcome, fought-HP, turns,
    items."""
    _to_menu(walk, ctx.max_turns)
    return _draw(walk, ctx)


def play_policy(scenario: dict, policy: str = "heal", draws: int = DRAWS,
                depth: int = DEPTH, max_decisions: int = 40,
                record: list | None = None, policies=PORTFOLIO) -> dict:
    """Play a whole battle with one arm and return its metrics.

    ``policy`` is a portfolio name (a fixed policy at every decision),
    ``"random"`` (uniform over the offered actions at every menu, seeded by
    the scenario) or ``"solver"`` (the solver's best action at every menu
    decision, over ``policies``).  The battle is the scenario's own; metrics:
    outcome, whether it won, the fought-HP fraction (mons ever on the field,
    final HP over HP at the start, capped at 1), items used and turns.
    ``record`` (solver only) collects each menu decision: index, the prefix
    before it, the solver's action and the rule's.
    """
    battle = build_battle(scenario)
    hp_at_start = [mon.hp for mon in battle.party]
    walk = _Walk(battle)
    walk.fought.add(battle.active_index[0])
    prefix: list[str] = []
    state = _PolicyState()
    rng = random.Random(scenario.get("battle_seed", 0))
    decisions = unsupported = 0
    error = ""
    try:
        while battle.outcome is None and walk.acts < MAX_TURNS:
            _to_menu(walk, log=prefix)
            if battle.outcome is not None:
                break
            if (policy == "solver" and decisions < max_decisions
                    and _is_menu(battle)):
                result = solve_state(scenario, prefix, draws=draws,
                                     depth=depth, policies=policies)
                if "best" not in result:
                    choice = rule_choice(battle)  # unsupported: the rule
                    unsupported += 1
                else:
                    choice = next(c for c in battle.choices()
                                  if action_id(c) == result["best"])
                decisions += 1
                if record is not None:
                    rule_pick = rule_choice(battle)
                    record.append({"index": decisions - 1,
                                   "prefix": list(prefix),
                                   "choice": choice,
                                   "action": action_id(choice),
                                   "rule_choice": rule_pick,
                                   "rule": (action_id(rule_pick)
                                            if rule_pick else None)})
            else:
                if policy == "random" and _is_menu(battle):
                    choice = rng.choice(list(battle.choices()))
                else:
                    choose = POLICIES.get(policy, _greedy)
                    choice = choose(battle, state)
                    if choice is None:
                        choice = rule_choice(battle)
            if choice is None:
                error = "the battle waits on nothing"
                break
            _act(walk, choice)
            prefix.append(choice)
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        error = f"{type(exc).__name__}: {str(exc)[:120]}"
    hp = sum(battle.party[index].hp for index in walk.fought)
    base = sum(hp_at_start[index] for index in walk.fought)
    return {"outcome": battle.outcome or ("error" if error else "unfinished"),
            "won": battle.outcome == "won", "fought_hp":
            min(1.0, hp / base) if base else 0.0, "items": walk.items,
            "turns": walk.acts, "decisions": decisions,
            "unsupported": unsupported, "error": error}


# -- in-episode battle player -------------------------------------------------

def choice_call(choice: str | None, battle) -> ToolCall | None:
    """A Battle choice string as the harness tool call that makes it."""
    if not choice:
        return None
    kind, _, rest = choice.partition(":")
    if kind == "fight":
        return ToolCall("fight", [1 if rest == "struggle" else int(rest) + 1])
    if kind == "item":
        name, _, target = rest.partition(":")
        if target and int(target) != battle.active_index[0]:
            return ToolCall("use_item", [name, int(target) + 1])
        return ToolCall("use_item", [name])
    if kind == "switch":
        return ToolCall("switch", [int(rest) + 1])
    if kind == "run":
        return ToolCall("run", [])
    return None


def game_of(policy):
    """The SimGame behind a harness policy (ScriptedExecutor or Teacher)."""
    game = getattr(policy, "game", None)
    if game is None:
        runner = getattr(policy, "runner", None)
        game = getattr(getattr(runner, "emu", None), "sim_game", None)
    return game


def live_choice(battle, start, config: str = "fast",
                allowed: tuple = HARNESS_ACTIONS,
                policies=PORTFOLIO) -> str | None:
    """The solver's best allowed action at a live battle menu, or None.

    ``start`` is the battle's ``BattleStart`` (sim.battle_start): the factory
    plus the choices so far replay the battle exactly.  The decision is
    cached on it by prefix and settings.  None means: not a menu, the replay
    does not match the live choices, no action is allowed, or the deadline
    passed (``FAST_CONFIGS[config]["time_cap"]``).
    """
    settings = FAST_CONFIGS[config]
    if battle is None or start is None:
        return None
    cache = start.__dict__.setdefault("solver_cache", {})
    key = (tuple(start.prefix), config, tuple(allowed), tuple(policies),
           settings["draws"], settings["depth"], settings["max_turns"])
    if key in cache:
        action = cache[key]
        LIVE_STATS["cached"] += 1
    else:
        spent = start.__dict__.setdefault("solver_seconds", 0.0)
        if spent >= settings.get("battle_cap", float("inf")):
            return None
        LIVE_STATS["calls"] += 1
        started = time.monotonic()
        try:
            cap = settings["time_cap"]
            result = solve_battle(
                start.factory, tuple(start.prefix), draws=settings["draws"],
                depth=settings["depth"],
                policies=settings.get("policies", PORTFOLIO),
                deadline=None if cap is None else time.monotonic() + cap,
                max_turns=settings["max_turns"])
        except SolverTimeout:
            LIVE_STATS["timeouts"] += 1
            return None
        finally:
            elapsed = time.monotonic() - started
            LIVE_STATS["seconds"] += elapsed
            start.solver_seconds = spent + elapsed
        if "best" not in result:
            return None
        live = {action_id(choice) for choice in battle.choices()}
        if set(result["actions"]) != live:
            return None
        action = next((name for name in result["rank"]
                       if name.split(":")[0] in allowed), None)
        if action is None:
            return None
        rule = rule_choice(battle)
        if rule is not None and action != action_id(rule):
            LIVE_STATS["different"] += 1
        cache[key] = action
    return next((choice for choice in battle.choices()
                 if action_id(choice) == action), None)


def _battle_call(policy, obs, config: str) -> ToolCall | None:
    if obs.situation not in ("battle_menu", "battle_moves"):
        return None
    game = game_of(policy)
    battle = getattr(game, "battle", None)
    if battle is None:
        return None
    choice = live_choice(battle, getattr(game, "battle_start", None),
                         config=config)
    if choice is None:
        # The fallback: the heal rule, with an item replaced by the rule (the
        # battle BAG screen is not ported inside an episode).
        choice = _heal(battle, _PolicyState())
        if choice is not None and choice.startswith("item:"):
            choice = rule_choice(battle)
    return choice_call(choice, battle)


def battle_call(policy, obs) -> ToolCall | None:
    """The fast solver as an in-episode battle player (the harness calls it
    at battle menus); falls back to the heal rule on a timeout."""
    return _battle_call(policy, obs, "fast")


battle_call.battle_name = "solver_fast"


# -- timing ----------------------------------------------------------------

def time_decision(seeds=(920000, 920001, 920002), draws: int = DRAWS,
                  depth: int = DEPTH, workers: int = 1) -> dict:
    """Seconds per decision for the first decision of each seed."""
    rows = []
    for seed in seeds:
        scenario = make_scenario(seed)
        started = time.perf_counter()
        result = solve_state(scenario, [], draws=draws, depth=depth,
                             workers=workers)
        seconds = time.perf_counter() - started
        rows.append({"seed": seed, "seconds": round(seconds, 3),
                     "best": result.get("best"),
                     "actions": len(result.get("draws_by_action") or {})})
    mean = sum(row["seconds"] for row in rows) / len(rows)
    return {"draws": draws, "depth": depth, "workers": workers,
            "mean_seconds": round(mean, 3), "rows": rows}


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "time"
    if command == "time":
        for count in ([int(sys.argv[2])] if len(sys.argv) > 2 else [100, 200]):
            depth = int(sys.argv[3]) if len(sys.argv) > 3 else DEPTH
            print(time_decision(draws=count, depth=depth), flush=True)
    else:
        print(__doc__)
