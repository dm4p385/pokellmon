"""The hand-written catch rule oracle (docs/catching-labels-design.md §2c).

Two jobs:

- ``catch_rule_label(battle)`` returns a confident action id and the reason
  for easy catching decisions only (never trainer battles, only a wild foe in
  a normal menu); ambiguous states return ``confident=False`` and are dropped
  from labels.
- ``catch_rule_call(policy, obs)`` is the rule as an in-episode battle player
  (the E8 calibration arm named ``catch_rule``): it throws a ball when the
  rule's conditions hold and otherwise plays ``oracle.rule_battle``.

The thresholds are mechanics-driven, not walkthrough lore: a warm body while
the party is under three mons, not a duplicate of a type already in the
party, keep one ball in reserve (worlds have no shops), throw at half HP or
below for a high catch rate (>= 190) or a third or below otherwise, a status
move first when one is usable, and a Great Ball instead of a Poké Ball only
when the Poké Ball's exact ported catch chance is under ``LOW_CATCH`` and a
Great Ball is in the bag. The catch chance comes from ``sim.catch_probability``
(never re-derived), and the rule only runs in catch-enabled worlds/battles.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from pokellmon.data import SPECIES  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402

PARTY_FULL_FOR_CATCH = 3   # catch only while party < 3
HIGH_CATCH_RATE = 190      # half-HP threshold for common species
LOW_CATCH = 0.35           # prefer a Great Ball under this exact chance
BALL_ORDER = ("POKE BALL", "GREAT BALL", "ULTRA BALL")


def _alive_party(battle) -> list:
    return [mon for mon in battle.party if mon.hp > 0]


def _balls(battle) -> dict[str, int]:
    """Balls in the battle's bag, keyed by the simulator's ball names."""
    counts = {}
    for name in BALL_ORDER:
        item = sim.BALL_IDS[name]
        counts[name] = battle.bag.get(item, 0)
    return counts


def _p_catch(battle, ball_name: str) -> float:
    item = sim.BALL_IDS[ball_name]
    enemy = battle.active[1]
    return sim.catch_probability(
        SPECIES[enemy.mon.species]["catch_rate"],
        sim.BALL_CATCH_BONUSES[item], enemy.mon.stats["max_hp"],
        enemy.mon.hp, enemy.status1)


def _pick_ball(battle) -> str | None:
    """The ball to throw, keeping one ball in reserve; a Great Ball when the
    Poké Ball's exact chance is low and a Great Ball exists, else the first
    available ball in BALL_ORDER."""
    counts = _balls(battle)
    total = sum(counts.values())
    if total <= 1:
        return None  # keep the last ball in reserve
    available = [name for name in BALL_ORDER if counts[name] > 0]
    if not available:
        return None
    if "GREAT BALL" in available and _p_catch(battle, "POKE BALL") < LOW_CATCH:
        return "GREAT BALL"
    return available[0]


def _status_slot(battle) -> int | None:
    """The best usable status move on the active mon (sleep first), skipping
    moves the foe is immune to; None when none is legal."""
    from battle_solver import STATUS_EFFECTS
    from pokellmon.data import MOVES, type_multiplier
    foe = battle.active[1].mon
    me = battle.active[0].mon
    best = None
    for slot, move in enumerate(me.moves):
        if me.pp[slot] <= 0:
            continue
        score = STATUS_EFFECTS.get(MOVES[move]["effect"])
        if score is None:
            continue
        if type_multiplier(MOVES[move]["type"],
                           SPECIES[foe.species]["battle_types"]) == 0:
            continue
        if best is None or score > best[0]:
            best = (score, slot)
    return best[1] if best else None


def catch_rule_label(battle) -> dict:
    """The rule's decision on one battle state:

    ``{"confident": bool, "action": action id or None, "reason": str,
       "p_catch": ...}``. Only wild battles in a normal action menu are
    considered; trainer battles raise no catch label (never throw)."""
    if battle is None or battle.outcome is not None or battle.prompt is not None:
        return {"confident": False, "action": None, "reason": "not a menu"}
    choices = battle.choices()
    if not any(choice.startswith("fight:") for choice in choices):
        return {"confident": False, "action": None, "reason": "not a menu"}
    if battle.trainer:
        return {"confident": False, "action": None,
                "reason": "trainer battle: balls are blocked"}
    enemy = battle.active[1].mon
    alive = _alive_party(battle)
    party_ok = len(battle.party) < PARTY_FULL_FOR_CATCH
    enemy_types = set(SPECIES[enemy.species]["battle_types"])
    party_types = set()
    for mon in alive:
        party_types.update(SPECIES[mon.species]["battle_types"])
    duplicate = bool(enemy_types & party_types)
    ball = _pick_ball(battle)
    if not (party_ok and not duplicate and ball is not None):
        reasons = []
        if not party_ok:
            reasons.append(f"party {len(battle.party)} >= {PARTY_FULL_FOR_CATCH}")
        if duplicate:
            reasons.append("duplicate type")
        if ball is None:
            reasons.append("no ball in reserve")
        return {"confident": False, "action": None,
                "reason": "; ".join(reasons)}
    chance = _p_catch(battle, ball)
    hp_frac = enemy.hp / enemy.stats["max_hp"]
    catch_rate = SPECIES[enemy.species]["catch_rate"]
    threshold = 0.5 if catch_rate >= HIGH_CATCH_RATE else 1.0 / 3.0
    if hp_frac <= threshold:
        choice = f"item:{ball}"
        return {"confident": True, "action": choice,
                "reason": f"throw at HP {hp_frac:.2f} <= {threshold:.2f}",
                "p_catch": chance}
    # Foe still healthy: status first when a status move is usable, else
    # weaken with the rule's damaging move.
    if battle.active[1].status1 == 0:
        slot = _status_slot(battle)
        if slot is not None and f"fight:{slot}" in choices:
            return {"confident": True, "action": f"fight:{slot}",
                    "reason": "status first", "p_catch": chance}
    from gen_sft_battle import rule_choice
    pick = rule_choice(battle)
    if pick is not None and pick.startswith("fight:"):
        return {"confident": True, "action": pick,
                "reason": f"weaken (HP {hp_frac:.2f} > {threshold:.2f})",
                "p_catch": chance}
    return {"confident": False, "action": None, "reason": "no damaging move"}


def catch_rule_call(policy, obs) -> ToolCall | None:
    """The catch rule as an in-episode battle player (battle_name
    ``catch_rule``): throw on a confident throw, otherwise play the oracle's
    rule battle."""
    from pokellmon.oracle import rule_battle
    game = getattr(policy, "game", None)
    if game is None:
        runner = getattr(policy, "runner", None)
        game = getattr(getattr(runner, "emu", None), "sim_game", None)
    battle = getattr(game, "battle", None)
    if battle is not None and obs.situation in ("battle_menu", "battle_moves"):
        label = catch_rule_label(battle)
        if label["confident"] and (label["action"] or "").startswith("item:"):
            return ToolCall("use_item", [label["action"][len("item:"):]])
    return rule_battle(policy, obs)


catch_rule_call.battle_name = "catch_rule"
