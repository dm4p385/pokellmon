"""Battle SFT data from standalone battle scenarios (design section 6).

A battle is played in the simulator alone, not inside a world: a sampled
matchup (player party, enemy party, bag, wild or trainer) is started in a
``SimGame``, the harness renders each battle prompt exactly as it does in a
run (``SimRunner``), and DeepSeek (``eval_decisions.deepseek``, the eval v2
arm, user-approved for training data) answers it. Every decision is valued
with the battle answer key of ``docs/eval-battle-v2.md``: each legal action
is forced, the battle is finished with the harness's scripted rule
(``oracle.rule_battle``), over three RNG draws, and an action is acceptable
within ``TOLERANCE`` of the best. Only acceptable replies are kept; states
where every action is acceptable are uninformative and go to the full set
only.

    play SEED_RANGE [WORKERS]   e.g. play 1000-1019 4
    play-key SEED_RANGE WORKERS teacher-free: the key labels the battle
    play-solver SEED_RANGE WORKERS
                                teacher-free: the battle solver labels it
    report-key [WORKERS]        action mix, informative share, win rates
    report / report-solver      kept rate, informative share, action mix
    export / export-solver      chat JSONL: train.jsonl (informative, the
                                main set) and train_all.jsonl (the rest too);
                                the solver also writes train_strategic.jsonl

The key has two versions: v1 (above, ``docs/eval-battle-v2.md``, kept for the
saved DeepSeek run) and v2 (``docs/battle-key-v2.md``: 100 draws, wins first,
then the HP of the mons that fought), which ``play-key`` uses. ``play-key``
makes no model call: the battle is played by the key itself and each
informative decision is written with its label as the exact tool call.

``play-solver`` is the solver label mode (``docs/eval-v3.md``, Amendment 1):
the battle is played by ``spike/battle_solver.py`` (depth-limited search over
the player's own choices, paired RNG offsets, a portfolio of leaf policies)
and each informative decision is written with the solver's best action as
the exact tool call, every action's score (wins, win rate, fought HP, turns,
items), the rank, the wrong actions with their tests, and the solver's
settings (draws, depth, policies). The potion gate is applied: an item is
never the label through the HP tie-break, only when it wins significantly
more often than the best non-item (eval v3's wins rule: a win-rate gap of at
least 10 points and an exact sign test p < 0.05 on the paired draws). A
decision is informative when some legal action is wrong under that rule, and
only informative decisions are written. Output goes to its own folder,
``states/sft/battle_solver`` (``SFT_BATTLE_SOLVER_DIR`` overrides it), never
the key's. ``SOLVER_DRAWS`` (200) and ``SOLVER_DEPTH`` (2) are the solver
settings; a battle over ``SOLVER_TIME_CAP`` seconds is stopped between
decisions and counted as skipped.

Sampler v5 (``V5_SEEDS``, 50000-899999) draws fixed buckets so the solver
sees strategic situations: a low-HP active mon with a healing item, a low-HP
wild battle with no item and a foe at or above the player's level (the run
case), a partly exhausted moveset, a trainer battle with a switch option, and
the ordinary sampler. Each v5 battle line's scenario records its ``bucket``
and the ``switches`` the run used; run it with ``POKELLMON_SHOW_STATUS=1``,
``POKELLMON_SHOW_MOVE_TYPES=1`` and ``POKELLMON_RUN_LABELS=1`` for the prompt
and label set the SFT model is trained on. Older seeds rebuild byte for byte.

``export-solver`` also derives, at export time only, whether a decision is
``strategic`` (a non-run action is wrong), ``run_only`` (only run is wrong)
and ``hp_only_pick`` (the label is not provably ahead on wins), and writes
``train_strategic.jsonl``: every strategic decision plus run-only decisions
capped at ``RUN_ONLY_SHARE`` of that file.

A scenario is one battle; up to ``MAX_DECISIONS`` prompts are keyed per
battle. Output (git-ignored): states/sft/battle/scenarios/<seed>.jsonl (one
line per decision, then one "battle" line; written to .tmp and renamed when
the battle ends, so an interrupted battle is replayed).

Study runs (docs/battle-key-potion-study.md) set SFT_BATTLE_KEY_DIR to a
separate folder and SFT_BATTLE_KEY_VARIANT to one of KEY_VARIANTS; unset, the
default key set and the v2 valuation are unchanged.

IMPORTANT: battle executor turns may only become training data once the I2
check (battle screens and text match the real game) passes. Until then this
script exists to be built and tested on a small run only.

What is shared with eval v2 rather than copied: ``TOLERANCE`` and the value
of one draw (``value``) are imported from ``spike/eval_battle_v2.py``, the
draw offsets from ``spike/lookahead.py``, and the reply rule is the live
executor's own ``validate_tool_call``. Where the simulator cannot do what
the emulator did:

- The forced action is given to the simulator's own ``Battle.act`` instead
  of button presses: the simulator models the battle logic, not button
  timing. A choice the battle does not offer is never forced.
- An offset of N idle frames is N draws from ``Random()`` (``sim_key.py``,
  the simulator has no per-frame RNG).
- The finish calls ``oracle.rule_battle`` with the four fields it reads
  (situation, party, enemy, tools), rendered as ``Observation.from_state``
  renders them, because a bare battle has no harness Observation.
- Items are in the key (the battle menu offers them) but the simulator's
  battle BAG screen is not ported, so when the teacher picks an item the
  battle continues with the rule's action instead; the example is kept.
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_battle_v2 import TOLERANCE, value  # noqa: E402
from eval_decisions import ARMS, strip_thinking  # noqa: E402
from lookahead import OFFSETS  # noqa: E402

from pokellmon import runner as _harness_runner  # noqa: E402
from pokellmon.data import ITEMS  # noqa: E402
from pokellmon.oracle import PARTY_LINE, rule_battle  # noqa: E402
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.prompts import TOOL_SETS  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.game import (POCKETS, SimEpisodeEnd, SimGame,  # noqa: E402
                                SimUnsupported)
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import BridgePolicy, SimRunner, sim_config  # noqa: E402
from pokellmon.sim.worldgen import (ENEMY_SPECIES, PLAYER_SPECIES,  # noqa: E402
                                    generate_world, register, training_seeds,
                                    unregister)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "sft" / "battle"
SCENARIOS = OUT / "scenarios"
TRAIN = OUT / "train.jsonl"
TRAIN_META = OUT / "train_meta.jsonl"
TRAIN_ALL = OUT / "train_all.jsonl"
TRAIN_ALL_META = OUT / "train_all_meta.jsonl"
# The teacher-free key mode's own set (never mixed with the DeepSeek one).
KEY_OUT = OUT / "key"
# Study overrides (docs/battle-key-potion-study.md): a separate output folder
# and a valuation variant, so a study run never touches the default key set.
KEY_DIR = (Path(os.environ["SFT_BATTLE_KEY_DIR"])
           if os.environ.get("SFT_BATTLE_KEY_DIR") else KEY_OUT)
KEY_SCENARIOS = KEY_DIR / "scenarios"
# Prompts keyed per battle. A battle's early turns are the varied ones (full
# HP, fresh PP); later turns repeat the same menu, so four cover a battle and
# keep the DeepSeek cost per scenario bounded.
MAX_DECISIONS = 4
# Harness turns per battle before it is abandoned (a stuck menu, not a long
# battle: decisions stop at MAX_DECISIONS anyway).
MAX_TURNS = 60
# Battle turns the finish may take before a draw counts as unfinished
# (eval v2 rule 6: 150 steps).
MAX_FINISH_TURNS = 150
PROVIDER_ATTEMPTS = 6
PROVIDER_BACKOFF = (5, 15, 30, 60, 120)
# A reply with a real place or person name is sampled again (the planner's
# rule); after this many it is kept out of the data.
NAME_RESAMPLES = 3
DEEPSEEK, DEEPSEEK_THINKING = ARMS["deepseek"]  # as eval v2's DeepSeek arm
BATTLE_TOOLS = ("fight", "switch", "use_item", "run")
# Status conditions the scenarios start mons in (all handled by the ported
# end-turn and move effects; sleep/freeze need counters no scenario sets).
START_STATUSES = {"poison": sim.STATUS1_POISON, "burn": sim.STATUS1_BURN,
                  "paralysis": sim.STATUS1_PARALYSIS}
# Opt-in: POKELLMON_SHOW_STATUS=1 makes the prompts show the status sampled
# above (RunConfig.show_status). Off by default, so recorded data and key rows
# re-render byte-identically.
SHOW_STATUS = os.environ.get("POKELLMON_SHOW_STATUS") == "1"
# Opt-in: POKELLMON_RUN_LABELS=1 lets the run rule label a wild battle "run"
# (solver_verdict). Off by default, so existing pools and E1/E2 keys are
# unchanged.
RUN_LABELS = os.environ.get("POKELLMON_RUN_LABELS") == "1"
# Same for POKELLMON_SHOW_MOVE_TYPES=1 (RunConfig.show_move_types): the FIGHT
# menu's move types on the party lines.
SHOW_MOVE_TYPES = os.environ.get("POKELLMON_SHOW_MOVE_TYPES") == "1"
# -- scenario sampler versions ---------------------------------------------
#
# Sampler v5 (seeds 50000-899999, below the held-out eval seeds at 900000+)
# draws a fixed share of each scenario bucket, so the solver sees the
# situations where its label is strategic: a low-HP active mon with a healing
# item, a low-HP wild battle with no item and a foe at or above the player's
# level (the run case), a partly exhausted moveset, a trainer battle with a
# switch option, and the ordinary sampler. Seeds below 50000 and the eval
# seeds rebuild exactly as before.
V5_SEEDS = range(50_000, 900_000)
SAMPLER_ORDINARY = 4
SAMPLER_STRATEGIC = 5
# Fixed share of seeds per bucket, in order; the shares sum to 100. Trainer
# battles have the best strict-strategic yield (a switch or a move beats
# fight:1 by 20+ points), low-HP item and partial-PP states the next; ordinary
# battles are kept small so the model still sees normal fights.
V5_BUCKETS = (("low_hp_heal", 25), ("low_hp_run", 20), ("partial_pp", 15),
              ("trainer", 30), ("ordinary", 10))
# The strategic top-up (seeds 51000-51999) keeps only the three buckets with
# the best strict-strategic yield in seeds 50000-50999 (per 100 scenarios:
# trainer 27.6, low_hp_heal 27.3, partial_pp 16.0; ordinary 11.6, low_hp_run
# 5.6). Seeds outside it keep V5_BUCKETS, so stored scenarios do not change.
V5_TOPUP_SEEDS = range(51_000, 52_000)
V5_TOPUP_BUCKETS = (("low_hp_heal", 40), ("trainer", 40), ("partial_pp", 20))
# The held-out eval seeds, never used for training data.
EVAL_SEED_RANGES = ((900_000, 900_099), (910_000, 910_499))
# Invented trainer names (checked against pret's trainers.h): never a real
# character's, so no real name reaches a prompt.
TRAINER_NAMES = ("VELA", "ODA", "KITO", "MERA")
TRAINER_CLASS_NAME = "TRAINER"

# Every Runner() runs `git rev-parse` (its manifest's harness_commit): asked
# once per process, as sim_key.py does.
_harness_runner._git_commit = functools.cache(_harness_runner._git_commit)


class ProviderFailed(BaseException):
    """DeepSeek gave no answer after PROVIDER_ATTEMPTS: the battle stops; a
    provider error is never scored or kept."""


# -- scenarios -------------------------------------------------------------

def mon_spec(mon) -> dict:
    """A ``battle.Mon`` as JSON, enough to rebuild it exactly."""
    return {"species": mon.species, "level": mon.level,
            "personality": mon.personality, "ivs": list(mon.ivs),
            "evs": list(mon.evs), "moves": list(mon.moves),
            "pp": list(mon.pp), "hp": mon.hp, "status": mon.status,
            "is_player_ot": mon.is_player_ot}


def mon_from(spec: dict):
    """The ``Mon`` a spec describes (stats from its species, level, IVs,
    EVs and personality; exp for its level, as CreateMon sets it)."""
    ivs, evs = tuple(spec["ivs"]), tuple(spec["evs"])
    stats = sim.calc_stats(spec["species"], spec["level"], ivs, evs,
                           spec["personality"])
    return sim.Mon(species=spec["species"], level=spec["level"],
                   personality=spec["personality"], ivs=ivs, evs=evs,
                   moves=list(spec["moves"]), pp=list(spec["pp"]),
                   hp=min(spec["hp"], stats["max_hp"]),
                   stats=stats, status=spec.get("status", 0),
                   exp=sim.exp_for_level(spec["species"], spec["level"]),
                   is_player_ot=spec.get("is_player_ot", True))


def _weaken(rng: random.Random, mon, *, full=False) -> None:
    """Sample the starting HP fraction, PP and status of a mon."""
    fraction = 1.0 if full else rng.choice((1.0, 1.0, 0.75, 0.5, 0.25))
    mon.hp = max(1, int(mon.stats["max_hp"] * fraction))
    for slot in range(len(mon.pp)):
        if rng.random() < 0.25:
            mon.pp[slot] = rng.randint(0, max(0, mon.pp[slot] - 1))
    if not any(mon.pp):
        mon.pp[0] = 1
    if rng.random() < 0.25:
        mon.status = START_STATUSES[rng.choice(sorted(START_STATUSES))]


def sampler_version(seed: int) -> int:
    """The sampler a seed uses: v5 in 50000-899999, else the original."""
    return SAMPLER_STRATEGIC if seed in V5_SEEDS else SAMPLER_ORDINARY


def assert_not_eval_seeds(seeds: list[int]) -> list[int]:
    """``seeds`` unchanged, or ValueError if one is a held-out eval seed."""
    held = [seed for seed in seeds
            if any(low <= seed <= high for low, high in EVAL_SEED_RANGES)]
    if held:
        raise ValueError(f"seeds {held[:5]}... are held out for evaluation "
                         f"({EVAL_SEED_RANGES})")
    return seeds


def make_scenario(seed: int) -> dict:
    """One battle scenario, reproducible from ``seed`` alone.

    Species come from worldgen's pools (every one allowed at level 8 and none
    held out), levels stay at or below ``WORLD_MAX_LEVEL``, and the mons are
    created by the simulator's own CreateMon (``create_mon`` / ``make_wild``)
    so moves, IVs and abilities are what the game would give them.

    Seeds in ``V5_SEEDS`` use sampler v5's buckets; every other seed uses the
    original sampler, byte for byte.
    """
    if sampler_version(seed) == SAMPLER_STRATEGIC:
        return _v5_scenario(seed)
    return _ordinary_scenario(seed)


def _ordinary_scenario(seed: int) -> dict:
    rng = random.Random(f"battle-sft:{seed}")
    create = Rng((seed * 2654435761 + 1) & 0xFFFFFFFF)
    battle_seed = (seed * 1103515245 + 24691) & 0xFFFFFFFF
    return _ordinary_body(seed, rng, create, battle_seed)


def _ordinary_body(seed: int, rng: random.Random, create: Rng,
                   battle_seed: int) -> dict:
    """The original sampler's scenario, from the rng state it is given."""
    trainer = rng.random() < 0.5
    player = []
    for _ in range(rng.choice((1, 2, 2, 3))):
        mon = sim.create_mon(rng.choice(PLAYER_SPECIES), rng.randint(3, 8),
                             create)
        _weaken(rng, mon)
        player.append(mon_spec(mon))
    enemy = []
    if trainer:
        for _ in range(rng.choice((1, 2, 2, 3))):
            mon = sim.create_mon(rng.choice(ENEMY_SPECIES), rng.randint(3, 8),
                                 create, trainer=True)
            _weaken(rng, mon)
            enemy.append(mon_spec(mon))
    else:
        mon = sim.make_wild(rng.choice(ENEMY_SPECIES), rng.randint(2, 7),
                            create)
        _weaken(rng, mon)
        enemy.append(mon_spec(mon))
    bag = {}
    if rng.random() < 0.7:
        bag[next(k for k, name in ITEMS.items() if name == "POTION")] = \
            rng.randint(1, 2)
    if rng.random() < 0.3:
        bag[next(k for k, name in ITEMS.items() if name == "SUPER POTION")] = 1
    return {"seed": seed, "trainer": trainer, "player": player,
            "enemy": enemy, "bag": bag, "battle_seed": battle_seed,
            "trainer_name": rng.choice(TRAINER_NAMES)}


def _switches() -> dict:
    """The prompt and label switches a run used, recorded in the scenario."""
    return {"show_status": SHOW_STATUS, "show_move_types": SHOW_MOVE_TYPES,
            "run_labels": RUN_LABELS}


def _heal_bag(rng: random.Random) -> dict:
    """A bag with a healing item guaranteed (POTION, maybe SUPER POTION)."""
    bag = {next(k for k, name in ITEMS.items() if name == "POTION"):
           rng.randint(1, 2)}
    if rng.random() < 0.4:
        bag[next(k for k, name in ITEMS.items() if name == "SUPER POTION")] = 1
    return bag


def _ordinary_bag(rng: random.Random) -> dict:
    """The original bag: a potion 70% of the time, a super potion 30%."""
    bag = {}
    if rng.random() < 0.7:
        bag[next(k for k, name in ITEMS.items() if name == "POTION")] = \
            rng.randint(1, 2)
    if rng.random() < 0.3:
        bag[next(k for k, name in ITEMS.items() if name == "SUPER POTION")] = 1
    return bag


def _v5_bucket(rng: random.Random, buckets=V5_BUCKETS) -> str:
    """The bucket of a v5 seed: a fixed share of 100."""
    roll = rng.randrange(100)
    upto = 0
    for name, share in buckets:
        upto += share
        if roll < upto:
            return name
    return buckets[-1][0]


def _v5_player(rng: random.Random, create: Rng, *,
               active_hp: tuple | None = None, zero_pp: int = 0,
               count: int | None = None,
               level_range: tuple = (3, 8)) -> list[dict]:
    """The player party; the active mon's HP fraction (a (low, high) bound) and
    zero-PP moves are set after the usual weakening (at least one usable move
    always remains)."""
    party = []
    for index in range(count if count is not None
                      else rng.choice((1, 2, 2, 3))):
        mon = sim.create_mon(rng.choice(PLAYER_SPECIES),
                             rng.randint(*level_range), create)
        if index == 0 and zero_pp:
            # A mon with one move cannot lose PP and still act: redraw one
            # with at least two (level 5+ usually has them).
            for _ in range(8):
                if sum(pp > 0 for pp in mon.pp) >= 2:
                    break
                mon = sim.create_mon(rng.choice(PLAYER_SPECIES),
                                     rng.randint(*level_range), create)
        _weaken(rng, mon)
        if index == 0 and active_hp is not None:
            low, high = active_hp
            most = mon.stats["max_hp"]
            fraction = rng.uniform(low, high)
            mon.hp = max(max(1, math.ceil(most * low)),
                         min(max(1, int(most * high)),
                             math.ceil(most * fraction)))
        if index == 0 and zero_pp:
            slots = [slot for slot, pp in enumerate(mon.pp) if pp > 0]
            rng.shuffle(slots)
            for slot in slots[:min(zero_pp, len(slots) - 1)]:
                mon.pp[slot] = 0
        party.append(mon_spec(mon))
    return party


def _v5_enemy(rng: random.Random, create: Rng, trainer: bool, *,
              least: int = 1, level_range: tuple | None = None,
              full_hp: bool = False) -> list[dict]:
    """The enemy party; ``level_range`` overrides the level and ``full_hp``
    leaves the foe at full HP (a threat, not another weakened mon)."""
    def make(mon):
        _weaken(rng, mon, full=full_hp)
        return mon_spec(mon)

    enemy = []
    if trainer:
        counts = [n for n in (1, 2, 2, 3) if n >= least]
        for _ in range(rng.choice(counts)):
            enemy.append(make(sim.create_mon(
                rng.choice(ENEMY_SPECIES),
                rng.randint(*(level_range or (3, 8))), create, trainer=True)))
    else:
        enemy.append(make(sim.make_wild(
            rng.choice(ENEMY_SPECIES),
            rng.randint(*(level_range or (2, 7))), create)))
    return enemy


def _v5_scenario(seed: int) -> dict:
    """One scenario from sampler v5's bucket for ``seed``."""
    rng = random.Random(f"battle-sft:{seed}")
    create = Rng((seed * 2654435761 + 1) & 0xFFFFFFFF)
    battle_seed = (seed * 1103515245 + 24691) & 0xFFFFFFFF
    bucket = _v5_bucket(rng, V5_TOPUP_BUCKETS if seed in V5_TOPUP_SEEDS
                        else V5_BUCKETS)
    if bucket == "low_hp_heal":
        player = _v5_player(rng, create, active_hp=(0.05, 0.25),
                            count=rng.choice((2, 2, 3)), level_range=(5, 8))
        trainer = rng.random() < 0.4
        enemy = _v5_enemy(rng, create, trainer, full_hp=True,
                          level_range=(max(5, player[0]["level"]), 8))
        bag = _heal_bag(rng)
    elif bucket == "low_hp_run":
        player = _v5_player(rng, create, active_hp=(0.05, 0.30),
                            level_range=(4, 8))
        trainer = False
        enemy = _v5_enemy(rng, create, False, full_hp=True,
                          level_range=(player[0]["level"], 8))
        bag = {}
    elif bucket == "partial_pp":
        player = _v5_player(rng, create, zero_pp=rng.randint(1, 2),
                            level_range=(5, 8))
        trainer = rng.random() < 0.5
        enemy = _v5_enemy(rng, create, trainer, full_hp=True,
                          level_range=(max(5, player[0]["level"]), 8))
        bag = _ordinary_bag(rng)
    elif bucket == "trainer":
        player = _v5_player(rng, create, count=rng.choice((2, 2, 3)),
                            level_range=(5, 8))
        trainer = True
        enemy = _v5_enemy(rng, create, True, least=2, full_hp=True,
                          level_range=(max(5, player[0]["level"]), 8))
        bag = _ordinary_bag(rng)
    else:
        scenario = _ordinary_body(seed, rng, create, battle_seed)
        scenario.update({"sampler": SAMPLER_STRATEGIC, "bucket": bucket,
                         "switches": _switches()})
        return scenario
    scenario = {"seed": seed, "trainer": trainer, "player": player,
                "enemy": enemy, "bag": bag, "battle_seed": battle_seed,
                "trainer_name": rng.choice(TRAINER_NAMES)}
    scenario.update({"sampler": SAMPLER_STRATEGIC, "bucket": bucket,
                     "switches": _switches()})
    return scenario


def build_battle(scenario: dict):
    """The battle the scenario describes, fresh (mons and RNG new)."""
    rng = Rng(scenario["battle_seed"])
    player = [mon_from(spec) for spec in scenario["player"]]
    enemy = [mon_from(spec) for spec in scenario["enemy"]]
    bag = {int(item): count for item, count in scenario["bag"].items()}
    if scenario["trainer"]:
        return sim.TrainerBattle(
            player, enemy, 1, bag, rng, trainer_class="YOUNGSTER",
            trainer_name=scenario["trainer_name"],
            class_name=TRAINER_CLASS_NAME, items=(), shift=False)
    return sim.WildBattle(player, enemy[0], bag, rng)


# -- the answer key (docs/eval-battle-v2.md) --------------------------------

def action_id(choice: str) -> str:
    """The key's action name for a Battle choice, in eval v2's spelling:
    ``fight:1`` (1-based), ``switch:2``, ``item:POTION[:2]``, ``run``."""
    kind, _, rest = choice.partition(":")
    if kind in ("fight", "switch"):
        return f"{kind}:{rest}" if rest == "struggle" \
            else f"{kind}:{int(rest) + 1}"
    if kind == "item":
        name, _, target = rest.partition(":")
        return f"item:{name}" + (f":{int(target) + 1}" if target else "")
    return choice


def teacher_action(reply: str, situation: str, active_index: int,
                   offered: list[str] = ()) -> str | None:
    """The action id of a reply under the live executor's own rule (eval v2's
    ``action_of``, keeping the item's target as the key names it). When every
    move is out of PP the menu offers only Struggle, so any fight slot the
    reply names is Struggle."""
    call, error = validate_tool_call(
        strip_thinking(reply), situation=situation,
        offered=TOOL_SETS[situation])
    if error is not None or call.name not in BATTLE_TOOLS:
        return None
    if call.name == "run":
        return "run"
    if call.name == "use_item":
        target = call.args[1] if len(call.args) > 1 else "active"
        index = (active_index if target == "active"
                 else int(target) - 1 if isinstance(target, int) else None)
        name = str(call.args[0]).upper()
        return f"item:{name}" + ("" if index == active_index
                                 else f":{index}")
    action = f"{call.name}:{call.args[0]}"
    if (action not in offered and call.name == "fight"
            and "fight:struggle" in offered):
        return "fight:struggle"
    return action


class _RuleView:
    """The fields ``oracle.rule_battle`` reads, rendered as
    ``Observation.from_state`` renders them from a battle state."""
    situation = "battle_menu"
    tools = TOOL_SETS["battle_menu"]

    def __init__(self, battle, active_only: bool = False) -> None:
        self.party = []
        mons = battle.party[:1] if active_only else battle.party
        for mon in mons:
            moves = " | ".join(
                f"{sim.MOVES[move]['name']} {mon.pp[slot]}/"
                f"{sim.max_pp(mon, slot)}"
                for slot, move in enumerate(mon.moves))
            self.party.append(
                f"{mon.nickname or sim.SPECIES[mon.species]['name']} "
                f"Lv{mon.level} HP {mon.hp}/{mon.stats['max_hp']}"
                + (f" | {moves}" if moves else ""))
        foe = battle.active[1].mon
        percent = 100 * foe.hp // max(1, foe.stats["max_hp"])
        self.enemy = f"Enemy: {foe.name} Lv{foe.level} HP {percent}%"


def rule_choice(battle) -> str | None:
    """The scripted rule's next choice: ``oracle.rule_battle``'s move at a
    menu, the first able mon at a send-out, keep at a SHIFT question, run if
    only that is left. None when the battle waits on nothing."""
    choices = battle.choices()
    if not choices:
        return None
    if battle.prompt == "next":
        targets = [c for c in choices if c.startswith("switch:")]
        return targets[0] if targets else ("run" if "run" in choices
                                           else choices[0])
    if battle.prompt == "send_out":
        targets = [c for c in choices if c.startswith("switch:")]
        return targets[0] if targets else choices[0]
    if battle.prompt == "shift":
        return "keep" if "keep" in choices else choices[0]
    if battle.prompt == "nickname":
        return "nickname:no"
    fights = [c for c in choices if c.startswith("fight:")]
    if fights:
        view = _RuleView(battle, active_only=True)
        if not view.party or PARTY_LINE.match(view.party[0]) is None:
            # The second mon would be first if the first line did not parse;
            # only then pay for the whole party.
            view = _RuleView(battle)
        call = rule_battle(None, view)
        wanted = f"fight:{call.args[0] - 1}" if call is not None else ""
        return wanted if wanted in fights else fights[0]
    if "run" in choices:
        return "run"
    return choices[0]


def one_draw(scenario: dict, prefix: list[str], action: str,
             offset: int) -> dict:
    """Force ``action`` after ``prefix`` and ``offset`` idle draws, finish the
    battle with the rule, and return the outcome with the party's HP left."""
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        for _ in range(offset):
            battle.rng.next()  # an idle frame's Random() draw
        battle.act(action)
        turns = 0
        while battle.outcome is None:
            turns += 1
            if turns > MAX_FINISH_TURNS:
                return {"error": "unfinished after "
                                 f"{MAX_FINISH_TURNS} turns"}
            choice = rule_choice(battle)
            if choice is None:
                return {"error": "unfinished: the battle waits on nothing"}
            battle.act(choice)
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    return {"outcome": battle.outcome,
            "hp": sum(mon.hp for mon in battle.party),
            "max_hp": sum(mon.stats["max_hp"] for mon in battle.party)}


def key_state(scenario: dict, prefix: list[str]) -> dict:
    """Every legal action's value: the mean of eval v2's value over the three
    draws. A draw the simulator cannot finish marks the whole state
    unsupported (the best value would be unknown)."""
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        actions = list(battle.choices())
    except (sim.Refused, ValueError) as exc:
        return {"unsupported": f"replay: {type(exc).__name__}: "
                               f"{str(exc)[:120]}"}
    values, draws = {}, {}
    for action in actions:
        taken = [one_draw(scenario, prefix, action, offset)
                 for offset in OFFSETS]
        broken = next((d["error"] for d in taken if "error" in d), None)
        if broken is not None:
            return {"unsupported": f"{action_id(action)}: {broken}"}
        values[action_id(action)] = sum(value(d) for d in taken) / len(taken)
        draws[action_id(action)] = [
            {"outcome": d["outcome"], "hp": d["hp"],
             "value": round(value(d), 3)} for d in taken]
    return {"values": values, "draws": draws,
            "acceptable": acceptable(values)}


def acceptable(values: dict) -> list[str]:
    """eval v2 rule 5: within TOLERANCE of the best action's value."""
    if not values:
        return []
    best = max(values.values())
    return sorted(action for action, v in values.items()
                  if v >= best - TOLERANCE)


def is_informative(record: dict) -> bool:
    """The key separates the actions (eval v2's drop rule: not every one
    acceptable)."""
    values = (record.get("key") or {}).get("values") or {}
    return bool(values) and len(record["acceptable"]) < len(values)


def is_kept(record: dict) -> bool:
    """A valid reply, a keyed state with every draw finishable and at least
    two actions, and the reply's action acceptable."""
    values = (record.get("key") or {}).get("values") or {}
    return bool(record.get("valid") and record.get("action") in
                record.get("acceptable", []) and len(values) >= 2)


# -- the answer key, v2 (docs/battle-key-v2.md) ------------------------------
#
# v1 values a won draw as 1 + the whole party's HP fraction, so healing a mon
# that never fights raises the value of an action. v2 counts wins first and
# then only the HP of the mons that were on the field during the draw.

KEY_DRAWS = 100   # from the variance study (docs/battle-key-v2.md)
KEY_TOLERANCE = 0.25   # fought-HP fraction, among actions with as many wins
KEY_MAX_DECISIONS = 8  # keyed decisions per battle in play-key
# The potion study's variants (docs/battle-key-potion-study.md), chosen with
# SFT_BATTLE_KEY_VARIANT; the default is the v2 key above, unchanged.
# cost: a used item costs ITEM_COST of fought-HP fraction.
# gate: an item may only be best when it wins by more than the margin.
# heal: the HP an item restored is not counted.
KEY_VARIANTS = ("v2", "cost", "gate", "heal")
KEY_VARIANT = os.environ.get("SFT_BATTLE_KEY_VARIANT") or "v2"
ITEM_COST = 0.5

# -- the solver label mode (docs/eval-v3.md, Amendment 1) --------------------
#
# The battle is played by spike/battle_solver.py; each informative decision is
# written with the solver's best action as the exact tool call and every
# action's score, so a label can be audited. Its own folder, never the key's.

SOLVER_DIR = (Path(os.environ["SFT_BATTLE_SOLVER_DIR"])
              if os.environ.get("SFT_BATTLE_SOLVER_DIR")
              else OUT.parent / "battle_solver")
SOLVER_SCENARIOS = SOLVER_DIR / "scenarios"
SOLVER_TRAIN = SOLVER_DIR / "train.jsonl"
SOLVER_TRAIN_META = SOLVER_DIR / "train_meta.jsonl"
SOLVER_TRAIN_ALL = SOLVER_DIR / "train_all.jsonl"
SOLVER_TRAIN_ALL_META = SOLVER_DIR / "train_all_meta.jsonl"
SOLVER_TRAIN_STRATEGIC = SOLVER_DIR / "train_strategic.jsonl"
# The strategic set's rule: run-only decisions are at most this share of
# train_strategic.jsonl, so "do not run" examples cannot drown strategy.
RUN_ONLY_SHARE = 0.20
ACTION_KINDS = ("fight", "switch", "item", "run")
# The solver's settings: 200 paired offsets (eval v3's E2 draw count, the
# accepted configuration) and the solver's default depth of 2.
SOLVER_DRAWS = 200
SOLVER_DEPTH = 2
SOLVER_MAX_DECISIONS = KEY_MAX_DECISIONS
# Wall-clock cap per battle (seconds), checked between decisions (the solver
# cannot be interrupted mid-decision): a battle over it is stopped, written
# and counted as skipped, so one pathological battle cannot hold a worker.
SOLVER_TIME_CAP = float(os.environ.get("SFT_BATTLE_SOLVER_TIME_CAP") or 1800)

# -- catch-aware solver labels (step 5, docs/catching-labels-design.md) ------
#
# Behind POKELLMON_SOLVER_CATCH=1 (and POKELLMON_SIM_CATCH=1, off by default):
# a separate pilot folder, its own catch scenario sampler with POKé BALLs (and
# occasionally Great Balls) in the bag, and the solver's utility labels
# (spike/battle_solver.py: depth 2, 30 paired draws, utility margin 0.10).
CATCH_OUT = ROOT / "states" / "sft" / "battle_catch_pilot"
CATCH_SCENARIOS = CATCH_OUT / "scenarios"
CATCH_TRAIN = CATCH_OUT / "train.jsonl"
CATCH_TRAIN_META = CATCH_OUT / "train_meta.jsonl"
CATCH_TRAIN_ALL = CATCH_OUT / "train_all.jsonl"
CATCH_TRAIN_ALL_META = CATCH_OUT / "train_all_meta.jsonl"
CATCH_TRAIN_STRATEGIC = CATCH_OUT / "train_strategic.jsonl"
CATCH_REPORT = CATCH_OUT / "report.json"
CATCH_REPORT_TXT = CATCH_OUT / "report.txt"
CATCH_DRAWS = 30
CATCH_DEPTH = 2
CATCH_TIME_CAP = float(os.environ.get("SFT_BATTLE_CATCH_TIME_CAP") or 1800)
CATCH_BUCKETS = ("throw", "weaken", "attack", "run", "switch")


def solver_catch_mode() -> bool:
    """Whether the catch-aware solver label mode is on (both switches)."""
    return (os.environ.get("POKELLMON_SOLVER_CATCH") == "1"
            and os.environ.get("POKELLMON_SIM_CATCH") == "1")


def make_catch_scenario(seed: int) -> dict:
    """One catch-pilot battle scenario: a wild battle (85%, the catch
    decision) or a trainer battle (15%, balls are blocked and must not be
    labelled), 1-3 party mons, a wild foe at mixed HP, and Poké Balls in the
    bag (1-5, sometimes a Great Ball) plus maybe a potion."""
    rng = random.Random(f"battle-catch-sft:{seed}")
    create = Rng((seed * 2654435761 + 1) & 0xFFFFFFFF)
    battle_seed = (seed * 1103515245 + 24691) & 0xFFFFFFFF
    trainer = rng.random() < 0.15
    player = _v5_player(rng, create, count=rng.choice((1, 2, 2, 3)),
                        level_range=(3, 8))
    enemy = _v5_enemy(rng, create, trainer, full_hp=rng.random() < 0.35,
                      level_range=(2, 8) if not trainer else
                      (max(3, player[0]["level"]), 8))
    bag = {}
    poke = next(k for k, name in ITEMS.items() if name == "POKé BALL")
    great = next(k for k, name in ITEMS.items() if name == "GREAT BALL")
    bag[poke] = rng.choice((1, 2, 3, 3, 5))
    if rng.random() < 0.15:
        bag[great] = 1
    if rng.random() < 0.6:
        potion = next(k for k, name in ITEMS.items() if name == "POTION")
        bag[potion] = rng.randint(1, 2)
    scenario = {"seed": seed, "trainer": trainer, "player": player,
                "enemy": enemy, "bag": bag, "battle_seed": battle_seed,
                "trainer_name": rng.choice(TRAINER_NAMES)}
    switches = dict(_switches())
    switches["solver_catch"] = True
    scenario["switches"] = switches
    scenario["sampler"] = 6
    scenario["bucket"] = "catch_trainer" if trainer else "catch_wild"
    return scenario


def _catch_bucket(action: str, battle) -> str:
    """The semantic bucket of a catch-mode label at the live battle: throw
    (a ball item), weaken (a wild fight while balls remain and the foe is
    above half HP), attack (any other fight), run, or switch."""
    if action.startswith("item:"):
        name = action[len("item:"):].partition(":")[0]
        return "throw" if name in sim.BALL_IDS else "other_item"
    if action == "run":
        return "run"
    if action.startswith("switch"):
        return "switch"
    if action.startswith("fight"):
        if battle is not None and not battle.trainer:
            balls = sum(battle.bag.get(item, 0)
                        for item in sim.BALL_IDS.values())
            foe = battle.active[1].mon
            if balls > 0 and foe.hp * 2 > foe.stats["max_hp"]:
                return "weaken"
        return "attack"
    return "other"


def key_offsets(draws: int = KEY_DRAWS) -> tuple[int, ...]:
    """Idle draws before the action: 0..N-1. The simulator has no per-frame
    RNG, so an offset is only a position in the RNG stream (sim_key.py)."""
    return tuple(range(draws))


def key_margin(draws: int = KEY_DRAWS) -> int:
    """One standard error of a win-rate difference at worst-case p=0.5, in
    wins: sqrt(2 * 0.25 / N) * N = sqrt(N / 2)."""
    return max(1, round((draws / 2) ** 0.5))


def item_heal(battle, action: str) -> tuple[int, int]:
    """(party index, HP an item action restores), from the bag menu's own
    numbers (``Battle._use_item``); (0, 0) for a non-item action."""
    if not action.startswith("item:"):
        return 0, 0
    name, _, index = action.partition(":")[2].partition(":")
    target = int(index) if index else battle.active_index[0]
    amount = sim.HP_ITEMS[name]
    missing = battle.party[target].stats["max_hp"] - battle.party[target].hp
    return target, missing if amount == 255 else min(amount, missing)


def draw_outcome(scenario: dict, prefix: list[str], action: str,
                 offset: int) -> dict:
    """Force ``action`` after ``prefix`` and ``offset`` idle draws, finish
    with the rule, and return the outcome, the HP fraction of the mons that
    fought, the fraction an item restored and the turns taken; or an error."""
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        for _ in range(offset):
            battle.rng.next()
        fought = {battle.active_index[0]}
        target, healed = item_heal(battle, action)
        battle.act(action)
        turns = 1
        while battle.outcome is None:
            turns += 1
            if turns > MAX_FINISH_TURNS:
                return {"error": f"unfinished after {MAX_FINISH_TURNS} turns"}
            choice = rule_choice(battle)
            if choice is None:
                return {"error": "unfinished: the battle waits on nothing"}
            battle.act(choice)
            fought.add(battle.active_index[0])
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    hp = sum(battle.party[index].hp for index in fought)
    max_hp = sum(battle.party[index].stats["max_hp"] for index in fought)
    return {"outcome": battle.outcome,
            "fought_hp": hp / max_hp if max_hp else 0.0,
            "healed": (healed / max_hp if max_hp and target in fought
                       else 0.0), "turns": turns}


def score_draws(taken: list[dict], variant: str = "v2") -> dict:
    """One action's N draws: wins first, then the fought-HP fraction on won
    draws, then the turns a win took, then losses (a run is not a loss).
    ``heal`` removes the HP an item restored from that fraction."""
    won = [d for d in taken if d["outcome"] in ("won", "caught")]
    hp = ((sum(d["fought_hp"] for d in won) / len(won)) if won else 0.0)
    if variant == "heal" and won:
        hp = (sum(max(0.0, d["fought_hp"] - d["healed"]) for d in won)
              / len(won))
    return {"draws": len(taken), "wins": len(won),
            "losses": sum(d["outcome"] == "lost" for d in taken),
            "runs": sum(d["outcome"] not in ("won", "caught", "lost")
                        for d in taken),
            "hp": hp,
            "turns": (sum(d["turns"] for d in won) / len(won)) if won else 0.0}


def rank_of(stats: dict, position: int) -> tuple:
    """The key's order, lexicographic: most wins; then the fought-HP fraction
    on won draws; then the fewest turns per win; then the fewest losses; then
    the battle menu's own order (a deterministic last tie-break)."""
    return (stats["wins"], stats["hp"], -stats["turns"], -stats["losses"],
            -position)


def clearly_worse(stats: dict, best: dict, margin: int) -> bool:
    """More than one standard error fewer wins, or as many wins with a
    fought-HP fraction more than KEY_TOLERANCE below the best's."""
    if stats["wins"] <= best["wins"] - margin:
        return True
    return (stats["wins"] == best["wins"]
            and stats["hp"] <= best["hp"] - KEY_TOLERANCE)


def key_state_v2(scenario: dict, prefix: list[str],
                 draws: int = KEY_DRAWS,
                 variant: str = KEY_VARIANT) -> dict:
    """Every legal action scored over ``draws`` draws, ranked by ``rank_of``,
    with the actions the key cannot separate from the best (``acceptable``).
    A draw the simulator cannot finish marks the state unsupported.
    ``variant`` changes the valuation only (docs/battle-key-potion-study.md).
    """
    if variant not in KEY_VARIANTS:
        return {"unsupported": f"unknown variant {variant}"}
    battle = build_battle(scenario)
    try:
        for choice in prefix:
            battle.act(choice)
        actions = list(battle.choices())
    except (sim.Refused, ValueError) as exc:
        return {"unsupported": f"replay: {type(exc).__name__}: "
                               f"{str(exc)[:120]}"}
    scores, positions = {}, {}
    for position, action in enumerate(actions):
        taken = [draw_outcome(scenario, prefix, action, offset)
                 for offset in key_offsets(draws)]
        broken = next((d["error"] for d in taken if "error" in d), None)
        if broken is not None:
            return {"unsupported": f"{action_id(action)}: {broken}"}
        name = action_id(action)
        scores[name] = score_draws(taken, variant)
        if variant == "cost" and name.startswith("item:"):
            scores[name]["hp"] = max(0.0, scores[name]["hp"] - ITEM_COST)
        positions[name] = position
    ranked = sorted(scores, key=lambda a: rank_of(scores[a], positions[a]),
                    reverse=True)
    best = ranked[0]
    margin = key_margin(draws)
    if variant == "gate" and best.startswith("item:"):
        others = [a for a in ranked if not a.startswith("item:")]
        if others and (scores[best]["wins"] - scores[others[0]]["wins"]
                       <= margin):
            best = others[0]
    acceptable = [a for a in ranked
                  if not clearly_worse(scores[a], scores[best], margin)]
    return {"draws": draws, "variant": variant, "scores": scores,
            "rank": ranked, "best": best, "margin": margin,
            "acceptable": sorted(acceptable),
            "informative": len(acceptable) < len(ranked)}


# -- the solver label (docs/eval-v3.md, Amendment 1) -------------------------

def solve_decision(scenario: dict, prefix: list[str], draws: int,
                   depth: int) -> dict:
    """The battle solver on one decision. Imported late: battle_solver imports
    this module (its scenarios, actions and battle builder)."""
    from battle_solver import solve_state
    return solve_state(scenario, prefix, draws=draws, depth=depth)


def solver_verdict(actions: list[str], draws: dict[str, list[dict]],
                   wild: bool = False, run_labels: bool = False) -> dict:
    """``battle_solver.judge`` with the potion gate's wins test on the label,
    and the run rule when it is opted in.

    An item is the label only when it wins significantly more often than the
    best non-item: eval v3's wrong-action wins rule (a win-rate gap of at
    least 10 points and an exact sign test p < 0.05 on the paired draws).
    Otherwise the best non-item is the label and the verdict is rejudged on
    the non-items, with an item wrong only through the same wins rule. So an
    item is never best, and never makes another action wrong, through the HP
    tie-break.

    ``run_labels`` (POKELLMON_RUN_LABELS=1) and ``wild`` apply
    ``battle_solver.run_rule`` on top: when run's survival rate beats the best
    non-run action's win rate by the pre-stated gap with a significant paired
    sign test, run is the label and the action it displaced is wrong under
    that test. Otherwise the verdict above stands unchanged.
    """
    from battle_solver import judge, run_rule, win_rule
    result = judge(actions, draws)
    best = result["best"]
    verdict = result
    if best.startswith("item:"):
        non_items = [action for action in result["rank"]
                     if not action.startswith("item:")]
        if non_items and win_rule(non_items[0], best, draws) is None:
            verdict = judge(non_items,
                            {action: draws[action] for action in non_items})
            for item in (action for action in actions
                         if action.startswith("item:")):
                by_wins = win_rule(item, verdict["best"], draws)
                if by_wins is not None:
                    verdict["wrong"][item] = {"wins": by_wins}
            verdict["informative"] = bool(verdict["wrong"])
            verdict["raw_best"] = best
    if run_labels and wild and "run" in actions:
        reference = next((action for action in verdict["rank"]
                          if action != "run"), None)
        if reference is not None:
            test = run_rule("run", reference, draws, wild=True)
            if test is not None:
                displaced = verdict["best"]
                verdict["run"] = test
                verdict["best"] = "run"
                verdict["wrong"].setdefault(reference, {})["run"] = test
                if displaced not in ("run", reference):
                    verdict["wrong"].setdefault(displaced, {})["run"] = test
                verdict["informative"] = True
    return verdict


def solver_record(scenario: dict, index: int, prompt: str, situation: str,
                  replies: list[str], choices: list[str], result: dict,
                  verdict: dict, label: str, seconds: float,
                  bucket: str | None = None) -> dict:
    """One keyed solver decision as it is written: the prompt, the label and
    everything the label can be audited from (every action's score and win
    rate, the rank, the wrong actions, the draws and the solver settings)."""
    scores = {action: dict(stats, win_rate=round(
                  stats["wins"] / max(1, stats["draws"]), 4))
              for action, stats in result["scores"].items()}
    record = {"kind": "decision", "seed": scenario["seed"], "index": index,
              "trainer": scenario["trainer"], "situation": situation,
              "prompt": prompt, "replies_before": list(replies),
              "choices_before": list(choices),
              "actions": list(result["actions"]),
              "solver": {"draws": result["draws"], "depth": result["depth"],
                         "policies": result["policies"], "scores": scores,
                         "rank": result["rank"], "best": result["best"],
                         "label_best": verdict["best"],
                         "wrong": verdict["wrong"],
                         "run": verdict.get("run"),
                         "informative": verdict["informative"],
                         "margin": result["margin"]},
              "action": verdict["best"], "label": label, "raw": label,
              "informative": verdict["informative"], "kept": True,
              "seconds": round(seconds, 3)}
    if result.get("catch_mode"):
        record["solver"].update({
            "catch_mode": True, "catch_value": result.get("catch_value"),
            "utility": result.get("utility"),
            "utility_gap": result.get("utility_gap"),
            "ball_odds": result.get("balls"),
            "bucket": bucket,
        })
    return record


def render_action(action: str) -> str:
    """A key action id as the tool call the harness accepts: ``fight:1`` ->
    fight(1), ``switch:2`` -> switch(2), ``item:POTION:3`` ->
    use_item("POTION", 3), ``item:POTION`` -> use_item("POTION", "active"),
    ``run`` -> run()."""
    kind, _, rest = action.partition(":")
    if kind == "fight":
        # Struggle has no slot of its own; the FIGHT menu uses the first move
        # box (the game never opens the list when every move is out of PP).
        return f"fight({1 if rest == 'struggle' else rest})"
    if kind == "switch":
        return f"switch({rest})"
    if kind == "item":
        name, _, target = rest.partition(":")
        return f'use_item("{name}", {target or "active"})'
    return "run()"


def label_action(label: str) -> str | None:
    """The key's action id for a tool call, or None if it is not a battle tool
    call. Items keep the 1-based party slot the key names (``item:POTION:3``),
    the active mon with no slot (``item:POTION``)."""
    from pokellmon.output import OutputError, parse_tool_call
    try:
        call = parse_tool_call(label)
    except OutputError:
        return None
    if call.name == "run":
        return "run"
    if call.name == "use_item":
        name = str(call.args[0]).upper()
        target = call.args[1] if len(call.args) > 1 else "active"
        suffix = "" if target == "active" else f":{int(target)}"
        return f"item:{name}{suffix}"
    if call.name in ("fight", "switch"):
        return f"{call.name}:{call.args[0]}"
    return None


def labels_match(action: str, label: str) -> bool:
    """Whether ``label`` reads back to ``action``. A Struggle action is
    labelled ``fight(1)``, which reads back as ``fight:1``: when every move is
    out of PP any valid slot means Struggle."""
    read = label_action(label)
    if read == action:
        return True
    return action == "fight:struggle" and bool(read) and read.startswith("fight:")


def checked_label(action: str, situation: str) -> str:
    """The action as a tool call, validated by the live executor's own rule
    and read back to the same action id (the key's item target is the 1-based
    party slot; v1's teacher_action prints it 0-based, so it is not used)."""
    label = render_action(action)
    _, error = validate_tool_call(label, situation=situation,
                                  offered=TOOL_SETS[situation])
    if error is not None:
        raise RuntimeError(f"label {label!r} is not accepted: {error}")
    if not labels_match(action, label):
        raise RuntimeError(f"label {label!r} reads back as "
                           f"{label_action(label)}, not {action}")
    return label


# -- playing a battle through the harness -----------------------------------

class ChoiceLog:
    """Records every choice given to a battle (the game layer's calls to
    ``Battle.act``), so a battle can be replayed exactly."""

    def __init__(self, battle) -> None:
        self.battle = battle
        self.choices: list[str] = []
        self._act = battle.act

    def __enter__(self) -> "ChoiceLog":
        self.battle.act = self.act
        return self

    def __exit__(self, *exc) -> None:
        self.battle.act = self._act

    def act(self, choice: str):
        self.choices.append(choice)
        return self._act(choice)


def new_game(scenario: dict, world) -> SimGame:
    """The scenario's battle started in a SimGame on ``world``."""
    game = SimGame(world, Rng(scenario["battle_seed"]))
    game.mons = [mon_from(spec) for spec in scenario["player"]]
    game._sync_party()
    game.bag = {pocket: [] for pocket in POCKETS}
    for item, count in scenario["bag"].items():
        pocket = ("poke_balls" if int(item) in sim.BALL_IDS.values()
                  else "items")
        game.bag[pocket].append({"item": int(item), "name": ITEMS[int(item)],
                                 "quantity": count})
    bag = {int(item): count for item, count in scenario["bag"].items()}
    rng = Rng(scenario["battle_seed"])
    if scenario["trainer"]:
        enemy = [mon_from(spec) for spec in scenario["enemy"]]
        game.begin_battle(lambda _bag: sim.TrainerBattle(
            game.mons, enemy, 1, bag, rng, trainer_class="YOUNGSTER",
            trainer_name=scenario["trainer_name"],
            class_name=TRAINER_CLASS_NAME, items=(), shift=False,
            **game.battle_kwargs()))
    else:
        enemy = mon_from(scenario["enemy"][0])
        game.begin_battle(lambda _bag: sim.WildBattle(
            game.mons, enemy, bag, rng, **game.battle_kwargs()))
    return game


def open_runner(scenario: dict, world, max_turns: int = MAX_TURNS,
                battle_stall: bool = True,
                show_status: bool | None = None,
                show_move_types: bool | None = None) -> tuple[SimRunner, SimGame]:
    """A SimRunner on the scenario's battle, at its first prompt. The prompt
    switches default to the env-driven module constants."""
    game = new_game(scenario, world)
    config = sim_config(max_turns)
    config.battle_stall = battle_stall
    config.show_status = SHOW_STATUS if show_status is None else show_status
    config.show_move_types = (SHOW_MOVE_TYPES if show_move_types is None
                              else show_move_types)
    sim_runner = SimRunner(game, policy=BridgePolicy(), config=config)
    sim_runner.start()
    # Mid-run: the battle is already under way, so the start and no-target
    # planner triggers must not fire (a standalone battle has no target).
    sim_runner.harness.started = True
    sim_runner.harness.no_target_fired = True
    return sim_runner, game


def replay_prompt(scenario: dict, replies: list[str]) -> str:
    """The prompt the harness renders after ``replies`` (the check's
    re-render: byte-identical to what play saw)."""
    world = generate_world(scenario["seed"])
    register(world)
    try:
        sim_runner, _ = open_runner(scenario, world)
        try:
            turn = sim_runner.next_turn()
            for reply in replies:
                if turn["kind"] != "executor":
                    raise RuntimeError(f"turn {turn['kind']} before a reply")
                sim_runner._reply(reply)
                turn = sim_runner.next_turn()
            if turn["kind"] != "executor":
                raise RuntimeError(f"turn {turn['kind']} at the decision")
            return turn["prompt"]
        finally:
            sim_runner.close()
    finally:
        unregister(world)


def scripted_reply(game: SimGame, situation: str) -> str:
    """The reply for a turn that is not keyed: the scripted executor's own
    conduct (battle rule, advance text, no to questions, first able mon)."""
    battle = game.battle
    if situation in ("battle_menu", "battle_moves") and battle is not None:
        if battle.prompt is None:
            call = rule_battle(None, _RuleView(battle))
            slot = call.args[0] if call is not None else 1
            if not 1 <= slot <= len(battle.active[0].mon.moves) or \
                    battle.active[0].mon.pp[slot - 1] == 0:
                slot = next((i + 1 for i, pp in
                             enumerate(battle.active[0].mon.pp) if pp), 1)
            return f"fight({slot})"
        targets = [c for c in battle.choices() if c.startswith("switch:")]
        if targets:
            return "fight(1)"  # the A on the yes/no box answers YES
        if "run" in battle.choices():
            return "run()"
        return "fight(1)"
    if situation == "party_menu":
        order = game.battle_order or list(range(len(game.mons)))
        for position, index in enumerate(order, 1):
            if position > 1 and game.mons[index].hp > 0:
                return f"switch({position})"
        return "switch(1)"
    if situation == "choice":
        return "choose(no)"
    return "advance()"


def normal_decision(game: SimGame, situation: str) -> bool:
    """A turn the key covers: the action menu (or move list) of a battle,
    not a yes/no box or a party screen."""
    battle = game.battle
    return (battle is not None and battle.outcome is None
            and situation in ("battle_menu", "battle_moves")
            and battle.prompt is None
            and any(c.startswith("fight") for c in battle.choices()))


def play_seed(seed: int, call=DEEPSEEK, max_decisions: int = MAX_DECISIONS,
              out_dir: Path = SCENARIOS, log=print) -> dict:
    """Play one battle scenario; write its decisions and summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    partial = out_dir / f"{seed}.jsonl.tmp"
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    started = time.monotonic()
    counts = Counter()
    handle = partial.open("w")
    sim_runner = None
    try:
        sim_runner, game = open_runner(scenario, world)
        with ChoiceLog(game.battle) as log_choices:
            replies: list[str] = []
            stop = ""
            provider_errors: list[str] = []
            resamples = 0
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    stop = f"runner {turn['kind']}"
                    break
                if sim_runner.harness.step > MAX_TURNS:
                    stop = "turn cap"
                    break
                if stuck > 4:
                    stop = "stuck (no battle choice for 5 turns)"
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                decisions = counts["decisions"]
                if normal_decision(game, situation) and \
                        decisions < max_decisions:
                    record = decision(scenario, decisions, turn["prompt"],
                                      situation, game, replies,
                                      log_choices.choices, call)
                    provider_errors += record.pop("provider_errors", [])
                    resamples += record.pop("resamples", 0)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    counts["decisions"] += 1
                    log(f"seed {seed} decision {decisions}: "
                        f"{record['action']} kept={record['kept']} "
                        f"informative={record['informative']}")
                    # Only a valid fight or run reply is fed: the teacher's
                    # action steers the battle when the harness can carry it
                    # out; items (no BAG screen) and switches (a party turn)
                    # continue with the rule instead.
                    feed = (record["raw"]
                            if record["valid"]
                            and (record["action"] or "").split(":")[0]
                            in ("fight", "run") else scripted_reply(
                                game, situation))
                    if len(log_choices.choices) != consumed:
                        raise RuntimeError("the teacher's reply ran a turn "
                                           "before it was fed")
                else:
                    feed = scripted_reply(game, situation)
                sim_runner.apply_executor_reply(feed)
                replies.append(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed \
                    else 0
                if game.battle is None:
                    stop = f"battle over ({game.battle_outcome})"
                    break
                if counts["decisions"] >= max_decisions:
                    stop = "decision cap"
                    break
        summary = {"kind": "battle", "seed": seed, "scenario": scenario,
                   "stop": stop, "decisions": counts["decisions"],
                   "provider_errors": provider_errors,
                   "name_resamples": resamples,
                   "seconds": round(time.monotonic() - started, 1)}
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        handle = None
        if stop.startswith("provider"):
            partial.rename(out_dir / f"{seed}.provider_failed.jsonl")
        else:
            partial.rename(final)
        return summary
    except ProviderFailed as exc:
        handle.write(json.dumps({"kind": "battle", "seed": seed,
                                 "scenario": scenario,
                                 "stop": f"provider error: {exc}",
                                 "decisions": counts["decisions"]}) + "\n")
        handle.close()
        handle = None
        partial.rename(out_dir / f"{seed}.provider_failed.jsonl")
        return {"seed": seed, "stop": f"provider error: {exc}",
                "decisions": counts["decisions"]}
    except (SimUnsupported, SimEpisodeEnd, sim.Refused) as exc:
        handle.write(json.dumps({"kind": "battle", "seed": seed,
                                 "scenario": scenario,
                                 "stop": f"refused: {exc}",
                                 "decisions": counts["decisions"]}) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return {"seed": seed, "stop": f"refused: {exc}",
                "decisions": counts["decisions"]}
    finally:
        if sim_runner is not None:
            sim_runner.close()
        if handle is not None:
            handle.close()
            partial.rename(out_dir / f"{seed}.abandoned.jsonl")
        unregister(world)


def decision(scenario: dict, index: int, prompt: str, situation: str,
             game: SimGame, replies: list[str], choices: list[str],
             call) -> dict:
    """One keyed battle decision: the harness prompt, the teacher's reply,
    the key of every legal action and the reply's value under it."""
    key = key_state(scenario, choices)
    live = [action_id(choice) for choice in game.battle.choices()]
    if "values" in key and set(key["values"]) != set(live):
        raise RuntimeError(f"key replay actions {sorted(key['values'])} != "
                           f"live {sorted(live)}")
    record = {"kind": "decision", "seed": scenario["seed"], "index": index,
              "trainer": scenario["trainer"], "situation": situation,
              "prompt": prompt, "replies_before": list(replies),
              "choices_before": list(choices),
              "actions": live, "key": key}
    if "values" in key:
        record["acceptable"] = acceptable(key["values"])
    else:
        record["acceptable"] = []
    raw, errors, resamples, hits = ask_teacher(prompt, call)
    action = (teacher_action(raw, situation, game.battle.active_index[0],
                             live) if raw else None)
    record.update(
        raw=raw, action=action, active_index=game.battle.active_index[0],
        valid=action is not None and action in live,
        name_hits=hits, resamples=resamples, provider_errors=errors)
    record["informative"] = is_informative(record)
    record["kept"] = is_kept(record)
    return record


def ask_teacher(prompt: str, call) -> tuple[str, list[str], int, list[str]]:
    """DeepSeek's reply: provider errors and empty replies retried, a reply
    with a real name sampled again up to NAME_RESAMPLES times. Returns the
    reply, the provider errors seen, the resamples and the name hits."""
    from sft_data_check import Scanner
    scanner = Scanner()
    errors: list[str] = []
    hits: list[str] = []
    resamples = 0
    for sample in range(NAME_RESAMPLES + 1):
        text = _ask(prompt, call, errors)
        hits = scanner.names(text) + scanner.species(text)
        if not hits:
            return text, errors, resamples, []
        if sample < NAME_RESAMPLES:
            resamples += 1
    return text, errors, resamples, hits


def _ask(prompt: str, call, errors: list[str]) -> str:
    for attempt in range(PROVIDER_ATTEMPTS):
        try:
            text = call(prompt, "executor", DEEPSEEK_THINKING)
        except Exception as exc:  # noqa: BLE001 - a provider error
            errors.append(str(exc)[:200])
        else:
            if text.strip():
                return text
            errors.append("empty reply")
        if attempt < len(PROVIDER_BACKOFF):
            time.sleep(PROVIDER_BACKOFF[attempt])
    raise ProviderFailed(errors[-1])


# -- play command ----------------------------------------------------------

def _play_job(seed: int) -> dict:
    log_path = OUT / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_seed(seed, log=log)
        except Exception:  # noqa: BLE001 - one battle's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play(seeds: list[int], workers: int) -> None:
    SCENARIOS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if not (SCENARIOS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_job, seed): seed for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"{result.get('seconds')} s", flush=True)


# -- the key's own play command (no model, no teacher) -----------------------

def play_key_seed(seed: int, draws: int = KEY_DRAWS,
                  max_decisions: int = KEY_MAX_DECISIONS,
                  out_dir: Path = KEY_SCENARIOS, log=print) -> dict:
    """Play one battle following the key; write its informative decisions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "already played", "decisions": 0}
    partial = out_dir / f"{seed}.jsonl.tmp"
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    started = time.monotonic()
    counts = Counter()
    handle = partial.open("w")
    sim_runner = None
    try:
        sim_runner, game = open_runner(scenario, world, max_turns=600)
        with ChoiceLog(game.battle) as log_choices:
            replies: list[str] = []
            stop = ""
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    stop = f"runner {turn['kind']}"
                    break
                if stuck > 4:
                    stop = "stuck (no battle choice for 5 turns)"
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                label = None
                if normal_decision(game, situation) and \
                        counts["decisions"] < max_decisions:
                    index = counts["decisions"]
                    counts["decisions"] += 1
                    key = key_state_v2(scenario, log_choices.choices, draws)
                    live = [action_id(choice)
                            for choice in game.battle.choices()]
                    if "scores" in key and set(key["scores"]) != set(live):
                        raise RuntimeError(
                            f"key replay actions {sorted(key['scores'])} != "
                            f"live {sorted(live)}")
                    if "scores" in key:
                        counts["keyed"] += 1
                        label = checked_label(key["best"], situation)
                        informative = key["informative"]
                        counts["informative"] += informative
                        if informative:
                            record = {
                                "kind": "decision", "seed": seed,
                                "index": index,
                                "trainer": scenario["trainer"],
                                "situation": situation,
                                "prompt": turn["prompt"],
                                "replies_before": list(replies),
                                "choices_before": list(log_choices.choices),
                                "actions": live, "key": key,
                                "action": key["best"], "label": label}
                            handle.write(json.dumps(record) + "\n")
                            handle.flush()
                            counts["written"] += 1
                            log(f"seed {seed} decision {index}: "
                                f"{key['best']} ({label}) informative")
                    else:
                        log(f"seed {seed} decision {index}: unsupported "
                            f"{(key.get('unsupported') or '')[:80]}")
                # The harness carries out a fight, run or switch label; items
                # (no BAG screen) continue with the rule, as in play.
                if label is not None and \
                        label.split("(")[0] in ("fight", "run", "switch"):
                    feed = label
                else:
                    feed = scripted_reply(game, situation)
                if len(log_choices.choices) != consumed:
                    raise RuntimeError("the label ran a turn before it was fed")
                sim_runner.apply_executor_reply(feed)
                replies.append(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed \
                    else 0
                if game.battle is None:
                    stop = f"battle over ({game.battle_outcome})"
                    break
                if counts["decisions"] >= max_decisions:
                    stop = "decision cap"
                    break
        summary = {"kind": "battle", "seed": seed, "scenario": scenario,
                   "stop": stop, "decisions": counts["decisions"],
                   "keyed": counts["keyed"],
                   "informative": counts["informative"],
                   "written": counts["written"],
                   "outcome": game.battle_outcome,
                   "draws": draws,
                   "seconds": round(time.monotonic() - started, 1)}
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return summary
    except (SimUnsupported, SimEpisodeEnd, sim.Refused) as exc:
        handle.write(json.dumps({"kind": "battle", "seed": seed,
                                 "scenario": scenario,
                                 "stop": f"refused: {exc}",
                                 "decisions": counts["decisions"]}) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return {"seed": seed, "stop": f"refused: {exc}",
                "decisions": counts["decisions"]}
    finally:
        if sim_runner is not None:
            sim_runner.close()
        if handle is not None:
            handle.close()
            partial.rename(out_dir / f"{seed}.abandoned.jsonl")
        unregister(world)


def _play_key_job(seed: int) -> dict:
    log_path = KEY_DIR / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_key_seed(seed, log=log)
        except Exception:  # noqa: BLE001 - one battle's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play_key(seeds: list[int], workers: int) -> None:
    KEY_SCENARIOS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds
            if not (KEY_SCENARIOS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers, {KEY_DRAWS} draws", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_key_job, seed): seed for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"informative {result.get('informative')} "
                  f"{result.get('seconds')} s", flush=True)


# -- the solver's own play command (no model, no teacher) --------------------

def play_solver_seed(seed: int, draws: int = SOLVER_DRAWS,
                     depth: int = SOLVER_DEPTH,
                     max_decisions: int = SOLVER_MAX_DECISIONS,
                     time_cap: float = SOLVER_TIME_CAP,
                     out_dir: Path = SOLVER_SCENARIOS, log=print) -> dict:
    """Play one battle following the solver; write its informative decisions.

    Only ``<seed>.jsonl`` counts as done: a battle interrupted before it ends
    (a killed process leaves ``.jsonl.tmp``; an error renames it
    ``.abandoned``) is replayed from scratch on the next run. A battle over
    ``time_cap`` seconds between decisions is stopped and marked skipped; its
    decisions so far stay written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "already played", "decisions": 0}
    partial = out_dir / f"{seed}.jsonl.tmp"
    scenario = make_scenario(seed)
    world = generate_world(seed)
    register(world)
    started = time.monotonic()
    counts = Counter()
    skipped = False
    handle = partial.open("w")
    sim_runner = None
    try:
        sim_runner, game = open_runner(scenario, world, max_turns=600)
        with ChoiceLog(game.battle) as log_choices:
            replies: list[str] = []
            stop = ""
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    stop = f"runner {turn['kind']}"
                    break
                if stuck > 4:
                    stop = "stuck (no battle choice for 5 turns)"
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                label = None
                if normal_decision(game, situation) and \
                        counts["decisions"] < max_decisions:
                    if time.monotonic() - started > time_cap:
                        stop = f"time cap ({time_cap:.0f} s)"
                        skipped = True
                        break
                    index = counts["decisions"]
                    counts["decisions"] += 1
                    began = time.monotonic()
                    result = solve_decision(scenario, log_choices.choices,
                                            draws, depth)
                    seconds = time.monotonic() - began
                    counts["solver_seconds"] += seconds
                    live = [action_id(choice)
                            for choice in game.battle.choices()]
                    if "best" in result and \
                            set(result["actions"]) != set(live):
                        raise RuntimeError(
                            f"solver replay actions "
                            f"{sorted(result['actions'])} != live "
                            f"{sorted(live)}")
                    if "best" in result:
                        errors = sum(
                            draw["outcome"] == "error"
                            for rows in result["draws_by_action"].values()
                            for draw in rows)
                        verdict = solver_verdict(
                            result["actions"], result["draws_by_action"],
                            wild=not scenario["trainer"],
                            run_labels=RUN_LABELS)
                        counts["keyed"] += 1
                        if errors:
                            counts["draw_errors"] += 1
                            log(f"seed {seed} decision {index}: unsupported "
                                f"({errors} error draws)")
                        else:
                            label = checked_label(verdict["best"], situation)
                            informative = verdict["informative"]
                            counts["informative"] += informative
                            if informative:
                                record = solver_record(
                                    scenario, index, turn["prompt"], situation,
                                    replies, log_choices.choices, result,
                                    verdict, label, seconds)
                                handle.write(json.dumps(record) + "\n")
                                handle.flush()
                                counts["written"] += 1
                                log(f"seed {seed} decision {index}: "
                                    f"{verdict['best']} ({label}) informative "
                                    f"{seconds:.2f} s")
                            else:
                                log(f"seed {seed} decision {index}: "
                                    f"{verdict['best']} ({label}) not "
                                    f"informative {seconds:.2f} s")
                    else:
                        counts["unsupported"] += 1
                        log(f"seed {seed} decision {index}: unsupported "
                            f"{(result.get('unsupported') or '')[:80]}")
                # The harness carries out a fight, run or switch label; items
                # (no BAG screen) continue with the rule, as in play.
                if label is not None and \
                        label.split("(")[0] in ("fight", "run", "switch"):
                    feed = label
                else:
                    feed = scripted_reply(game, situation)
                if len(log_choices.choices) != consumed:
                    raise RuntimeError("the label ran a turn before it was fed")
                sim_runner.apply_executor_reply(feed)
                replies.append(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed \
                    else 0
                if game.battle is None:
                    stop = f"battle over ({game.battle_outcome})"
                    break
                if counts["decisions"] >= max_decisions:
                    stop = "decision cap"
                    break
        seconds = time.monotonic() - started
        summary = {"kind": "battle", "seed": seed, "scenario": scenario,
                   "stop": stop, "decisions": counts["decisions"],
                   "keyed": counts["keyed"],
                   "informative": counts["informative"],
                   "written": counts["written"],
                   "unsupported": counts["unsupported"],
                   "draw_errors": counts["draw_errors"],
                   "skipped": skipped,
                   "outcome": game.battle_outcome,
                   "draws": draws, "depth": depth,
                   "seconds": round(seconds, 1),
                   "solver_seconds": round(counts["solver_seconds"], 1)}
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return summary
    except (SimUnsupported, SimEpisodeEnd, sim.Refused) as exc:
        handle.write(json.dumps({"kind": "battle", "seed": seed,
                                 "scenario": scenario,
                                 "stop": f"refused: {exc}",
                                 "decisions": counts["decisions"],
                                 "keyed": counts["keyed"],
                                 "informative": counts["informative"],
                                 "written": counts["written"],
                                 "unsupported": counts["unsupported"],
                                 "draw_errors": counts["draw_errors"],
                                 "skipped": skipped,
                                 "draws": draws, "depth": depth,
                                 "seconds": round(time.monotonic() - started,
                                                  1),
                                 "solver_seconds": round(
                                     counts["solver_seconds"], 1)}) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return {"seed": seed, "stop": f"refused: {exc}",
                "decisions": counts["decisions"]}
    finally:
        if sim_runner is not None:
            sim_runner.close()
        if handle is not None:
            handle.close()
            partial.rename(out_dir / f"{seed}.abandoned.jsonl")
        unregister(world)


def _play_solver_job(seed: int, draws: int, depth: int, max_decisions: int,
                     time_cap: float) -> dict:
    log_path = SOLVER_DIR / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_solver_seed(seed, draws, depth, max_decisions,
                                    time_cap, log=log)
        except Exception:  # noqa: BLE001 - one battle's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play_solver(seeds: list[int], workers: int, draws: int = SOLVER_DRAWS,
                depth: int = SOLVER_DEPTH,
                max_decisions: int = SOLVER_MAX_DECISIONS,
                time_cap: float = SOLVER_TIME_CAP) -> None:
    SOLVER_SCENARIOS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds
            if not (SOLVER_SCENARIOS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers, {draws} draws, depth {depth}", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_solver_job, seed, draws, depth,
                               max_decisions, time_cap): seed
                   for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"informative {result.get('informative')} "
                  f"{result.get('seconds')} s", flush=True)


# -- catch-aware solver play (step 5, POKELLMON_SOLVER_CATCH=1) -------------

def play_solver_catch_seed(seed: int, draws: int = CATCH_DRAWS,
                           depth: int = CATCH_DEPTH,
                           max_decisions: int = SOLVER_MAX_DECISIONS,
                           time_cap: float = CATCH_TIME_CAP,
                           out_dir: Path = CATCH_SCENARIOS,
                           log=print) -> dict:
    """One catch-pilot battle played by the catch-aware solver; informative
    decisions (utility gap >= the solver margin) are written in the same row
    format as the ordinary solver set."""
    if not solver_catch_mode():
        raise RuntimeError("catch labels need POKELLMON_SOLVER_CATCH=1 and "
                           "POKELLMON_SIM_CATCH=1")
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "already played", "decisions": 0}
    partial = out_dir / f"{seed}.jsonl.tmp"
    scenario = make_catch_scenario(seed)
    world = generate_world(seed, catch_enabled=True,
                           battle_gates=seed % 2)
    register(world)
    started = time.monotonic()
    counts = Counter()
    skipped = False
    handle = partial.open("w")
    sim_runner = None
    try:
        sim_runner, game = open_runner(scenario, world, max_turns=600)
        with ChoiceLog(game.battle) as log_choices:
            replies: list[str] = []
            stop = ""
            stuck = 0
            while True:
                turn = sim_runner.next_turn()
                if turn["kind"] != "executor":
                    stop = f"runner {turn['kind']}"
                    break
                if stuck > 4:
                    stop = "stuck (no battle choice for 5 turns)"
                    break
                situation = game.state()["situation"]
                consumed = len(log_choices.choices)
                label = None
                if normal_decision(game, situation) and \
                        counts["decisions"] < max_decisions:
                    if time.monotonic() - started > time_cap:
                        stop = f"time cap ({time_cap:.0f} s)"
                        skipped = True
                        break
                    index = counts["decisions"]
                    counts["decisions"] += 1
                    began = time.monotonic()
                    result = solve_decision(scenario, log_choices.choices,
                                            draws, depth)
                    seconds = time.monotonic() - began
                    counts["solver_seconds"] += seconds
                    live = [action_id(choice)
                            for choice in game.battle.choices()]
                    if "best" in result and \
                            set(result["actions"]) != set(live):
                        raise RuntimeError(
                            f"solver replay actions "
                            f"{sorted(result['actions'])} != live "
                            f"{sorted(live)}")
                    if "best" in result:
                        errors = sum(
                            draw["outcome"] == "error"
                            for rows in result["draws_by_action"].values()
                            for draw in rows)
                        verdict = result
                        counts["keyed"] += 1
                        if errors:
                            counts["draw_errors"] += 1
                            log(f"seed {seed} decision {index}: unsupported "
                                f"({errors} error draws)")
                        else:
                            label = checked_label(verdict["best"], situation)
                            informative = verdict["informative"]
                            if informative:
                                counts["informative"] += 1
                                bucket = _catch_bucket(verdict["best"],
                                                       game.battle)
                                record = solver_record(
                                    scenario, index, turn["prompt"], situation,
                                    replies, log_choices.choices, result,
                                    verdict, label, seconds, bucket=bucket)
                                handle.write(json.dumps(record) + "\n")
                                handle.flush()
                                counts["written"] += 1
                                log(f"seed {seed} decision {index}: "
                                    f"{verdict['best']} ({label}) informative "
                                    f"gap {verdict.get('utility_gap')} "
                                    f"bucket {bucket} {seconds:.2f} s")
                            else:
                                counts["below_margin"] += 1
                                log(f"seed {seed} decision {index}: "
                                    f"{verdict['best']} ({label}) below margin "
                                    f"gap {verdict.get('utility_gap')} "
                                    f"{seconds:.2f} s")
                    else:
                        counts["unsupported"] += 1
                        log(f"seed {seed} decision {index}: unsupported "
                            f"{(result.get('unsupported') or '')[:80]}")
                ball_label = (label is not None and label.startswith(
                    'use_item("') and any(
                    f'"{name}"' in label for name in sim.BALL_IDS))
                if label is not None and (ball_label or label.split("(")[0]
                                          in ("fight", "run", "switch")):
                    feed = label
                else:
                    feed = scripted_reply(game, situation)
                if len(log_choices.choices) != consumed:
                    raise RuntimeError("the label ran a turn before it was fed")
                sim_runner.apply_executor_reply(feed)
                replies.append(feed)
                stuck = stuck + 1 if len(log_choices.choices) == consumed \
                    else 0
                if game.battle is None:
                    stop = f"battle over ({game.battle_outcome})"
                    break
                if counts["decisions"] >= max_decisions:
                    stop = "decision cap"
                    break
        seconds = time.monotonic() - started
        summary = {"kind": "battle", "seed": seed, "scenario": scenario,
                   "stop": stop, "decisions": counts["decisions"],
                   "keyed": counts["keyed"],
                   "informative": counts["informative"],
                   "written": counts["written"],
                   "below_margin": counts["below_margin"],
                   "unsupported": counts["unsupported"],
                   "draw_errors": counts["draw_errors"],
                   "skipped": skipped,
                   "outcome": game.battle_outcome,
                   "draws": draws, "depth": depth,
                   "catch_mode": True,
                   "seconds": round(seconds, 1),
                   "solver_seconds": round(counts["solver_seconds"], 1)}
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return summary
    except (SimUnsupported, SimEpisodeEnd, sim.Refused) as exc:
        handle.write(json.dumps({"kind": "battle", "seed": seed,
                                 "scenario": scenario,
                                 "stop": f"refused: {exc}",
                                 "decisions": counts["decisions"],
                                 "keyed": counts["keyed"],
                                 "informative": counts["informative"],
                                 "written": counts["written"],
                                 "below_margin": counts["below_margin"],
                                 "unsupported": counts["unsupported"],
                                 "draw_errors": counts["draw_errors"],
                                 "skipped": skipped,
                                 "draws": draws, "depth": depth,
                                 "catch_mode": True,
                                 "seconds": round(time.monotonic() - started,
                                                  1),
                                 "solver_seconds": round(
                                     counts["solver_seconds"], 1)}) + "\n")
        handle.close()
        handle = None
        partial.rename(final)
        return {"seed": seed, "stop": f"refused: {exc}",
                "decisions": counts["decisions"]}
    finally:
        if sim_runner is not None:
            sim_runner.close()
        if handle is not None:
            handle.close()
            partial.rename(out_dir / f"{seed}.abandoned.jsonl")
        unregister(world)


def _play_solver_catch_job(seed: int, draws: int, depth: int,
                           max_decisions: int, time_cap: float) -> dict:
    log_path = CATCH_OUT / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_solver_catch_seed(seed, draws, depth, max_decisions,
                                          time_cap, log=log)
        except Exception:  # noqa: BLE001 - one battle's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play_solver_catch(seeds: list[int], workers: int,
                      draws: int = CATCH_DRAWS, depth: int = CATCH_DEPTH,
                      max_decisions: int = SOLVER_MAX_DECISIONS,
                      time_cap: float = CATCH_TIME_CAP) -> None:
    if not solver_catch_mode():
        raise RuntimeError("catch labels need POKELLMON_SOLVER_CATCH=1 and "
                           "POKELLMON_SIM_CATCH=1")
    CATCH_SCENARIOS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds
            if not (CATCH_SCENARIOS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers, {draws} draws, depth {depth}", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_solver_catch_job, seed, draws, depth,
                               max_decisions, time_cap): seed
                   for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"informative {result.get('informative')} "
                  f"{result.get('seconds')} s", flush=True)


def load_catch(folder: Path | None = None) -> tuple[list[dict], list[dict]]:
    """The catch pilot's decision rows and battle summaries."""
    folder = CATCH_SCENARIOS if folder is None else folder
    decisions, battles = [], []
    for path in sorted(folder.glob("*.jsonl")):
        if ".abandoned." in path.name or ".provider_failed." in path.name:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            (decisions if row["kind"] == "decision" else battles).append(row)
    return decisions, battles


def catch_report(folder: Path | None = None,
                 write: bool = False) -> dict:
    """Action shares (throw / weaken / attack / run / switch) and utility
    margins of the catch pilot; writes report.json and report.txt beside the
    scenarios when ``write``."""
    decisions, battles = load_catch(folder)
    buckets = Counter(d["solver"].get("bucket") or "other"
                      for d in decisions)
    total = len(decisions)
    action_kinds = Counter(d["action"].split(":")[0] for d in decisions)
    gaps = sorted(float((d.get("solver") or {}).get("utility_gap") or 0.0)
                  for d in decisions)
    wrong_gaps = sorted(
        float(entry.get("utility_gap") or 0.0)
        for d in decisions
        for entry in ((d.get("solver") or {}).get("wrong") or {}).values())
    margins_used = sorted({float((d.get("solver") or {}).get("margin") or 0.0)
                           for d in decisions})
    items = sorted(d["action"] for d in decisions if d["action"].startswith("item:"))
    report = {
        "decisions": total,
        "battles": len(battles),
        "keyed": sum(b.get("keyed") or 0 for b in battles),
        "informative": sum(b.get("informative") or 0 for b in battles),
        "below_margin": sum(b.get("below_margin") or 0 for b in battles),
        "unsupported": sum(b.get("unsupported") or 0 for b in battles),
        "draw_errors": sum(b.get("draw_errors") or 0 for b in battles),
        "buckets": {name: buckets.get(name, 0) for name in CATCH_BUCKETS},
        "bucket_shares": {name: round(buckets.get(name, 0) / max(1, total), 4)
                          for name in CATCH_BUCKETS},
        "action_kinds": dict(action_kinds),
        "item_labels": dict(Counter(items)),
        "margins": {
            "min": round(gaps[0], 4) if gaps else 0.0,
            "median": round(statistics.median(gaps), 4) if gaps else 0.0,
            "mean": round(statistics.mean(gaps), 4) if gaps else 0.0,
            "max": round(gaps[-1], 4) if gaps else 0.0,
            "gap_ge_0.1": sum(g >= 0.1 - 1e-12 for g in gaps),
            "gap_ge_0.2": sum(g >= 0.2 - 1e-12 for g in gaps),
            "gap_ge_0.5": sum(g >= 0.5 - 1e-12 for g in gaps),
            "gap_lt_0.02": sum(g < 0.02 for g in gaps),
            "gap_lt_0.02_share": (round(sum(g < 0.02 for g in gaps)
                                         / len(gaps), 4) if gaps else 0.0),
            "gap_lt_0.05": sum(g < 0.05 for g in gaps),
            "gap_lt_0.05_share": (round(sum(g < 0.05 for g in gaps)
                                         / len(gaps), 4) if gaps else 0.0),
            "margin_threshold": margins_used,
            "wrong_actions": len(wrong_gaps),
            "wrong_gap_min": round(wrong_gaps[0], 4) if wrong_gaps else 0.0,
            "wrong_gap_median": (round(statistics.median(wrong_gaps), 4)
                                 if wrong_gaps else 0.0),
        },
        "draws": sorted({b.get("draws") for b in battles if b.get("draws")}),
        "depth": sorted({b.get("depth") for b in battles
                         if b.get("depth") is not None}),
        "stops": dict(Counter(b["stop"].split(" [")[0][:60]
                              for b in battles).most_common()),
        "catch_value": sorted({
            (d.get("solver") or {}).get("catch_value") for d in decisions
            if (d.get("solver") or {}).get("catch_value") is not None}),
    }
    if write:
        folder = CATCH_OUT if folder is None else folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report.json").write_text(
            json.dumps(report, indent=1) + "\n")
        lines = [
            f"catch pilot: {report['decisions']} decisions from "
            f"{report['battles']} battles",
            f"keyed {report['keyed']}, informative {report['informative']}, "
            f"below margin {report['below_margin']}, "
            f"unsupported {report['unsupported']}, "
            f"draw errors {report['draw_errors']}",
            "action shares: " + ", ".join(
                f"{name} {report['buckets'][name]} "
                f"({report['bucket_shares'][name]:.1%})"
                for name in CATCH_BUCKETS),
            f"action kinds: {report['action_kinds']}",
            f"item labels: {report['item_labels']}",
            f"margins (utility gap): min {report['margins']['min']}, "
            f"median {report['margins']['median']}, "
            f"mean {report['margins']['mean']}, max {report['margins']['max']}; "
            f">=0.1 {report['margins']['gap_ge_0.1']}, "
            f">=0.2 {report['margins']['gap_ge_0.2']}, "
            f">=0.5 {report['margins']['gap_ge_0.5']}, "
            f"<0.02 {report['margins']['gap_lt_0.02']} "
            f"({report['margins']['gap_lt_0.02_share']:.1%}), "
            f"<0.05 {report['margins']['gap_lt_0.05']} "
            f"({report['margins']['gap_lt_0.05_share']:.1%}); "
            f"margin threshold {report['margins']['margin_threshold']}, "
            f"{report['margins']['wrong_actions']} wrong actions with gap "
            f"min {report['margins']['wrong_gap_min']} / median "
            f"{report['margins']['wrong_gap_median']}",
            f"catch value {report['catch_value']}, draws {report['draws']}, "
            f"depth {report['depth']}",
            f"stops: {report['stops']}",
        ]
        (folder / "report.txt").write_text("\n".join(lines) + "\n")
    return report


def _catch_meta(record: dict) -> dict:
    solver = record["solver"]
    meta = _solver_meta(record)
    meta.update({"catch_mode": True,
                 "catch_value": solver.get("catch_value"),
                 "utility": solver.get("utility"),
                 "utility_gap": solver.get("utility_gap"),
                 "bucket": solver.get("bucket")})
    return meta


def export_solver_catch(folder: Path | None = None) -> None:
    """Export the catch pilot in the same chat/meta format as the solver
    set; train.jsonl is the informative set (all rows kept are informative,
    every one above the utility margin)."""
    folder = CATCH_OUT if folder is None else folder
    decisions, _ = load_catch(folder / "scenarios")
    chosen = select(decisions)
    write_chat(chosen, folder / "train.jsonl", folder / "train_meta.jsonl",
               _catch_meta)
    write_chat(chosen, folder / "train_all.jsonl",
               folder / "train_all_meta.jsonl", _catch_meta)
    write_chat(chosen, folder / "train_strategic.jsonl",
               folder / "train_strategic_meta.jsonl", _catch_meta)
    print(f"wrote {len(chosen)} catch examples to {folder / 'train.jsonl'}")


# -- report and export -----------------------------------------------------

def load(folder: Path | None = None) -> tuple[list[dict], list[dict]]:
    folder = SCENARIOS if folder is None else folder
    decisions, battles = [], []
    for path in sorted(folder.glob("*.jsonl")):
        if ".provider_failed." in path.name or ".abandoned." in path.name:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "decision":
                if (row.get("key") or {}).get("values"):
                    row["acceptable"] = acceptable(row["key"]["values"])
                row["informative"] = is_informative(row)
                row["kept"] = is_kept(row)
                decisions.append(row)
            else:
                battles.append(row)
    return decisions, battles


def prompt_body(prompt: str) -> str:
    """The prompt without its executor system block (which always ends with
    the fixed harness text before the GOAL block). The block names
    "Pokemon FireRed" by design; the scanner checks everything after it."""
    head, marker, tail = prompt.partition("== GOAL ==")
    return marker + tail if marker else prompt


def select(decisions: list[dict], dropped: Counter | None = None) -> list[dict]:
    """Kept decisions, no real names, prompts deduplicated."""
    from sft_data_check import Scanner, contamination
    scanner = Scanner()
    dropped = dropped if dropped is not None else Counter()
    seen, chosen = set(), []
    for record in sorted(decisions, key=lambda r: (r["seed"], r["index"])):
        if not record["kept"]:
            continue
        if record["prompt"] in seen:
            dropped["duplicate prompt"] += 1
            continue
        hits = contamination(scanner, prompt_body(record["prompt"]),
                             record["raw"])
        if hits:
            dropped["real names"] += 1
            for hit in set(hits):
                dropped[f"  {hit}"] += 1
            continue
        seen.add(record["prompt"])
        chosen.append(record)
    return chosen


# Characters per prompt token, as the planner's estimate (no tokenizer is
# installed here either).
CHARS_PER_TOKEN = 3.0


def approx_tokens(chars: int) -> int:
    return round(chars / CHARS_PER_TOKEN)


def report() -> None:
    decisions, battles = load()
    dropped = Counter()
    chosen = select(decisions, dropped)
    main = [d for d in chosen if d["informative"]]
    print(f"TRAINING SET: {len(main)} informative examples ({TRAIN.name}); "
          f"full set {len(chosen)} incl. uninformative ({TRAIN_ALL.name}); "
          f"from {len(decisions)} decisions in {len(battles)} battles")
    print("stop causes:", dict(Counter(
        b["stop"].split(" [")[0][:60] for b in battles).most_common()))
    errors = sum(len(b.get("provider_errors") or []) for b in battles)
    failed = list(SCENARIOS.glob("*.provider_failed.jsonl"))
    print(f"provider errors retried {errors}; battles abandoned on provider "
          f"errors {len(failed)}")
    per_battle = Counter(d["seed"] for d in decisions)
    if per_battle:
        counts = sorted(per_battle.values())
        print(f"decisions per battle: min {counts[0]} median "
              f"{counts[len(counts) // 2]} max {counts[-1]}")
    unsupported = Counter(
        ((d.get("key") or {}).get("unsupported") or "").split(":")[0]
        for d in decisions if "unsupported" in (d.get("key") or {}))
    print("unsupported states:", dict(unsupported.most_common(8)))
    total = len(decisions)
    kept = sum(d["kept"] for d in decisions)
    informative = sum(d["informative"] for d in decisions)
    kept_pct = f"{kept / total:.0%}" if total else "0%"
    print(f"kept {kept}/{total} ({kept_pct}); informative {informative}/{total}"
          f"; kept and informative "
          f"{sum(d['kept'] and d['informative'] for d in decisions)}")
    valid = [d for d in decisions if d["valid"]]
    print(f"valid replies {len(valid)}/{total}; action mix (valid):",
          dict(Counter((d["action"] or "").split(":")[0] for d in valid)
               .most_common()))
    kept_rows = [d for d in decisions if d["kept"]]
    print("action mix (kept):",
          dict(Counter((d["action"] or "").split(":")[0] for d in kept_rows)
               .most_common()))
    if valid:
        print("  acceptable among valid:",
              f"{sum(d['action'] in d['acceptable'] for d in valid)}"
              f"/{len(valid)}")
        print("  moves chosen:", dict(Counter(
            d["action"] for d in valid if d["action"].startswith("fight"))
            .most_common(8)))
    print(f"full set: {len(chosen)} examples; dropped from kept: "
          f"{ {k: v for k, v in dropped.items() if not k.startswith(' ')} }")
    hits = [(k.strip(), v) for k, v in dropped.most_common() if k.startswith(" ")]
    if hits:
        print("  real-name hits in dropped examples:", hits[:10])
    if chosen:
        lengths = sorted(len(d["prompt"]) for d in chosen)
        replies = sorted(len(d["raw"]) for d in chosen)
        print(f"  prompt chars min {lengths[0]} median "
              f"{lengths[len(lengths) // 2]} max {lengths[-1]} (~tokens "
              f"{approx_tokens(lengths[0])}/"
              f"{approx_tokens(lengths[len(lengths) // 2])}/"
              f"{approx_tokens(lengths[-1])}, estimated)")
        print(f"  reply chars median {replies[len(replies) // 2]}; total "
              f"~tokens {approx_tokens(sum(lengths) + sum(replies))} "
              "(estimated)")
        print("  settings:", dict(Counter(
            "trainer" if d["trainer"] else "wild" for d in chosen)))


def chat_row(record: dict) -> dict:
    """The chat example: one user message (the whole harness prompt, system
    block included, as LLMPolicy._chat sends it) and the assistant reply."""
    return {"messages": [{"role": "user", "content": record["prompt"]},
                         {"role": "assistant", "content": record["raw"]}]}


def write_chat(rows: list[dict], path: Path, meta_path: Path, meta_of) -> None:
    """Write a set as chat JSONL plus one meta line per example."""
    with path.open("w") as train, meta_path.open("w") as meta:
        for record in rows:
            train.write(json.dumps(chat_row(record)) + "\n")
            meta.write(json.dumps(meta_of(record)) + "\n")


def _key_meta(record: dict) -> dict:
    return {"seed": record["seed"], "index": record["index"],
            "trainer": record["trainer"], "situation": record["situation"],
            "action": record["action"], "acceptable": record["acceptable"],
            "values": record["key"]["values"],
            "informative": record["informative"]}


def export() -> None:
    decisions, _ = load()
    chosen = select(decisions)
    main = [d for d in chosen if d["informative"]]
    write_chat(main, TRAIN, TRAIN_META, _key_meta)
    write_chat(chosen, TRAIN_ALL, TRAIN_ALL_META, _key_meta)
    print(f"wrote {len(main)} informative examples to {TRAIN.name} (+ "
          f"{TRAIN_META.name}) and the full set of {len(chosen)} to "
          f"{TRAIN_ALL.name} (+ {TRAIN_ALL_META.name})")


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return training_seeds(assert_not_eval_seeds(seeds))


# -- the key's report ------------------------------------------------------

def load_key(folder: Path | None = None) -> tuple[list[dict], list[dict]]:
    folder = KEY_SCENARIOS if folder is None else folder
    decisions, battles = [], []
    for path in sorted(folder.glob("*.jsonl")):
        if ".abandoned." in path.name:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            (decisions if row["kind"] == "decision" else battles).append(row)
    return decisions, battles


def playout(scenario: dict, policy: str, draws: int = KEY_DRAWS,
            rng: random.Random | None = None, max_turns: int = 400,
            max_keyed: int = 40) -> dict:
    """Play one battle to its end with a policy: ``rule`` (the scripted
    oracle), ``random`` (uniform over the menu) or ``key`` (the key's best,
    then the rule after ``max_keyed`` decisions). Prompts are always the
    rule's."""
    battle = build_battle(scenario)
    prefix: list[str] = []
    keyed = 0
    turns = 0
    while battle.outcome is None and turns < max_turns:
        turns += 1
        choices = battle.choices()
        if not choices:
            return {"outcome": "stuck", "turns": turns}
        if policy == "key" and battle.prompt is None and keyed < max_keyed:
            key = key_state_v2(scenario, prefix, draws)
            if "scores" not in key:
                return {"outcome": "unsupported", "turns": turns}
            keyed += 1
            choice = next(c for c in choices
                          if action_id(c) == key["best"])
        elif policy == "random" and battle.prompt is None:
            choice = rng.choice(choices)
        else:
            choice = rule_choice(battle)
            if choice is None:
                return {"outcome": "stuck", "turns": turns}
        battle.act(choice)
        prefix.append(choice)
    hp = sum(mon.hp for mon in battle.party)
    max_hp = sum(mon.stats["max_hp"] for mon in battle.party)
    return {"outcome": battle.outcome or "unfinished",
            "hp": hp / max_hp if max_hp else 0.0, "turns": turns,
            "keyed": keyed}


def _playout_job(seed: int, draws: int) -> dict:
    scenario = make_scenario(seed)
    rng = random.Random(f"random:{seed}")
    return {"seed": seed,
            "key": playout(scenario, "key", draws),
            "rule": playout(scenario, "rule"),
            "random": playout(scenario, "random", rng=rng)}


def report_key(workers: int = 1, draws: int = KEY_DRAWS) -> None:
    decisions, battles = load_key()
    seeds = sorted(b["seed"] for b in battles)
    informative = sum(b.get("informative") or 0 for b in battles)
    keyed = sum(b.get("keyed") or 0 for b in battles)
    print(f"KEY SET ({KEY_VARIANT}, {KEY_DIR.name}): {len(decisions)} written "
          f"decisions from {len(battles)} battles "
          f"(informative {informative}/{keyed} keyed)")
    print("stop causes:", dict(Counter(
        b["stop"].split(" [")[0][:60] for b in battles).most_common()))
    print("action mix (labels):", dict(Counter(
        d["action"].split(":")[0] for d in decisions).most_common()))
    print("label values (mean wins at "
          f"{draws} draws):", {a: round(sum(
              d["key"]["scores"][d["action"]]["wins"] for d in decisions
              if d["action"].split(":")[0] == a) /
          max(1, sum(d["action"].split(":")[0] == a for d in decisions)), 1)
          for a in sorted({d["action"].split(":")[0] for d in decisions})})
    if not seeds:
        return
    with cf.ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_playout_job, seeds, [draws] * len(seeds)))
    print(f"\nfull battles ({len(results)} scenarios, key at {draws} draws):")
    print(f"{'arm':8} {'won':>4} {'lost':>4} {'ran':>4} {'other':>5} "
          f"{'win rate':>8} {'mean HP on wins':>15}")
    for arm in ("key", "rule", "random"):
        rows = [result[arm] for result in results]
        won = sum(row["outcome"] == "won" for row in rows)
        lost = sum(row["outcome"] == "lost" for row in rows)
        ran = sum(row["outcome"] == "ran" for row in rows)
        other = len(rows) - won - lost - ran
        hp = [row.get("hp", 0) for row in rows if row["outcome"] == "won"]
        print(f"{arm:8} {won:4} {lost:4} {ran:4} {other:5} "
              f"{won / len(rows):8.1%} "
              f"{sum(hp) / len(hp) if hp else 0:15.2f}")


# -- the solver's report ----------------------------------------------------

def load_solver(folder: Path | None = None) -> tuple[list[dict], list[dict]]:
    """The solver set's decisions and battle summaries (an interrupted or
    abandoned battle is skipped: only a finished battle is a ``.jsonl``)."""
    folder = SOLVER_SCENARIOS if folder is None else folder
    decisions, battles = [], []
    for path in sorted(folder.glob("*.jsonl")):
        if ".abandoned." in path.name or ".provider_failed." in path.name:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            (decisions if row["kind"] == "decision" else battles).append(row)
    return decisions, battles


def decision_flags(record: dict) -> dict:
    """The export-time view of one decision, derived from the stored solver
    verdict (the scenario files are never rewritten):

    - ``strategic``: some legal action other than run is wrong under eval
      v3's rule.
    - ``run_only``: the only wrong actions are run.
    - ``hp_only_pick``: the label's win rate is not significantly higher
      than some other non-wrong action, so the ranking's fought-HP tie-break
      (or a later key) is what picked it. The rule's exact sign test needs the
      paired draws, which are not stored; from the stored win counts alone the
      rule provably cannot reject when the win-rate gap is under ``WIN_GAP``
      (the gap test fails first), and when even the most significant pairing
      the margins allow (p = 2 ** -delta, every discordant draw won by the
      label) is not below ``ALPHA``. A larger lead may or may not be
      significant, so it is not flagged.
    """
    from battle_solver import ALPHA, WIN_GAP
    solver = record.get("solver") or {}
    scores = solver.get("scores") or {}
    wrong = solver.get("wrong") or {}
    actions = record.get("actions") or list(scores)
    label = record.get("action") or solver.get("label_best")
    strategic = any(action != "run" for action in wrong)
    run_only = bool(wrong) and all(action == "run" for action in wrong)
    hp_only = False
    if label in scores:
        draws = scores[label].get("draws") or 0
        for action in actions:
            if action == label or action in wrong or action not in scores:
                continue
            delta = (scores[label].get("wins", 0)
                     - scores[action].get("wins", 0))
            gap = delta / draws if draws else 0.0
            if gap < WIN_GAP - 1e-12 or 2.0 ** -max(0, delta) >= ALPHA:
                hp_only = True
                break
    return {"strategic": strategic, "run_only": run_only,
            "hp_only_pick": hp_only}


def _run_only_sample(rows: list[dict], cap: int) -> list[dict]:
    """Every k-th run-only decision, sorted by (seed, index), with
    k = ceil(len / cap): deterministic, spread over the whole set, at most
    ``cap`` of them."""
    rows = sorted(rows, key=lambda r: (r["seed"], r["index"]))
    if cap <= 0:
        return []
    k = max(1, -(-len(rows) // cap))
    return rows[::k]


def strategic_train_set(decisions: list[dict]) -> list[dict]:
    """train_strategic: every strategic decision plus run-only decisions
    sampled to at most ``RUN_ONLY_SHARE`` of the file. With S strategic ones
    the run-only cap is S * share / (1 - share), so run-only stays at or
    under the share of the whole file."""
    flagged = [(record, decision_flags(record)) for record in decisions]
    strategic = [record for record, flags in flagged if flags["strategic"]]
    run_only = [record for record, flags in flagged if flags["run_only"]]
    cap = int(len(strategic) * RUN_ONLY_SHARE / (1 - RUN_ONLY_SHARE))
    chosen = strategic + _run_only_sample(run_only, cap)
    return sorted(chosen, key=lambda r: (r["seed"], r["index"]))


def action_mix(decisions: list[dict]) -> dict:
    """Counts of fight, switch, item and run labels (all four, zero included)."""
    counts = Counter((d.get("action") or "").split(":")[0] for d in decisions)
    return {kind: counts.get(kind, 0) for kind in ACTION_KINDS}


def _spread(values: list[float]) -> str:
    if not values:
        return "n/a"
    values = sorted(values)
    p95 = values[min(len(values) - 1, int(0.95 * (len(values) - 1)))]
    return (f"mean {statistics.mean(values):.2f} s, median "
            f"{statistics.median(values):.2f} s, p95 {p95:.2f} s, "
            f"max {values[-1]:.1f} s")


def report_solver() -> None:
    """The solver set's numbers: battles, decisions, informative share,
    action mix, item share against the old key v2 set, skip rate and timing."""
    decisions, battles = load_solver()
    if not decisions and not battles:
        print(f"SOLVER SET ({SOLVER_DIR}): no battles yet")
        return
    draws = sorted({b["draws"] for b in battles if b.get("draws")})
    depths = sorted({b["depth"] for b in battles if b.get("depth") is not None})
    print(f"SOLVER SET ({SOLVER_DIR.name}): {len(decisions)} written decisions "
          f"from {len(battles)} battles (draws {draws}, depth {depths})")
    print("stop causes:", dict(Counter(
        b["stop"].split(" [")[0][:60] for b in battles).most_common()))
    keyed = sum(b.get("keyed") or 0 for b in battles)
    informative = sum(b.get("informative") or 0 for b in battles)
    print(f"keyed {keyed} decisions, informative {informative} "
          f"({informative / max(1, keyed):.0%}), written {len(decisions)}; "
          f"unsupported {sum(b.get('unsupported') or 0 for b in battles)}, "
          f"draw errors {sum(b.get('draw_errors') or 0 for b in battles)}")
    skipped = sum(bool(b.get("skipped")) or b["stop"].startswith("time cap")
                  for b in battles)
    print(f"skipped over the time cap: {skipped}/{len(battles)} "
          f"({skipped / max(1, len(battles)):.1%})")
    flags = [decision_flags(d) for d in decisions]
    strategic = sum(f["strategic"] for f in flags)
    run_only = sum(f["run_only"] for f in flags)
    hp_only = sum(f["hp_only_pick"] for f in flags)
    hp_strategic = sum(f["hp_only_pick"] and f["strategic"] for f in flags)
    print(f"derived: total {len(decisions)}, strategic {strategic}, "
          f"run_only {run_only}, hp_only_pick {hp_only} "
          f"(within strategic {hp_strategic}/{strategic})")
    main = [d for d in decisions if d.get("informative")]
    train = strategic_train_set(select(decisions))
    for name, rows in (("informative", main), ("train_strategic", train)):
        mix = action_mix(rows)
        count = len(rows)
        print(f"action mix ({name}): " + ", ".join(
            f"{kind} {n} ({n / max(1, count):.0%})" for kind, n in mix.items())
            + f"; item share {mix['item']}/{count} "
              f"({mix['item'] / max(1, count):.0%})")
    mix = Counter(d["action"].split(":")[0] for d in decisions)
    total = sum(mix.values())
    print("action mix (labels):", {a: f"{n} ({n / max(1, total):.0%})"
                                   for a, n in mix.most_common()})
    key_decisions, _ = load_key()
    key_items = sum(d["action"].startswith("item:") for d in key_decisions)
    key_total = len(key_decisions)
    print(f"item share: solver {mix.get('item', 0)}/{total} "
          f"({mix.get('item', 0) / max(1, total):.0%}) vs key v2 "
          f"{key_items}/{key_total} ({key_items / max(1, key_total):.0%}) "
          f"[{KEY_SCENARIOS}]")
    spread = _spread([d.get('seconds') or 0.0 for d in decisions])
    print(f"per decision: {spread}")
    print(f"per battle:   {_spread([b.get('seconds') or 0.0 for b in battles])}")
    solver_seconds = sum(b.get("solver_seconds") or 0 for b in battles)
    wall = sum(b.get("seconds") or 0 for b in battles)
    print(f"solver time {solver_seconds:.0f} s of {wall:.0f} s played "
          f"({solver_seconds / max(1, wall):.0%}); the rest is the harness "
          "and the scripted turns")


def _solver_meta(record: dict) -> dict:
    solver = record["solver"]
    meta = {"seed": record["seed"], "index": record["index"],
            "trainer": record["trainer"], "situation": record["situation"],
            "action": record["action"], "label": record["label"],
            "solver_best": solver["best"], "label_best": solver["label_best"],
            "draws": solver["draws"], "depth": solver["depth"],
            "policies": solver["policies"], "scores": solver["scores"],
            "wrong": solver["wrong"], "informative": record["informative"]}
    if solver.get("catch_mode"):
        meta.update({"catch_mode": True, "catch_value": solver.get("catch_value"),
                     "utility": solver.get("utility"),
                     "utility_gap": solver.get("utility_gap"),
                     "bucket": solver.get("bucket")})
    return meta


def export_solver() -> None:
    """The solver set as chat JSONL, in the same format as ``export``, plus
    train_strategic.jsonl: every strategic decision and a capped, deterministic
    sample of the run-only ones."""
    decisions, _ = load_solver()
    chosen = select(decisions)
    main = [d for d in chosen if d["informative"]]
    write_chat(main, SOLVER_TRAIN, SOLVER_TRAIN_META, _solver_meta)
    write_chat(chosen, SOLVER_TRAIN_ALL, SOLVER_TRAIN_ALL_META, _solver_meta)
    strategic = strategic_train_set(chosen)
    with SOLVER_TRAIN_STRATEGIC.open("w") as out:
        for record in strategic:
            out.write(json.dumps(chat_row(record)) + "\n")
    print(f"wrote {len(main)} informative examples to {SOLVER_TRAIN} (+ "
          f"{SOLVER_TRAIN_META.name}), the full set of {len(chosen)} to "
          f"{SOLVER_TRAIN_ALL} (+ {SOLVER_TRAIN_ALL_META.name}) and "
          f"{len(strategic)} strategic examples to {SOLVER_TRAIN_STRATEGIC}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_seeds(sys.argv[2]),
             int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "play-key":
        play_key(parse_seeds(sys.argv[2]),
                 int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "play-solver":
        play_solver(parse_seeds(sys.argv[2]),
                    int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif command == "report-key":
        report_key(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif command == "report-solver":
        report_solver()
    elif command == "play-solver-catch":
        play_solver_catch(parse_seeds(sys.argv[2]),
                          int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif command == "report-solver-catch":
        report = catch_report(write=True)
        print((CATCH_OUT / "report.txt").read_text(), end="")
    elif command == "export-solver-catch":
        export_solver_catch()
    elif command == "export":
        export()
    elif command == "export-solver":
        export_solver()
    else:
        report()
