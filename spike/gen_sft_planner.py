"""Planner SFT data from synthetic worlds (design section 6, ruling 4).

DeepSeek (eval_decisions.deepseek, the eval v2 arm, user-approved for
training data) plays generated worlds as the planner; the outcome tables'
scripted executor carries each target out. Before every planner step the
game and harness memory are saved; at each planner decision the answer key
(``spike/sim_key.py``: ladder plus a 3-call greedy lookahead over 3 draws)
values every CHECKLIST label from that save, and the quest's exact scores
(``score_labels_at``) and true progress are kept beside it.

Two filters (docs/planner-key-v3.md). The key is a mistake veto only
(``sim_key.acceptable``): it rules out a label that finds nothing new, or
risks a whiteout, beside one that finds something new safely. It does not
rank the rest, since its follow-up sees behind every door and so penalises
exploring. Which of the rest was good is judged by outcome: a decision is
credited when the world's quest progress rose within OUTCOME_WINDOW
decisions of it, on the teacher's own run.

    play SEED_RANGE [WORKERS]   e.g. play 1000-1039 6; even seeds without
                                battle gates, odd seeds with them
    report                      credited and full counts, label mix,
                                decisions per world, prompt lengths, stops
    export                      chat JSONL: train.jsonl (kept and credited,
                                the main set) and train_all.jsonl (also the
                                kept decisions with no progress after them)
    play-heal SEED_RANGE [WORKERS]
                                the low-HP generation mode: the same play,
                                but every harness switch on (facts, status,
                                move types, field items, target fixes) and
                                low-HP situations injected on purpose (see
                                below), written to states/sft/planner_subq_heal
    classify-lowhp FOLDER       run the low-HP filter over an existing
                                planner folder (e.g. planner_subq_v4) and
                                report how many low-HP rows it would keep

Low-HP mode (``play-heal``). At free-movement planner calls, after a short
warm-up, a seeded draw sometimes (``HEAL_INJECT_RATE``) puts the party in a
low-HP situation through the simulator's own SetMonData path
(``SimGame._set_mon``): the lead mon at 5-34% HP, sometimes a poison status,
sometimes a fainted non-lead member, and a POTION/SUPER POTION in the bag in
about 60% of the cases (no healing item in the rest). Every decision of the
world is recorded; the ones at or below ``LOW_HP_PCT`` of the lead's max HP
carry ``low_hp: true`` and the injected facts.

The low-HP filter (``heal_decision``) keeps a low-HP decision only when the
teacher ACTS on it in the same reply:

- a usable healing item is in the bag: the reply must write a valid
  ``use_item("<ITEM>", <slot>)`` line on a party member that the item helps
  (HP item on a hurt, non-fainted mon; status item on a matching ailment);
- no usable item: the reply must target a heal place (a POKéMON CENTER door
  or nurse, the player's house door or Mom), or explicitly say it avoids
  grass or battles while not targeting an unseen area or an edge (a sweep)
  and not naming a gym or trainer as the target.

Everything else is dropped: replies that ignore the HP (no heal words), and
replies that mention healing in a note but go on sweeping. The rule is
applied by ``load``/``export`` for rows that carry ``low_hp`` and by
``classify-lowhp`` over any folder.

A reply is kept when: DeepSeek's first reply passed the harness's own
validation (no repair), every label of the state has a key value (no
simulator refusal on any path), the prompt re-rendered from the save equals
the prompt DeepSeek saw and the reply's first label passes the veto. The
main training set is the kept examples that are also credited by outcome;
the full set keeps the uncredited ones too. A low-HP row (play-heal) is kept
by the low-HP filter instead and skips the key's rollouts: its prompt must
still re-render equal and its reply must still be valid. Identical prompts
are kept once and at most PER_WORLD_CAP examples come from
one world. Provider errors are retried and never scored or kept.

Output (git-ignored): states/sft/planner/worlds/<seed>.jsonl (one line per
planner decision, then one "world" line; written to .tmp and renamed when the
world ends, so an interrupted world is replayed), states/sft/planner/
train.jsonl and train_meta.jsonl from ``export``.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_decisions import ARMS, first_label, location  # noqa: E402
from provider_retry import ProviderFailed, retry  # noqa: E402
from sim_key import (Key, acceptable, hindsight_acceptable,  # noqa: E402
                     quest_progress, stem_prompt)

from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (ScriptedExecutor, SimRunner,  # noqa: E402
                                  SnapshotInBattle, battle_player_name,
                                  sim_config)
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    training_seeds, unregister)

ROOT = Path(__file__).resolve().parents[1]
# SFT_PLANNER_OUT and SFT_TEACHER (an eval_decisions arm) allow a dry run
# with another teacher without touching the main data.
OUT = Path(os.environ.get("SFT_PLANNER_OUT", ROOT / "states" / "sft" / "planner"))
WORLDS = OUT / "worlds"
# The main training set is the kept examples credited by outcome;
# train_all.jsonl adds the kept ones with no quest progress after them.
TRAIN = OUT / "train.jsonl"
TRAIN_META = OUT / "train_meta.jsonl"
TRAIN_ALL = OUT / "train_all.jsonl"
TRAIN_ALL_META = OUT / "train_all_meta.jsonl"
# True quest progress at each decision of worlds recorded before decisions
# stored it (planner_key_audit.py progress: replayed, prompts byte-equal).
PROGRESS = OUT / "progress.jsonl"
# A decision is credited when the quest's progress rises within this many
# planner decisions of it on the teacher's own run: the median number of
# decisions between two quest steps in the first 101 DeepSeek worlds
# (quartiles 5/8/10, 95 steps), so a credited decision is in the stretch
# of play that reached the next step.
OUTCOME_WINDOW = 8
# The main set with the system block as its own message, for trainers that
# want system/user/assistant; the harness itself sends one user message.
TRAIN_SPLIT = OUT / "train_system_split.jsonl"
# Runner steps per world (sim.runner.PLAY_STEPS) and planner decisions per
# world: about 70% of decisions are kept and at most PER_WORLD_CAP per world
# are used, so past about 20 a world's DeepSeek calls are mostly wasted and
# are better spent on a new world. A free teacher (SubQ) has no such cost;
# a quest chain is about 6 steps at about 8 decisions each, so
# SFT_MAX_DECISIONS=60 lets a world reach its later stages (gate, gym).
MAX_STEPS = 1500
MAX_DECISIONS = int(os.environ.get("SFT_MAX_DECISIONS", 20))
# Kept examples per world. A world is one layout and one quest chain; at
# most 8 of its states keeps any world under 2% of a 400-example set, so the
# set needs 50+ worlds, and 8 still covers the stages of a typical episode
# (start town, routes, gate, gym), taken evenly over the episode. With the
# 60-decision cap and 200 worlds a higher cap (SFT_PER_WORLD_CAP=16) still
# keeps a world under 2% of the set.
PER_WORLD_CAP = int(os.environ.get("SFT_PER_WORLD_CAP", 8))
# Provider errors are retried by the shared rule (provider_retry): the same
# attempts and waits as E3, E6 and E7, and never scored as a model mistake.
REPAIR_MARK = "\n\n== REJECTED ==\n"
# DeepSeek reads "Pokemon FireRed" in the system block and writes FireRed
# places and people into its notes and objectives ("head to Pewter City for
# Brock's badge": 13 of 85 replies in the first run). Notes and the
# objective are shown again in later prompts, so one such reply spoils the
# next ten prompts of its world. A reply with a real name is sampled again
# (same prompt), up to this many times, before it reaches the game; the
# last sample is used if all have one (its examples are then dropped at
# export by the same scan).
NAME_RESAMPLES = 3
# Free-roam steps with no open target (both planner replies rejected) before
# the world stops: each such step presses nothing, and the runner's "no
# target" trigger asks the planner again.
NO_TARGET_STEPS = 3
DEEPSEEK, DEEPSEEK_THINKING = ARMS[os.environ.get("SFT_TEACHER", "deepseek")]

# -- low-HP generation mode (play-heal) -------------------------------------
# Its own folder and its own seed range (planner_subq_v2 used 4000-4199,
# planner_subq_v4 5000-5149).
HEAL_OUT = Path(os.environ.get(
    "SFT_PLANNER_HEAL_OUT", ROOT / "states" / "sft" / "planner_subq_heal"))
HEAL_WORLDS = HEAL_OUT / "worlds"
# The harness switches the v4 data was made with only target_fixes on; the
# low-HP mode turns every one of them on, so the prompt shows status, move
# types and the use_item line and the reply can use a field item.
HEAL_SWITCHES = {"target_fixes": True, "facts_not_verdicts": True,
                 "show_status": True, "show_move_types": True,
                 "field_items": True}
# sim_config reads the switches from the environment in the helper runners
# (stem_prompt, the key's rollouts), so play-heal exports them too.
HEAL_ENV = {"target_fixes": "POKELLMON_TARGET_FIXES",
            "facts_not_verdicts": "POKELLMON_FACTS_NOT_VERDICTS",
            "show_status": "POKELLMON_SHOW_STATUS",
            "show_move_types": "POKELLMON_SHOW_MOVE_TYPES",
            "field_items": "POKELLMON_FIELD_ITEMS"}
# The lead mon is "low" at or below this percentage of its max HP (a fainted
# lead, 0 HP, is included: the task counts "HP 0/24" as low).
LOW_HP_PCT = 34
# Share of eligible steps that get a low-HP injection, and the least number
# of steps between two injections (so potions and damage are not stacked).
HEAL_INJECT_RATE = 0.5
HEAL_EVERY_STEPS = 6
# The first steps of a world are left alone so the world gets going.
HEAL_WARMUP = 2
HEAL_ITEM_SHARE = 0.6
HEAL_STATUS_SHARE = 0.25
HEAL_FAINT_SHARE = 0.15
HEAL_ITEMS = ("POTION", "SUPER POTION")


class Teacher(ScriptedExecutor):
    """DeepSeek as the planner, through LLMPolicy.plan (the harness's own
    prompt, validation and repair retry); the outcome tables' scripted
    executor for every executor turn, on whatever target the plan made
    current (a plan of two or three labels moves on without a planner
    call)."""

    def __init__(self, game: SimGame, call=DEEPSEEK) -> None:
        super().__init__("")
        self.game = game
        self.call = call
        self.chats: list[dict] = []
        self.provider_errors: list[str] = []
        self.empty_replies = 0
        self.name_resamples = 0
        self.no_target_steps = 0
        self.quest_scores: dict | None = None
        self.progress = 0
        from sft_data_check import Scanner
        self.scanner = Scanner()

    def plan(self, obs):
        game = self.game
        game.end_episode_if_due()
        points = list(getattr(obs, "point_items", None) or [])
        quest = game.world.quest
        self.progress = quest_progress(game)
        self.quest_scores = quest.score_labels_at(
            game.key, game.x, game.y, game.quest_flags, points)
        self.quest_stay = -(1.0 + quest.distance(quest.node(
            game.key, (game.x, game.y), game.quest_flags)))
        result = self._llm_plan(obs)
        return result

    def _llm_plan(self, obs):
        from pokellmon.llm import LLMPolicy
        return LLMPolicy.plan(self, obs)

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        self.requests_made += 1
        started = time.monotonic()
        names = []
        for sample in range(NAME_RESAMPLES + 1):
            text = self._ask(prompt)
            hits = self.scanner.names(text) + self.scanner.species(text)
            if not hits:
                break
            names.append(sorted(set(hits)))
            if sample < NAME_RESAMPLES:
                self.name_resamples += 1
        self.chats.append({"prompt": prompt, "raw": text,
                           "repair": REPAIR_MARK in prompt,
                           "name_hits": names,
                           "seconds": round(time.monotonic() - started, 1)})
        self.last_usage = {}
        self.last_tokens_in = self.last_tokens_out = 0
        return text

    def _ask(self, prompt: str) -> str:
        """One DeepSeek reply; provider errors and empty replies retried by
        the shared rule (provider_retry), and counted here."""
        def note(error: str) -> None:
            if error == "empty reply":
                self.empty_replies += 1
            self.provider_errors.append(error)

        return retry(self.call, prompt, "planner", DEEPSEEK_THINKING,
                     accept=lambda text: bool(text.strip()), on_error=note)

    def act(self, obs):
        if obs.situation == "free":
            target = self.runner.target if self.runner else None
            if target is None or target.state != "open":
                self.no_target_steps += 1
                if self.no_target_steps > NO_TARGET_STEPS:
                    raise StopIteration
                return ToolCall("invalid", [])  # presses nothing
            self.no_target_steps = 0
            self.label = target.label
        return super().act(obs)


class HealTeacher(Teacher):
    """The v4 teacher, but low-HP situations are injected on purpose before a
    free-movement planner call, so the teacher answers them too.

    The draw is seeded by the world's seed, so a world replays the same
    injections. The facts are recorded on the decision (``heal_injected``).
    """

    def __init__(self, game: SimGame, call=DEEPSEEK) -> None:
        super().__init__(game, call)
        self.heal_rng = random.Random(game.world.seed * 7919 + 17)
        self.last_inject_step = -HEAL_EVERY_STEPS
        self.pending_injection: dict | None = None
        self.heal_injected: dict | None = None
        self.low_hp = False
        self.lead_hp = self.lead_max_hp = 0

    def maybe_inject_step(self, step: int) -> bool:
        """Before a step's pre-state is saved (a clean step boundary, so the
        prompt re-renders from it), sometimes put the party in a low-HP
        situation. Injecting at the boundary instead of inside the planner
        call keeps ``prompt_matches`` true: the saved game state then holds
        the injected HP and bag."""
        if step < HEAL_WARMUP or \
                step - self.last_inject_step < HEAL_EVERY_STEPS or \
                self.heal_rng.random() >= HEAL_INJECT_RATE:
            return False
        self.last_inject_step = step
        self.pending_injection = inject_low_hp(self.game, self.heal_rng)
        return True

    def plan(self, obs):
        self.heal_injected, self.pending_injection = \
            self.pending_injection, None
        lead = self.game.party[0] if self.game.party else None
        if lead is not None:
            self.lead_hp, self.lead_max_hp = lead["hp"], lead["max_hp"]
            # The filter is for out-of-battle decisions: use_item is a field
            # action and a battle prompt has its own tools.
            self.low_hp = bool(
                obs.situation == "free"
                and lead["hp"] * 100 <= LOW_HP_PCT * max(1, lead["max_hp"]))
        return super().plan(obs)


def inject_low_hp(game: SimGame, rng: random.Random) -> dict:
    """Put the party in a low-HP situation through the simulator's own
    SetMonData path (``SimGame._set_mon``), varying it as the data needs:
    lead 5-34% HP, sometimes poisoned, sometimes a fainted second mon, and a
    POTION/SUPER POTION in the bag in HEAL_ITEM_SHARE of the cases (none in
    the rest, so the right plan is to go heal or stay out of trouble)."""
    from pokellmon.items import STATUS_POISON
    lead = 0
    mon = game.mons[lead] if game.mons is not None else game.party[lead]
    max_hp = game.party[lead]["max_hp"]
    percent = rng.randint(5, LOW_HP_PCT)
    hp = max(1, max_hp * percent // 100)
    game._set_mon(mon, hp=hp)
    info = {"hp": hp, "max_hp": max_hp, "percent": percent}
    if rng.random() < HEAL_STATUS_SHARE:
        game._set_mon(mon, status=STATUS_POISON)
        info["status"] = "POISON"
    if len(game.party) > 1 and rng.random() < HEAL_FAINT_SHARE:
        other = game.mons[1] if game.mons is not None else game.party[1]
        if game._mon_hp(other) > 0:
            game._set_mon(other, hp=0)
            info["fainted"] = 1
    if rng.random() < HEAL_ITEM_SHARE:
        name = HEAL_ITEMS[1] if rng.random() < 0.3 else HEAL_ITEMS[0]
        game.add_item(name, 1)
        info["added"] = name
    else:
        removed = []
        for name in (*HEAL_ITEMS, "HYPER POTION", "MAX POTION",
                     "FULL RESTORE"):
            slot = next((slot for slot in game.bag["items"]
                         if slot["name"] == name), None)
            if slot:
                game.remove_item(name, slot["quantity"])
                removed.append(name)
        info["removed"] = removed
    if "status" in info and rng.random() < 0.5:
        game.add_item("ANTIDOTE", 1)
        info["added_status_item"] = "ANTIDOTE"
    return info


def world_setting(seed: int) -> bool:
    """Battle gates on odd seeds, off on even ones."""
    return seed % 2 == 1


def default_battle_player():
    """The battle player new planner data is generated with: the battle
    solver's named fast setting (docs/whiteout-diagnosis.md). Imported here so
    the solver is loaded only when data is actually played."""
    from battle_solver import battle_call
    return battle_call


def play_seed(seed: int, call=DEEPSEEK, max_decisions: int = MAX_DECISIONS,
              out_dir: Path = WORLDS, log=print,
              key_decisions: bool = True, teacher_class: type = Teacher,
              game_kwargs: dict | None = None,
              battle_player=None,
              switches: dict | None = None) -> dict:
    """Play one world; write its decisions and summary to out_dir/seed.jsonl.

    ``teacher_class`` lets an eval swap the planner's reply source (it must
    subclass ``Teacher``); the default is the training path's own.
    ``game_kwargs`` are extra ``SimGame`` options (an eval's simulator
    settings); the training path passes none. ``battle_player`` is the
    callable that plays battle menus (default ``default_battle_player``, the
    fast solver); its name is recorded in the world summary.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    partial = out_dir / f"{seed}.jsonl.tmp"
    gates = world_setting(seed)
    world = generate_world(seed, battle_gates=gates)
    register(world)
    work = Path(tempfile.mkdtemp(prefix=f"sft_{seed}_"))
    started = time.monotonic()
    counts = Counter()
    try:
        game = SimGame(world, Rng(world.seed), **(game_kwargs or {}))
        teacher = teacher_class(game, call)
        # Every battle call is logged (``battle_calls`` in the summary) so a
        # replay plays the same battles: the solver's wall-clock cap makes a
        # second play differ under CPU load.
        from eval_executor import recorded_battles
        battle_log: list[str] = []
        teacher.battle_player = recorded_battles(
            battle_player or default_battle_player(), battle_log)
        config = sim_config(MAX_STEPS)
        for name, value in (switches or {}).items():
            setattr(config, name, value)
        teacher.switches = dict(switches or {})
        sim = SimRunner(game, policy=teacher, config=config)
        sim.start()
        harness = sim.harness
        # SimRunner.start leaves this unset; save_memory needs it and
        # load_memory defaults it to False, as a fresh run has it.
        if not hasattr(harness, "no_target_fired"):
            harness.no_target_fired = False
        key = Key(world)
        handle = partial.open("w")
        step_once = harness._step_once
        pre = work / "pre"

        def keyed_step() -> None:
            saved = False
            if game.battle is None:
                # A low-HP injection goes in before the pre-state is saved,
                # so the saved state is a clean step boundary that holds it.
                if isinstance(teacher, HealTeacher):
                    teacher.maybe_inject_step(harness.step)
                harness.save_memory(pre)
                saved = True
            chats_before = len(teacher.chats)
            rows_before = len(harness.rows)
            step = harness.step
            try:
                step_once()
            finally:
                chats = teacher.chats[chats_before:]
                firsts = [c for c in chats if not c["repair"]]
                if firsts:
                    row = (harness.rows[-1] if len(harness.rows) > rows_before
                           else {})
                    record = decision(seed, gates, step, row, chats,
                                      saved and key_decisions, key, world,
                                      pre, teacher)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    counts["decisions"] += 1
                    log(f"seed {seed} step {step} {record['map']}: "
                        f"{record['label']} kept={record['kept']} "
                        f"acc={record.get('acceptable')}")
                    if counts["decisions"] >= max_decisions:
                        raise StopIteration

        harness._step_once = keyed_step
        stop = ""
        try:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run()
            except SnapshotInBattle:
                pass
            if game.episode_end is not None:
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif counts["decisions"] >= max_decisions:
                stop = "decision cap"
            else:
                stop = f"stopped: {harness.stop_reason}"
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        except ProviderFailed as exc:
            stop = f"provider error: {exc}"
        summary = {"kind": "world", "seed": seed, "battle_gates": gates,
                   "first_stage_starter": True,
                   "worldgen_version": world.worldgen_version,
                   "target_fixes": harness.config.target_fixes,
                   "switches": dict(switches or {}),
                   "stop": stop, "steps": harness.step,
                   "battle_player": battle_player_name(teacher.battle_player),
                   "decisions": counts["decisions"],
                   "battles": game.battles,
                   "quest_flags": sorted(game.quest_flags),
                   "final_progress": quest_progress(game),
                   "provider_errors": teacher.provider_errors,
                   "empty_replies": teacher.empty_replies,
                   "name_resamples": teacher.name_resamples,
                   "key_rollouts": key.rollouts,
                   "seconds": round(time.monotonic() - started, 1),
                   "battle_calls": battle_log}
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        if stop.startswith("provider error"):
            # Replayed on the next run: nothing from it is scored.
            partial.rename(out_dir / f"{seed}.provider_failed.jsonl")
        else:
            partial.rename(final)
        return summary
    finally:
        unregister(world)
        shutil.rmtree(work, ignore_errors=True)


def decision(seed, gates, step, row, chats, saved, key, world, pre,
             teacher) -> dict:
    """One planner decision: prompt, reply, key, quest scores."""
    first = next(c for c in chats if not c["repair"])
    repair = next((c for c in chats if c["repair"]), None)
    first_rejected = row.get("planner_first_rejected", "") if repair else \
        row.get("planner_rejected", "")
    record = {
        "kind": "decision", "seed": seed, "battle_gates": gates,
        "worldgen_version": world.worldgen_version,
        "step": step, "map": location(first["prompt"]),
        "trigger": row.get("planner_trigger", ""),
        "prompt": first["prompt"], "raw": first["raw"],
        "label": first_label(first["raw"]),
        "valid_first": repair is None and not first_rejected,
        "first_rejected": first_rejected,
        "repair_raw": repair["raw"] if repair else "",
        "final_rejected": row.get("planner_rejected", ""),
        "deepseek_seconds": first["seconds"],
        "name_hits": first.get("name_hits", []),
        "planner_calls_in_step": len([c for c in chats if not c["repair"]]),
        "quest_scores": teacher.quest_scores,
        "quest_stay": teacher.quest_stay,
        "quest_progress": teacher.progress,
        "low_hp": bool(getattr(teacher, "low_hp", False)),
        "lead_hp": getattr(teacher, "lead_hp", 0),
        "lead_max_hp": getattr(teacher, "lead_max_hp", 0),
        "heal_injected": getattr(teacher, "heal_injected", None),
        "switches": dict(getattr(teacher, "switches", {})),
    }
    if not saved:
        record.update(keyed=False, why_unkeyed="no save (battle)")
    elif record["planner_calls_in_step"] > 1:
        record.update(keyed=False, why_unkeyed="second planner call in step")
    else:
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            rendered = stem_prompt(world, pre)
        record["prompt_matches"] = rendered == first["prompt"]
        if not record["prompt_matches"]:
            record["prompt_diff"] = first_difference(rendered, first["prompt"])
        if record["low_hp"]:
            # A low-HP row is kept by the low-HP filter (is_kept), not the
            # quest veto; the three-draw key over every label is the slow
            # part of a world, so it is skipped here.
            record.update(keyed=False, why_unkeyed="low HP (filter is its key)")
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                values = key.score_state(pre)
            ok, allowed = acceptable(values)
            record.update(
                keyed=True,
                key={label: ({"value": e["value"], "blackout": e["blackout"],
                              "draws": [d["best"] for d in e["draws"]],
                              "paths": [d["path"] for d in e["draws"]]}
                             if "value" in e else e)
                     for label, e in values.items()},
                acceptable=ok, allowed=allowed,
                unsupported=[label for label, e in values.items()
                             if "unsupported" in e])
        record["key_seconds"] = round(time.monotonic() - started, 1)
    record["kept"] = is_kept(record)  # recomputed by load()
    return record


def first_difference(saved: str, live: str) -> dict:
    """The first line where a re-rendered prompt differs from the one the
    teacher saw (for the prompt_matches check)."""
    a, b = saved.splitlines(), live.splitlines()
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"line": index, "saved": x[:200], "live": y[:200]}
    return {"line": min(len(a), len(b)),
            "saved": "<end>" if len(a) <= len(b) else a[len(b)][:200],
            "live": "<end>" if len(b) <= len(a) else b[len(a)][:200]}


def is_kept(record: dict) -> bool:
    """Valid, keyed, re-rendered equal, and the first label passes the
    key's veto. ``export`` writes the credited ones as the main file and
    all of them as the full set.

    A low-HP row is judged by the low-HP filter instead of the quest veto:
    going to heal is often the right plan but finds nothing new, so the key
    would veto it (and its three-draw rollouts are skipped for those rows).
    The replayability checks (valid, re-rendered equal) stay."""
    if record.get("low_hp"):
        return bool(record["valid_first"] and record.get("prompt_matches")
                    and record.get("heal_pass"))
    return bool(record["valid_first"] and record.get("keyed")
                and not record.get("unsupported")
                and record.get("prompt_matches")
                and record["label"] in (record.get("acceptable") or []))


def credit(decisions: list[dict], final: int) -> None:
    """Mark one world's decisions (in order) credited when its progress rose
    within OUTCOME_WINDOW decisions; ``final`` is the progress at its end."""
    progress = [d["quest_progress"] for d in decisions] + [final]
    for index, record in enumerate(decisions):
        later = progress[min(index + OUTCOME_WINDOW, len(progress) - 1)]
        record["credited"] = later > progress[index]


# -- play -----------------------------------------------------------------

def _play_job(seed: int) -> dict:
    log_path = OUT / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_seed(seed, log=log)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play(seeds: list[int], workers: int) -> None:
    from sft_gates import require_fixes
    require_fixes()
    WORLDS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if not (WORLDS / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_job, seed): seed for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"{result.get('seconds')} s", flush=True)


def _play_heal_job(seed: int) -> dict:
    log_path = HEAL_OUT / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_seed(seed, out_dir=HEAL_WORLDS, log=log,
                             teacher_class=HealTeacher,
                             switches=HEAL_SWITCHES)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play_heal(seeds: list[int], workers: int) -> None:
    """The low-HP generation mode: every switch on, SubQ teacher, its own
    folder and seed range."""
    from sft_gates import require_fixes
    # The gate, stem_prompt and the key's rollouts read the env switches;
    # the live world is also given them directly (HEAL_SWITCHES).
    for name, variable in HEAL_ENV.items():
        os.environ[variable] = "1" if HEAL_SWITCHES[name] else "0"
    require_fixes()
    HEAL_WORLDS.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds
            if not (HEAL_WORLDS / f"{seed}.jsonl").exists()]
    print(f"low-HP mode, switches {HEAL_SWITCHES}: "
          f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_heal_job, seed): seed for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} "
                  f"decisions {result.get('decisions')} "
                  f"{result.get('seconds')} s", flush=True)


# -- low-HP filter ---------------------------------------------------------

_PARTY = re.compile(r"^Party: (.*)$", re.MULTILINE)
_MON = re.compile(r"^(.*?) Lv(\d+) HP (\d+)/(\d+)(?: ([A-Z]{3}))?")
_BAG = re.compile(r"^Bag: (.*)$", re.MULTILINE)
_CHECK = re.compile(r"^([A-Z]+\d*)\s+(\S+)")
_LOCATION = re.compile(r"^Location: (.*?) \(\d+, \d+\)$", re.MULTILINE)
_ITEM_USE = re.compile(
    r'use_item\(\s*"([^"]+)"\s*,\s*([1-6])\s*\)', re.IGNORECASE)
# A reply that names healing is held to the rule: it must act, not only talk.
_HEAL_WORDS = re.compile(
    r"(?i)\b(hp|health|heal|healing|potion|hurt|low|faint\w*)\b")
_AVOID = re.compile(
    r"(?i)avoid(?:ing)? (?:the )?(?:tall )?grass|stay (?:out|away) "
    r"(?:of|from) (?:the )?grass|skip (?:the )?grass|leave the grass|"
    r"avoid(?:ing)? (?:wild )?battles?|no (?:more )?battles|"
    r"don'?t (?:fight|battle)|stop battling")
_HEAL_PLACE = re.compile(
    r"(?i)pok[eé]mon center|\bcenter\b|\bcentre\b|\bheal\b|\bmom\b|"
    r"player'?s house")
_CHECK_KINDS = {"sign", "door", "person", "npc", "unseen", "area", "edge",
                "item", "warp", "blocked", "object"}
_STATUS_TOKENS = {"PSN": "STATUS_POISON", "TOX": "STATUS_TOXIC",
                  "PAR": "STATUS_PARALYSIS", "SLP": "STATUS_SLEEP",
                  "BRN": "STATUS_BURN", "FRZ": "STATUS_FREEZE"}


def prompt_party(prompt: str) -> list[dict]:
    """The party lines the planner saw: name, level, hp, max_hp, status."""
    match = _PARTY.search(prompt)
    if not match or match.group(1).strip() == "none":
        return []
    party = []
    for chunk in match.group(1).split("; "):
        mon = _MON.match(chunk)
        if mon:
            party.append({"name": mon.group(1).strip(),
                          "level": int(mon.group(2)),
                          "hp": int(mon.group(3)),
                          "max_hp": int(mon.group(4)),
                          "status": mon.group(5) or ""})
    return party


def prompt_bag(prompt: str) -> dict[str, int]:
    match = _BAG.search(prompt)
    if not match or match.group(1).strip() == "empty":
        return {}
    bag = {}
    for chunk in match.group(1).split(", "):
        slot = re.match(r"^(.*) x(\d+)$", chunk)
        if slot:
            bag[slot.group(1)] = int(slot.group(2))
    return bag


def prompt_checklist(prompt: str) -> dict[str, dict]:
    """label -> {kind, text}, from the CHECKLIST block only."""
    if "== CHECKLIST ==" not in prompt:
        return {}
    points = {}
    block = prompt.split("== CHECKLIST ==", 1)[1].lstrip("\n")
    for line in block.splitlines():
        if not line.strip() or line.startswith(("==", "Not done")):
            break
        item = _CHECK.match(line)
        if item and item.group(2) in _CHECK_KINDS:
            points[item.group(1)] = {"kind": item.group(2), "text": line}
    return points


def prompt_location(prompt: str) -> str:
    match = _LOCATION.search(prompt)
    return match.group(1) if match else ""


def _status_bits(token: str) -> int:
    from pokellmon import items
    return getattr(items, _STATUS_TOKENS[token], 0)


def usable_items(party: list[dict], bag: dict[str, int]) -> list[str]:
    """Bag items that would help some party member right now (the filter
    only requires the reply to use one of these)."""
    from pokellmon import items
    usable = []
    for name, quantity in bag.items():
        if quantity <= 0:
            continue
        if name in items.HP_ITEMS and any(
                mon["hp"] > 0 and mon["hp"] < mon["max_hp"] for mon in party):
            usable.append(name)
        elif name in items.STATUS_ITEMS:
            mask = items.STATUS_ITEMS[name]
            if any(mon["hp"] > 0 and _status_bits(mon["status"]) & mask
                   for mon in party if mon["status"] in _STATUS_TOKENS):
                usable.append(name)
    return usable


def valid_item_use(item: str, slot: int, party: list[dict],
                   bag: dict[str, int]) -> tuple[bool, str]:
    from pokellmon import items
    if bag.get(item, 0) <= 0:
        return False, f"{item} is not in the bag"
    if not 1 <= slot <= len(party):
        return False, f"party slot {slot} is empty"
    mon = party[slot - 1]
    if mon["hp"] <= 0:
        return False, f"slot {slot} has fainted"
    if item in items.HP_ITEMS and mon["hp"] < mon["max_hp"]:
        return True, ""
    if item in items.STATUS_ITEMS and mon["status"] in _STATUS_TOKENS and \
            _status_bits(mon["status"]) & items.STATUS_ITEMS[item]:
        return True, ""
    return False, f"{item} would not help slot {slot}"


def heal_target(label: str | None, points: dict[str, dict], raw: str,
                location: str) -> bool:
    """Does the first target go to a heal place (a center door or nurse, the
    player's house door or Mom)?"""
    if not label:
        return False
    entry = points.get(label) or {}
    line, kind = entry.get("text", ""), entry.get("kind", "")
    if kind == "door":
        if re.search(r"(?i)-> .*(pok[eé]mon center|player'?s house)", line):
            return True
        return bool(_HEAL_PLACE.search(raw))
    if kind in ("person", "npc"):
        if re.search(r"(?i)pok[eé]mon center|\bheal\b|\bmom\b", line):
            return True
        return ("Center" in location or "house" in location.lower()) and \
            bool(_HEAL_PLACE.search(raw))
    return False


def heal_decision(prompt: str, raw: str,
                  field_items: bool | None = None) -> dict:
    """The low-HP filter for one planner decision (rule in the module
    docstring). Returns the facts it read and ``passes`` with a reason.

    ``field_items`` defaults to whether the prompt carries the use_item
    sentence, so an old prompt (the switch off) never credits an item line
    the harness would not have executed.
    """
    party, bag = prompt_party(prompt), prompt_bag(prompt)
    points, location = prompt_checklist(prompt), prompt_location(prompt)
    if field_items is None:
        field_items = 'use_item("<ITEM NAME>"' in prompt
    lead = party[0] if party else {"hp": 0, "max_hp": 1}
    low = bool(party and lead["hp"] * 100 <= LOW_HP_PCT * lead["max_hp"])
    label = first_label(raw)
    target = points.get(label or "", {})
    usable = usable_items(party, bag)
    mention = bool(_HEAL_WORDS.search(raw))
    result = {"low_hp": low, "lead_hp": lead["hp"],
              "lead_max_hp": lead["max_hp"], "target": label,
              "target_kind": target.get("kind", ""),
              "usable_items": usable, "mentions_heal": mention,
              "field_items": field_items, "passes": False, "reason": ""}
    if not low:
        result["reason"] = "not low HP"
        return result
    uses = _ITEM_USE.findall(raw)
    if uses:
        if not field_items:
            result["reason"] = "item line but field_items is off"
            return result
        checks = [valid_item_use(item, int(slot), party, bag)
                  for item, slot in uses]
        result["item_use"] = [{"item": item, "slot": int(slot),
                               "ok": good, "why": why}
                              for (item, slot), (good, why)
                              in zip(uses, checks)]
        from pokellmon import items
        heals_hp = any(good and item in items.HP_ITEMS
                       for (item, _), (good, _) in zip(uses, checks))
        # A status cure alone does not answer low HP: it only counts when the
        # plan also goes to a heal place.
        if heals_hp or (any(good for good, _ in checks)
                        and heal_target(label, points, raw, location)):
            result.update(passes=True, reason="item")
        elif any(good for good, _ in checks):
            result["reason"] = "cured status but kept sweeping"
        else:
            result["reason"] = "invalid item use"
        return result
    if usable:
        result["reason"] = "left HP low with a usable item in the bag"
        return result
    if heal_target(label, points, raw, location):
        result.update(passes=True, reason="heal_target")
        return result
    # A label the CHECKLIST does not show (a truncated block) is treated as
    # a sweep: saying "avoid battles" while walking into the unknown is not
    # acting on the HP.
    sweep = target.get("kind") in ("unseen", "edge") or not target
    if _AVOID.search(raw) and not sweep:
        result.update(passes=True, reason="avoids")
        return result
    result["reason"] = "sweeps despite low HP" if mention else "ignores HP"
    return result


# -- report and export ----------------------------------------------------

def load(folder: Path = WORLDS) -> tuple[list[dict], list[dict]]:
    """Decisions with the current veto and outcome credit, and world lines.
    A world with no stored or replayed progress credits nothing."""
    replayed = {row["seed"]: row for row in map(
        json.loads, PROGRESS.read_text().splitlines())} \
        if PROGRESS.exists() else {}
    decisions, worlds = [], []
    for path in sorted(folder.glob("*.jsonl")):
        if path.name.endswith(".provider_failed.jsonl"):
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        world = [row for row in rows if row["kind"] == "decision"]
        for row in world:
            if row.get("keyed"):  # the current rules
                row["acceptable"], row["allowed"] = acceptable(row["key"])
                row["hindsight"] = hindsight_acceptable(row["key"])[0]
            if "low_hp" in row:
                switches = row.get("switches") or {}
                row["heal"] = heal_decision(
                    row["prompt"], row["raw"],
                    field_items=(bool(switches["field_items"])
                                 if "field_items" in switches else None))
                row["heal_pass"] = row["heal"]["passes"]
                row["low_hp"] = row["heal"]["low_hp"]
            row["kept"] = is_kept(row)
            row["credited"] = False
        end = next((row for row in rows if row["kind"] == "world"), None)
        seed = world[0]["seed"] if world else None
        if end and "final_progress" in end:
            credit(world, end["final_progress"])
        elif seed in replayed and len(replayed[seed]["progress_at"]) == \
                len(world):
            for row, progress in zip(world, replayed[seed]["progress_at"]):
                row["quest_progress"] = progress
            credit(world, replayed[seed]["final"])
        decisions += world
        worlds += [row for row in rows if row["kind"] == "world"]
    return decisions, worlds


def label_kind(record: dict) -> str:
    """What the reply's first label names, from the CHECKLIST line."""
    label = record["label"] or ""
    for line in record["prompt"].split("== CHECKLIST ==", 1)[-1].splitlines():
        if line.startswith(label + " "):
            return line.split()[1]
    return "none"


def evenly(rows: list[dict], count: int) -> list[dict]:
    """``count`` rows spread evenly over ``rows`` (already in step order):
    the middle of each of ``count`` equal slices."""
    if len(rows) <= count:
        return rows
    return [rows[int((i + 0.5) * len(rows) / count)] for i in range(count)]


def select(decisions: list[dict], dropped: Counter | None = None) -> list[dict]:
    """Kept, without real names (sft_data_check.contamination), prompts
    deduplicated, at most PER_WORLD_CAP per world: credited decisions first,
    then the rest, each sampled evenly over the episode. The credited
    examples of the result are the main set (the cap fills them first, so
    it is the same set a cap on credited decisions alone gives)."""
    from sft_data_check import Scanner, contamination
    scanner = Scanner()
    dropped = dropped if dropped is not None else Counter()
    seen, by_world = set(), defaultdict(list)
    for record in sorted(decisions, key=lambda r: (r["seed"], r["step"])):
        if not record["kept"]:
            continue
        if record["prompt"] in seen:
            dropped["duplicate prompt"] += 1
            continue
        hits = contamination(scanner, record["prompt"], record["raw"])
        if hits:
            dropped["real names"] += 1
            for hit in set(hits):
                dropped[f"  {hit}"] += 1
            continue
        seen.add(record["prompt"])
        by_world[record["seed"]].append(record)
    chosen = []
    for seed, rows in sorted(by_world.items()):
        dropped["over the per-world cap"] += max(0, len(rows) - PER_WORLD_CAP)
        if len(rows) > PER_WORLD_CAP:
            # Heal examples first (the point of the low-HP set), then
            # credited decisions, then the rest, each spread evenly.
            first = evenly([r for r in rows if r.get("low_hp")
                            and r.get("heal_pass")], PER_WORLD_CAP)
            taken = {id(row) for row in first}
            second = evenly([r for r in rows if id(r) not in taken
                             and r["credited"]], PER_WORLD_CAP - len(first))
            taken |= {id(row) for row in second}
            third = evenly([r for r in rows if id(r) not in taken],
                           PER_WORLD_CAP - len(first) - len(second))
            rows = sorted(first + second + third,
                          key=lambda row: row["step"])
        chosen += rows
    return chosen


def preferred(record: dict) -> bool:
    """The main set: a kept low-HP row the filter passes (it acts on the HP),
    or an ordinary decision credited by outcome. The per-world cap fills
    these first, so a world's heal examples are not crowded out by sweeps."""
    return bool((record.get("low_hp") and record.get("heal_pass"))
                or record.get("credited"))


# Characters per prompt token, measured on 195 logged Qwen3.5-9B planner
# calls (states/pilot/qwen35_9b_v03*: planner_prompt length over
# planner_tokens_in, chat template included). No tokenizer is installed, so
# token counts here are estimates.
CHARS_PER_TOKEN = 3.0


def approx_tokens(chars: int) -> int:
    return round(chars / CHARS_PER_TOKEN)


def report() -> None:
    decisions, worlds = load()
    dropped = Counter()
    chosen = select(decisions, dropped)
    main = [d for d in chosen if preferred(d)]
    print(f"TRAINING SET: {len(main)} credited examples from "
          f"{len({d['seed'] for d in main})} worlds ({TRAIN.name}); full set "
          f"{len(chosen)} from {len({d['seed'] for d in chosen})} worlds "
          f"incl. uncredited ({TRAIN_ALL.name}); from {len(decisions)} "
          "decisions")
    print(f"worlds {len(worlds)} (battle gates "
          f"{sum(w['battle_gates'] for w in worlds)}), "
          f"decisions {len(decisions)}")
    print("stop causes:", dict(Counter(
        w["stop"].split(" [")[0][:60] for w in worlds).most_common()))
    failed = list(WORLDS.glob("*.provider_failed.jsonl"))
    errors = sum(len(w["provider_errors"]) for w in worlds)
    empties = sum(w["empty_replies"] for w in worlds)
    print(f"provider errors retried {errors} (empty replies {empties}); "
          f"worlds abandoned on provider errors {len(failed)}")
    resampled = sum(w.get("name_resamples", 0) for w in worlds)
    spoiled = sum(bool(d.get("name_hits")) and len(d["name_hits"]) >
                  NAME_RESAMPLES for d in decisions)
    print(f"replies resampled for real names {resampled}; first replies "
          f"still naming after {NAME_RESAMPLES} resamples {spoiled}")
    per_world = Counter(d["seed"] for d in decisions)
    if per_world:
        counts = sorted(per_world.values())
        print(f"decisions per world: min {counts[0]} median "
              f"{counts[len(counts) // 2]} max {counts[-1]}")
    funnel = [
        ("valid first reply", lambda d: d["valid_first"]),
        ("keyed", lambda d: d.get("keyed")),
        ("no unsupported label", lambda d: not d.get("unsupported")),
        ("prompt re-renders equal", lambda d: d.get("prompt_matches")),
        ("label passes the veto", lambda d: d["label"] in (d.get("acceptable") or [])),
        (f"progress within {OUTCOME_WINDOW} decisions", lambda d: d["credited"]),
    ]
    rows = decisions
    print("funnel:")
    for name, test in funnel:
        rows = [d for d in rows if test(d)]
        print(f"  {name:28} {len(rows)}")
    total = len(decisions)
    kept = sum(d["kept"] for d in decisions)
    credited = sum(d["credited"] for d in decisions)
    strict = sum(d["kept"] and d["credited"] for d in decisions)
    print(f"kept (veto) {kept}/{total}; credited {credited}/{total}; kept and "
          f"credited {strict}/{total} (before dedupe, real names and the "
          "per-world cap)")
    low = [d for d in decisions if d.get("low_hp")]
    if low:
        passed = [d for d in low if d["heal_pass"]]
        kept_low = [d for d in chosen if d.get("low_hp") and d["heal_pass"]]
        print(f"low HP: {len(low)} decisions, the filter passes {len(passed)} "
              f"({len(passed) / len(low):.0%}); in the full set {len(kept_low)}")
        print("  reasons:", dict(Counter(
            d["heal"]["reason"] for d in low).most_common()))
        print("  passes by reason:", dict(Counter(
            d["heal"]["reason"] for d in passed)))
        with_item = [d for d in low if d["heal"]["usable_items"]]
        print(f"  a usable item was in the bag in {len(with_item)} of them; "
              f"the reply used it in "
              f"{sum(d['heal']['reason'] == 'item' for d in with_item)}")
    keyed = [d for d in decisions if d.get("keyed") and not d.get("unsupported")]
    print("why unkeyed:", dict(Counter(d.get("why_unkeyed") for d in decisions
                                       if not d.get("keyed"))))
    reasons = Counter(e["unsupported"].split(": ", 1)[-1][:50]
                      for d in decisions for e in (d.get("key") or {}).values()
                      if "unsupported" in e)
    print("unsupported label reasons:", dict(reasons.most_common(8)))
    differ = sum(len(set(e["draws"])) > 1 for d in keyed
                 for e in d["key"].values())
    labels = sum(len(d["key"]) for d in keyed)
    print(f"labels whose three draws differ: {differ}/{labels}")
    scored = [d for d in keyed if d.get("prompt_matches") and d["acceptable"]]
    if scored:
        veto = sum(d["label"] in d["acceptable"] for d in scored)
        hindsight = sum(d["label"] in d["hindsight"] for d in scored)
        print(f"scored decisions {len(scored)}: first label passes the veto "
              f"{veto / len(scored):.0%}, the old hindsight rule "
              f"{hindsight / len(scored):.0%}")
        agree = Counter((d["label"] in d["hindsight"], d["credited"])
                        for d in scored)
        print("  (old rule acceptable, credited) counts:", dict(agree))
    print(f"full set: {len(chosen)} examples from "
          f"{len({d['seed'] for d in chosen})} worlds (cap {PER_WORLD_CAP}"
          f"/world); dropped from the kept: "
          f"{ {k: v for k, v in dropped.items() if not k.startswith(' ')} }")
    hits = [(k.strip(), v) for k, v in dropped.most_common() if k.startswith(" ")]
    if hits:
        print("  real-name hits in dropped examples:", hits[:15])
    if chosen:
        print(f"  credited {len(main)}")
        print("  settings:", dict(Counter(
            "gates" if d["battle_gates"] else "no gates" for d in chosen)))
        print("  label kinds:", dict(Counter(map(label_kind, chosen))
                                     .most_common()))
        print("  triggers:", dict(Counter(d["trigger"] for d in chosen)
                                  .most_common()))
        print("  plan length:", dict(Counter(
            len(__import__("table_report").chosen(d["raw"])) for d in chosen)))
        lengths = sorted(len(d["prompt"]) for d in chosen)
        replies = sorted(len(d["raw"]) for d in chosen)
        print(f"  prompt chars min {lengths[0]} median "
              f"{lengths[len(lengths) // 2]} max {lengths[-1]} (~tokens "
              f"{approx_tokens(lengths[0])}/"
              f"{approx_tokens(lengths[len(lengths) // 2])}/"
              f"{approx_tokens(lengths[-1])}, estimated, not measured)")
        print(f"  reply chars min {replies[0]} median "
              f"{replies[len(replies) // 2]} max {replies[-1]}")
        print(f"  total ~tokens {approx_tokens(sum(lengths) + sum(replies))}"
              " (estimated)")
        per = Counter(d["seed"] for d in chosen)
        print(f"  per world: max {max(per.values())}, worlds at the cap "
              f"{sum(v == PER_WORLD_CAP for v in per.values())}")
    seconds = [d.get("key_seconds", 0) for d in decisions if d.get("keyed")]
    deep = [d["deepseek_seconds"] for d in decisions]
    if seconds:
        print(f"seconds per decision: key {sum(seconds) / len(seconds):.1f}, "
              f"DeepSeek {sum(deep) / len(deep):.1f}")


def export() -> None:
    decisions, _ = load()
    chosen = select(decisions)
    main = [d for d in chosen if preferred(d)]

    def write(path: Path, rows: list[dict], meta_path: Path) -> None:
        with path.open("w") as train, meta_path.open("w") as meta:
            for d in rows:
                # LLMPolicy._chat sends the whole prompt (system block
                # included) as one user message; the example is what
                # deployment sends.
                train.write(json.dumps({"messages": [
                    {"role": "user", "content": d["prompt"]},
                    {"role": "assistant", "content": d["raw"]}]}) + "\n")
                row = {
                    key: d.get(key) for key in (
                        "seed", "battle_gates", "step", "map", "trigger",
                        "label", "acceptable", "allowed", "quest_scores",
                        "quest_stay", "quest_progress", "credited")}
                row["values"] = {label: e.get("value") for label, e in
                                 (d.get("key") or {}).items()}
                # The low-HP rows keep their tag, why the filter passed
                # them, and the switches the prompt was rendered with.
                for key in ("low_hp", "lead_hp", "lead_max_hp", "heal_pass",
                            "switches"):
                    if key in d:
                        row[key] = d[key]
                if d.get("heal"):
                    row["heal_reason"] = d["heal"]["reason"]
                meta.write(json.dumps(row) + "\n")

    write(TRAIN, main, TRAIN_META)
    write(TRAIN_ALL, chosen, TRAIN_ALL_META)
    from sft_data_check import SYSTEM_TEXT
    with TRAIN_SPLIT.open("w") as handle:
        for d in main:
            handle.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user",
                 "content": d["prompt"][len(SYSTEM_TEXT):].lstrip("\n")},
                {"role": "assistant", "content": d["raw"]}]}) + "\n")
    print(f"wrote {len(main)} credited examples to {TRAIN.name} (+ "
          f"{TRAIN_META.name}, {TRAIN_SPLIT.name}) and the full set of "
          f"{len(chosen)} to {TRAIN_ALL.name} (+ {TRAIN_ALL_META.name})")


def classify_lowhp(folder: Path, examples: int = 5) -> None:
    """Run the low-HP filter over every decision of an existing planner
    folder and report how many low-HP rows it would keep, with examples.
    Nothing is written."""
    folder = folder / "worlds" if (folder / "worlds").is_dir() else folder
    rows = []
    for path in sorted(folder.glob("*.jsonl")):
        if path.name.endswith(".provider_failed.jsonl"):
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("kind") == "decision":
                row["heal"] = heal_decision(row["prompt"], row["raw"],
                                            field_items=None)
                rows.append(row)
    low = [row for row in rows if row["heal"]["low_hp"]]
    passed = [row for row in low if row["heal"]["passes"]]
    with_item = [row for row in low if row["heal"]["usable_items"]]
    print(f"{folder}: {len(rows)} decisions, {len(low)} low HP "
          f"(lead at or below {LOW_HP_PCT}% of max)")
    if not low:
        return
    print(f"filter passes {len(passed)} ({len(passed) / len(low):.0%})")
    print("  passes by reason:", dict(Counter(
        row["heal"]["reason"] for row in passed)))
    print("  all low-HP reasons:", dict(Counter(
        row["heal"]["reason"] for row in low).most_common()))
    print(f"  a usable healing item was in the bag in {len(with_item)}; "
          f"the reply used it in "
          f"{sum(row['heal']['reason'] == 'item' for row in with_item)}")
    mentioned = [row for row in low
                 if not row["heal"]["passes"] and row["heal"]["mentions_heal"]]
    ignored = [row for row in low
               if not row["heal"]["passes"] and not row["heal"]["mentions_heal"]]
    print(f"  dropped: {len(mentioned)} mention healing but do not act, "
          f"{len(ignored)} say nothing about HP")
    for name, group in (("KEPT", passed), ("DROPPED", [row for row in low
                                                       if not row["heal"]
                                                       ["passes"]])):
        print(f"  {name} examples:")
        for row in group[:examples]:
            print(f"    seed {row['seed']} step {row['step']} "
                  f"HP {row['heal']['lead_hp']}/{row['heal']['lead_max_hp']} "
                  f"target {row['heal']['target']} "
                  f"({row['heal']['target_kind']}) -> {row['heal']['reason']}")
            print(f"      bag {row['heal']['usable_items'] or 'no usable item'}"
                  f"; reply: {' '.join(row['raw'].split())[:220]}")


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    return training_seeds(seeds)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(parse_seeds(sys.argv[2]),
             int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "play-heal":
        play_heal(parse_seeds(sys.argv[2]),
                  int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "classify-lowhp":
        classify_lowhp(Path(sys.argv[2]) if len(sys.argv) > 2 else HEAL_OUT)
    elif command == "export":
        export()
    else:
        report()
