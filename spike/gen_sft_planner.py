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

A reply is kept when: DeepSeek's first reply passed the harness's own
validation (no repair), every label of the state has a key value (no
simulator refusal on any path), the prompt re-rendered from the save equals
the prompt DeepSeek saw and the reply's first label passes the veto. The
main training set is the kept examples that are also credited by outcome;
the full set keeps the uncredited ones too. Identical prompts are kept once and at most PER_WORLD_CAP examples come from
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
              battle_player=None) -> dict:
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
        sim = SimRunner(game, policy=teacher, config=sim_config(MAX_STEPS))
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
    }
    if not saved:
        record.update(keyed=False, why_unkeyed="no save (battle)")
    elif record["planner_calls_in_step"] > 1:
        record.update(keyed=False, why_unkeyed="second planner call in step")
    else:
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            rendered = stem_prompt(world, pre)
            values = key.score_state(pre)
        ok, allowed = acceptable(values)
        record.update(
            keyed=True, prompt_matches=rendered == first["prompt"],
            key={label: ({"value": e["value"], "blackout": e["blackout"],
                          "draws": [d["best"] for d in e["draws"]],
                          "paths": [d["path"] for d in e["draws"]]}
                         if "value" in e else e)
                 for label, e in values.items()},
            acceptable=ok, allowed=allowed,
            unsupported=[label for label, e in values.items()
                         if "unsupported" in e],
            key_seconds=round(time.monotonic() - started, 1))
    record["kept"] = is_kept(record)  # recomputed by load()
    return record


def is_kept(record: dict) -> bool:
    """Valid, keyed, re-rendered equal, and the first label passes the
    key's veto. ``export`` writes the credited ones as the main file and
    all of them as the full set."""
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
            first = evenly([r for r in rows if r["credited"]],
                           PER_WORLD_CAP)
            rest = [row for row in rows if not row["credited"]]
            rows = sorted(first + evenly(rest, PER_WORLD_CAP - len(first)),
                          key=lambda row: row["step"])
        chosen += rows
    return chosen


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
    main = [d for d in chosen if d["credited"]]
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
    main = [d for d in chosen if d["credited"]]

    def write(path: Path, rows: list[dict], meta_path: Path) -> None:
        with path.open("w") as train, meta_path.open("w") as meta:
            for d in rows:
                # LLMPolicy._chat sends the whole prompt (system block
                # included) as one user message; the example is what
                # deployment sends.
                train.write(json.dumps({"messages": [
                    {"role": "user", "content": d["prompt"]},
                    {"role": "assistant", "content": d["raw"]}]}) + "\n")
                meta.write(json.dumps({
                    key: d[key] for key in (
                        "seed", "battle_gates", "step", "map", "trigger",
                        "label", "acceptable", "allowed", "quest_scores",
                        "quest_stay", "quest_progress", "credited")}
                    | {"values": {label: e.get("value") for label, e in
                                  d["key"].items()}}) + "\n")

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
    elif command == "export":
        export()
    else:
        report()
