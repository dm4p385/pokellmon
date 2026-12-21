"""Audit the eval-v2 answer key against the simulator's true quest progress.

The key (``spike/sim_key.py``) is a heuristic: it scores a label by a 3-call
greedy lookahead over 3 RNG draws and calls a label acceptable when it is
within TOLERANCE of the best. The simulator, unlike the emulator, knows the
world's exact quest state (``Quest.progress``: how many of the chain flags are
set), so the saved DeepSeek decisions in ``states/sft/planner/worlds`` can be
replayed deterministically and the key's judgements compared with real
progress.

    determinism   replay every world and compare the planner prompts with
                  the recorded ones byte for byte (the worlds were played at
                  different commits; a mismatch means the replay is not the
                  recorded run)
    q1            (a) true quest progress after decisions the teacher's first
                  label made key-acceptable vs not (K = 3, 10, and by the end
                  of the recorded world)
                  (b) the same for the key's best vs worst label, forced from
                  the decision state in the simulator
                  (c) how often the key's best label is the quest's best
    q2            for every kept plan with 2-3 labels, rebuild where each
                  later label starts and key it there; write one line per
                  decision to states/sft/planner/plan_audit.jsonl
    progress      write each world's true quest progress at every recorded
                  decision to states/sft/planner/progress.jsonl, for the
                  outcome filter of gen_sft_planner (worlds recorded before
                  decisions stored it)

No model is called: the recorded replies are fed back through the harness's
own LLMPolicy (validation and repair included), and everything else is the
simulator. Only this file is created, plus the q2 output.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import (SimEpisodeEnd, SimGame,  # noqa: E402
                                SimUnsupported)
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (ScriptedExecutor, SimRunner,  # noqa: E402
                                  SnapshotInBattle, sim_config)
from pokellmon.sim.worldgen import (generate_world, register,  # noqa: E402
                                    unregister)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "states" / "sft" / "planner"
WORLDS = OUT / "worlds"
AUDIT = OUT / "plan_audit.jsonl"
PROGRESS = OUT / "progress.jsonl"

REPAIR_MARK = "\n\n== REJECTED ==\n"
NO_TARGET_STEPS = 3          # gen_sft_planner.NO_TARGET_STEPS
MAX_STEPS = 1500            # gen_sft_planner.MAX_STEPS
LOW_MATCH = 0.95            # below this the replay is not the recorded run
TARGET_LINE = re.compile(r"set_target\(([^)]*)\)")

# The saved worlds were played before the merge that widened the species pool
# (6345289 "widen-species-pool-gen3-mechanics"): its battle.py change to
# species_allowed shifts worldgen's rng.choice of the starter and the wild
# tables, so on the current tree no recorded prompt reproduces (0/1460 when
# checked). These are the pools of its parent (git show 6345289^1:src/
# pokellmon/sim/worldgen.py), pinned at runtime by --pools recorded; the
# simulator's code is not edited.
RECORDED_PLAYER_SPECIES = (11, 14, 16, 17, 19, 21, 25, 29, 30, 32, 33, 41,
                          43, 44, 53, 84, 111, 123, 125, 167, 177, 179, 198,
                          214)
RECORDED_ENEMY_SPECIES = (10, 11, 13, 14, 16, 17, 19, 21, 25, 29, 30, 32, 33,
                         41, 43, 44, 53, 84, 111, 123, 125, 167, 177, 179,
                         190, 198, 214)


def pin_recorded_pools() -> None:
    from pokellmon.sim import worldgen
    worldgen.PLAYER_SPECIES = RECORDED_PLAYER_SPECIES
    worldgen.ENEMY_SPECIES = RECORDED_ENEMY_SPECIES


# -- data -------------------------------------------------------------------

def load_worlds(folder: Path = WORLDS) -> dict[int, dict]:
    """seed -> {decisions in play order, world summary}; .tmp skipped."""
    worlds: dict[int, dict] = {}
    for path in sorted(folder.glob("*.jsonl")):
        if path.name.endswith(".tmp") or \
                path.name.endswith(".provider_failed.jsonl"):
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        decisions = [row for row in rows if row["kind"] == "decision"]
        summary = next((row for row in rows if row["kind"] == "world"), None)
        if summary is None:
            continue
        worlds[summary["seed"]] = {"decisions": decisions, "world": summary}
    return worlds


def plan_labels(raw: str) -> list[str]:
    """table_report.chosen: the labels of the reply's last set_target."""
    found = TARGET_LINE.findall(raw or "")
    return re.findall(r'"([^"]+)"', found[-1]) if found else []


def quest_progress(game: SimGame) -> int:
    """Quest.progress on the game's own flags (sim_key.quest_progress)."""
    return sum(flag in game.world.quest.steps for flag in game.quest_flags)


def accepted_labels(record: dict) -> list[str]:
    """The labels of the reply the harness accepted (first, or the repair)."""
    if record.get("valid_first"):
        return plan_labels(record["raw"])
    if record.get("repair_raw") and not record.get("final_rejected"):
        return plan_labels(record["repair_raw"])
    return []


def acceptable_now(record: dict, acceptable) -> list[str]:
    """The stored key under the current acceptable rule (gen_sft_planner.load)."""
    if not record.get("keyed"):
        return []
    return acceptable(record["key"])[0]


# -- replay -----------------------------------------------------------------

class ReplayDiverged(Exception):
    """The replay asked for a reply the recorded run does not have."""


class ReplayPolicy(ScriptedExecutor):
    """The DeepSeek planner, replaced by its recorded replies.

    ``LLMPolicy.plan`` is the harness's own prompt, validation and repair
    retry; ``_chat`` returns the reply recorded for that call instead of
    asking a model. Everything else is ``gen_sft_planner.Teacher``: the
    scripted executor carries out whatever target the plan made current.
    """

    def __init__(self, replay: "Replay") -> None:
        super().__init__("")
        self.replay = replay
        self.game = replay.game
        self.no_target_steps = 0
        self.index = -1
        self.chat_i = 0
        self.cur: dict | None = None

    def plan(self, obs):
        self.game.end_episode_if_due()
        self.index += 1
        self.chat_i = 0
        if self.index >= len(self.replay.decisions):
            self.replay.overran = True
            raise StopIteration
        self.cur = self.replay.decisions[self.index]
        self.replay.decision_entered(self)
        return LLMPolicy.plan(self, obs)

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        record = self.cur
        if self.chat_i == 0:
            raw = record["raw"]
            self.replay.prompt_seen(prompt, record)
        elif self.chat_i == 1:
            raw = record.get("repair_raw") or ""
            if not raw:
                raise ReplayDiverged(
                    f"decision {self.index}: a repair was asked but the "
                    "record has no repair reply")
        else:
            raise ReplayDiverged(f"decision {self.index}: a third chat call")
        self.chat_i += 1
        return raw

    def act(self, obs) -> ToolCall:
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


class Replay:
    """One recorded world, replayed from its seed with the recorded replies."""

    def __init__(self, seed: int, entry: dict, *,
                 save_decision_stems: bool = False,
                 track_plan_starts: bool = False,
                 run_config=None,
                 step_pre_hook=None,
                 save_all_stems: bool = False,
                 save_stem_steps=None) -> None:
        # run_config overrides sim_config(MAX_STEPS): the prompt switches a
        # re-render runs with (spike/sft_switches.py). None: as recorded.
        self.run_config = run_config
        # Called at each step start with (harness, game), before the pre
        # state is saved: the low-HP writer injects at this boundary.
        self.step_pre_hook = step_pre_hook
        self.seed = seed
        self.decisions: list[dict] = entry["decisions"]
        self.world_row = entry["world"]
        self.cap_stop = self.world_row["stop"].startswith("decision cap")
        self.save_decision_stems = save_decision_stems
        self.save_all_stems = save_all_stems
        self.save_stem_steps = save_stem_steps
        self.track_plan_starts = track_plan_starts
        self.prompts: list[bool] = []          # prompt matched the record
        self.progress_at: list[int] = []       # quest progress at each decision
        self.map_at: list[str] = []
        self.battle_at: list[bool] = []
        self.decision_stems: list[dict] = []   # q1(b) counterfactual states
        self.plan_audit: dict[int, dict] = {}  # q2 per-decision starts/drops
        self.plan: dict | None = None
        self.work: Path | None = None
        self.stop = ""
        self.diverged = ""
        self.overran = False
        self.capped = False
        self.recorded_end = False
        self.final_progress = 0
        self.final_flags: list[str] = []
        self.pre_ready = False
        self.pre_why = ""
        self.save_pre = save_decision_stems or track_plan_starts

    # -- hooks -------------------------------------------------------------

    def prompt_seen(self, prompt: str, record: dict) -> None:
        self.prompts.append(prompt == record["prompt"])

    def decision_entered(self, policy: ReplayPolicy) -> None:
        record = self.decisions[policy.index]
        self.progress_at.append(quest_progress(self.game))
        self.map_at.append(self.game.state()["map_name"])
        self.battle_at.append(self.game.battle is not None)
        self._finalize_plan("plan dropped before its next label "
                            "(a new planner call)")
        labels = accepted_labels(record)
        self.plan = ({"index": policy.index, "labels": labels, "next": 1}
                     if labels else None)
        audit = {"seed": self.seed, "step": record["step"], "labels": labels,
                 "kept": bool(record["kept"]), "per_label": {}}
        if labels:
            audit["per_label"][0] = {
                "index": 0, "label": labels[0], "started": True,
                "source": "stored", "map": record["map"], "step": record["step"]}
        self.plan_audit[policy.index] = audit
        wants = False
        if self.save_decision_stems:
            if self.save_stem_steps is not None:
                wants = int(record["step"]) in self.save_stem_steps
            else:
                wants = self.save_all_stems or self._wants_stem(record)
        if wants:
            stem = self.copy_pre(f"d{policy.index:04d}")
            self.decision_stems.append(
                {"index": policy.index, "stem": stem,
                 "why": "" if stem else self.pre_why, "record": record})

    def copy_pre(self, name: str) -> Path | None:
        """Copy the step's saved pre state (the state the planner saw)."""
        if not self.pre_ready:
            return None
        stem = self.work / name
        shutil.copyfile(self.work / "pre.state", stem.with_suffix(".state"))
        shutil.copyfile(self.work / "pre.json", stem.with_suffix(".json"))
        return stem

    def _wants_stem(self, record: dict) -> bool:
        values = [entry["value"] for entry in (record.get("key") or {}).values()
                  if "value" in entry]
        return bool(record.get("keyed") and not record.get("unsupported")
                    and len(values) >= 2 and min(values) != max(values))

    def plan_step_started(self, queue_label: str | None, state: dict) -> None:
        if self.plan is None:
            return
        index = self.plan["index"]
        slot = self.plan["next"]
        self.plan["next"] = slot + 1
        audit = self.plan_audit.get(index)
        if audit is None:
            return
        labels = self.plan["labels"]
        expected = labels[slot] if slot < len(labels) else None
        info = {"index": slot, "label": queue_label, "expected": expected,
                "started": True, "source": "rekeyed",
                "map": state["map_name"], "step": self.harness.step,
                "quest_progress": quest_progress(self.game),
                "target_open": self.harness.target is not None,
                "adopted_done": self.harness.target is None}
        if self.track_plan_starts:
            stem = self.copy_pre(f"p{index:04d}_{slot}")
            if stem is not None:
                info["stem"] = stem
            else:
                info["key_reason"] = self.pre_why
        audit["per_label"][slot] = info

    def plan_step_refused(self, queue_label: str | None) -> None:
        if self.plan is None:
            return
        index = self.plan["index"]
        slot = self.plan["next"]
        self.plan["next"] = slot + 1
        audit = self.plan_audit.get(index)
        labels = self.plan["labels"]
        if audit is not None:
            for position in range(slot, len(labels)):
                audit["per_label"][position] = {
                    "index": position, "label": labels[position],
                    "started": False, "source": "rekeyed", "acceptable": None,
                    "reason": ("plan step refused by the harness "
                               "(resolve_target)" if position == slot else
                               "the rest of the plan was dropped after a "
                               "refused step")}
        self.plan = None

    def _finalize_plan(self, reason: str) -> None:
        if self.plan is None:
            return
        index = self.plan["index"]
        audit = self.plan_audit.get(index)
        labels = self.plan["labels"]
        for slot in range(self.plan["next"], len(labels)):
            if audit is not None and slot not in audit["per_label"]:
                audit["per_label"][slot] = {
                    "index": slot, "label": labels[slot], "started": False,
                    "source": "rekeyed", "acceptable": None,
                    "reason": reason}
        self.plan = None

    # -- run ---------------------------------------------------------------

    def run(self) -> "Replay":
        gates = bool(self.world_row["battle_gates"])
        # World lines written before the first-stage starter pool lack the
        # flag; their worlds drew from every player species. Lines written
        # before world generation was versioned are version 1.
        self.world = generate_world(
            self.seed, battle_gates=gates,
            first_stage_starter=self.world_row.get("first_stage_starter",
                                                   False),
            worldgen_version=self.world_row.get("worldgen_version", 1))
        register(self.world)
        self.registered = True
        self.work = Path(tempfile.mkdtemp(prefix=f"keyaudit_{self.seed}_"))
        try:
            self.game = SimGame(self.world, Rng(self.world.seed))
            policy = ReplayPolicy(self)
            if self.world_row.get("battle_calls") is not None:
                # The recorded battles, call for call (gen_sft_planner logs
                # them; the solver's wall-clock cap is not reproducible).
                from eval_executor import replayed_battles
                from gen_sft_planner import default_battle_player
                policy.battle_player = replayed_battles(
                    self.world_row["battle_calls"], default_battle_player())
            self.policy = policy
            self.sim = SimRunner(self.game, policy=policy,
                                 config=self.run_config
                                 or sim_config(MAX_STEPS))
            self.sim.start()
            harness = self.harness = self.sim.harness
            if not hasattr(harness, "no_target_fired"):
                harness.no_target_fired = False
            original_next = harness._next_plan_step
            original_step = harness._step_once

            def next_plan(step: int, state: dict) -> bool:
                label = harness.plan_queue[0] if harness.plan_queue else None
                ok = original_next(step, state)
                if ok:
                    self.plan_step_started(label, state)
                else:
                    self.plan_step_refused(label)
                return ok

            def step_once() -> None:
                # The state the step (and so any planner call in it) starts
                # from, as gen_sft_planner saves it: a planner call needs a
                # pending trigger (or the first step), and restoring the
                # memory brings the trigger back.
                if self.step_pre_hook is not None:
                    self.step_pre_hook(harness, self.game)
                self.pre_ready = False
                self.pre_why = ""
                if self.save_pre:
                    if self.game.battle is not None:
                        self.pre_why = "in battle"
                    elif harness.pending_triggers or (
                            not harness.started and harness.plan is None
                            and harness.target is None):
                        harness.save_memory(self.work / "pre")
                        self.pre_ready = True
                    else:
                        self.pre_why = "no pending trigger at the step start"
                original_step()
                if self.cap_stop and policy.index >= len(self.decisions) - 1:
                    self.capped = True
                    raise StopIteration
                # Never run past the recorded world: the saved run is the
                # truth, and the working tree may have moved since (a later
                # mechanic port can make the replay go on where the record
                # stopped). Labels after this point were never reached.
                if (self.harness.step >= self.world_row["steps"]
                        and policy.index >= len(self.decisions) - 1):
                    self.recorded_end = True
                    raise StopIteration

            harness._next_plan_step = next_plan
            harness._step_once = step_once
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run()
            except SnapshotInBattle:
                self.stop = "snapshot in battle"
            except SimEpisodeEnd as end:
                self.stop = end.cause
            except (SimUnsupported, Refused) as exc:
                self.stop = f"refused: {exc}"
            except ReplayDiverged as exc:
                self.diverged = str(exc)
                self.stop = f"diverged: {exc}"
            if not self.stop:
                self.stop = ("decision cap" if self.capped else
                             f"recorded end at step {self.harness.step}"
                             if self.recorded_end else
                             harness.stop_reason or "ended")
            self.final_flags = sorted(self.game.quest_flags)
            self.final_progress = quest_progress(self.game)
            self._finalize_plan(f"recorded world ended ({self.stop})")
        except Exception:
            self.cleanup()
            raise
        return self

    def cleanup(self) -> None:
        """Unregister the world and drop the saved states."""
        if getattr(self, "registered", False):
            unregister(self.world)
            self.registered = False
        if self.work is not None:
            shutil.rmtree(self.work, ignore_errors=True)

    # -- verdicts ----------------------------------------------------------

    def matched(self) -> bool:
        """The replay is the recorded run: every prompt equal, same count."""
        return (not self.diverged and not self.overran
                and len(self.prompts) == len(self.decisions)
                and all(self.prompts))

    def prompt_match_rate(self) -> tuple[int, int]:
        return sum(self.prompts), len(self.prompts)


# -- q1 ---------------------------------------------------------------------

def _log(log, line: str) -> None:
    if log is not None:
        log(line)


def replay_all(log=print, **options) -> list[Replay]:
    worlds = load_worlds()
    replays = []
    for seed in sorted(worlds):
        started = time.monotonic()
        replay = Replay(seed, worlds[seed], **options)
        try:
            replay.run()
        except Exception as exc:  # noqa: BLE001 - one world's bug, reported
            replay.diverged = f"{type(exc).__name__}: {exc}"
            replay.stop = "error"
        matched, calls = replay.prompt_match_rate()
        _log(log, f"seed {seed}: {matched}/{calls} prompts match, "
                  f"stop {replay.stop[:60]!r}, {time.monotonic() - started:.1f} s")
        replays.append(replay)
        replay.cleanup()
    return replays


def determinism_summary(replays: list[Replay], log=print) -> bool:
    total = sum(len(r.prompts) for r in replays)
    hit = sum(sum(r.prompts) for r in replays)
    matched_worlds = [r for r in replays if r.matched()]
    counts = Counter()
    for r in replays:
        if r.matched():
            counts["matched"] += 1
        elif r.diverged or r.overran or len(r.prompts) != len(r.decisions):
            counts["diverged"] += 1
        else:
            counts["prompt mismatch"] += 1
    _log(log, f"DETERMINISM: {hit}/{total} recorded planner prompts "
              f"reproduced byte for byte ({hit / total:.1%}); worlds "
              f"fully matched {len(matched_worlds)}/{len(replays)} "
              f"{dict(counts)}")
    flags = [r for r in replays
             if r.final_flags == r.world_row["quest_flags"]]
    _log(log, f"  final quest flags equal to the recorded world line: "
              f"{len(flags)}/{len(replays)}")
    return hit / total >= LOW_MATCH


def gain_rows(replays: list[Replay], acceptable) -> list[dict]:
    """One row per keyed, non-unsupported decision of a matched world."""
    rows = []
    for replay in replays:
        if not replay.matched():
            continue
        for index, record in enumerate(replay.decisions):
            acc = acceptable_now(record, acceptable)
            if not record.get("keyed") or record.get("unsupported"):
                continue
            rows.append({
                "seed": replay.seed, "index": index,
                "step": record["step"], "label": record["label"],
                "labels": plan_labels(record["raw"]),
                "acceptable": record["label"] in acc,
                "progress": replay.progress_at[index],
                "progress_at": replay.progress_at,
                "final": replay.final_progress,
                "total": len(replay.world.quest.steps),
                "capped": replay.capped,
                "n": len(replay.progress_at),
            })
    return rows


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def _median(values):
    if not values:
        return float("nan")
    ordered = sorted(values)
    mid = len(ordered) // 2
    return (ordered[mid] if len(ordered) % 2 else
            (ordered[mid - 1] + ordered[mid]) / 2)


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def mann_whitney(a: list[float], b: list[float]) -> dict:
    """U, z and two-sided p (normal approximation, tie correction)."""
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return {"u": float("nan"), "z": float("nan"), "p": float("nan")}
    ranks = _ranks(list(a) + list(b))
    u1 = sum(ranks[:n1]) - n1 * (n1 + 1) / 2
    n = n1 + n2
    ties = sum(t ** 3 - t for t in Counter(list(a) + list(b)).values())
    var = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if var <= 0:
        return {"u": u1, "z": 0.0, "p": 1.0}
    z = (u1 - n1 * n2 / 2) / math.sqrt(var)
    return {"u": u1, "z": z, "p": math.erfc(abs(z) / math.sqrt(2))}


def cluster_bootstrap_diff(rows_a: list[dict], rows_b: list[dict],
                           value, samples: int = 4000,
                           seed: int = 0) -> tuple[float, float]:
    """95% CI of mean(a) - mean(b), resampling worlds (the independent unit)."""
    by_a, by_b = defaultdict(list), defaultdict(list)
    for row in rows_a:
        by_a[row["seed"]].append(value(row))
    for row in rows_b:
        by_b[row["seed"]].append(value(row))
    clusters = sorted(set(by_a) | set(by_b))
    if not clusters:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    diffs = []
    for _ in range(samples):
        sample = [clusters[rng.randrange(len(clusters))]
                  for _ in clusters]
        a = [v for cluster in sample for v in by_a.get(cluster, [])]
        b = [v for cluster in sample for v in by_b.get(cluster, [])]
        diffs.append(_mean(a) - _mean(b))
    diffs.sort()
    return diffs[int(0.025 * samples)], diffs[int(0.975 * samples)]


def _group_line(name: str, rows: list[dict], value) -> str:
    values = [value(row) for row in rows]
    return (f"  {name:22} n={len(values):4} mean {_mean(values):7.3f} "
            f"median {_median(values):5.1f} "
            f">0 {sum(v > 0 for v in values) / len(values):5.1%} "
            f"sum {sum(values):5.0f}")


def q1(log=print) -> None:
    from sim_key import acceptable
    started = time.monotonic()
    replays = replay_all(log)
    if not determinism_summary(replays, log):
        _log(log, "STOP: the replay does not reproduce the recorded run; "
                  "no key verdicts are computed.")
        for replay in replays:
            replay.cleanup()
        return
    rows = gain_rows(replays, acceptable)
    yes = [row for row in rows if row["acceptable"]]
    no = [row for row in rows if not row["acceptable"]]
    _log(log, f"\nQ1(a): {len(rows)} keyed decisions without an unsupported "
              f"label in matched worlds; teacher label key-acceptable "
              f"{len(yes)}, not {len(no)}")
    for k in (3, 10):
        def gain_k(row, k=k):
            if row["index"] + k >= row["n"]:
                return None
            return row["progress_at"][row["index"] + k] - row["progress"]
        a = [row for row in yes if gain_k(row) is not None]
        b = [row for row in no if gain_k(row) is not None]
        _log(log, f"  K={k} (decisions with {k} more):")
        _log(log, _group_line("acceptable", a, gain_k))
        _log(log, _group_line("not acceptable", b, gain_k))
        test = mann_whitney([gain_k(r) for r in a], [gain_k(r) for r in b])
        low, high = cluster_bootstrap_diff(a, b, gain_k)
        _log(log, f"  difference of means "
                  f"{_mean([gain_k(r) for r in a]) - _mean([gain_k(r) for r in b]):+.3f} "
                  f"(95% cluster-bootstrap CI {low:+.3f}..{high:+.3f}); "
                  f"Mann-Whitney p={test['p']:.3g}")

    def gain_end(row):
        return row["final"] - row["progress"]
    _log(log, "  by the end of the recorded world:")
    _log(log, _group_line("acceptable", yes, gain_end))
    _log(log, _group_line("not acceptable", no, gain_end))
    test = mann_whitney([gain_end(r) for r in yes], [gain_end(r) for r in no])
    low, high = cluster_bootstrap_diff(yes, no, gain_end)
    _log(log, f"  difference of means "
              f"{_mean([gain_end(r) for r in yes]) - _mean([gain_end(r) for r in no]):+.3f} "
              f"(95% cluster-bootstrap CI {low:+.3f}..{high:+.3f}); "
              f"Mann-Whitney p={test['p']:.3g}")
    capped = [row for row in rows if row["capped"]]
    _log(log, f"  ({len(capped)} of {len(rows)} decisions are in a world that "
              f"stopped at the decision cap, not a real episode end)")
    for name, group in (("acceptable", yes), ("not acceptable", no)):
        _log(log, f"  {name}: progress at the decision mean "
                  f"{_mean([row['progress'] for row in group]):.2f}, final "
                  f"progress mean {_mean([row['final'] for row in group]):.2f}, "
                  f"quest chain mean {_mean([row['total'] for row in group]):.2f}")

    def frac_end(row):
        room = row["total"] - row["progress"]
        return (row["final"] - row["progress"]) / room if room > 0 else None
    fa = [frac_end(row) for row in yes if frac_end(row) is not None]
    fb = [frac_end(row) for row in no if frac_end(row) is not None]
    _log(log, f"  share of the remaining quest chain reached by the end: "
              f"acceptable {_mean(fa):.1%} (n={len(fa)}), not acceptable "
              f"{_mean(fb):.1%} (n={len(fb)})")
    by_world = defaultdict(lambda: ([], []))
    for row in rows:
        by_world[row["seed"]][0 if row["acceptable"] else 1].append(
            gain_end(row))
    world_diffs = [_mean(a) - _mean(b) for a, b in by_world.values()
                   if a and b]
    _log(log, f"  per world with both groups: {len(world_diffs)} worlds, "
              f"acceptable higher in {sum(d > 0 for d in world_diffs)}, "
              f"lower in {sum(d < 0 for d in world_diffs)}, mean per-world "
              f"difference {_mean(world_diffs):+.3f}")
    examples = ([row for row in yes if gain_end(row) == 0][:1]
                + [row for row in no if gain_end(row) >= 2][:2])
    for row in examples:
        _log(log, f"  example: seed {row['seed']} step {row['step']} plan "
                  f"{row['labels']} first {row['label']} acceptable="
                  f"{row['acceptable']}: progress {row['progress']} -> end "
                  f"{row['final']}")
    # (b) key-best vs key-worst, forced from the decision state.
    _log(log, "\nQ1(b): forcing the key's best and worst label from the "
              "decision state (scripted executor, no model)")
    pairs = []
    skipped = Counter()
    for seed, entry in sorted(load_worlds().items()):
        replay = Replay(seed, entry, save_decision_stems=True).run()
        try:
            for item in replay.decision_stems:
                record = item["record"]
                if item["stem"] is None:
                    skipped[item["why"]] += 1
                    continue
                values = {label: entry["value"]
                          for label, entry in record["key"].items()
                          if "value" in entry}
                if len(values) < 2 or min(values.values()) == max(values.values()):
                    skipped["no distinct best/worst"] += 1
                    continue
                best = max(sorted(values), key=lambda label: values[label])
                worst = min(sorted(values), key=lambda label: values[label])
                result = {"seed": replay.seed, "index": item["index"],
                          "step": record["step"], "map": record["map"],
                          "labels": plan_labels(record["raw"]),
                          "best": best, "worst": worst,
                          "best_value": values[best],
                          "worst_value": values[worst]}
                for side, label in (("best", best), ("worst", worst)):
                    greedy = greedy_progress(replay.world, item["stem"], label)
                    result[f"{side}_labels"] = greedy["labels"]
                    result[f"{side}_gains"] = greedy["gains"]
                    result[f"{side}_gain"] = (greedy["gains"][0]
                                             if greedy["gains"] else None)
                    result[f"{side}_greedy3"] = sum(greedy["gains"])
                    result[f"{side}_end"] = greedy["end"]
                    result[f"{side}_whiteout"] = greedy["whiteout"]
                    if greedy["unsupported"]:
                        result[f"{side}_unsupported"] = greedy["unsupported"]
                pairs.append(result)
        finally:
            replay.cleanup()
    usable = [p for p in pairs if p.get("best_greedy3") is not None
              and p.get("worst_greedy3") is not None
              and "best_unsupported" not in p and "worst_unsupported" not in p]
    _log(log, f"  pairs run: {len(pairs)}, both valued {len(usable)}; "
              f"skipped {dict(skipped)}")
    if usable:
        for horizon, title in (("gain", "1 label (the key's pick)"),
                               ("greedy3", "3 labels (then oracle-greedy)")):
            _log(log, f"  horizon {title}:")
            _log(log, _group_line("key-best", usable,
                                  lambda p, h=horizon: p[f"best_{h}"]))
            _log(log, _group_line("key-worst", usable,
                                  lambda p, h=horizon: p[f"worst_{h}"]))
            diffs = [p[f"best_{horizon}"] - p[f"worst_{horizon}"]
                     for p in usable]
            _log(log, f"    paired best-worst: mean {_mean(diffs):+.3f}, "
                      f"best>worst {sum(d > 0 for d in diffs)}, equal "
                      f"{sum(d == 0 for d in diffs)}, best<worst "
                      f"{sum(d < 0 for d in diffs)}")
            test = mann_whitney([p[f"best_{horizon}"] for p in usable],
                               [p[f"worst_{horizon}"] for p in usable])
            _log(log, f"    Mann-Whitney p={test['p']:.3g}")
        _log(log, f"  best branch whiteout {sum(p['best_whiteout'] for p in usable)}, "
                  f"worst branch whiteout {sum(p['worst_whiteout'] for p in usable)}; "
                  f"best unsupported {sum('best_unsupported' in p for p in usable)}, "
                  f"worst unsupported {sum('worst_unsupported' in p for p in usable)}")
        backward = [p for p in usable
                    if p["best_greedy3"] < p["worst_greedy3"]]
        for p in backward[:3]:
            _log(log, f"  example: seed {p['seed']} step {p['step']} "
                      f"{p['map']}: plan {p['labels']}, key-best {p['best']} "
                      f"(value {p['best_value']}) -> {p['best_gains']}, "
                      f"key-worst {p['worst']} (value {p['worst_value']}) "
                      f"-> {p['worst_gains']}")

    # (c) key best vs quest best.
    agree = disagree = 0
    strict = Counter()
    both = 0
    for replay in replays:
        if not replay.matched():
            continue
        for record in replay.decisions:
            if not record.get("keyed") or record.get("unsupported"):
                continue
            key_values = {label: entry["value"]
                          for label, entry in record["key"].items()
                          if "value" in entry}
            scores = record.get("quest_scores") or {}
            if not key_values or not scores:
                continue
            both += 1
            key_best = {label for label, value in key_values.items()
                        if value == max(key_values.values())}
            quest_best = {label for label, value in scores.items()
                          if value == max(scores.values())}
            if key_best & quest_best:
                agree += 1
            else:
                disagree += 1
            strict[(len(key_best) == 1 and len(quest_best) == 1
                   and key_best == quest_best)] += 1
    _log(log, f"\nQ1(c): key best is also a quest best {agree}/{both} "
              f"({agree / both:.1%}) when both exist; unique best on both "
              f"sides and equal {strict[True]}/{both}; disagreed {disagree}")
    _log(log, f"\nQ1 runtime {time.monotonic() - started:.0f} s")


def forced_run(world, stem: Path, label: str,
               save_to: Path | None = None) -> dict:
    """Carry ``label`` out from the saved state; true quest progress gained.

    ``save_to`` keeps the state after the label (for a continuation) when
    the run can go on: no episode end, outside a battle.
    """
    from sim_key import MAX_STEPS as KEY_MAX_STEPS
    game = SimGame(world, Rng(world.seed))
    sim = SimRunner(game, config=sim_config(0))
    sim.load_memory(stem)
    before = quest_progress(game)
    end = ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sim.carry_out(label, KEY_MAX_STEPS)
    except SimEpisodeEnd as exc:
        end = exc.cause
    except SnapshotInBattle:
        end = "mid-battle"
    except (SimUnsupported, Refused) as exc:
        return {"unsupported": str(exc)[:200], "gain": None, "end": end,
                "saved": False}
    policy = sim.harness.policy
    saved = False
    if save_to is not None and not end and game.battle is None:
        sim.harness.save_memory(save_to)
        saved = True
    return {"gain": quest_progress(game) - before, "end": end,
            "refused": getattr(policy, "refused", ""),
            "unresolved": getattr(policy, "unresolved", ""),
            "map": game.state()["map_name"], "saved": saved}



def greedy_labels(world, stem: Path) -> list[str]:
    """Labels at the state, best exact quest score first (the oracle)."""
    game = SimGame(world, Rng(world.seed))
    sim = SimRunner(game, config=sim_config(0))
    sim.load_memory(stem)
    harness = sim.harness
    state = game.state()
    harness.world.update(state, harness.step)
    points = harness.world.points(state)
    scores = world.quest.score_labels_at(
        game.key, game.x, game.y, game.quest_flags, points)
    return sorted(scores, key=lambda label: (-scores[label], label))


def greedy_progress(world, stem: Path, first_label: str, k: int = 3) -> dict:
    """True quest progress over ``k`` labels: the forced first label, then
    the oracle-greedy label at each state (the same policy on both sides)."""
    gains: list[int] = []
    labels: list[str] = []
    current = stem
    end = ""
    for turn in range(k):
        if turn == 0:
            options = [first_label]
        else:
            options = greedy_labels(world, current)[:3]
            if not options:
                break
            current = as_decision_stem(current, current.name + f"_g{turn}")
        outcome = {}
        for label in options:
            target = current.with_name(current.name + f"_{label}_after")
            outcome = forced_run(world, current, label, save_to=target)
            if outcome["gain"] is not None:
                current = target
                break
        else:
            return {"gains": gains, "labels": labels, "end": end,
                    "unsupported": outcome.get("unsupported", ""),
                    "whiteout": end == "whiteout"}
        labels.append(label)
        gains.append(outcome["gain"])
        end = outcome["end"]
        if end or not outcome["saved"]:
            break
    return {"gains": gains, "labels": labels, "end": end,
            "unsupported": "", "whiteout": end == "whiteout"}


# -- q2 ---------------------------------------------------------------------

def as_decision_stem(stem: Path, name: str | None = None) -> Path:
    """The saved state with the running plan forgotten, as a decision point.

    A later label starts mid-plan: plan_queue and a target are set. Keying
    that state as it is would force the plan's own next label, not the label
    under test, for every other label. With the plan cleared (and a pending
    trigger ensured), the planner is called and the forced label is adopted,
    exactly as at a recorded decision. The game state is untouched.
    """
    data = json.loads(stem.with_suffix(".json").read_text())
    changed = False
    if data.get("plan_queue") or data.get("target") is not None \
            or data.get("plan") is not None:
        data["plan_queue"] = []
        data["target"] = None
        data["plan"] = None
        changed = True
    trigger_state = data.setdefault("trigger_state", {})
    if not trigger_state.get("pending_triggers"):
        trigger_state["pending_triggers"] = [
            {"kind": "plan", "reason": "continuation", "planner_value": "plan",
             "detail": {}}]
        changed = True
    if not changed:
        return stem
    out = stem.with_name(name or (stem.name + "_decision"))
    shutil.copyfile(stem.with_suffix(".state"), out.with_suffix(".state"))
    out.with_suffix(".json").write_text(json.dumps(data))
    return out


def q2_world(replay: Replay, Key, key_acceptable, reasons: Counter) -> list[dict]:
    """The kept 2-3 label plans of one matched world, each label keyed where
    it actually starts (the first from its stored key)."""
    key = Key(replay.world)
    lines = []
    for index, record in enumerate(replay.decisions):
        if not record["kept"]:
            continue
        audit = replay.plan_audit.get(index)
        if audit is None or len(audit["labels"]) < 2:
            continue
        line = {"seed": replay.seed, "step": record["step"],
                "labels": audit["labels"], "kept": True, "per_label": []}
        for slot in range(len(audit["labels"])):
            info = audit["per_label"].get(slot)
            label = audit["labels"][slot]
            if slot == 0:
                acceptable = acceptable_now(record, key_acceptable)
                line["per_label"].append({
                    "index": 0, "label": label, "started": True,
                    "source": "stored",
                    "acceptable": label in acceptable,
                    "value": (record.get("key") or {}).get(label, {}).get("value"),
                    "map": record["map"], "step": record["step"]})
                continue
            if info is None or not info.get("started"):
                reason = (info or {}).get("reason", "no start recorded")
                reasons[reason] += 1
                line["per_label"].append({
                    "index": slot, "label": label, "started": False,
                    "source": "rekeyed", "acceptable": None,
                    "reason": reason})
                continue
            stem = info.get("stem")
            if stem is None:
                reason = info.get("key_reason", "no stem")
                reasons[reason] += 1
                line["per_label"].append({
                    "index": slot, "label": label, "started": True,
                    "source": "rekeyed", "acceptable": None,
                    "reason": reason, "map": info.get("map")})
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                values = key.score_state(as_decision_stem(stem))
            acc, allowed = key_acceptable(values)
            entry = {"index": slot, "label": label, "started": True,
                     "source": "rekeyed", "map": info.get("map"),
                     "step": info.get("step"),
                     "quest_progress": info.get("quest_progress"),
                     "adopted_done": info.get("adopted_done", False)}
            unsupported = {name: value["unsupported"]
                           for name, value in values.items()
                           if "unsupported" in value}
            if label in values and "value" in values[label]:
                entry["value"] = values[label]["value"]
                valued = [v["value"] for v in values.values()
                          if "value" in v]
                if valued:
                    entry["best"] = max(valued)
                entry["allowed"] = label in allowed
                entry["acceptable"] = label in acc
            else:
                entry["acceptable"] = None
                entry["reason"] = ("label not among the state's labels"
                                   if label not in values else
                                   "the label's own key is unsupported")
            if unsupported:
                entry["unsupported"] = {name: why[:120] for name, why
                                        in unsupported.items()}
                entry["acceptable"] = None
                entry.setdefault("reason",
                                 "key unsupported for some label "
                                 "(the decision would be dropped)")
            if entry.get("acceptable") is None:
                reasons[entry.get("reason", "unkeyed")] += 1
            line["per_label"].append(entry)
        lines.append(line)
    return lines


def q2(log=print) -> None:
    from sim_key import Key
    from sim_key import acceptable as key_acceptable
    started = time.monotonic()
    # Determinism first: a world whose replay is not the recorded run is not
    # audited (its prompts would not be the ones a label was chosen in).
    if not determinism_summary(replay_all(log), log):
        _log(log, "STOP: the replay does not reproduce the recorded run; "
                  "no plan audit is written.")
        return
    lines = []
    reasons = Counter()
    for seed, entry in sorted(load_worlds().items()):
        replay = Replay(seed, entry, track_plan_starts=True).run()
        try:
            if replay.matched():
                lines.extend(q2_world(replay, Key, key_acceptable, reasons))
        finally:
            replay.cleanup()
    AUDIT.write_text("".join(json.dumps(line) + "\n" for line in lines))
    summarise_audit(lines, reasons, log)
    _log(log, f"\nQ2 runtime {time.monotonic() - started:.0f} s; "
              f"wrote {len(lines)} decisions to {AUDIT}")


def summarise_audit(lines: list[dict], reasons: Counter, log=print) -> None:
    plans = len(lines)
    complete_ok = complete_bad = dropped = unkeyable = 0
    per_slot = defaultdict(Counter)
    every_ok = later_bad = later_dropped = later_unknown = 0
    for line in lines:
        later = line["per_label"][1:]
        started = [entry for entry in later if entry.get("started")]
        never = [entry for entry in later if not entry.get("started")]
        bad = [entry for entry in started if entry.get("acceptable") is False]
        unknown = [entry for entry in started
                   if entry.get("acceptable") is None]
        later_dropped += bool(never)
        later_bad += bool(bad)
        later_unknown += bool(unknown)
        every_ok += not never and not bad and not unknown
        if never:
            dropped += 1
        elif bad:
            complete_bad += 1
        elif unknown:
            unkeyable += 1
        else:
            complete_ok += 1
        for entry in line["per_label"]:
            bucket = ("never reached" if not entry.get("started")
                      else "acceptable" if entry.get("acceptable") is True
                      else "not acceptable" if entry.get("acceptable") is False
                      else "unkeyable")
            per_slot[entry["index"]][bucket] += 1
    _log(log, f"\nQ2: {plans} kept plans with 2-3 labels")
    _log(log, f"  every executed label acceptable: "
              f"{every_ok} ({every_ok / plans:.1%})")
    _log(log, f"  a later label not acceptable: "
              f"{later_bad} ({later_bad / plans:.1%})")
    _log(log, f"  a later label never reached (plan dropped): "
              f"{later_dropped} ({later_dropped / plans:.1%})")
    _log(log, f"  a later label reached but unkeyable: "
              f"{later_unknown} ({later_unknown / plans:.1%})")
    _log(log, f"  partition (dropped first, then bad, then unkeyable): "
              f"all acceptable {complete_ok}, bad later label {complete_bad}, "
              f"unkeyable {unkeyable}, dropped {dropped}")
    _log(log, "  per slot (0 = the teacher's first label):")
    for slot in sorted(per_slot):
        counts = per_slot[slot]
        total = sum(counts.values())
        _log(log, f"    slot {slot}: {total} labels "
                  f"{ {name: counts[name] for name in counts} }")
    if reasons:
        _log(log, f"  null reasons: {dict(reasons.most_common(8))}")


def progress(log=print) -> None:
    """Quest progress at each recorded decision, from matched replays only
    (a diverged replay's progress is not the recorded run's)."""
    replays = replay_all(log=None)
    determinism_summary(replays, log)
    matched = [r for r in replays if r.matched()]
    PROGRESS.write_text("".join(json.dumps({
        "seed": r.seed, "progress_at": r.progress_at,
        "final": r.final_progress}) + "\n" for r in matched))
    _log(log, f"wrote {len(matched)}/{len(replays)} worlds to {PROGRESS}")


# -- cli --------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("determinism", "q1", "q2", "progress"))
    parser.add_argument("--pools", choices=("recorded", "current"),
                        default="recorded",
                        help="species pools the worlds were generated with: "
                             "recorded (default: the saved data predates the "
                             "species-pool merge) or the current tree")
    args = parser.parse_args()
    if args.pools == "recorded":
        pin_recorded_pools()
    else:
        print("species pools: the current tree (the saved worlds predate "
              "6345289, so the replay is expected to diverge)")
    started = time.monotonic()
    if args.command == "determinism":
        replays = replay_all()
        determinism_summary(replays)
    elif args.command == "q1":
        q1()
    elif args.command == "progress":
        progress()
    else:
        q2()
    print(f"total {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
