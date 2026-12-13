"""E3: synthetic episode eval on held-out worlds (docs/eval-v3.md).

    play ARM [SEED_RANGE] [WORKERS]
         [--battle rule_battle|solver] [--continue-after-whiteout]
    play-full ARM [SEED_RANGE] [WORKERS] [--continue-after-whiteout]
    report [--full]

E3 (planner): an episode is ``gen_sft_planner.play_seed``'s loop (SimRunner,
the scripted executor, the battle player in battle, the same prompt) with the
arm as the planner and no answer key and no veto (``key_decisions=False``):
the arm's plan is carried out as given. 60 planner decisions or 1500 runner
steps, or the badge, a whiteout or a refusal. An invalid reply gets the
harness's one repair retry, as in the live harness; a second invalid reply
leaves that decision with no target and counts as invalid.

Worlds are seeds 900000-900099 by default (``E3_SEEDS``; docs/eval-v3.md E3
as amended), with battle gates set by ``world_setting(seed)`` as in training.

E3-full: the same runner and prompts with the model as planner AND executor,
exactly as in live runs (``harness_walks=False``, the live harness's model
executor path), on the first 40 worlds (``E3_FULL_SEEDS``). Battles are played
by the model too. Extra metrics: executor invalid-call rate, off-target
refusals (the runner's off-target count and its off-plan refusals) and model
calls per world.

Arms:

- ``random``: uniform over the CHECKLIST labels the harness would accept,
  seeded per world and decision (``Random(seed * 1000003 + decision)``).
- ``explorer``: the first not-done label in this order: person, sign, door
  not entered, edge not crossed, unseen area; ties by label. When the map has
  no not-done label left it leaves through an exit (an entered door or
  crossed edge: the only way to find anything new is to leave), and when
  there is no exit either it picks uniformly at random among the valid
  labels, so it never stops while a valid label exists.
- ``oracle``: the quest's exact scores, ``sim_play_check``'s planner
  (``WorldPlanner``): best score, ties by label, and it stops when no label
  beats staying put.
- ``subq``: the SubQ model arm of ``eval_decisions.ARMS``. ``qwen`` needs the
  Modal endpoint and is run by the parent, not here.

Battle players (``--battle``, recorded in every world line): ``solver_fast``,
the default, is the battle solver's named fast setting
(``battle_solver.FAST_CONFIGS``: fewer paired draws, depth 1, a per-decision
time cap with the heal rule as fallback), loaded from
``spike/battle_solver.py`` and failing clearly when that file is not in the
tree; ``rule_battle`` is the oracle's rule, kept selectable.
``--continue-after-whiteout`` is recorded in every world line and passed
to ``SimGame`` only when its constructor has that option (the whiteout
continuation port); otherwise the world line says it was requested but not
applied.

Seeds are held out for evaluation: 900000-999999 only
(``worldgen.EVAL_SEEDS``). ``gen_sft_planner.parse_seeds`` refuses them for
training on purpose, and this file refuses every other seed.

Output (git-ignored): ``states/eval/episodes/<arm>/<seed>.jsonl`` for E3 and
``states/eval/episodes_full/<arm>/<seed>.jsonl`` for E3-full, one line per
planner (E3-full: planner or executor) turn then one world line; written to
``.tmp`` and renamed, so a finished world is kept and a rerun skips it.
``EPISODES_OUT`` / ``EPISODES_FULL_OUT`` move those folders (as ``EXECUTOR_OUT``
does for E7), so a rerun after a harness change never overwrites old results.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import gen_sft_planner as gen  # noqa: E402
from eval_decisions import ARMS, ask, first_label  # noqa: E402

from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.oracle import rule_battle  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (BridgePolicy, SimRunner,  # noqa: E402
                                  hidden_goals, oracle_label)
from pokellmon.sim.worldgen import EVAL_SEEDS, generate_world, register, \
    unregister  # noqa: E402
import eval_switches  # noqa: E402
from eval_switches import sim_config  # noqa: E402

OUT = eval_switches.out_dir(os.environ.get(
    "EPISODES_OUT", ROOT / "states" / "eval" / "episodes"))
OUT_FULL = eval_switches.out_dir(os.environ.get(
    "EPISODES_FULL_OUT", ROOT / "states" / "eval" / "episodes_full"))
# E3's 100 worlds and E3-full's first 40 (docs/eval-v3.md, Amendment 1).
E3_SEEDS = list(range(900_000, 900_100))
E3_FULL_SEEDS = E3_SEEDS[:40]
# E3's caps: 60 planner decisions, and gen_sft_planner.MAX_STEPS (1500)
# runner steps, set by play_seed's sim_config.
MAX_DECISIONS = 60
# What the explorer tries first: the CHECKLIST kind order of docs/eval-v3.md.
KIND_RANK = {"npc": 0, "sign": 1, "door": 2, "exit": 3, "region": 4}
# Bootstrap over worlds: 10,000 resamples, seed 0 (docs/eval-v3.md). The
# interval is the 2.5% and 97.5% quantiles of the resampled means.
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
BATTLE_PLAYERS = ("rule_battle", "solver_fast")
# New E3 runs use the fast solver (docs/whiteout-diagnosis.md); rule_battle
# stays selectable with --battle rule_battle.
DEFAULT_BATTLE_PLAYER = "solver_fast"
SOLVER_PATH = ROOT / "spike" / "battle_solver.py"
# The runner's refusal of a call that serves something other than the target.
OFF_PLAN = "error: the target is "


# -- battle players and simulator options ---------------------------------------

def load_battle_player(name: str):
    """A callable ``(policy, obs) -> ToolCall | None`` for battle menus."""
    if name == "rule_battle":
        return rule_battle
    if name == "solver_fast":
        if not SOLVER_PATH.exists():
            raise SystemExit(
                f"battle player 'solver_fast' needs {SOLVER_PATH}, which is "
                "not in this tree; use --battle rule_battle")
        spec = importlib.util.spec_from_file_location("battle_solver",
                                                      SOLVER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.battle_call
    raise SystemExit(f"unknown battle player {name!r}: "
                     f"{', '.join(BATTLE_PLAYERS)}")


def sim_options(continue_after_whiteout: bool) -> tuple[dict, bool]:
    """SimGame kwargs for the whiteout setting, and whether it was applied.

    The option belongs to the whiteout continuation port; until it lands the
    setting is only recorded.
    """
    if not continue_after_whiteout:
        return {}, True
    parameters = inspect.signature(gen.SimGame.__init__).parameters
    if "continue_after_whiteout" in parameters:
        return {"continue_after_whiteout": True}, True
    return {}, False


# -- arms ---------------------------------------------------------------------

class Arm:
    """A planner arm: it prepares one decision's replies, then answers each
    harness call (the first reply, and the repair retry if one comes)."""

    name = ""
    teacher: "EpisodeTeacher | None" = None

    def prepare(self, teacher: "EpisodeTeacher") -> None:
        """Set up this decision's replies; called once per planner call."""

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        raise NotImplementedError


class QueuedArm(Arm):
    """Replies with the labels of a preference list, one per call, so the
    repair retry gets the next one. An empty list replies a non-label, which
    the harness refuses."""

    def __init__(self) -> None:
        self.queue: deque[str] = deque()

    def check_queue(self) -> None:
        # Nothing left to try: the arm has no target, so the episode ends
        # here rather than spending decisions on refused replies.
        if not self.queue:
            raise StopIteration

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        label = self.queue.popleft() if self.queue else "ZZZ"
        return f'set_target("{label}")'


class RandomArm(QueuedArm):
    name = "random"

    def prepare(self, teacher: "EpisodeTeacher") -> None:
        labels = sorted({item["label"] for item in accepted_points(teacher)})
        rng = random.Random(teacher.game.world.seed * 1_000_003
                            + teacher.decision_index)
        rng.shuffle(labels)  # the first is uniform over the accepted labels
        self.queue = deque(labels)
        self.check_queue()


def explorer_labels(teacher: "EpisodeTeacher") -> list[str]:
    """The explorer's preference list for this decision.

    Not-done labels first (person, sign, door not entered, edge not crossed,
    unseen area; ties by label). When the map has nothing not-done left, an
    exit (an entered door or a crossed edge: leaving is the only way to find
    anything new), and when there is no exit either, a uniform shuffle of the
    valid labels (seeded per world and decision).
    """
    world = teacher.runner.world  # the harness's memory, not SimWorld
    key = teacher.game.key
    fresh, exits = [], []
    for item in accepted_points(teacher):
        kind, label = item["kind"], item["label"]
        rank = KIND_RANK.get(kind, 9)
        if kind == "door" and world.entered_key(key, label):
            exits.append((rank, label))
        elif kind == "exit" and world.crossed_key(key, label):
            exits.append((rank, label))
        else:
            fresh.append((rank, label))
    if fresh:
        return [label for _, label in sorted(fresh)]
    if exits:
        return [label for _, label in sorted(exits)]
    labels = sorted({item["label"] for item in accepted_points(teacher)})
    random.Random(teacher.game.world.seed * 1_000_003
                  + teacher.decision_index).shuffle(labels)
    return labels


class ExplorerArm(QueuedArm):
    name = "explorer"

    def prepare(self, teacher: "EpisodeTeacher") -> None:
        self.queue = deque(explorer_labels(teacher))
        self.check_queue()


class OracleArm(Arm):
    """The quest oracle, ``sim_play_check``'s ``WorldPlanner``: the label with
    the best exact score (ties by label), carried out by the scripted
    executor, and a stop when no label scores above staying put.

    The label is recorded as the arm's reply (so the decision is counted and
    written like any other) and then planned through ``ScriptedExecutor``,
    WorldPlanner's own path, rather than through the model reply validation.
    """

    name = "oracle"

    def plan(self, teacher: "EpisodeTeacher", obs):
        # A label the harness reported blocked is not named again in this map
        # visit, the same veto a model's prompt shows (failed_targets).
        blocked = set(getattr(teacher, "failed_targets", set()) or ())
        runner = getattr(teacher, "runner", None)
        points = list(getattr(obs, "point_items", None) or [])
        label = oracle_label(points,
                             teacher.quest_scores or {}, teacher.quest_stay,
                             blocked,
                             bool(runner and runner.config.target_fixes),
                             lambda: hidden_goals(teacher.game, points),
                             teacher.__dict__.setdefault(
                                 "oracle_signs_tried", {}).setdefault(
                                 teacher.game.key, set()))
        if not label:
            raise StopIteration
        teacher.chats.append({
            "prompt": teacher.planner_prompt or "", "raw": f'set_target("{label}")',
            "repair": False, "name_hits": [], "seconds": 0.0})
        teacher.requests_made += 1
        teacher.label = label
        teacher.forced = False
        return gen.ScriptedExecutor.plan(teacher, obs)

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        raise AssertionError("the oracle plans through ScriptedExecutor")


class ModelArm(Arm):
    def __init__(self, name: str) -> None:
        self.name = name
        self.call, self.thinking = ARMS[name]

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        return ask(self.name, prompt, role, self.thinking)


def checklist_labels(prompt: str) -> list[str]:
    """The labels of a planner prompt's CHECKLIST block."""
    block = prompt.split("== CHECKLIST ==", 1)[-1].split("\n== ", 1)[0]
    return re.findall(r"^(\S+)\s", block.strip(), re.M)


def offered_tools(prompt: str) -> list[str]:
    """The tool names an executor prompt offers (its ``TOOLS NOW`` block),
    or those of a planner prompt's ``Tools:`` line."""
    line = next((line for line in prompt.splitlines()
                 if line.startswith("Tools: ")), "")
    if line:
        return [spec.split("(", 1)[0].strip()
                for spec in line[len("Tools: "):].split(", ")
                if spec.split("(", 1)[0].strip() not in ("", "none")]
    block = prompt.split("== TOOLS NOW ==", 1)[-1].split("\n== ", 1)[0]
    return re.findall(r"^([a-z_]+)\(", block, re.M)


class RandomFullArm(Arm):
    """E3-full's smoke-test arm: a uniform CHECKLIST label as planner and a
    random valid-looking tool call as executor, seeded per world."""

    name = "random"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def __call__(self, prompt: str, role: str, thinking: bool) -> str:
        if role == "planner":
            labels = checklist_labels(prompt)
            return f'set_target("{self.rng.choice(labels)}")' if labels \
                else 'set_target("ZZZ")'
        tools = offered_tools(prompt)
        labels = checklist_labels(prompt) or ["ZZZ"]

        def calls(tool: str) -> list[str]:
            if tool == "choose":
                return ['choose("yes")', 'choose("no")']
            if tool == "fight":
                return [f"fight({slot})" for slot in range(1, 5)]
            if tool == "switch":
                return ["switch(1)"]
            if tool in ("go_to", "talk_to"):
                return [f'{tool}("{self.rng.choice(labels)}")']
            if tool == "face":
                return ['face("up")']
            if tool == "wait":
                return ["wait(1)"]
            if tool == "type_name":
                return ['type_name("A")']
            if tool == "pick":
                return ["pick(1)"]
            if "(" in tool:
                return []
            return [f"{tool}()"]

        options = [call for tool in tools for call in calls(tool)]
        return self.rng.choice(options) if options else "advance()"


def make_arm(name: str) -> Arm:
    if name == "random":
        return RandomArm()
    if name == "explorer":
        return ExplorerArm()
    if name == "oracle":
        return OracleArm()
    if name in ARMS:
        return ModelArm(name)
    raise SystemExit(f"unknown arm {name!r}: random, explorer, oracle or "
                     f"{', '.join(ARMS)}")


def make_full_arm(name: str, seed: int) -> Arm:
    if name == "random":
        return RandomFullArm(seed)
    if name in ARMS:
        return ModelArm(name)
    raise SystemExit(f"arm {name!r} cannot be the executor in E3-full: "
                     f"random or {', '.join(ARMS)}")


# -- the planner ---------------------------------------------------------------

class EpisodeTeacher(gen.Teacher):
    """gen_sft_planner.Teacher with an arm as its reply source.

    ``Teacher.plan`` already computes what an oracle needs (the quest's exact
    scores and the value of staying put) and ``LLMPolicy.plan`` already does
    the harness's own validation and one repair retry; this class only hands
    the arm the planner's observation, lets it prepare its replies, plays
    battles with the arm's battle player and counts the yes/no choices the
    scripted executor answers.
    """

    def __init__(self, game, call) -> None:
        super().__init__(game, call)
        self.arm: Arm = call
        self.arm.teacher = self
        self.obs = None
        self.decision_index = -1
        self.choices: Counter = Counter()

    def plan(self, obs):
        self.obs = obs
        self.decision_index += 1
        return super().plan(obs)

    def _llm_plan(self, obs):
        if isinstance(self.arm, OracleArm):
            return self.arm.plan(self, obs)
        self.arm.prepare(self)
        return LLMPolicy.plan(self, obs)

    def act(self, obs):
        call = super().act(obs)
        if obs.situation == "choice" and call.name == "choose" and call.args:
            self.choices[str(call.args[0]).lower()] += 1
        return call


def accepted_points(teacher: EpisodeTeacher) -> list[dict]:
    """The CHECKLIST items the harness would accept as a target now: the
    same validation LLMPolicy.plan runs, tried on every label."""
    points = list(getattr(teacher.obs, "point_items", None) or [])
    named = set(getattr(teacher.obs, "named", None) or [])
    context = dict(getattr(teacher, "objective_context", {}) or {})
    accepted = []
    for item in points:
        _, error = validate_planner_reply(
            f'set_target("{item["label"]}")', points=points, named=named,
            failed=getattr(teacher, "failed_targets", set()),
            done=getattr(teacher, "done_labels", {}),
            exhausted=getattr(teacher, "exhausted_targets", {}), **context)
        if error is None:
            accepted.append(item)
    return accepted


# -- one world ----------------------------------------------------------------

_COMMIT: str | None = None


def git_commit() -> str:
    global _COMMIT
    if _COMMIT is None:
        try:
            _COMMIT = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            _COMMIT = ""
    return _COMMIT


def stop_cause(stop: str) -> str:
    if stop == "quest done":
        return "badge"
    if stop == "whiteout":
        return "whiteout"
    if stop.startswith("refused:"):
        return "refusal"
    if stop == "decision cap":
        return "decision cap"
    if stop.startswith("stopped: max steps") or stop == "step cap":
        return "step cap"
    if stop.startswith("stopped: no targets left"):
        return "no targets left"
    if stop.startswith("stopped:"):
        return "exhausted"
    if stop.startswith("provider error"):
        return "provider error"
    return stop


def refused(record: dict) -> bool:
    """A planner reply the harness refused (first or repair)."""
    return bool(record.get("first_rejected") or record.get("final_rejected"))


def e3_records(rows: list[dict], arm: str, seed: int, *,
               battle_player: str = "rule_battle",
               continue_after_whiteout: bool = False,
               continue_applied: bool = True,
               choices: dict | None = None) -> list[dict]:
    """One world's play_seed rows as E3 rows: per decision the reply, label,
    valid flag and quest progress, then the world summary."""
    end = next((row for row in rows if row.get("kind") == "world"), {})
    world = generate_world(seed, battle_gates=gen.world_setting(seed),
                           worldgen_version=end.get("worldgen_version", 1))
    chain = len(world.quest.steps)
    final = end.get("final_progress", 0)
    commit = git_commit()
    records = []
    for index, row in enumerate(row for row in rows
                                if row.get("kind") == "decision"):
        repair = row.get("repair_raw") or ""
        valid_first = bool(row.get("valid_first"))
        final_rejected = row.get("final_rejected") or ""
        valid = valid_first or (bool(repair) and not final_rejected)
        label = row.get("label") if valid_first else (
            first_label(repair) if repair and not final_rejected else None)
        records.append({
            "kind": "decision", "arm": arm, "seed": seed, "index": index,
            "role": "planner",
            "step": row.get("step"), "map": row.get("map"),
            "trigger": row.get("trigger"),
            "reply": row.get("raw", ""),
            "label": row.get("label"),
            "repair_reply": repair,
            "final_label": label,
            "valid_first": valid_first,
            "valid": valid,
            "first_rejected": row.get("first_rejected", ""),
            "final_rejected": final_rejected,
            "quest_progress": row.get("quest_progress", 0),
            "seconds": row.get("deepseek_seconds"),
            "worldgen_version": world.worldgen_version,
        })
    stop = end.get("stop", "error")
    refusals = sum(refused(record) for record in records)
    last_refused = bool(records) and refused(records[-1])
    refusal_stop = (stop.startswith("refused:")
                    or (stop == "stopped: policy exhausted" and last_refused))
    records.append({
        "kind": "world", "arm": arm, "seed": seed, "mode": "planner",
        "battle_gates": gen.world_setting(seed),
        "worldgen_version": world.worldgen_version,
        "target_fixes": sim_config(0).target_fixes,
        **eval_switches.header(),
        "battle_player": battle_player,
        "continue_after_whiteout": continue_after_whiteout,
        "continue_after_whiteout_applied": continue_applied,
        "max_decisions": MAX_DECISIONS, "max_steps": gen.MAX_STEPS,
        "stop": stop,
        "stop_cause": "refusal" if refusal_stop else stop_cause(stop),
        "refusals": refusals, "refusal_stop": refusal_stop,
        "choices": dict(choices or {}),
        "decisions": end.get("decisions", len(records)),
        "steps": end.get("steps", 0),
        "battles": end.get("battles", 0),
        "final_progress": final,
        "chain_length": chain,
        "progress_fraction": final / chain if chain else 0.0,
        "badge": BADGE in (end.get("quest_flags") or []),
        "quest_flags": end.get("quest_flags", []),
        "provider_errors": end.get("provider_errors", []),
        "seconds": end.get("seconds"),
        "commit": commit,
    })
    return records


def play_one(arm: Arm, seed: int, out_dir: Path = OUT,
             max_decisions: int = MAX_DECISIONS, log=print,
             battle_player: str = "rule_battle",
             continue_after_whiteout: bool = False) -> dict:
    """Play one world with ``arm`` and write its E3 file; kept on rerun."""
    folder = Path(out_dir) / arm.name
    final = folder / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "kept (file exists)"}
    game_kwargs, applied = sim_options(continue_after_whiteout)
    staging = Path(tempfile.mkdtemp(prefix=f"e3_{arm.name}_{seed}_"))
    try:
        summary = gen.play_seed(seed, call=arm, max_decisions=max_decisions,
                                out_dir=staging, log=log, key_decisions=False,
                                teacher_class=EpisodeTeacher,
                                game_kwargs=game_kwargs,
                                battle_player=load_battle_player(
                                    battle_player))
        produced = staging / f"{seed}.jsonl"
        if not produced.exists():
            # A provider failure: nothing scored, replayed on the next run.
            return summary
        rows = [json.loads(line) for line in produced.read_text().splitlines()]
        records = e3_records(rows, arm.name, seed,
                             battle_player=battle_player,
                             continue_after_whiteout=continue_after_whiteout,
                             continue_applied=applied,
                             choices=getattr(arm.teacher, "choices", None))
        folder.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(final) + ".tmp")
        tmp.write_text("".join(json.dumps(row) + "\n" for row in records))
        tmp.rename(final)
        return summary
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# -- one world, full agent -------------------------------------------------------

def episode_stop(game, harness, planner_turns: int,
                 max_decisions: int, max_steps: int) -> str:
    if game.episode_end is not None:
        return game.episode_end
    if BADGE in game.quest_flags:
        return "quest done"
    if planner_turns >= max_decisions:
        return "decision cap"
    if harness.step >= max_steps:
        return "step cap"
    return f"stopped: {harness.stop_reason}"


def play_full_one(arm: Arm, seed: int, out_dir: Path = OUT_FULL,
                  max_decisions: int = MAX_DECISIONS,
                  max_steps: int = gen.MAX_STEPS, log=print,
                  continue_after_whiteout: bool = False) -> dict:
    """Play one world with the model as planner and executor, as in live runs."""
    folder = Path(out_dir) / arm.name
    final = folder / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "kept (file exists)"}
    game_kwargs, applied = sim_options(continue_after_whiteout)
    world = generate_world(seed, battle_gates=gen.world_setting(seed))
    register(world)
    started = time.monotonic()
    records: list[dict] = []
    choices: Counter = Counter()
    planner_turns = executor_turns = repairs = 0
    invalid_planner = invalid_executor = off_plan = 0
    sim = None
    try:
        game = SimGame(world, Rng(world.seed), **game_kwargs)
        sim = SimRunner(game, policy=BridgePolicy(),
                        config=sim_config(max_steps))
        sim.start()
        harness = sim.harness
        stop = ""
        thinking = getattr(arm, "thinking", True)
        try:
            while True:
                if planner_turns >= max_decisions:
                    stop = "decision cap"
                    break
                if harness.step >= max_steps:
                    stop = "step cap"
                    break
                turn = sim.next_turn()
                if turn["kind"] == "done":
                    stop = episode_stop(game, harness, planner_turns,
                                        max_decisions, max_steps)
                    break
                prompt = turn["prompt"]
                state = game.state()
                if turn["kind"] == "planner":
                    repair = "== REJECTED ==" in prompt
                    reply = arm(prompt, "planner", thinking)
                    result = sim.apply_reply(reply)
                    if repair:
                        repairs += 1
                    else:
                        planner_turns += 1
                    if not result["valid"]:
                        invalid_planner += 1
                    role = "planner"
                else:
                    reply = arm(prompt, "executor", thinking)
                    row_count = len(harness.rows)
                    result = sim.apply_executor_reply(reply)
                    executor_turns += 1
                    if not result["valid"]:
                        invalid_executor += 1
                    # The off-plan refusal is the tool call's own result, not
                    # the policy's validation error.
                    off_plan += sum(
                        str(row.get("result", "")).startswith(OFF_PLAN)
                        for row in harness.rows[row_count:])
                    if reply.strip().lower().startswith("choose"):
                        answer = reply.split("(", 1)[-1].split(")", 1)[0]
                        choices[answer.strip(" \"'").lower()] += 1
                    role = "executor"
                records.append({
                    "kind": "decision", "arm": arm.name, "seed": seed,
                    "index": len(records), "role": role,
                    "step": harness.step,
                    "map": state.get("map_name", ""),
                    "situation": state.get("situation", ""),
                    "reply": reply, "valid": result["valid"],
                    "refused": result["refused"],
                    "quest_progress": sum(
                        flag in world.quest.steps for flag in game.quest_flags),
                })
                if result["done"]:
                    stop = episode_stop(game, harness, planner_turns,
                                        max_decisions, max_steps)
                    break
        except SimEpisodeEnd as end:
            stop = end.cause
        summary_end = {
            "kind": "world", "arm": arm.name, "seed": seed, "mode": "full",
            "battle_gates": gen.world_setting(seed),
            "worldgen_version": world.worldgen_version,
            "battle_player": "model",
            "continue_after_whiteout": continue_after_whiteout,
            "continue_after_whiteout_applied": applied,
            "max_decisions": max_decisions, "max_steps": max_steps,
            "stop": stop, "stop_cause": stop_cause(stop),
            "decisions": planner_turns, "repairs": repairs,
            "executor_calls": executor_turns,
            "invalid_planner": invalid_planner,
            "invalid_executor": invalid_executor,
            "executor_invalid_rate": (invalid_executor / executor_turns
                                      if executor_turns else 0.0),
            "off_target": harness.counters.off_target,
            "off_plan_refusals": off_plan,
            "model_calls": harness.policy.requests_made,
            "choices": dict(choices),
            "steps": harness.step,
            "battles": game.battles,
            "final_progress": sum(flag in world.quest.steps
                                  for flag in game.quest_flags),
            "chain_length": len(world.quest.steps),
            "quest_flags": sorted(game.quest_flags),
            "seconds": round(time.monotonic() - started, 1),
            "commit": git_commit(),
            **eval_switches.header(),
        }
        summary_end["progress_fraction"] = (
            summary_end["final_progress"] / summary_end["chain_length"]
            if summary_end["chain_length"] else 0.0)
        summary_end["badge"] = BADGE in game.quest_flags
        records.append(summary_end)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(final) + ".tmp")
        tmp.write_text("".join(json.dumps(row) + "\n" for row in records))
        tmp.rename(final)
        log(f"seed {seed} full: {stop} planner {planner_turns} executor "
            f"{executor_turns}")
        return summary_end
    finally:
        if sim is not None:
            sim.close()
        unregister(world)


# -- play ----------------------------------------------------------------------

def parse_seeds(text: str) -> list[int]:
    """Eval seeds only: 900000-999999 (worldgen.EVAL_SEEDS)."""
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    held = [seed for seed in seeds if seed not in EVAL_SEEDS]
    if held:
        raise ValueError(f"seeds {held[:5]}... are not held-out eval seeds "
                         f"({EVAL_SEEDS.start}-{EVAL_SEEDS.stop - 1})")
    return seeds


def _play_job(arm_name: str, seed: int, battle_player: str,
              continue_after_whiteout: bool) -> dict:
    log_path = OUT / arm_name / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        def log(line: str) -> None:
            handle.write(line + "\n")
            handle.flush()
        try:
            return play_one(make_arm(arm_name), seed, log=log,
                            battle_player=battle_player,
                            continue_after_whiteout=continue_after_whiteout)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def _play_full_job(arm_name: str, seed: int,
                   continue_after_whiteout: bool) -> dict:
    log_path = OUT_FULL / arm_name / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        def log(line: str) -> None:
            handle.write(line + "\n")
            handle.flush()
        try:
            return play_full_one(make_full_arm(arm_name, seed), seed, log=log,
                                 continue_after_whiteout=continue_after_whiteout)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def whiteout_note(continue_after_whiteout: bool, applied: bool) -> str:
    if not continue_after_whiteout:
        return "whiteout continuation off"
    return ("whiteout continuation on" if applied
            else "whiteout continuation requested (not supported by this "
                 "simulator: recorded only)")


def play(arm_name: str, seeds: list[int], workers: int,
         battle_player: str = DEFAULT_BATTLE_PLAYER,
         continue_after_whiteout: bool = False) -> None:
    load_battle_player(battle_player)  # fail here, not in a worker
    _, applied = sim_options(continue_after_whiteout)
    todo = [seed for seed in seeds
            if not (OUT / arm_name / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers, battle {battle_player}, "
          f"{whiteout_note(continue_after_whiteout, applied)}", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_job, arm_name, seed, battle_player,
                               continue_after_whiteout): seed
                   for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} decisions "
                  f"{result.get('decisions')} {result.get('seconds')} s",
                  flush=True)


def play_full(arm_name: str, seeds: list[int], workers: int,
              continue_after_whiteout: bool = False) -> None:
    _, applied = sim_options(continue_after_whiteout)
    todo = [seed for seed in seeds
            if not (OUT_FULL / arm_name / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers, "
          f"{whiteout_note(continue_after_whiteout, applied)}", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_full_job, arm_name, seed,
                               continue_after_whiteout): seed
                   for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} planner "
                  f"{result.get('decisions')} executor "
                  f"{result.get('executor_calls')} {result.get('seconds')} s",
                  flush=True)


# -- report --------------------------------------------------------------------

def load_arm(name: str, out_dir: Path = OUT) -> dict[int, dict]:
    worlds = {}
    for path in sorted(Path(out_dir / name).glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        end = next((row for row in rows if row.get("kind") == "world"), None)
        if end is None:
            continue
        worlds[end["seed"]] = {
            "world": end,
            "decisions": [row for row in rows if row.get("kind") == "decision"]}
    return worlds


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values) -> tuple[float, float, float]:
    """(mean, 2.5%, 97.5%) of 10,000 resampled means, seed 0."""
    values = list(values)
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(BOOTSTRAP_SEED)
    size = len(values)
    stats = sorted(mean(values[rng.randrange(size)] for _ in range(size))
                   for _ in range(BOOTSTRAP))
    return (mean(values), stats[int(0.025 * BOOTSTRAP)],
            stats[int(0.975 * BOOTSTRAP) - 1])


def planner_decisions(entry: dict) -> list[dict]:
    return [row for row in entry["decisions"]
            if row.get("role", "planner") == "planner"]


def progress_after(entry: dict, count: int) -> float:
    """Progress fraction after ``count`` planner decisions (final if ended)."""
    decisions = planner_decisions(entry)
    chain = entry["world"]["chain_length"]
    if len(decisions) > count and chain:
        return decisions[count]["quest_progress"] / chain
    return entry["world"]["progress_fraction"]


def steps_after(entry: dict, count: int) -> int:
    decisions = planner_decisions(entry)
    return (decisions[count]["step"] if len(decisions) > count
            else entry["world"]["steps"])


def arm_row(name: str, worlds: dict[int, dict]) -> str:
    fractions = [entry["world"]["progress_fraction"]
                 for entry in worlds.values()]
    value, low, high = bootstrap_ci(fractions)
    badges = [bool(entry["world"]["badge"]) for entry in worlds.values()]
    badge, badge_low, badge_high = bootstrap_ci(badges)
    decisions = [row for entry in worlds.values()
                 for row in entry["decisions"]]
    invalid = sum(not row["valid"] for row in decisions)
    return (f"{name:9} {len(worlds):3}  {value:.3f} [{low:.3f}, {high:.3f}]"
            f"  {badge:.2f} [{badge_low:.2f}, {badge_high:.2f}]"
            f"  {mean(progress_after(e, 20) for e in worlds.values()):.2f}"
            f"  {mean(progress_after(e, 40) for e in worlds.values()):.2f}"
            f"  {mean(steps_after(e, 20) for e in worlds.values()):5.0f}"
            f"  {mean(steps_after(e, 40) for e in worlds.values()):5.0f}"
            f"  {invalid / len(decisions) if decisions else 0:.2f}"
            f"  {len(decisions):5}")


def arm_extras(name: str, worlds: dict[int, dict], full: bool) -> str:
    """Refusals and choices (E3), or the executor metrics (E3-full)."""
    ends = [entry["world"] for entry in worlds.values()]
    if full:
        calls = sum(end.get("executor_calls", 0) for end in ends)
        invalid = sum(end.get("invalid_executor", 0) for end in ends)
        return (f"  {name}: executor calls {calls}, invalid "
                f"{invalid / calls if calls else 0:.3f}, off-target "
                f"{sum(end.get('off_target', 0) for end in ends)}, off-plan "
                f"refusals {sum(end.get('off_plan_refusals', 0) for end in ends)}, "
                f"model calls/world "
                f"{mean(end.get('model_calls', 0) for end in ends):.1f}")
    refusals = sum(end.get("refusals", 0) for end in ends)
    refused_worlds = sum(bool(end.get("refusals")) for end in ends)
    refusal_stops = sum(entry["world"]["stop_cause"] == "refusal"
                        for entry in worlds.values())
    answered = Counter()
    for end in ends:
        answered.update(end.get("choices") or {})
    provider = sum(len(end.get("provider_errors") or []) for end in ends)
    return (f"  {name}: refusals {refusals} in {refused_worlds} worlds, "
            f"refusal stops {refusal_stops}; provider errors {provider}; "
            f"yes/no answered yes {answered.get('yes', 0)} "
            f"no {answered.get('no', 0)}")


def refused_world(entry: dict) -> bool:
    return bool(entry["world"].get("refusals")) \
        or entry["world"]["stop_cause"] == "refusal"


def paired(loaded: dict[str, dict[int, dict]], name: str, base: str,
           exclude_refused: bool) -> str:
    seeds = sorted(set(loaded[name]) & set(loaded[base]))
    if exclude_refused:
        seeds = [seed for seed in seeds
                 if not refused_world(loaded[name][seed])
                 and not refused_world(loaded[base][seed])]
    diffs = [loaded[name][seed]["world"]["progress_fraction"]
             - loaded[base][seed]["world"]["progress_fraction"]
             for seed in seeds]
    value, low, high = bootstrap_ci(diffs)
    tag = " (neither refused)" if exclude_refused else ""
    return (f"  {name} - {base}{tag}: {value:+.3f} [{low:+.3f}, "
            f"{high:+.3f}] n={len(seeds)}")


def report(full: bool = False) -> None:
    out_dir = OUT_FULL if full else OUT
    names = sorted(path.name for path in Path(out_dir).glob("*")
                   if path.is_dir() and any(path.glob("*.jsonl")))
    loaded = {name: load_arm(name, out_dir) for name in names}
    worlds = [entry["world"] for arm in loaded.values()
              for entry in arm.values()]
    switches, kept = eval_switches.dominant(worlds)
    eval_switches.note_mixed(worlds, switches, "world rows")
    keep = {(row.get("arm"), row["seed"]) for row in kept}
    loaded = {name: {seed: entry for seed, entry in arm.items()
                     if (name, seed) in keep}
              for name, arm in loaded.items()}
    title = "E3-full (model planner and executor)" if full else "E3 episodes"
    print(f"{title}: mean quest progress fraction over worlds, 95% "
          "bootstrap CI (10,000 resamples, seed 0); "
          f"switches {eval_switches.describe(switches)}")
    print(f"{'arm':9} {'n':>3}  progress             badge"
          f"                p@20  p@40  s@20   s@40  inval  decs")
    for name, worlds in loaded.items():
        print(arm_row(name, worlds))
    for name, worlds in loaded.items():
        stops = Counter(entry["world"]["stop_cause"]
                        for entry in worlds.values())
        print(f"  {name} stops: {dict(stops.most_common())}")
        print(arm_extras(name, worlds, full))
    print("paired difference in progress fraction (95% bootstrap CI over "
          "the shared worlds):")
    for name in loaded:
        for base in ("random", "explorer"):
            if name == base or base not in loaded:
                continue
            print(paired(loaded, name, base, exclude_refused=False))
            print(paired(loaded, name, base, exclude_refused=True))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description="E3 synthetic episode eval (docs/eval-v3.md)")
    sub = parser.add_subparsers(dest="command")
    play_p = sub.add_parser("play", help="E3: scripted executor, arm planner")
    play_p.add_argument("arm")
    play_p.add_argument("seeds", nargs="?", default="900000-900099")
    play_p.add_argument("workers", nargs="?", type=int, default=4)
    play_p.add_argument("--battle", choices=BATTLE_PLAYERS,
                        default=DEFAULT_BATTLE_PLAYER)
    play_p.add_argument("--continue-after-whiteout", action="store_true")
    full_p = sub.add_parser("play-full",
                            help="E3-full: the arm is planner and executor")
    full_p.add_argument("arm")
    full_p.add_argument("seeds", nargs="?", default="900000-900039")
    full_p.add_argument("workers", nargs="?", type=int, default=4)
    full_p.add_argument("--continue-after-whiteout", action="store_true")
    report_p = sub.add_parser("report")
    report_p.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "play":
        play(args.arm, parse_seeds(args.seeds), args.workers, args.battle,
             args.continue_after_whiteout)
    elif args.command == "play-full":
        play_full(args.arm, parse_seeds(args.seeds), args.workers,
                  args.continue_after_whiteout)
    else:
        report(full=bool(getattr(args, "full", False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
