"""E6: FireRed episode eval on the real game (planner arm, scripted executor).

Section E6 of docs/eval-v3.md. The arm is the PLANNER only: it sees the
planner prompt and names a target. The executor is scripted (outcome_table's
scripted executor: walk/talk to the target, yes to offers, no to nicknames,
close menus) and battles are played by ``oracle.rule_battle``. An episode
starts from a real save state along the early route, runs for 40 planner
decisions, and is scored by the checkpoints of docs/milestones.md it reaches
(count of new checkpoints and the highest one), with 95% bootstrap CIs over
episodes (10,000 resamples, seed 0).

Every start is played at 4 RNG offsets (idle frames 0, 19, 53, 97 before the
first call) and in 2 variants: ``plain`` and ``masked`` (mask.py's renaming,
seed 1, replies mapped back to the real labels as eval_v2 does).

    .venv/bin/python spike/eval_fr_episodes.py play random 4
    .venv/bin/python spike/eval_fr_episodes.py play subq 3
    .venv/bin/python spike/eval_fr_episodes.py report

Per-episode results go to ``states/eval/fr_episodes/<arm>/<episode>.json``;
a finished episode is not rerun, so ``play`` resumes after an interruption.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.checkpoints import CHECKPOINTS, MILESTONES  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.mask import Mask  # noqa: E402
from pokellmon.oracle import latest_text, rule_battle  # noqa: E402
from pokellmon.output import (ToolCall, validate_planner_reply)  # noqa: E402
from pokellmon.runner import Runner, RunConfig  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from eval_decisions import ARMS, ask  # noqa: E402
import eval_switches  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
OUT = eval_switches.out_dir(os.environ.get(
    "FR_EPISODES_OUT", STATES / "eval" / "fr_episodes"))
OFFSETS = (0, 19, 53, 97)
VARIANTS = ("plain", "masked")
MASK_SEED = 1
DECISIONS = 40
MAX_STEPS = 3000  # safety cap; 40 decisions normally end the episode first
RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
TALKED_KINDS = ("npc", "sign")
MENU_TOOLS = ("close_menu",)
NICKNAME = "MON"


@dataclass(frozen=True)
class Start:
    name: str
    kind: str  # "snap" (game plus harness memory) or "named" (game only)
    where: str  # snapshot stem, or the named state
    source: str

    def path(self) -> Path:
        if self.kind == "snap":
            return ROOT / self.where
        return STATES / f"{self.where}.state"


# Snapshots come from logged runs (outcome_table.py snapshot); the two
# places no logged run in the tables reached use the route-checkpoint states.
STARTS = (
    Start("oaks_lab", "snap",
          "states/tables/deepseek_flash_v031_newgame_seed1/snap/step_123",
          "deepseek_flash_v031_newgame_seed1 step 123 (Oak's lab, starter had)"),
    Start("route1", "snap",
          "states/tables/deepseek_flash_v031_newgame_seed1/snap/step_186",
          "deepseek_flash_v031_newgame_seed1 step 186 (Route 1 entry)"),
    Start("viridian", "snap",
          "states/tables/deepseek_flash_v031_newgame_seed1/snap/step_257",
          "deepseek_flash_v031_newgame_seed1 step 257 (Viridian entry)"),
    Start("route2", "named", "route_09_route2",
          "states/route_09_route2.state (Route 2, route checkpoint spike)"),
    Start("pewter", "named", "debug_pewter",
          "states/debug_pewter.state (Pewter City, route checkpoint spike)"),
)


def commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def config() -> RunConfig:
    # Every prompt switch from the environment (eval_switches): the same
    # set the training data and the other evals use.
    return eval_switches.apply(
        RunConfig(policy_name="llm", max_model_calls=10**9,
                  max_tokens=10**9, max_seconds=10**6,
                  store_prompts=False, game_clock="pause", fps=60))


# -- arms ---------------------------------------------------------------------

class RandomArm:
    """Uniform over the CHECKLIST labels the harness would accept."""

    name = "random"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def reply(self, prompt, obs, policy, mask) -> str:
        points = list(obs.point_items or [])
        named = set(obs.named or [])
        context = dict(getattr(policy, "objective_context", {}) or {})
        labels = [item["label"] for item in points]
        accepted = [label for label in labels
                    if validate_planner_reply(
                        f'set_target("{label}", "random")', points=points,
                        named=named,
                        failed=getattr(policy, "failed_targets", set()),
                        done=getattr(policy, "done_labels", {}),
                        exhausted=getattr(policy, "exhausted_targets", {}),
                        **context)[1] is None]
        label = self.rng.choice(accepted or labels or ["N1"])
        shown = mask.labels.get(label, label) if mask else label
        return f'set_target("{shown}", "random pick")'


class ModelArm:
    """A model from eval_decisions.ARMS; one chat call per planner decision."""

    name = ""

    def __init__(self, name: str) -> None:
        self.name = name
        self.call = ARMS[name][0]

    def reply(self, prompt, obs, policy, mask) -> str:
        # A provider error is retried with the shared backoff, never scored.
        return ask(self.name, prompt, "planner", ARMS[self.name][1])


def make_arm(name: str, key: str):
    if name == "random":
        return RandomArm(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    if name in ARMS:
        return ModelArm(name)
    raise SystemExit(f"unknown arm {name!r}: random or one of {sorted(ARMS)}")


# -- episode policy: planner arm + scripted executor --------------------------

class EpisodePolicy(LLMPolicy):
    """The arm plans; the executor is scripted, battles go to rule_battle."""

    def __init__(self, arm, mask: Mask | None, limit: int) -> None:
        super().__init__(arm.name, "", arm.name)
        self.arm = arm
        self.mask = mask
        self.limit = limit
        self.runner: Runner | None = None
        self.decisions: list[dict] = []

    def attach(self, runner: Runner) -> None:
        self.runner = runner

    def _render_prompt(self, obs) -> str:
        if self.mask is None:
            return self.planner_prompt
        return self.mask.observation(obs).render_planner(
            self.planner_trigger).text

    def _context(self, obs) -> dict:
        return dict(prompt=str(self._render_prompt(obs)),
                    points=list(obs.point_items or []),
                    named=set(obs.named or []),
                    failed=set(getattr(self, "failed_targets", set())),
                    done=dict(getattr(self, "done_labels", {}) or {}),
                    exhausted=dict(getattr(self, "exhausted_targets", {}) or {}),
                    objective=dict(getattr(self, "objective_context", {}) or {}))

    def plan(self, obs):
        self.rejected = ""
        self.last_raw = ""
        started = time.monotonic()
        context = self._context(obs)
        prompt = context.pop("prompt")
        reply = self.arm.reply(prompt, obs, self, self.mask)
        self.last_raw = reply
        mapped = self.mask.unmask_reply(reply) if self.mask is not None else reply
        spec, error = validate_planner_reply(
            mapped, points=context["points"], named=context["named"],
            failed=context["failed"], done=context["done"],
            exhausted=context["exhausted"],
            call_line_hint=getattr(self, "call_line_hint", False),
            **context["objective"])
        repaired = False
        if error is not None:
            # One repair with the harness's error, as the live harness does.
            shown = self.mask.rename(error) if self.mask is not None else error
            retry = (f"{prompt}\n\n== REJECTED ==\n{shown}\n"
                     "Reply again in the reply format above. Fix only what "
                     "the error names.")
            second = self.arm.reply(retry, obs, self, self.mask)
            mapped = (self.mask.unmask_reply(second)
                      if self.mask is not None else second)
            spec, error = validate_planner_reply(
                mapped, points=context["points"], named=context["named"],
                failed=context["failed"], done=context["done"],
                exhausted=context["exhausted"],
            call_line_hint=getattr(self, "call_line_hint", False),
            **context["objective"])
            repaired = True
        state = read_state(self.runner.emu)
        self.decisions.append({
            "index": len(self.decisions) + 1,
            "trigger": self.planner_trigger,
            "reply": reply,
            "reply_mapped": mapped,
            "label": (spec or {}).get("target", {}).get("label", ""),
            "valid": error is None,
            "error": error or "",
            "repaired": repaired,
            "map": state["map_name"],
            "position": [state["x"], state["y"]],
            "checkpoints": sorted(self.runner.checkpoint_hit),
            "seconds": round(time.monotonic() - started, 2),
        })
        if error is not None:
            self.rejected = error
            return None
        return spec

    def act(self, obs) -> ToolCall:
        situation = obs.situation
        runner = self.runner
        if situation == "free":
            target = runner.target if runner else None
            if target is not None and target.state == "open":
                tool = "talk_to" if target.kind in TALKED_KINDS else "go_to"
                return ToolCall(tool, [target.label])
            if "close_menu" in obs.tools:  # nothing to serve yet: no-op
                return ToolCall("close_menu", [])
            raise StopIteration("free with no target")
        if situation == "choice":
            # The question is on screen before the journal has it.
            shown = (read_state(runner.emu).get("text") or ""
                     if runner else latest_text(obs))
            nickname = "nickname" in shown.lower()
            return ToolCall("choose", ["no" if nickname else "yes"])
        if situation == "naming":
            return ToolCall("type_name", [NICKNAME])
        if situation in ("battle_menu", "battle_moves"):
            return rule_battle(self, obs) or ToolCall("fight", [1])
        for tool in MENU_TOOLS:
            if tool in obs.tools:
                return ToolCall(tool, [])
        if "advance" in obs.tools:
            return ToolCall("advance", [])
        raise StopIteration(f"nothing to do in {situation}")


class EpisodeRunner(Runner):
    """Stops after the arm's decision limit, or the safety caps."""

    def _should_stop(self) -> bool:
        if len(self.policy.decisions) >= self.policy.limit:
            self.stop_reason = "planner decisions"
            return True
        return super()._should_stop()


# -- one episode --------------------------------------------------------------

def episode_name(start: Start, offset: int, variant: str) -> str:
    return f"{start.name}_{variant}_off{offset}"


def jobs(only: str = "") -> list[dict]:
    made = []
    for start in STARTS:
        for offset in OFFSETS:
            for variant in VARIANTS:
                name = episode_name(start, offset, variant)
                if only and only not in name:
                    continue
                made.append({"start": start, "offset": offset,
                             "variant": variant, "name": name})
    return made


def run_episode(job: dict, arm_name: str, decisions: int = DECISIONS,
                write: bool = True) -> dict:
    start: Start = job["start"]
    key = f"{arm_name}:{job['name']}"
    arm = make_arm(arm_name, key)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy = EpisodePolicy(arm, None, decisions)
    runner = EpisodeRunner(emu, policy, config())
    policy.attach(runner)
    started_at = time.monotonic()
    error = ""
    try:
        if start.kind == "snap":
            runner.load_memory(ROOT / start.where)
            # Begin a new plan from this moment: the logged run's target is
            # not the arm's. Harness knowledge (world, journal, checkpoints)
            # is kept.
            runner.target = None
            runner.plan = None
            runner.plan_queue = []
            runner.pending_triggers = []
            runner.pending_trigger_step = None
            runner.started = False
        else:
            runner.load_start(start.where)
        first_step = runner.step
        if job["offset"]:
            emu.step(job["offset"])
        if job["variant"] == "masked":
            policy.mask = Mask.for_state(MASK_SEED, read_state(emu))
        runner.config.max_steps = runner.step + MAX_STEPS
        baseline = sorted(runner.checkpoint_hit)
        summary = runner.run()
    except Exception as exc:  # noqa: BLE001 - recorded as the stop cause
        error = f"{type(exc).__name__}: {exc}"
        summary = runner.summary()
        first_step = locals().get("first_step", runner.step)
        baseline = locals().get("baseline", sorted(runner.checkpoint_hit))
    final = [name for name in CHECKPOINTS if summary["checkpoints"].get(name)]
    new = [name for name in final if name not in baseline]
    milestones = [name for name in ("H1", "H2", "H3", "H4", "H5")
                  if summary["checkpoints"].get(name)]
    after = [name for name in (*CHECKPOINTS, *MILESTONES)
             if summary["checkpoints"].get(name)]
    for decision in reversed(policy.decisions):
        decision["checkpoints_after"] = after
        after = decision["checkpoints"]
    record = {
        "arm": arm_name,
        "episode": job["name"],
        "start": start.name,
        "source": start.source,
        "start_kind": start.kind,
        "offset": job["offset"],
        "variant": job["variant"],
        "mask_seed": MASK_SEED if job["variant"] == "masked" else None,
        "decisions_limit": decisions,
        "decision_count": len(policy.decisions),
        "decisions": policy.decisions,
        "baseline_checkpoints": baseline,
        "final_checkpoints": final,
        "new_checkpoints": new,
        "highest": summary["checkpoints"].get("highest", "-"),
        "milestones": milestones,
        "final_map": summary["final_map"],
        "final_position": summary["final_position"],
        "steps": summary["steps"] - first_step,
        "stop_cause": summary["stop_reason"],
        "target_fixes": runner.config.target_fixes,
        **eval_switches.header(),
        "scored": not error,
        "error": error,
        "commit": runner.harness_commit,
        "seconds": round(time.monotonic() - started_at, 1),
    }
    if write:
        folder = OUT / arm_name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{job['name']}.json").write_text(
            json.dumps(record, indent=2))
    return record


def provider_failed(path: Path) -> bool:
    """An episode cut short by the provider: unscored, so play it again."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return True
    return not record.get("scored") and "ProviderFailed" in str(record.get("error"))


def play(arm: str, workers: int, only: str = "") -> None:
    todo = [job for job in jobs(only)
            if not (OUT / arm / f"{job['name']}.json").exists()
            or provider_failed(OUT / arm / f"{job['name']}.json")]
    print(f"{arm}: {len(todo)} episodes to play with {workers} worker(s)",
          flush=True)
    if not todo:
        return
    with cf.ThreadPoolExecutor(max(1, workers)) as pool:
        futures = {pool.submit(run_episode, job, arm): job for job in todo}
        for done, future in enumerate(cf.as_completed(futures), 1):
            job = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001 - keep the rest running
                print(f"[{done}/{len(todo)}] {job['name']} FAILED {exc!r}",
                      flush=True)
                continue
            print(f"[{done}/{len(todo)}] {job['name']}: "
                  f"{record['stop_cause']} new {record['new_checkpoints']} "
                  f"highest {record['highest']} {record['seconds']}s",
                  flush=True)


# -- report -------------------------------------------------------------------

def rank(checkpoint: str) -> int:
    return int(checkpoint[1:]) if checkpoint.startswith("C") else -1


def bootstrap_ci(values: list[float], resamples: int = RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """95% percentile CI of the mean, resampling episodes with replacement."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def cell(values: list[float], digits: int = 2) -> str:
    if not values:
        return "-"
    low, high = bootstrap_ci(values)
    return (f"{statistics.mean(values):.{digits}f} "
            f"[{low:.{digits}f}-{high:.{digits}f}] n={len(values)}")


def load_episodes(arm: str) -> list[dict]:
    folder = OUT / arm
    if not folder.exists():
        return []
    return [json.loads(path.read_text())
            for path in sorted(folder.glob("*.json"))]


def paired(first: list[dict], second: list[dict], metric) -> str:
    """95% bootstrap CI of the paired difference, episode by episode."""
    one = {episode["episode"]: episode for episode in first}
    two = {episode["episode"]: episode for episode in second}
    keys = sorted(set(one) & set(two))
    if not keys:
        return "- (no shared episodes)"
    diffs = [metric(one[key]) - metric(two[key]) for key in keys]
    return cell(diffs)


def new_count(episode: dict) -> float:
    return float(len(episode["new_checkpoints"]))


def highest_rank(episode: dict) -> float:
    return float(rank(episode["highest"]))


def report(arms: list[str]) -> None:
    loaded = {}
    for arm in arms:
        episodes = load_episodes(arm)
        switches, kept = eval_switches.dominant(episodes)
        eval_switches.note_mixed(episodes, switches, f"{arm} episodes")
        loaded[arm] = kept
        episodes = kept
        if not episodes:
            print(f"{arm}: no episodes in {OUT / arm}")
            continue
        scored = [episode for episode in episodes if episode["scored"]]
        dropped = [episode for episode in episodes if not episode["scored"]]
        counts = [float(len(episode["new_checkpoints"]))
                  for episode in scored]
        highest = [float(rank(episode["highest"])) for episode in scored]
        invalid = sum(not decision["valid"]
                      for episode in scored
                      for decision in episode["decisions"])
        calls = sum(len(episode["decisions"]) for episode in scored)
        stops = Counter(episode["stop_cause"] for episode in episodes)
        commits = Counter(episode["commit"] for episode in episodes)
        print(f"\n{arm}: {len(scored)} episodes scored"
              f"{f', {len(dropped)} dropped' if dropped else ''}"
              f"  commit {', '.join(commits)}"
              f"  switches {eval_switches.describe(eval_switches.dominant(episodes)[0])}")
        print(f"  new checkpoints  {cell(counts)}")
        print(f"  highest          {cell(highest, 1)}"
              f"  median C{statistics.median(highest):.0f}"
              if highest else "  highest          -")
        print(f"  invalid replies  {invalid}/{calls}"
              f"  ({invalid / calls:.1%})" if calls else "  invalid replies  -")
        print(f"  stop causes      {dict(stops)}")
        provider = [e for e in dropped if "ProviderFailed" in (e["error"] or "")]
        print(f"  provider errors  {len(provider)} episodes dropped unscored"
              if provider else "  provider errors  0")
        if dropped:
            print(f"  dropped          {[(e['episode'], e['error'][:60]) for e in dropped]}")
        for variant in VARIANTS:
            rows = [episode for episode in scored
                    if episode["variant"] == variant]
            print(f"  {variant:7} {cell([float(len(e['new_checkpoints'])) for e in rows])}"
                  f"  highest {cell([float(rank(e['highest'])) for e in rows], 1)}")
        for start in STARTS:
            rows = [episode for episode in scored
                    if episode["start"] == start.name]
            print(f"  {start.name:9} {cell([float(len(e['new_checkpoints'])) for e in rows])}"
                  f"  highest {cell([float(rank(e['highest'])) for e in rows], 1)}")
    for index, first in enumerate(arms):
        for second in arms[index + 1:]:
            if not loaded.get(first) or not loaded.get(second):
                continue
            if not eval_switches.same(loaded[first][0], loaded[second][0]):
                print(f"\npaired {first} - {second}: skipped, the arms ran "
                      "with different switches")
                continue
            print(f"\npaired {first} - {second}: "
                  f"new checkpoints {paired(loaded[first], loaded[second], new_count)}"
                  f"  highest {paired(loaded[first], loaded[second], highest_rank)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("play")
    run.add_argument("arm")
    run.add_argument("workers", nargs="?", type=int, default=1)
    run.add_argument("--only", default="", help="substring of an episode name")
    show = sub.add_parser("report")
    show.add_argument("arms", nargs="*")
    args = parser.parse_args()
    if args.command == "play":
        play(args.arm, args.workers, args.only)
    else:
        report(args.arms or ["random", "subq"])


if __name__ == "__main__":
    main()
