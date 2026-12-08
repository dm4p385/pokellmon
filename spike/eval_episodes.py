"""E3: synthetic episode eval on held-out worlds (docs/eval-v3.md).

    play ARM SEED_RANGE [WORKERS]   one episode per world, one file per world
    report                          per-arm table, paired differences

An episode is ``gen_sft_planner.play_seed``'s loop (SimRunner, the scripted
executor, ``rule_battle`` in battle, the same prompt) with the arm as the
planner and no answer key and no veto (``key_decisions=False``): the arm's
plan is carried out as given. 60 planner decisions or 1500 runner steps, or
the badge, a whiteout or a refusal. An invalid reply gets the harness's one
repair retry, as in the live harness; a second invalid reply leaves that
decision with no target and counts as invalid.

Arms:

- ``random``: uniform over the CHECKLIST labels the harness would accept,
  seeded per world and decision (``Random(seed * 1000003 + decision)``).
- ``explorer``: the first not-done label in this order: person, sign, door
  not entered, edge not crossed, unseen area; ties by label.
- ``oracle``: the quest's exact scores, ``sim_play_check``'s planner
  (``WorldPlanner``): best score, ties by label, and it stops when no label
  beats staying put.
- ``subq``: the SubQ model arm of ``eval_decisions.ARMS``. ``qwen`` needs the
  Modal endpoint and is run by the parent, not here.

Seeds are held out for evaluation: 900000-999999 only
(``worldgen.EVAL_SEEDS``). ``gen_sft_planner.parse_seeds`` refuses them for
training on purpose, and this file refuses every other seed.

Output (git-ignored): ``states/eval/episodes/<arm>/<seed>.jsonl``, one line
per planner decision then one world line; written to ``.tmp`` and renamed,
so a finished world is kept and a rerun skips it.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

import gen_sft_planner as gen  # noqa: E402
from eval_decisions import ARMS, first_label  # noqa: E402

from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.worldgen import EVAL_SEEDS, generate_world  # noqa: E402

OUT = ROOT / "states" / "eval" / "episodes"
# E3's caps: 60 planner decisions, and gen_sft_planner.MAX_STEPS (1500)
# runner steps, set by play_seed's sim_config.
MAX_DECISIONS = 60
# What the explorer tries first: the CHECKLIST kind order of docs/eval-v3.md.
KIND_RANK = {"npc": 0, "sign": 1, "door": 2, "exit": 3, "region": 4}
# Bootstrap over worlds: 10,000 resamples, seed 0 (docs/eval-v3.md). The
# interval is the 2.5% and 97.5% quantiles of the resampled means.
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0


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


class ExplorerArm(QueuedArm):
    name = "explorer"

    def prepare(self, teacher: "EpisodeTeacher") -> None:
        game = teacher.game
        world = teacher.runner.world  # the harness's memory, not SimWorld
        order = []
        for item in accepted_points(teacher):
            kind, label = item["kind"], item["label"]
            if kind == "door" and world.entered_key(game.key, label):
                continue
            if kind == "exit" and world.crossed_key(game.key, label):
                continue
            order.append((KIND_RANK.get(kind, 9), label))
        self.queue = deque(label for _, label in sorted(order))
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
        best = max((teacher.quest_scores or {}).values(),
                   default=teacher.quest_stay)
        if best <= teacher.quest_stay:
            raise StopIteration
        label = min(label for label, score in teacher.quest_scores.items()
                    if score == best)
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
        return self.call(prompt, role, self.thinking)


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


# -- the planner ---------------------------------------------------------------

class EpisodeTeacher(gen.Teacher):
    """gen_sft_planner.Teacher with an arm as its reply source.

    ``Teacher.plan`` already computes what an oracle needs (the quest's exact
    scores and the value of staying put) and ``LLMPolicy.plan`` already does
    the harness's own validation and one repair retry; this class only hands
    the arm the planner's observation and lets it prepare its replies.
    """

    def __init__(self, game, call) -> None:
        super().__init__(game, call)
        self.arm: Arm = call
        self.arm.teacher = self
        self.obs = None
        self.decision_index = -1

    def plan(self, obs):
        self.obs = obs
        self.decision_index += 1
        return super().plan(obs)

    def _llm_plan(self, obs):
        if isinstance(self.arm, OracleArm):
            return self.arm.plan(self, obs)
        self.arm.prepare(self)
        return LLMPolicy.plan(self, obs)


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
    if stop.startswith("stopped: max steps"):
        return "step cap"
    if stop.startswith("stopped:"):
        return "exhausted"
    if stop.startswith("provider error"):
        return "provider error"
    return stop


def e3_records(rows: list[dict], arm: str, seed: int) -> list[dict]:
    """One world's play_seed rows as E3 rows: per decision the reply, label,
    valid flag and quest progress, then the world summary."""
    chain = len(generate_world(seed, battle_gates=gen.world_setting(seed))
                .quest.steps)
    end = next((row for row in rows if row.get("kind") == "world"), {})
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
        })
    stop = end.get("stop", "error")
    records.append({
        "kind": "world", "arm": arm, "seed": seed,
        "battle_gates": gen.world_setting(seed),
        "stop": stop, "stop_cause": stop_cause(stop),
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
             max_decisions: int = MAX_DECISIONS, log=print) -> dict:
    """Play one world with ``arm`` and write its E3 file; kept on rerun."""
    folder = Path(out_dir) / arm.name
    final = folder / f"{seed}.jsonl"
    if final.exists():
        return {"seed": seed, "stop": "kept (file exists)"}
    staging = Path(tempfile.mkdtemp(prefix=f"e3_{arm.name}_{seed}_"))
    try:
        summary = gen.play_seed(seed, call=arm, max_decisions=max_decisions,
                                out_dir=staging, log=log, key_decisions=False,
                                teacher_class=EpisodeTeacher)
        produced = staging / f"{seed}.jsonl"
        if not produced.exists():
            # A provider failure: nothing scored, replayed on the next run.
            return summary
        rows = [json.loads(line) for line in produced.read_text().splitlines()]
        records = e3_records(rows, arm.name, seed)
        folder.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(final) + ".tmp")
        tmp.write_text("".join(json.dumps(row) + "\n" for row in records))
        tmp.rename(final)
        return summary
    finally:
        shutil.rmtree(staging, ignore_errors=True)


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


def _play_job(arm_name: str, seed: int) -> dict:
    log_path = OUT / arm_name / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        def log(line: str) -> None:
            handle.write(line + "\n")
            handle.flush()
        try:
            return play_one(make_arm(arm_name), seed, log=log)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


def play(arm_name: str, seeds: list[int], workers: int) -> None:
    todo = [seed for seed in seeds
            if not (OUT / arm_name / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"{workers} workers", flush=True)
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_play_job, arm_name, seed): seed
                   for seed in todo}
        for future in cf.as_completed(futures):
            result = future.result()
            print(f"seed {futures[future]}: {result.get('stop')} decisions "
                  f"{result.get('decisions')} {result.get('seconds')} s",
                  flush=True)


# -- report --------------------------------------------------------------------

def load_arm(name: str) -> dict[int, dict]:
    worlds = {}
    for path in sorted((OUT / name).glob("*.jsonl")):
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


def progress_after(entry: dict, count: int) -> float:
    """Progress fraction after ``count`` decisions (final if it ended first)."""
    decisions = entry["decisions"]
    chain = entry["world"]["chain_length"]
    if len(decisions) > count and chain:
        return decisions[count]["quest_progress"] / chain
    return entry["world"]["progress_fraction"]


def steps_after(entry: dict, count: int) -> int:
    decisions = entry["decisions"]
    return (decisions[count]["step"] if len(decisions) > count
            else entry["world"]["steps"])


def arm_row(name: str, worlds: dict[int, dict]) -> str:
    fractions = [entry["world"]["progress_fraction"]
                 for entry in worlds.values()]
    value, low, high = bootstrap_ci(fractions)
    decisions = [row for entry in worlds.values()
                 for row in entry["decisions"]]
    invalid = sum(not row["valid"] for row in decisions)
    badges = mean(entry["world"]["badge"] for entry in worlds.values())
    return (f"{name:9} {len(worlds):3}  {value:.3f} [{low:.3f}, {high:.3f}]"
            f"  {badges:.2f}  {mean(progress_after(e, 20) for e in worlds.values()):.2f}"
            f"  {mean(progress_after(e, 40) for e in worlds.values()):.2f}"
            f"  {mean(steps_after(e, 20) for e in worlds.values()):5.0f}"
            f"  {mean(steps_after(e, 40) for e in worlds.values()):5.0f}"
            f"  {invalid / len(decisions) if decisions else 0:.2f}"
            f"  {len(decisions):5}")


def report() -> None:
    names = sorted(path.name for path in OUT.glob("*")
                   if path.is_dir() and any(path.glob("*.jsonl")))
    loaded = {name: load_arm(name) for name in names}
    print("E3 episodes: mean quest progress fraction over worlds, 95% "
          "bootstrap CI (10,000 resamples, seed 0)")
    print(f"{'arm':9} {'n':>3}  progress             badge  p@20  p@40"
          f"  s@20   s@40  inval  decs")
    for name, worlds in loaded.items():
        print(arm_row(name, worlds))
    for name, worlds in loaded.items():
        stops = Counter(entry["world"]["stop_cause"]
                        for entry in worlds.values())
        print(f"  {name} stops: {dict(stops.most_common())}")
    print("paired difference in progress fraction (95% bootstrap CI over "
          "the shared worlds):")
    for name in loaded:
        for base in ("random", "explorer"):
            if name == base or base not in loaded:
                continue
            seeds = sorted(set(loaded[name]) & set(loaded[base]))
            diffs = [loaded[name][seed]["world"]["progress_fraction"]
                     - loaded[base][seed]["world"]["progress_fraction"]
                     for seed in seeds]
            value, low, high = bootstrap_ci(diffs)
            print(f"  {name} - {base}: {value:+.3f} [{low:+.3f}, "
                  f"{high:+.3f}] n={len(seeds)}")


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "play":
        play(sys.argv[2], parse_seeds(sys.argv[3]),
             int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif command == "report":
        report()
    else:
        raise SystemExit(f"unknown command {command!r}: play or report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
