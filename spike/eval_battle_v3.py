"""Battle decision eval v3 (E1 of docs/eval-v3.md): real FireRed battle
moments, 40 paired offsets per action, scored by the pre-registered rules.

Every distinct battle snapshot of ``states/tables/*/battle`` (deduplicated as
in eval battle v2) has each offered action forced at 40 idle-frame offsets
(0, 3, ..., 117), and the battle is finished with ``oracle.rule_battle``. A
draw records the outcome, the turns and the fought-HP fraction: the HP left of
the party mons that were on the field, over their HP at the decision (not their
max HP after a level-up), capped at 1. The best action is battle key v2's rank
(most wins, then fought-HP on won draws, then fewest turns, then fewest losses,
then menu order). An action is wrong when its win rate is at least 10 points
below the best's and an exact one-sided sign test on the discordant draws
rejects at 0.05, or when both win at least half their draws, its fought-HP on
draws both won is at least 0.15 below the best's, and the paired sign test on
those draws rejects at 0.05. A state is informative when some action is wrong.

  time RUN:STEP|INDEX    one state at the 40 offsets: seconds per draw and the
                         distinct (outcome, fought-HP, turns) traces per action.
                         Stops (exit 1) if an action has fewer than 10.
  rollout [WORKERS]      every distinct state, every action, 40 offsets,
                         resumable -> states/eval/battle_v3/rollouts_*.jsonl
  build                  apply the E1 rules -> states/eval/battle_v3_points.jsonl
  run ARM N [WORKERS]    new replies for ARM (qwen, qwen_think, deepseek, subq),
                         importing the stored v2 replies when the prompt is
                         byte-identical -> states/eval/battle_v3_results_ARM.jsonl
  report                 per arm and calibration arm: score with n and a 95%
                         bootstrap CI over states, and the paired difference
                         against always fight(1).

The v2 outcome files under states/tables/*/battle are only ever read.

    .venv/bin/python spike/eval_battle_v3.py time deepseek_flash_v031_newgame_seed1:191
    .venv/bin/python spike/eval_battle_v3.py rollout 3
    .venv/bin/python spike/eval_battle_v3.py build
    .venv/bin/python spike/eval_battle_v3.py run subq 2 3
    .venv/bin/python spike/eval_battle_v3.py report
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from eval_battle_v2 import action_of  # noqa: E402
from eval_decisions import ARMS, OUT  # noqa: E402
from eval_v2 import SEEN_MAPS  # noqa: E402
from gen_sft_battle import rank_of, score_draws  # noqa: E402
from outcome_table import (ROM, STATES, TABLES, BATTLE_MAX_STEPS,  # noqa: E402
                           BATTLE_SITUATIONS, BattleRunner, CaptureAct,
                           Captured, Emu, ForcedAction, ForcedLabel,
                           battle_actions, battle_prompt, replay_config)
from pokellmon.oracle import rule_battle  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.progress import OUTCOME_WORDS  # noqa: E402
from pokellmon.runner import Runner  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

V3 = OUT / "battle_v3"
POINTS = OUT / "battle_v3_points.jsonl"
V2_POINTS = OUT / "battle_v2_points.jsonl"
OFFSETS = tuple(range(0, 120, 3))  # 40 idle-frame offsets: 0, 3, ..., 117
DRAWS = len(OFFSETS)
MIN_TRACES = 10      # E1: fewer than 10 distinct traces on one action stops
WIN_GAP = 0.10       # E1 wrong by wins: win-rate gap, in fraction
HP_GAP = 0.15        # E1 wrong by HP: fought-HP gap
ALPHA = 0.05         # one-sided, exact sign tests, no correction
RESAMPLES = 10_000
BOOT_SEED = 0
BATTLE_TOOLS = ("fight", "switch", "use_item", "run")
MENU_GROUP = {"fight": 0, "item": 1, "switch": 2, "run": 3}


# -- small helpers ------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    """Complete JSON lines; a torn last line from a killed writer is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def commit() -> str:
    """The git commit the data is made at (``-dirty`` when the tree has
    uncommitted code), recorded in every output file."""
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def stem_of(meta: dict) -> Path:
    return Path(meta["folder"]) / f"step_{meta['step']}"


def owner_states() -> list[dict]:
    """Every distinct battle moment, deduplicated as in v2: the same map, menu,
    active mon (species, level, HP, moves with PP), enemy, party HP, bag and
    trainer flag. The first run in name order owns it."""
    owners: dict[str, dict] = {}
    for path in sorted(TABLES.glob("*/battle/step_*_meta.json")):
        meta = json.loads(path.read_text()) | {"folder": str(path.parent)}
        owners.setdefault(meta["key"], meta)
    return list(owners.values())


def load_actions(emu: Emu, meta: dict) -> tuple[dict, list[str]]:
    """The snapshot's state and the actions its open menu offers."""
    runner = Runner(emu, ForcedLabel(""), replay_config(0))
    runner.load_memory(stem_of(meta))
    state = read_state(emu)
    return state, battle_actions(state, meta["trainer"])


def battle_observation(emu: Emu, stem: Path):
    runner = Runner(emu, CaptureAct(""), replay_config(0))
    runner.load_memory(stem)
    try:
        runner._step_once()
    except Captured as caught:
        return caught.args[0]
    raise ValueError(f"{stem.name}: no executor call at this step")


def active_index(party: list[dict], player: dict | None) -> int | None:
    """The party index of the mon on the field, by the same fields the live
    tools match on. None when the party cannot be matched."""
    if not player:
        return None
    exact = [index for index, mon in enumerate(party)
             if (mon["species"], mon["level"], mon["hp"], mon["max_hp"])
             == (player["species"], player["level"], player["hp"],
                 player["max_hp"])]
    if exact:
        return exact[0]
    same = [index for index, mon in enumerate(party)
            if (mon["species"], mon["level"], mon["max_hp"])
            == (player["species"], player["level"], player["max_hp"])]
    return same[0] if same else None


# -- rolling out --------------------------------------------------------------

class ForcedActionV3(ForcedAction):
    """One battle call at the first battle menu, the oracle's move choice
    after it, and the set of party mons that were on the field."""

    def __init__(self, action: str) -> None:
        super().__init__(action)
        self.fought: set[int] = set()
        self.unknown_active = 0

    def act(self, obs):
        state = read_state(self.runner.emu)
        player = (state.get("battle") or {}).get("player")
        if state.get("in_battle") and player is not None:
            index = active_index(state["party"], player)
            if index is None:
                self.unknown_active += 1
            else:
                self.fought.add(index)
        if obs.situation == "party_menu" and state.get("in_battle"):
            # A faint opens the forced send-out screen: the battle only goes
            # on with a replacement. Anything else on that screen is closed.
            if player is None or player["hp"] <= 0:
                slot = next((number for number, mon in
                             enumerate(state["party"], 1) if mon["hp"] > 0),
                            None)
                if slot is not None:
                    self.fought.add(slot - 1)
                    return ToolCall("switch", [slot])
        return super().act(obs)


from pokellmon.output import ToolCall  # noqa: E402  (used by ForcedActionV3)


def battle_draw(emu: Emu, stem: Path, action: str, offset: int,
                tmp: Path) -> dict:
    """Force ``action`` after ``offset`` idle frames, play the battle out and
    record the draw. Nothing carries over but the emulator."""
    policy = ForcedActionV3(action)
    log = tmp / (f"{stem.parent.parent.name}_{stem.name}_"
                 f"{action.replace(':', '_')}_{offset}.jsonl")
    log.unlink(missing_ok=True)
    runner = BattleRunner(emu, policy, replay_config(0), log_path=log,
                          manifest_path=log.with_suffix(".manifest.json"))
    policy.runner = runner
    runner.load_memory(stem)
    decision = read_state(emu)
    if offset:
        emu.step(offset)
    runner.config.max_steps = runner.step + BATTLE_MAX_STEPS
    runner.run()
    state = read_state(emu)
    ended = runner.stop_reason == "battle ended"
    outcome = (OUTCOME_WORDS.get(state["battle_outcome"], "unknown")
               if ended else "unfinished")
    fought = sorted(index for index in policy.fought
                    if index < len(decision["party"]))
    base = sum(decision["party"][index]["hp"] for index in fought)
    left = sum(state["party"][index]["hp"] for index in fought
               if index < len(state["party"]))
    if outcome == "lost":
        # A blackout warps to a Pokemon Center and heals the party before the
        # runner stops; the mons that fought fainted, so their HP left is 0.
        left = 0
    log.unlink(missing_ok=True)
    log.with_suffix(".manifest.json").unlink(missing_ok=True)
    return {
        "offset": offset, "outcome": outcome, "turns": policy.turns,
        "fought": fought,
        "fought_hp": round(min(1.0, left / base) if base else 0.0, 6),
        "fought_hp_base": base, "fought_hp_left": left,
        "invalid": policy.invalid, "unfinished": not ended,
        "active_unknown": policy.unknown_active,
        "map": state["map_name"],
        "party_wiped": all(mon["hp"] <= 0 for mon in state["party"]),
    }


def _roll_draws(emu: Emu, stem: Path, action: str, tmp: Path) -> list[dict]:
    draws = []
    for offset in OFFSETS:
        for attempt in range(2):
            try:
                draws.append(battle_draw(emu, stem, action, offset, tmp))
                break
            except Exception as exc:  # noqa: BLE001 - a draw, not the run
                if attempt:
                    draws.append({"offset": offset, "outcome": "unfinished",
                                  "turns": 0, "fought": [], "fought_hp": 0.0,
                                  "invalid": "", "unfinished": True,
                                  "error": f"{type(exc).__name__}: {exc}"[:300]})
    return draws


def trace(draw: dict) -> tuple:
    return (draw["outcome"], draw["fought_hp"], draw["turns"])


# -- the E1 rules -------------------------------------------------------------

def won(draw: dict) -> bool:
    return draw["outcome"] in ("won", "caught")


def sign_test(ahead: int, behind: int) -> float:
    """Exact one-sided p that the action is not worse: among the discordant
    draws, P(X <= ahead) with X ~ Binomial(ahead + behind, 0.5)."""
    total = ahead + behind
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(ahead + 1))
    return tail / 2 ** total


def wrong_by_wins(draws: list[dict], best: list[dict]) -> bool:
    rate = sum(map(won, draws)) / len(draws)
    best_rate = sum(map(won, best)) / len(best)
    if best_rate - rate < WIN_GAP - 1e-12:
        return False
    action_only = sum(1 for mine, theirs in zip(draws, best)
                      if won(mine) and not won(theirs))
    best_only = sum(1 for mine, theirs in zip(draws, best)
                    if won(theirs) and not won(mine))
    return sign_test(action_only, best_only) < ALPHA


def wrong_by_hp(draws: list[dict], best: list[dict]) -> bool:
    if sum(map(won, draws)) * 2 < len(draws):
        return False
    if sum(map(won, best)) * 2 < len(best):
        return False
    common = [(mine, theirs) for mine, theirs in zip(draws, best)
              if won(mine) and won(theirs)]
    if not common:
        return False
    mean = sum(d["fought_hp"] for d, _ in common) / len(common)
    best_mean = sum(d["fought_hp"] for _, d in common) / len(common)
    if best_mean - mean < HP_GAP - 1e-12:
        return False
    better = sum(d["fought_hp"] > b["fought_hp"] for d, b in common)
    worse = sum(d["fought_hp"] < b["fought_hp"] for d, b in common)
    return sign_test(better, worse) < ALPHA


def menu_order(actions: list[str]) -> dict[str, int]:
    """The battle menu's own order: moves, items, switches, run."""
    def key(action: str) -> tuple:
        name, _, argument = action.partition(":")
        return (MENU_GROUP.get(name, 4),
                int(argument) if argument.isdigit() else 0)
    return {action: position
            for position, action in enumerate(sorted(actions, key=key))}


def judge(actions: list[str], draws: dict[str, list[dict]]) -> dict:
    """Best action by battle key v2's rank, per-action stats and the wrong set
    of E1. The best action is never wrong by construction."""
    stats = {action: score_draws(draws[action]) for action in actions}
    positions = menu_order(actions)
    best = max(actions, key=lambda a: rank_of(stats[a], positions[a]))
    wrong = sorted(action for action in actions if action != best
                   and (wrong_by_wins(draws[action], draws[best])
                        or wrong_by_hp(draws[action], draws[best])))
    return {"best": best, "rank": sorted(actions, key=lambda a: rank_of(
        stats[a], positions[a]), reverse=True), "stats": stats, "wrong": wrong}


# -- rollout ------------------------------------------------------------------

WORKER: dict = {}


def _worker_init(rom: str, states_dir: str, v3_dir: str, commit_hash: str,
                 count: int) -> None:
    slot = mp.current_process()._identity[0] - 1
    WORKER["emu"] = Emu(rom, load_save=True, states_dir=states_dir,
                       strict=True)
    WORKER["shard"] = Path(v3_dir) / f"rollouts_{slot}of{count}.jsonl"
    WORKER["tmp"] = Path(v3_dir) / "tmp"
    WORKER["tmp"].mkdir(parents=True, exist_ok=True)
    WORKER["commit"] = commit_hash


def _rollout_job(job: tuple[dict, str]) -> tuple:
    meta, action = job
    stem = stem_of(meta)
    started = time.monotonic()
    draws = _roll_draws(WORKER["emu"], stem, action, WORKER["tmp"])
    row = {"run": meta["run"], "step": meta["step"], "key": meta["key"],
           "action": action, "offsets": list(OFFSETS),
           "commit": WORKER["commit"], "draws": draws}
    with WORKER["shard"].open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    return (meta["run"], meta["step"], action, time.monotonic() - started,
            len({trace(draw) for draw in draws}))


def repair_shards(v3_dir: Path) -> int:
    """Drop torn or malformed lines before workers append to the shards."""
    fixed = 0
    for path in sorted(v3_dir.glob("rollouts_*.jsonl")):
        text = path.read_text()
        lines = text.splitlines()
        good = []
        for line in lines:
            try:
                json.loads(line)
                good.append(line)
            except ValueError:
                pass
        if len(good) != len(lines) or (text and not text.endswith("\n")):
            path.write_text("".join(line + "\n" for line in good))
            fixed += 1
    return fixed


def rollout(workers: int, limit: int | None = None) -> None:
    V3.mkdir(parents=True, exist_ok=True)
    repair_shards(V3)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    states = owner_states()
    if limit is not None:
        states = states[:limit]
    jobs = []
    for meta in states:
        _, actions = load_actions(emu, meta)
        jobs += [(meta, action) for action in actions]
    done = {(row["run"], row["step"], row["action"])
            for path in V3.glob("rollouts_*.jsonl")
            for row in read_jsonl(path) if len(row.get("draws", [])) == DRAWS}
    todo = [job for job in jobs if (job[0]["run"], job[0]["step"],
                                    job[1]) not in done]
    print(f"{len(states)} states, {len(jobs)} action rollouts, "
          f"{len(jobs) - len(todo)} done, {len(todo)} to do with "
          f"{workers} workers", flush=True)
    if not todo:
        return
    hash_ = commit()
    started = time.monotonic()
    context = mp.get_context("spawn")
    with context.Pool(workers, initializer=_worker_init,
                      initargs=(str(ROM), str(STATES), str(V3), hash_,
                                workers)) as pool:
        for index, result in enumerate(pool.imap_unordered(_rollout_job, todo),
                                      1):
            run, step, action, seconds, traces = result
            elapsed = time.monotonic() - started
            eta = elapsed / index * (len(todo) - index)
            print(f"{index}/{len(todo)} {run}:{step} {action:12} "
                  f"{seconds:5.1f}s traces {traces:2} elapsed "
                  f"{elapsed / 60:5.1f}m eta {eta / 60:5.1f}m", flush=True)


# -- time ---------------------------------------------------------------------

def resolve_state(emu: Emu, state_id: str) -> dict:
    states = owner_states()
    if state_id.isdigit():
        return states[int(state_id)]
    run, _, step = state_id.partition(":")
    for meta in states:
        if meta["run"] == run and str(meta["step"]) == step:
            return meta
    raise SystemExit(f"{state_id}: not a distinct battle state "
                     f"(use RUN:STEP or an index 0..{len(states) - 1})")


def time_state(state_id: str) -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    meta = resolve_state(emu, state_id)
    stem = stem_of(meta)
    _, actions = load_actions(emu, meta)
    tmp = V3 / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    print(f"{meta['run']}:{meta['step']} {meta['map']} "
          f"{'trainer' if meta['trainer'] else 'wild'} actions {actions}",
          flush=True)
    short = []
    for action in actions:
        started = time.monotonic()
        draws = _roll_draws(emu, stem, action, tmp)
        seconds = time.monotonic() - started
        traces = len({trace(draw) for draw in draws})
        outcomes = Counter(draw["outcome"] for draw in draws)
        print(f"{action:12} {seconds:6.1f}s {seconds / DRAWS:5.2f} s/draw  "
              f"distinct traces {traces:2}/{DRAWS}  {dict(outcomes)}",
              flush=True)
        if traces < MIN_TRACES:
            short.append((action, traces))
    if short:
        print(f"STOP: fewer than {MIN_TRACES} distinct traces on "
              f"{short}. E1 says the offsets are widened and the change noted "
              "in docs/eval-v3.md before any scoring; not done here.",
              flush=True)
        raise SystemExit(1)


# -- build --------------------------------------------------------------------

def v2_prompt_ids() -> dict[str, str]:
    return {point["prompt"]: point["id"]
            for point in read_jsonl(V2_POINTS)}


def rollout_rows() -> dict[tuple[str, int, str], dict]:
    rows = {}
    for path in sorted(V3.glob("rollouts_*.jsonl")):
        for row in read_jsonl(path):
            rows.setdefault((row["run"], row["step"], row["action"]), row)
    return rows


def build() -> None:
    V3.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    rolled = rollout_rows()
    prompts = v2_prompt_ids()
    hash_ = commit()
    points = []
    dropped = Counter()
    for meta in owner_states():
        stem = stem_of(meta)
        _, actions = load_actions(emu, meta)
        draws = {}
        for action in actions:
            row = rolled.get((meta["run"], meta["step"], action))
            if row is None or len(row["draws"]) != DRAWS:
                draws = {}
                break
            draws[action] = sorted(row["draws"], key=lambda d: d["offset"])
        if not draws:
            dropped["missing draws"] += 1
            continue
        if any(draw["invalid"] for ds in draws.values() for draw in ds):
            dropped["tool refused an offered action"] += 1
            continue
        if any(draw["unfinished"] for ds in draws.values() for draw in ds):
            dropped["unfinished draw"] += 1
            continue
        if len(draws) < 2:
            dropped["one legal action"] += 1
            continue
        judged = judge(actions, draws)
        if not judged["wrong"]:
            dropped["no action wrong"] += 1
            continue
        prompt = battle_prompt(emu, stem)
        pick = rule_battle(None, battle_observation(emu, stem))
        rule_pick = (None if pick is None else
                     f"{pick.name}:{pick.args[0]}" if pick.name == "fight"
                     else pick.name)
        points.append({
            "id": f"{meta['run']}:{meta['step']}", "map": meta["map"],
            "split": "seen" if meta["map"] in SEEN_MAPS else "held_out",
            "situation": meta["situation"], "trainer": meta["trainer"],
            "prompt": prompt, "v2_id": prompts.get(prompt),
            "actions": actions, "best": judged["best"],
            "rank": judged["rank"], "stats": judged["stats"],
            "wrong": judged["wrong"],
            "acceptable": sorted(set(actions) - set(judged["wrong"])),
            "rule_pick": rule_pick, "draws": DRAWS, "commit": hash_})
    POINTS.write_text("".join(json.dumps(point) + "\n" for point in points))
    trainer = Counter(point["trainer"] for point in points)
    print(f"{len(points)} points ({len(points) - trainer[True]} wild, "
          f"{trainer[True]} trainer); dropped {dict(dropped)} -> {POINTS}",
          flush=True)


# -- run ----------------------------------------------------------------------

def v2_replies(arm: str) -> dict[str, list[dict]]:
    rows = defaultdict(list)
    for row in read_jsonl(OUT / f"battle_v2_results_{arm}.jsonl"):
        if not row.get("error"):
            rows[row["id"]].append(row)
    return rows


def run(arm: str, samples: int, workers: int) -> None:
    call, thinking = ARMS[arm]
    points = read_jsonl(POINTS)
    if not points:
        raise SystemExit(f"{POINTS} is empty: run build first")
    path = OUT / f"battle_v3_results_{arm}.jsonl"
    hash_ = commit()
    existing = read_jsonl(path)
    imported = Counter((row["id"], row.get("v2_sample"))
                       for row in existing if row.get("imported_from"))
    have = Counter(row["id"] for row in existing if not row["error"])
    stored = v2_replies(arm)
    # Byte-identical prompts take the stored v2 replies, never a new call.
    with path.open("a") as handle:
        for point in points:
            v2_id = point.get("v2_id")
            if not v2_id or v2_id not in stored:
                continue
            for sample, row in enumerate(stored[v2_id][:samples]):
                if have[point["id"]] >= samples:
                    break
                if (point["id"], sample) in imported:
                    continue
                handle.write(json.dumps({
                    "id": point["id"], "arm": arm, "reply": row["reply"],
                    "error": "", "imported_from": v2_id,
                    "v2_sample": sample, "commit": hash_}) + "\n")
                have[point["id"]] += 1
        handle.flush()
    done = Counter()
    for row in read_jsonl(path):
        done[row["id"]] += not row["error"]
    jobs = [point for point in points
            for _ in range(samples - done[point["id"]])]

    def one(point: dict) -> dict:
        started = time.monotonic()
        reply, error = "", ""
        for attempt in range(3):
            try:
                reply, error = call(point["prompt"], "executor", thinking), ""
                break
            except Exception as exc:  # noqa: BLE001 - retried, never scored
                error = str(exc)[:300]
                time.sleep(5 * (attempt + 1))
        action = action_of(reply, point["situation"]) if not error else None
        return {"id": point["id"], "arm": arm, "reply": reply,
                "error": error, "answer": action,
                "parsed": action is not None,
                "correct": action in point["acceptable"],
                "seconds": round(time.monotonic() - started, 1),
                "commit": hash_}

    with cf.ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(one, jobs), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 5 == 0 or index == len(jobs):
                print(f"{arm}: {index}/{len(jobs)}", flush=True)


# -- report -------------------------------------------------------------------

def bootstrap_ci(values: list[float], seed: int = BOOT_SEED,
                 resamples: int = RESAMPLES) -> tuple[float, float]:
    if len(values) < 2:
        return (values[0], values[0]) if values else (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * resamples)],
            means[min(resamples - 1, int(0.975 * resamples))])


def arm_replies(arm: str, points: list[dict]) -> dict[str, list[str]]:
    """Replies per point: the v3 results file first, then the stored v2
    replies by byte-identical prompt for points it does not answer."""
    by_id = defaultdict(list)
    for row in read_jsonl(OUT / f"battle_v3_results_{arm}.jsonl"):
        if not row.get("error"):
            by_id[row["id"]].append(row["reply"])
    stored = v2_replies(arm)
    for point in points:
        if by_id.get(point["id"]) or not point.get("v2_id"):
            continue
        if point["v2_id"] in stored:
            by_id[point["id"]] = [row["reply"] for row in stored[point["v2_id"]]]
    return dict(by_id)


def report() -> None:
    points = read_jsonl(POINTS)
    if not points:
        raise SystemExit(f"{POINTS} is empty: run build first")

    def correct(point: dict, action: str | None) -> bool:
        # A pick the screen does not offer (or no pick at all) is wrong.
        return (action is not None and action in point["actions"]
                and action not in point["wrong"])

    per_state: dict[str, dict[str, float]] = defaultdict(dict)
    for point in points:
        per_state["random pick (expected)"][point["id"]] = (
            sum(correct(point, action) for action in point["actions"])
            / len(point["actions"]))
        per_state["always fight(1)"][point["id"]] = float(
            correct(point, "fight:1"))
        others = [action for action in point["actions"] if action != "run"]
        if others:
            per_state["never-run (uniform)"][point["id"]] = (
                sum(correct(point, action) for action in others) / len(others))
        per_state["rule_battle pick"][point["id"]] = float(
            correct(point, point["rule_pick"]))
        per_state["key best"][point["id"]] = 1.0
    extra = ""
    for arm in ("qwen", "subq", "deepseek", "qwen_think"):
        replies = arm_replies(arm, points)
        if not replies:
            continue
        unparsed = 0
        for point in points:
            rows = replies.get(point["id"]) or []
            if not rows:
                continue
            answers = []
            for reply in rows:
                action = action_of(reply, point["situation"])
                unparsed += action is None
                answers.append(correct(point, action))
            per_state[arm][point["id"]] = sum(answers) / len(answers)
        extra += f"\n  {arm}: {unparsed} unparsed replies"

    fight = per_state["always fight(1)"]
    print(f"{'arm':26} {'n':>3} {'score':>6} {'95% CI':>14} "
          f"{'diff vs fight(1)':>17} {'95% CI':>14}")
    for name, by_id in per_state.items():
        values = list(by_id.values())
        low, high = bootstrap_ci(values)
        if name == "always fight(1)":
            diff, interval = "-", "-"
        else:
            paired = [value - fight[point_id]
                      for point_id, value in by_id.items()
                      if point_id in fight]
            diff_low, diff_high = bootstrap_ci(paired)
            diff = f"{sum(paired) / len(paired):+.3f}"
            interval = f"[{diff_low:+.3f}, {diff_high:+.3f}]"
        print(f"{name:26} {len(values):3} {sum(values) / len(values):6.3f} "
              f"[{low:5.3f}, {high:5.3f}] {diff:>17} {interval:>14}")
    if fight and bootstrap_ci(list(fight.values()))[1] >= 1.0:
        print("\nalways fight(1) is within CI of the key's best: the eval "
              "cannot measure battle skill on these states.")
    print(extra)


# -- main ---------------------------------------------------------------------

def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "time":
        time_state(sys.argv[2])
    elif command == "rollout":
        rollout(int(sys.argv[2]) if len(sys.argv) > 2 else 3,
                int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif command == "build":
        build()
    elif command == "run":
        run(sys.argv[2], int(sys.argv[3]),
            int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    elif command == "report":
        report()
    else:
        raise SystemExit(f"unknown command {command}")


if __name__ == "__main__":
    main()
