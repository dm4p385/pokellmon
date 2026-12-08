"""The decision eval v2 answer key, run in the simulator.

A port of ``spike/lookahead.py`` (``follow``, ``draw``, ``score_state``) and
``spike/outcome_table.py`` (``rollout_one``, ``labels_at``, ``facts``) from
emulator save states to ``SimGame`` snapshots and ``SimRunner.carry_out``.
The ladder is ``table_report.tier`` itself and the constants (OFFSETS,
MAX_STEPS, DEPTH, TOLERANCE) are imported from the eval code, so the
training filter and the eval key share one definition of a good label
(design ruling 4).

Where the simulator cannot do what the emulator did:

- Idle frames do not move the simulator's RNG (it models no per-frame
  draws, ``sim/rng.py``), so an offset of N idle frames is ported as N draws
  taken from the game's ``Random()`` stream before acting (the wild
  encounter generator, ``WildEncounterRandom``, is left alone: it is drawn
  only on steps). The idle frames themselves are a modelling choice for the
  key's three draws, but what they move matches the game (pret, checked in
  the D2 fix round 1): `Random()` feeds the global dice roll
  (wild_encounter.c:350), the cooldown roll (752), the slot, level and
  nature (73, 172, 233, 248), while the rate test that decides whether a step starts an
  encounter uses `WildEncounterRandom`, a separate generator seeded once
  at new game (new_game.c:103, `SeedWildEncounterRng(Random())`). The
  simulator splits the two the same way, so three draws legitimately
  differ little: the same steps start the same encounters and the draws
  mostly change what is met. Offset 0 is the state as saved, as on mGBA.
- FireRed's checkpoints (C0-C14) are real map keys and flags that no
  generated world has. The rung 5 event ("reached a story checkpoint") is
  a rise in the quest's progress (``Quest.progress()``: how many of the
  world's chain flags, ending in the badge, are set): each chain flag is
  one story checkpoint of the generated world (a clue given, a gate
  opened, an item handed over, a trainer beaten, the badge), as C0-C14 are
  the story flags of FireRed's early game. A rollout that raises the count
  scores 5, so the key rewards quest progress, not just a new map or item.
- A whiteout or the badge ends a simulator episode (``SimEpisodeEnd``): the
  path ends there. On mGBA a greedy follow-up could go on after a whiteout.
- A rollout that reaches a mechanic the simulator refuses
  (``SimUnsupported``, ``battle.Refused``), or ends mid-battle so its state
  cannot be saved for the follow-up, has no value: the label is marked
  ``unsupported`` and the caller decides (``gen_sft_planner.py`` drops the
  whole decision, since the best value is then unknown).
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_v2 import TOLERANCE  # noqa: E402
from lookahead import CHECKPOINT, MAX_STEPS, OFFSETS  # noqa: E402
from table_report import NAMES, tier  # noqa: E402

from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (ScriptedExecutor, SimRunner,  # noqa: E402
                                  SnapshotInBattle, sim_config)

import functools  # noqa: E402

from pokellmon import runner as _harness_runner  # noqa: E402

DEPTH = 3  # lookahead.py --depth default, the one eval v2's key used
# Every Runner() runs `git rev-parse` (its manifest's harness_commit): 60% of
# the key's time at about 300 runners per decision. Asked once per process;
# nothing the key reads depends on it.
_harness_runner._git_commit = functools.cache(_harness_runner._git_commit)
QUEST_STEP = "quest step"  # the rung 5 event in checkpoints_reached


def quest_progress(game: SimGame) -> int:
    """``Quest.progress()`` on the game's own flags (``game.quest_flags``)."""
    return sum(flag in game.world.quest.steps for flag in game.quest_flags)


class Unsupported(Exception):
    """A rollout the simulator cannot value."""


def facts(harness, state: dict) -> dict:
    """outcome_table.facts on the simulator's runner."""
    return {
        "map": state["map_name"],
        "visited": sorted(map(list, harness.world.visited)),
        "party": [mon["name"] for mon in state.get("party", [])],
        "party_hp": [mon["hp"] for mon in state.get("party", [])],
        "items": sorted(item["name"] for item in
                        state.get("bag", {}).get("items", [])),
        "flags": {key: bool(value) for key, value in state["flags"].items()},
        "seen_tiles": sum(len(tiles) for tiles in harness.world.seen.values()),
        "clues": len(harness.journal.clues),
    }


def _runner(world, stem: Path) -> tuple[SimRunner, dict]:
    game = SimGame(world, Rng(world.seed))
    sim = SimRunner(game, config=sim_config(0))
    memory = sim.load_memory(stem)
    return sim, memory


def labels_at(world, stem: Path) -> list[str]:
    """outcome_table.labels_at: the CHECKLIST labels the planner sees."""
    sim, _ = _runner(world, stem)
    harness = sim.harness
    state = sim.game.state()
    harness.world.update(state, harness.step)
    return [item["label"] for item in harness.world.points(state)]


class _Captured(Exception):
    pass


class _CapturePlanner(ScriptedExecutor):
    def plan(self, obs):
        raise _Captured(obs)


def stem_prompt(world, stem: Path) -> str | None:
    """outcome_table.snapshot_prompt (unmasked) on the simulator: the planner
    prompt the step saved at ``stem`` renders, or None if the step asks no
    planner."""
    game = SimGame(world, Rng(world.seed))
    policy = _CapturePlanner("")
    sim = SimRunner(game, policy=policy, config=sim_config(0))
    sim.load_memory(stem)
    try:
        sim.harness._step_once()
    except _Captured:
        return sim.harness.policy.planner_prompt
    except (StopIteration, SimUnsupported, SimEpisodeEnd, Refused):
        return None
    return None


def idle(game: SimGame, offset: int) -> None:
    """``offset`` idle frames: draws taken from ``Random()`` (module notes)."""
    for _ in range(offset):
        game.rng.next()


def rollout_one(world, stem: Path, label: str, save_to: Path | None = None,
                offset: int = 0) -> dict:
    """outcome_table.rollout_one on the simulator."""
    sim, _ = _runner(world, stem)
    harness, game = sim.harness, sim.game
    idle(game, offset)
    before = facts(harness, game.state())
    progress_before = quest_progress(game)
    first_step = harness.step
    end = ""
    try:
        sim.carry_out(label, MAX_STEPS)
    except SimEpisodeEnd as exc:
        end = exc.cause
    except SnapshotInBattle:
        pass  # the summary's final_ram_hash after a stop mid-battle
    except (SimUnsupported, Refused) as exc:
        raise Unsupported(f"{label}: {exc}") from None
    policy = harness.policy
    after_state = game.state()
    after = facts(harness, after_state)
    rows = harness.rows
    # Only a state the episode goes on from, outside a battle, can be
    # followed up.
    saved = save_to is not None and not end and game.battle is None
    if saved:
        sim.save_memory(save_to)
    events = [event for row in rows for event in row.get("progress", [])
              if event.get("type") != "hp_change"]
    if end == "whiteout" and not any(e["type"] == "whiteout" for e in events):
        events.append({"type": "whiteout", "map": after_state["map_name"]})
    reached = [QUEST_STEP] * (quest_progress(game) > progress_before)
    return {"label": label, "refused": getattr(policy, "refused", ""),
            "unresolved": getattr(policy, "unresolved", ""),
            "steps": harness.step - first_step, "end": end, "saved": saved,
            "before": before, "after": after, "checkpoints_reached": reached,
            "events": [{"type": e["type"]} for e in events]}


def gain(row: dict) -> tuple[int, int]:
    return tier(row), row["after"]["seen_tiles"] - row["before"]["seen_tiles"]


class Key:
    """lookahead.py's draw and score_state for one world."""

    def __init__(self, world, depth: int = DEPTH) -> None:
        self.world = world
        self.depth = depth
        self.rollouts = 0

    def _rollout(self, stem, label, save_to=None, offset=0) -> dict:
        self.rollouts += 1
        return rollout_one(self.world, stem, label, save_to, offset)

    def follow(self, stem: Path, depth: int, work: Path) -> list[tuple]:
        path = []
        for level in range(depth):
            rows = {label: self._rollout(stem, label,
                                         save_to=work / f"d{level}_{label}")
                    for label in labels_at(self.world, stem)}
            if not rows:
                break
            label = max(rows, key=lambda name: gain(rows[name]))
            path.append((label, tier(rows[label])))
            if tier(rows[label]) == CHECKPOINT or rows[label]["end"]:
                break  # nothing scores higher / the episode ended
            if level + 1 < depth and not rows[label]["saved"]:
                raise Unsupported(f"{label}: ends mid-battle, no state to "
                                  "follow")
            stem = work / f"d{level}_{label}"
        return path

    def draw(self, stem: Path, label: str, offset: int) -> dict:
        work = Path(tempfile.mkdtemp(prefix="simkey_"))
        try:
            first = self._rollout(stem, label, save_to=work / "first",
                                  offset=offset)
            goes_on = 0 <= tier(first) < CHECKPOINT and not first["end"]
            if goes_on and not first["saved"]:
                raise Unsupported(f"{label}: ends mid-battle, no state to "
                                  "follow")
            rest = self.follow(work / "first", self.depth, work) \
                if goes_on else []
        finally:
            shutil.rmtree(work)
        return {"first": tier(first), "best": max([tier(first)]
                                                  + [t for _, t in rest]),
                "path": [label] + [name for name, _ in rest]}

    def score_state(self, stem: Path) -> dict:
        """{label: {"value", "blackout", "draws"} or {"unsupported": why}}."""
        labels = {}
        for label in labels_at(self.world, stem):
            try:
                draws = [self.draw(stem, label, offset) for offset in OFFSETS]
            except Unsupported as exc:
                labels[label] = {"unsupported": str(exc)[:200]}
                continue
            labels[label] = {
                "value": sum(d["best"] for d in draws) / len(draws),
                "blackout": sum(d["first"] == -1 for d in draws) / len(draws),
                "draws": draws}
        return labels


# Rung 1 (new tiles seen): the least a label can give. Below it, a path of
# the label and two greedy follow-ups found nothing new at all.
NEW_TILES = 1


def hindsight_acceptable(key: dict) -> tuple[list[str], list[str]]:
    """eval_v2.build's rule: (acceptable labels, allowed labels). Empty if any
    label is unsupported (the best value is then unknown).

    Not the training filter any more (2026-12-08, docs/planner-key-v3.md):
    the greedy follow-up tries every label in the simulator, so it sees what
    is behind each door, and a label that only gathers information (a sign,
    a person, an unseen area) loses to the one that, in hindsight, led to
    the quest. Kept to report the old rule beside the new one.

    One guard beyond eval v2: a label with a negative value (some draw ended
    in a whiteout) is acceptable only when the best label is negative too,
    so the tolerance never makes a label that can lose the run a teacher
    example beside one that cannot (a mean of -1 is within 1.0 of 0)."""
    if any("unsupported" in entry for entry in key.values()):
        return [], []
    values = {label: entry["value"] for label, entry in key.items()}
    allowed = [label for label, value in values.items() if value > -2]
    if not values:
        return [], allowed
    best = max(values.values())
    return sorted(label for label in allowed
                  if values[label] >= best - TOLERANCE
                  and (values[label] >= 0 or best < 0)), allowed


def acceptable(key: dict) -> tuple[list[str], list[str]]:
    """The mistake veto: (acceptable labels, allowed labels). Empty if any
    label is unsupported (a refusal's value is unknown).

    The key only rules out what a player who cannot see ahead could also
    have avoided (docs/planner-key-v3.md): a label that finds nothing new
    when another label does, or one that risks a whiteout in some draw
    when another label finds something new with no risk. Among the labels
    that are left the key does not rank: which of them leads to the quest
    is judged by what the player's own run went on to do
    (gen_sft_planner's outcome filter). When no label finds anything new,
    the old rule applies (within TOLERANCE of the best, no whiteout risk
    beside a safe label)."""
    if any("unsupported" in entry for entry in key.values()):
        return [], []
    values = {label: entry["value"] for label, entry in key.items()}
    allowed = [label for label, value in values.items() if value > -2]
    if not values or max(values.values()) < NEW_TILES:
        return hindsight_acceptable(key)
    safe = any(entry["value"] >= NEW_TILES and not entry["blackout"]
               for entry in key.values())
    return sorted(label for label in allowed
                  if values[label] >= NEW_TILES
                  and not (key[label]["blackout"] and safe)), allowed


__all__ = ["Key", "acceptable", "labels_at", "rollout_one", "facts", "NAMES",
           "quest_progress",
           "stem_prompt",
           "TOLERANCE", "NEW_TILES", "hindsight_acceptable", "OFFSETS",
           "MAX_STEPS", "DEPTH", "Unsupported",
           "ScriptedExecutor"]
