"""Track B1: the simulator's game layer and runner against the real game.

Two parts.

``record`` replays every outcome-table snapshot label once more on the real
game (the scripted executor of ``spike/outcome_table.py``, unchanged) and keeps
what the tables leave out: the position and the set of tiles seen, the
visited maps, the journal and clues, the bag, and a trace of every step and
every tile walked. Rows go to ``states/conformance/``. Emulator only.

``check`` (the default) compares the simulator with the real game:

- ``prompts_match_replay``: for every snapshot, ``SimRunner.planner_prompt()``
  on a FireRed fixture game equals ``outcome_table.snapshot_prompt`` line for
  line, except lines listed in ``KNOWN_DIFFERENCES``.
- ``moves_match_outcomes``: for every recorded door, exit and unseen-area row,
  ``SimGame.carry_out`` from the same snapshot ends on the same map, position,
  visited maps, seen tiles and checkpoints.
- ``talk_mechanics_match``: for every recorded person and sign row, the
  journal and clues match, and the page effects (items, party, flags) land on
  the same A press. The effects themselves come from the fixture (the
  recording's own bag and flags), so this tests their timing, not what an
  item gift or a flag is (Track C's checks own that). Rows in
  ``TALK_NAV_DIFFERENCES`` were recorded approaching from a tile the recorded
  memory had never seen; a model executor's seen-only navigator refuses that
  approach, so they are reported apart instead of failed.

The fixture (real ``MAPS``, people, signs, text and warp arrivals taken from
the snapshot and its recorded rollout) is test data only, never training data.

    .venv/bin/python spike/sim_runner_check.py record --shard 0/4
    .venv/bin/python spike/sim_runner_check.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.runner import Runner  # noqa: E402
from pokellmon.sim.game import SimUnsupported  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

CONFORMANCE = ROOT / "states/conformance"


# -- recording on the real game ----------------------------------------------

def brief(state: dict) -> dict:
    """The parts of a read_state() dict the simulator is compared on."""
    player = next((obj for obj in state.get("object_events", [])
                   if obj["is_player"]), None)
    return {
        "key": [state["map_group"], state["map_num"]],
        "map": state["map_name"], "x": state["x"], "y": state["y"],
        "situation": state["situation"], "in_battle": state["in_battle"],
        "facing": player["facing"] if player else None,
        "text": state.get("text"), "text_source": state.get("text_source"),
        "text_page": state.get("text_page"),
        "text_valid": state.get("text_valid"),
        "text_ready": state.get("text_ready"),
        "text_active": state.get("text_active"),
        "objects": objects_of(state),
        "old_man_var": state.get("old_man_var"),
        "party": [[mon["name"], mon["level"], mon["hp"], mon["max_hp"]]
                  for mon in state.get("party", [])],
        "bag": {pocket: [[slot["name"], slot["quantity"]] for slot in slots]
                for pocket, slots in state.get("bag", {}).items()},
        "flags": {key: bool(value) for key, value in state["flags"].items()},
        "badges": sum(1 for flag in state["badges"] if flag),
        "battle_outcome": state.get("battle_outcome"),
    }


def objects_of(state: dict) -> list[list]:
    """Every non-player object event, as read_state gives it."""
    return [[obj["index"], obj["local_id"], obj["x"], obj["y"],
             obj["graphics"], obj["facing"], obj["invisible"],
             obj["off_screen"], obj["map_group"], obj["map_num"],
             obj["elevation"]]
            for obj in state.get("object_events", []) if not obj["is_player"]]


def forced_label_hash() -> str:
    """The recorded rollouts are only valid for this scripted executor."""
    import hashlib
    import inspect
    from outcome_table import ForcedLabel
    return hashlib.sha256(inspect.getsource(ForcedLabel).encode()).hexdigest()


class TraceNav(Navigator):
    """The real Navigator; each tile step, warp hold and A press is logged
    after it happens (reads only, so the game runs exactly as untraced)."""

    trace: list

    def _mark(self, what: str, result) -> None:
        state = self._state()
        player = next((obj for obj in state["object_events"]
                       if obj["is_player"]), None)
        self.trace.append([state["map_group"], state["map_num"], state["x"],
                           state["y"], state["situation"], what, result,
                           player["facing"] if player else None,
                           objects_of(state)])

    def _step(self, direction: str) -> str:
        result = super()._step(direction)
        self._mark(direction, result)
        return result

    def _hold_until_warp(self, direction, target, source, frames=150):
        result = super()._hold_until_warp(direction, target, source, frames)
        self._mark(f"hold {direction}", result)
        return result

    def interact(self) -> str:
        result = super().interact()
        self._mark("a", result)
        return result

    def face(self, direction: str) -> str:
        result = super().face(direction)
        self._mark(f"face {direction}", result)
        return result


class TraceRunner(Runner):
    """The real Runner with a step trace; behaviour unchanged."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.nav = TraceNav(self.emu, self.world,
                            enforce_seen=self.policy.is_model,
                            hand_over=self.policy.is_model)
        self.tile_trace: list = []
        self.nav.trace = self.tile_trace
        self.step_trace: list[dict] = []

    def _step_once(self) -> None:
        before = brief(read_state(self.emu))
        rows, tiles = len(self.rows), len(self.tile_trace)
        entry = {"step": self.step, "before": before}
        self.step_trace.append(entry)
        try:
            super()._step_once()
        finally:
            row = self.rows[-1] if len(self.rows) > rows else None
            entry.update({
                "call": row["call"] if row else None,
                "result": row["result"] if row else None,
                "auto": row["auto"] if row else None,
                "planner_called": row["planner_called"] if row else None,
                "tiles": self.tile_trace[tiles:]})


def harness_facts(runner: Runner, seen_before: dict | None = None,
                  first_step: int = 0) -> dict:
    """Harness memory the simulator must reproduce exactly."""
    seen = {f"{key[0]},{key[1]}": sorted(map(list, tiles))
            for key, tiles in runner.world.seen.items()}
    if seen_before is not None:
        seen = {key: [tile for tile in tiles
                      if tile not in seen_before.get(key, [])]
                for key, tiles in seen.items()}
        seen = {key: tiles for key, tiles in seen.items() if tiles}
    world = runner.world.to_dict()
    return {
        "visited": sorted(map(list, runner.world.visited)),
        "seen": seen,
        "clues": list(runner.journal.clues),
        "journal": [[entry.step, entry.map, entry.x, entry.y, entry.source,
                     entry.page, entry.text]
                    for entry in runner.journal.entries
                    if entry.step >= first_step],
        "checkpoints": sorted(runner.checkpoint_hit),
        "talks": world.get("talks"), "reads": world.get("reads"),
        "entered_doors": world.get("entered_doors"),
        "crossed_exits": world.get("crossed_exits"),
        "target_history": runner.target_history.to_dict(),
        "thread": list(runner.thread),
        "history": list(runner.history),
        "failures": runner.failures,
    }


def record_one(emu, stem: Path, label: str, max_steps: int) -> dict:
    """outcome_table.rollout_one with traces: the same policy, config, step
    budget and start, so the rollout is the one the tables record."""
    from outcome_table import ForcedLabel, facts, replay_config
    policy = ForcedLabel(label)
    runner = TraceRunner(emu, policy, replay_config(0))
    policy.runner = runner
    memory = runner.load_memory(stem)
    runner.config.max_steps = runner.step + max_steps
    start_state = read_state(emu)
    before = facts(runner, start_state)
    seen_before = {f"{key[0]},{key[1]}": sorted(map(list, tiles))
                   for key, tiles in runner.world.seen.items()}
    first_step = runner.step
    runner.run()
    after_state = read_state(emu)
    events = [event for row in runner.rows for event in row.get("progress", [])
              if event.get("type") != "hp_change"]
    checkpoints_before = set(memory.get("checkpoints", []) or [])
    reached = [key for key, value in (runner.rows[-1].get("checkpoints", {})
                                      if runner.rows else {}).items()
               if value is True and key.startswith("C")
               and key not in checkpoints_before]
    return {
        "label": label, "refused": policy.refused,
        "unresolved": policy.unresolved, "steps": runner.step - first_step,
        "end": after_state["situation"], "stop": runner.stop_reason,
        "before": before, "after": facts(runner, after_state),
        "checkpoints_reached": reached,
        "start": brief(start_state), "final": brief(after_state),
        "harness": harness_facts(runner, seen_before, first_step),
        "events": events, "trace": runner.step_trace,
    }


def snapshot_stems() -> list[tuple[str, Path]]:
    from outcome_table import TABLES
    stems = []
    for folder in sorted(TABLES.glob("*/snap")):
        run = folder.parent.name
        for path in sorted(folder.glob("step_*.state"),
                           key=lambda path: int(path.stem.split("_")[1])):
            stems.append((run, path.with_suffix("")))
    return stems


def record(shard: int, shards: int, max_steps: int) -> None:
    from outcome_table import ROM, STATES, labels_at
    from pokellmon.emu import Emu
    CONFORMANCE.mkdir(parents=True, exist_ok=True)
    out = CONFORMANCE / f"rollouts_{shard}of{shards}.jsonl"
    done = set()
    if out.exists():
        done = {(row["run"], row["step"], row["label"])
                for row in map(json.loads, out.read_text().splitlines())}
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    executor = forced_label_hash()
    stems = snapshot_stems()[shard::shards]
    started = time.monotonic()
    with out.open("a") as handle:
        for number, (run, stem) in enumerate(stems):
            step = int(stem.name.split("_")[1])
            for label in labels_at(emu, stem):
                if (run, step, label) in done:
                    continue
                row = record_one(emu, stem, label, max_steps)
                row |= {"run": run, "step": step, "executor": executor}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            print(f"[{shard}/{shards}] {number + 1}/{len(stems)} {run} "
                  f"step {step} {time.monotonic() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    rec = sub.add_parser("record")
    rec.add_argument("--shard", default="0/1")
    rec.add_argument("--max-steps", type=int, default=60)
    chk = sub.add_parser("check")
    chk.add_argument("--only", default="")
    chk.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.command == "record":
        shard, shards = map(int, args.shard.split("/"))
        record(shard, shards, args.max_steps)
        return
    raise SystemExit(run_checks(getattr(args, "only", ""),
                                getattr(args, "limit", 0)))


# -- the FireRed fixture (test data only) -------------------------------------

# Prompt lines allowed to differ between SimRunner and the real replay, each
# with its reason: (regular expression on the real line, reason). Empty: none.
KNOWN_DIFFERENCES: list[tuple[str, str]] = []

# Screens the simulator does not have, so a snapshot showing one cannot be
# built as a simulator game (left out, not approximated): the nickname
# keyboard (pret naming_screen.c; the harness's scripted executor answers
# "no" to the nickname question, and the design's non-goals exclude it).
UNPORTED_SCREENS = ("naming", "intro_menu", "menu", "party_menu", "bag_menu")

# read_state keys the harness reads (inventory section 1b); state() must
# give the same values as the emulator for each of them.
STATE_KEYS = ("map_group", "map_num", "map_name", "x", "y", "situation",
              "party", "bag", "badges", "in_battle", "battle", "object_events",
              "flags", "text", "text_ready", "text_valid", "text_active",
              "text_source", "text_page", "old_man_var", "player_name",
              "rival_name", "battle_outcome")


def pret_maps() -> dict:
    """MAPS plus what the fixture needs from pret: each tile's metatile
    behaviour and each warp's arrival tile (its destination map's warp
    ``dest_warp_id``). The same sources and code as spike/gen_maps.py."""
    import struct
    import gen_maps
    from pokellmon.maps import FIRST_MAPS, MAPS
    pret = gen_maps.PRET
    layouts = {entry["id"]: entry for entry in json.loads(
        (pret / "layouts.json").read_text())["layouts"] if "id" in entry}
    by_id = {data["id"]: key for key, data in MAPS.items()}
    full = next((ROOT / "scratch/pret/full").glob("pokefirered-*"))
    metas = {key: json.loads(
        (full / f"data/maps/{data['raw']}/map.json").read_text())
        for key, data in MAPS.items()}
    maps = {}
    for key, data in ((key, MAPS[key]) for key in FIRST_MAPS):
        meta = metas[key]
        layout = layouts[meta["layout"]]
        width, height = layout["width"], layout["height"]
        blocks = (pret / layout["blockdata_filepath"]).read_bytes()
        primary = gen_maps.load_attributes(
            pret / "data/tilesets/primary" / gen_maps.tileset_slug(
                layout["primary_tileset"]) / "metatile_attributes.bin")
        secondary = gen_maps.load_attributes(
            pret / "data/tilesets/secondary" / gen_maps.tileset_slug(
                layout["secondary_tileset"]) / "metatile_attributes.bin")
        behaviors = tuple(
            tuple(gen_maps.metatile_behavior(
                struct.unpack_from("<H", blocks, (y * width + x) * 2)[0],
                primary, secondary) for x in range(width))
            for y in range(height))
        # pret fieldmap.c sMetatileAttrMasks: encounter type is bits 24-26
        # of the metatile's attributes (the lookup gen_maps uses).
        encounter_types = tuple(
            tuple(metatile_attributes(
                struct.unpack_from("<H", blocks, (y * width + x) * 2)[0],
                primary, secondary) >> 24 & 7 for x in range(width))
            for y in range(height))
        # pret fieldmap.h: a map block's elevation is bits 12-15.
        elevations = tuple(
            tuple(struct.unpack_from("<H", blocks, (y * width + x) * 2)[0]
                  >> 12 for x in range(width))
            for y in range(height))
        warps = []
        for warp, event in zip(data["warps"], meta["warp_events"]):
            assert (warp["x"], warp["y"]) == (event["x"], event["y"])
            target = by_id.get(event["dest_map"])
            arrive = None
            if target is not None:
                dest = metas[target]["warp_events"][int(event["dest_warp_id"])]
                arrive = (dest["x"], dest["y"])
            warps.append(dict(warp, arrive=arrive))
        maps[key] = dict(data, behaviors=behaviors, elevations=elevations,
                         warps=warps, encounter_types=encounter_types)
    return maps


def metatile_attributes(block: int, primary: list, secondary: list) -> int:
    """gen_maps.metatile_behavior's lookup, all 32 attribute bits."""
    metatile = block & 0x3FF
    table, index = ((primary, metatile) if metatile < 640
                    else (secondary, metatile - 640))
    return table[index] if index < len(table) else 0


def wild_tables() -> tuple[dict, dict]:
    """Each fixture map's FireRed land table [(species, min, max, rate)] and
    encounter rate (pret src/data/wild_encounters.json)."""
    import re
    from pokellmon.maps import MAPS
    data = json.loads((ROOT / "scratch/pret/ref/src/data/wild_encounters.json")
                      .read_text())
    by_id = {entry["id"]: key for key, entry in MAPS.items()}
    ids = {name: int(number) for name, number in re.findall(
        r"#define (SPECIES_\w+) (\d+)",
        (ROOT / "scratch/pret/species.h").read_text())}
    rates = [field for group in data["wild_encounter_groups"]
             for field in group.get("fields", ())
             if field["type"] == "land_mons"][0]["encounter_rates"]
    tables, encounter_rates = {}, {}
    for group in data["wild_encounter_groups"]:
        for entry in group["encounters"]:
            key = by_id.get(entry["map"])
            if key is None or not entry["base_label"].endswith("_FireRed") \
                    or "land_mons" not in entry:
                continue
            land = entry["land_mons"]
            tables[key] = [(ids[mon["species"]],
                            mon["min_level"], mon["max_level"], rate)
                           for mon, rate in zip(land["mons"], rates)]
            encounter_rates[key] = land["encounter_rate"]
    return tables, encounter_rates


def object_homes(emu) -> dict:
    """Each loaded object event's template tile (its initialCoords in RAM,
    pret struct ObjectEvent offset 0x0C), by slot, in the coordinates
    read_state uses. read_state does not report it."""
    from pokellmon.state import OBJECT_EVENTS, OBJECT_SIZE
    homes = {}
    for index in range(16):
        data = emu.read_bytes(OBJECT_EVENTS + index * OBJECT_SIZE, OBJECT_SIZE)
        if data[0] & 0x01:
            homes[index] = (
                int.from_bytes(data[0x0C:0x0E], "little", signed=True) - 7,
                int.from_bytes(data[0x0E:0x10], "little", signed=True) - 7,
                data[0x0B] >> 4)  # previousElevation
    return homes


def frame_shift(current: tuple, other: tuple) -> tuple[int, int] | None:
    """What the game adds to a map's coordinates to give them in the
    connected map ``current``'s (the player's move across the edge)."""
    from pokellmon.maps import MAPS
    if current == other:
        return (0, 0)
    here = MAPS[other]
    for conn in here["connections"]:
        if tuple(conn["to"]) != current:
            continue
        there, offset = MAPS[current], conn["offset"]
        return {"up": (-offset, there["height"]),
                "down": (-offset, -here["height"]),
                "left": (there["width"], -offset),
                "right": (-here["width"], -offset)}[conn["direction"]]
    return None


class FixtureWorld:
    """One FireRed snapshot as a simulator world. Test data only."""

    def __init__(self, state: dict, maps: dict,
                 pages: list | None = None) -> None:
        from pokellmon.sim.game import FACING_WORDS, SimObject
        self.maps = maps
        key = (state["map_group"], state["map_num"])
        self.start = (key, state["x"], state["y"])
        player = next(obj for obj in state["object_events"]
                      if obj["is_player"])
        self.facing = FACING_WORDS[player["facing"]]
        self.player_graphics = player["graphics"]
        self.player_index = player["index"]
        self.player_elevation = player["elevation"]
        self.player_map = (player["map_group"], player["map_num"])
        homes = state.get("object_homes", {})
        if player["index"] in homes:
            self.player_previous_elevation = homes[player["index"]][2]
        for name in ("party", "bag", "flags", "badges", "player_name",
                     "rival_name", "gender", "old_man_var", "battle_outcome"):
            setattr(self, name, state[name])
        self.people = {}
        self.signs = {}
        self.objects_loaded = True
        homes = state.get("object_homes", {})
        self.objects = []
        for obj in state["object_events"]:
            if obj["is_player"]:
                continue
            own = (obj["map_group"], obj["map_num"])
            shift = frame_shift(key, own)
            if shift is None:
                raise ValueError(f"object {obj} is on a map not next to {key}")
            home = homes.get(obj["index"], (obj["x"], obj["y"]))[:2]
            self.objects.append(SimObject(
                local_id=obj["local_id"], x=obj["x"] - shift[0],
                y=obj["y"] - shift[1], map_key=own,
                graphics=obj["graphics"], facing=obj["facing"],
                index=obj["index"], elevation=obj["elevation"],
                invisible=obj["invisible"], off_screen=obj["off_screen"],
                pages=[], home=(home[0] - shift[0], home[1] - shift[1]),
                loaded=True, shift=shift))
        self.text = None
        if state["situation"] in ("dialogue", "choice") and state["text"]:
            self.text = open_page(state, pages or [])


def open_page(state: dict, pages: list) -> dict:
    """The snapshot's open text box: the recorded pages from the shown one
    on, typed as far as the snapshot shows."""
    from pokellmon.sim.game import (TEXT_FRAMES_PER_CHAR, TEXT_START_FRAMES,
                                    Page)
    shown = state["text"]
    pages = [copy.deepcopy(page) for page in pages]
    if not pages or not pages[0].text.startswith(shown):
        pages = [Page(text=shown, page=state["text_page"] or 1,
                      choice=state["situation"] == "choice",
                      valid=bool(state["text_valid"]))]
    typed = len(pages[0].text) if state["text_ready"] else len(shown)
    frames = 10_000
    pages[0].started = (frames - TEXT_START_FRAMES
                        - typed * TEXT_FRAMES_PER_CHAR)
    return {"page": pages[0], "rest": pages[1:], "frames": frames}


def fixture_game(state: dict, maps: dict, pages: list | None = None):
    from pokellmon.sim.game import SimGame
    from pokellmon.sim.rng import Rng
    return SimGame(FixtureWorld(state, maps, pages), Rng(0))


def check_prompts(emu, maps: dict, stems: list[tuple[str, Path]],
                  start_pages: dict) -> dict:
    """prompts_match_replay, after a state check on the same snapshots.

    The thread, history and failures lines come from the recording
    (``load_memory``), so this is mostly a ``state()`` round trip; how
    SimRunner itself builds those lines is compared in moves_match_outcomes
    (thread, RECENT, target history)."""
    from outcome_table import snapshot_prompt
    from pokellmon.sim.runner import SimRunner
    results = {"states": 0, "state_ok": 0, "prompts": 0, "prompt_ok": 0,
               "no_planner": 0, "battle": 0, "unported": 0, "known": 0,
               "failures": []}
    for run, stem in stems:
        emu.load_state_from(stem.with_suffix(".state"))
        real = read_state(emu)
        homes = object_homes(emu)
        if real["in_battle"]:
            results["battle"] += 1  # a battle screen: Track A
            continue
        if real["situation"] in UNPORTED_SCREENS:
            results["unported"] += 1
            continue
        game = fixture_game(real | {"object_homes": homes}, maps,
                            start_pages.get((run, int(
                                stem.name.split("_")[1]))))
        results["states"] += 1
        mine = game.state()
        wrong = [key for key in STATE_KEYS if mine[key] != real[key]]
        if wrong:
            results["failures"].append((run, stem.name, "state", wrong))
        else:
            results["state_ok"] += 1
        try:
            expected, _ = snapshot_prompt(emu, stem, None)
        except ValueError:
            results["no_planner"] += 1
            continue
        sim = SimRunner(game, source=stem.with_suffix(".state"))
        sim.load_memory(stem)
        try:
            prompt, _trigger = sim.planner_prompt()
        finally:
            sim.close()
        results["prompts"] += 1
        diff = prompt_diff(expected, prompt)
        if not diff["other"]:
            results["prompt_ok"] += 1
            results["known"] += bool(diff["known"])
        else:
            results["failures"].append((run, stem.name, "prompt",
                                        diff["other"][:3]))
    return results


def prompt_diff(expected: str, got: str) -> dict:
    import difflib
    import re
    known, other = [], []
    for line in difflib.unified_diff(expected.splitlines(), got.splitlines(),
                                     lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        if any(re.search(pattern, line[1:])
               for pattern, _reason in KNOWN_DIFFERENCES):
            known.append(line)
        else:
            other.append(line)
    return {"known": known, "other": other}


# -- recorded rollouts ----------------------------------------------------------

# Which recorded rollouts the simulator must match, fixed before any
# comparison from the recording alone (spec ruling 3):
#   battle    a battle started: compared up to the battle start (Track A, B2)
#   unported  a screen the simulator does not have (UNPORTED_SCREENS)
#   scripted  text no one was asked for (a coordinate or map script: Oak at
#             Pallet's north edge, the Viridian mart clerk) or the player
#             moved during text: scripted cutscenes are not ported
#   sign_timing  the player stepped or pushed facing north or south into
#             a signpost (pret field_control_avatar.c
#             TrySetUpWalkIntoSignpostScript fires at the tile centre). On
#             the emulator the sign's text starts printing only when a
#             free-running 32-frame countdown wraps (gSprites[61]
#             animDelayCounter, 0x0202169c: a two-frame, 32-frames-a-frame
#             animation, template 0x083A5604, not otherwise identified), and
#             at the wrap before it the message-box byte read_state uses
#             goes nonzero for 1-5 frames over the previous text. The
#             Navigator reads 36 frames after a step, so it sees free, the
#             stale text or the sign depending on that phase (measured: 3
#             snapshots, 8 idle offsets each, 37-47 frames from the hold, a
#             fixed 32-frame phase per snapshot unrelated to vblankCounter2).
#             What starts the countdown at each map load is unknown, so the
#             open cannot be timed exactly and is left out: SimGame raises
#             SimUnsupported on it (``_walk_into_sign``, the same rule as
#             ``walks_into_sign`` below), and worlds have no such signs.
#   moving    a person stood on two tiles of its own map during the
#             rollout: wandering is not ported
#   supported everything else: must match on 100%
MOVE_KINDS = ("D", "X", "E")
TALK_KINDS = ("N", "S")


def load_rollouts() -> list[dict]:
    rows = []
    for path in sorted(CONFORMANCE.glob("rollouts_*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines()
                 if line]
    return rows


def classify(row: dict) -> str:
    trace = row["trace"]
    befores = [entry["before"] for entry in trace] + [row["final"]]
    if any(state["in_battle"] for state in befores) or any(
            tile[6] == "battle" for entry in trace for tile in entry["tiles"]):
        return "battle"
    if any(state["situation"] in UNPORTED_SCREENS for state in befores):
        return "unported"  # see UNPORTED_SCREENS
    talked = row["label"][0] in TALK_KINDS
    for entry in trace:
        state = entry["before"]
        if state["situation"] in ("dialogue", "choice") \
                and state["text_source"] != "sign" and not talked:
            return "scripted"
        if entry["auto"] and entry["tiles"] == [] and entry is not trace[-1]:
            following = trace[trace.index(entry) + 1]["before"]
            if (following["key"], following["x"], following["y"]) != \
                    (state["key"], state["x"], state["y"]):
                return "scripted"
    # An A press on a complete page that left it showing: a script command
    # held the box between pages (Mom's heal after a whiteout or when talked
    # to: fadescreen, the heal fanfare, special HealPlayerParty; pret
    # EventScript_OutOfCenterPartyHeal). Script timing is not ported.
    for entry, after in zip(trace, befores[1:]):
        state = entry["before"]
        if (entry["call"] or "").startswith("advance") \
                and state["situation"] == "dialogue" and state["text_ready"] \
                and after["situation"] == "dialogue" and after["text_ready"] \
                and after["text"] == state["text"]:
            return "scripted"
    if any(walks_into_sign(tile) for entry in trace for tile in entry["tiles"]):
        return "sign_timing"
    # A person seen on two tiles of its own map walked (objects loading
    # and unloading as the player moves is ported, wandering is not).
    tiles: dict = {}
    for key, objects in observed_objects(row):
        for obj in objects:
            own = (obj[8], obj[9])
            shift = frame_shift(tuple(key), own)
            tile = ((obj[2] - shift[0], obj[3] - shift[1])
                    if shift is not None else None)
            tiles.setdefault((own, obj[1]), set()).add(tile)
    if any(len(seen) > 1 for seen in tiles.values()):
        return "moving"
    return "supported"


_PRET_MAPS: dict = {}


def walks_into_sign(tile: list) -> bool:
    """A recorded step or push (map, x, y, ..., facing) that ends facing a
    walk-into signpost: the game data alone, mirroring SimGame's
    ``_walk_into_sign`` (pret TrySetUpWalkIntoSignpostScript)."""
    from pokellmon.sim.game import (DIRECTIONS, FACING_WORDS, MB_SIGNPOST,
                                    MB_POKEMON_CENTER_SIGN, MB_POKEMART_SIGN)
    if not _PRET_MAPS:
        _PRET_MAPS.update(pret_maps())
    key, facing = (tile[0], tile[1]), FACING_WORDS.get(tile[7])
    data = _PRET_MAPS.get(key)
    if data is None or facing not in ("up", "down"):
        return False
    dx, dy = DIRECTIONS[facing]
    tx, ty = tile[2] + dx, tile[3] + dy
    if not (0 <= tx < data["width"] and 0 <= ty < data["height"]):
        return False
    behavior = data["behaviors"][ty][tx]
    return (tx, ty) in data["signs"] and (behavior == MB_SIGNPOST or (
        facing == "up"
        and behavior in (MB_POKEMON_CENTER_SIGN, MB_POKEMART_SIGN)))


def observed_objects(row: dict):
    """(map key, object list) at every recorded moment, in order."""
    for entry in row["trace"]:
        state = entry["before"]
        yield tuple(state["key"]), state["objects"]
        for tile in entry["tiles"]:
            yield (tile[0], tile[1]), tile[8]
    yield tuple(row["final"]["key"]), row["final"]["objects"]


def arrival_objects(row: dict, game) -> list:
    """Templates for the objects the recording shows that the snapshot has
    not loaded: each as first seen standing on its own map (where it
    spawned, at its template tile, unless it walked first: those rows are
    the replayed-people tier). Objects never seen are hidden or never came
    into view, so they stay out."""
    from pokellmon.sim.game import SimObject
    known = {(obj.map_key, obj.local_id) for obj in game.objects}
    first: dict = {}
    for key, objects in observed_objects(row):
        for obj in objects:
            ident = ((obj[8], obj[9]), obj[1])
            if ident[0] == tuple(key) and ident not in known:
                first.setdefault(ident, obj)
    return [SimObject(local_id=obj[1], x=obj[2], y=obj[3],
                      map_key=(obj[8], obj[9]), graphics=obj[4],
                      facing=obj[5], elevation=obj[10],
                      invisible=obj[6], pages=[])
            for obj in first.values()]


class ObjectReplay:
    """Second tier, for rows where people walk about: people stand where the
    recording shows them at each step and after each executor action
    (step, hold, A, turn). Wandering is not ported; the player's own moves,
    collisions and warps are still the simulator's. A person in mid-step
    cannot be placed from a recorded tile, so this tier is reported, not
    gated."""

    def __init__(self, row: dict) -> None:
        self.row = row
        self.step = None
        self.action = 0

    def install(self, sim) -> None:
        nav, harness = sim.harness.nav, sim.harness
        first = harness.step
        game = sim.game
        real_step_once = harness._step_once

        def step_once():
            index = harness.step - first
            self.step, self.action = index, 0
            if index < len(self.row["trace"]):
                self.place(game, self.row["trace"][index]["before"]["key"],
                           self.row["trace"][index]["before"]["objects"])
            real_step_once()

        harness._step_once = step_once
        for name in ("_step", "_hold_until_warp", "interact", "face"):
            self.wrap(nav, name, game)

    def wrap(self, nav, name: str, game) -> None:
        real = getattr(nav, name)

        def action(*args, **kwargs):
            result = real(*args, **kwargs)
            tiles = (self.row["trace"][self.step]["tiles"]
                     if self.step is not None
                     and self.step < len(self.row["trace"]) else [])
            if self.action < len(tiles):
                tile = tiles[self.action]
                self.place(game, [tile[0], tile[1]], tile[8])
            self.action += 1
            return result

        setattr(nav, name, action)

    @staticmethod
    def place(game, key, objects: list) -> None:
        key = tuple(key)
        if key != game.key:
            return
        known = {obj.local_id: obj for obj in game.objects
                 if tuple(obj.map_key) == key}
        for obj in objects:
            if (obj[8], obj[9]) != key or obj[1] not in known:
                continue
            placed = known[obj[1]]
            placed.x, placed.y, placed.index = obj[2], obj[3], obj[0]
            placed.shift, placed.loaded = (0, 0), True


def sign_pages(rows: list[dict]) -> dict:
    """Every sign's pages as the game showed them: (map key, tile) -> pages."""
    from pokellmon.sim.game import DIRECTIONS, FACING_WORDS
    signs: dict = {}
    for row in rows:
        reading, pages = None, []
        for entry in row["trace"] + [{"before": row["final"]}]:
            state = entry["before"]
            if state["situation"] in ("dialogue", "choice") \
                    and state["text_source"] == "sign":
                dx, dy = DIRECTIONS[FACING_WORDS[state["facing"]]]
                where = (tuple(state["key"]), state["x"] + dx,
                         state["y"] + dy)
                if reading not in (None, where):
                    signs.setdefault(reading, pages)
                    pages = []
                reading = where
                if state["text_ready"] and (
                        not pages or pages[-1][0] != state["text"]):
                    pages.append((state["text"], state["text_page"],
                                  state["situation"] == "choice"))
            elif reading is not None:
                signs.setdefault(reading, pages)
                reading, pages = None, []
    return signs


def sim_rollout(state: dict, maps: dict, stem: Path, label: str,
                signs: dict, row: dict, hook=None,
                replay: bool = False) -> tuple:
    from pokellmon.sim.game import Page
    from pokellmon.sim.runner import ScriptedExecutor, SimRunner, sim_config
    talks = conversations(row)
    start = talks[0][1] if talks and row["start"]["situation"] in (
        "dialogue", "choice") else None
    speaker = speaker_of(row["start"]) if start == [] else None
    if speaker is not None and speaker[0] == "sign":
        # The rollout never saw the sign's page complete: its text as the
        # other recordings read it.
        start = [Page(text=text, page=page or 1, choice=choice)
                 for text, page, choice in signs.get(
                     (speaker[1], *speaker[2]), [])]
    game = fixture_game(state, maps, start)
    game.objects += arrival_objects(row, game)
    for (key, x, y), pages in signs.items():
        game.signs[(key, x, y)] = [Page(text=text, page=page or 1,
                                        choice=choice)
                                   for text, page, choice in pages]
    if hook is not None:
        hook(game)
    sim = SimRunner(game, policy=ScriptedExecutor(label),
                    config=sim_config(0), source=stem.with_suffix(".state"))
    if replay:
        ObjectReplay(row).install(sim)
    memory = sim.load_memory(stem)
    seen_before = {f"{key[0]},{key[1]}": sorted(map(list, tiles))
                   for key, tiles in sim.harness.world.seen.items()}
    first_step = sim.harness.step
    events = sim.carry_out(label)
    checkpoints_before = set(memory.get("checkpoints", []) or [])
    rows = sim.harness.rows
    reached = [key for key, value in (rows[-1].get("checkpoints", {})
                                      if rows else {}).items()
               if value is True and key.startswith("C")
               and key not in checkpoints_before]
    return (sim, harness_facts(sim.harness, seen_before, first_step),
            events, reached, sim.harness.step - first_step)


MOVE_FIELDS = ("map", "position", "visited", "seen", "checkpoints")


def move_facts(final: dict, facts: dict, reached: list) -> dict:
    return {"map": list(final["key"]), "position": [final["x"], final["y"]],
            "visited": facts["visited"], "seen": facts["seen"],
            "checkpoints": [facts["checkpoints"], sorted(reached)]}


def refused(kind: str, counts: dict, failures: list,
            moving_failures: list, row: dict, exc: BaseException) -> None:
    """A rollout SimGame refused (SimUnsupported): a failure in a supported
    row, a counted mismatch in the replayed-people tier."""
    ident = (row["run"], row["step"], row["label"])
    if kind == "moving":
        counts["moving refused"] = counts.get("moving refused", 0) + 1
        moving_failures.append(ident + ([f"refused: {exc}"],))
    else:
        failures.append(ident + ([f"refused: {exc}"],))


def check_moves(rows: list[dict], states: dict, maps: dict,
                signs: dict) -> dict:
    from pokellmon.sim.runner import read_state as sim_read_state
    from outcome_table import TABLES
    tally: dict = {}
    failures = []
    moving_failures = []
    extra = {"steps": 0, "recent": 0, "thread": 0, "history": 0}
    for row in rows:
        if row["label"][0] not in MOVE_KINDS:
            continue
        kind = classify(row)
        counts = tally.setdefault(row["label"][0], {})
        counts[kind] = counts.get(kind, 0) + 1
        if kind not in ("supported", "moving"):
            continue
        stem = TABLES / row["run"] / "snap" / f"step_{row['step']}"
        try:
            sim, facts, _events, reached, steps = sim_rollout(
                states[(row["run"], row["step"])], maps, stem, row["label"],
                signs, row, replay=kind == "moving")
        except SimUnsupported as exc:
            refused(kind, counts, failures, moving_failures, row, exc)
            continue
        final = brief(sim_read_state(sim.emu))
        want = move_facts(row["final"], row["harness"],
                          row["checkpoints_reached"])
        got = move_facts(final, facts, reached)
        wrong = [field for field in MOVE_FIELDS if want[field] != got[field]]
        if kind == "moving":
            counts["moving match"] = counts.get("moving match", 0) + (not wrong)
            if wrong:
                moving_failures.append((row["run"], row["step"], row["label"],
                                        wrong))
            continue
        counts["match"] = counts.get("match", 0) + (not wrong)
        if wrong:
            failures.append((row["run"], row["step"], row["label"], wrong,
                             {field: (want[field], got[field])
                              for field in wrong if field != "seen"}))
        extra["steps"] += steps == row["steps"]
        extra["recent"] += facts["history"] == row["harness"]["history"]
        extra["thread"] += facts["thread"] == row["harness"]["thread"]
        extra["history"] += (facts["target_history"]
                             == row["harness"]["target_history"])
    return {"tally": tally, "failures": failures, "extra": extra,
            "moving_failures": moving_failures}


def speaker_of(state: dict) -> tuple | None:
    """Who a recorded page belongs to: the sign or the object the player
    faces (the game opens text only for what is in front of the player)."""
    from pokellmon.sim.game import DIRECTIONS, FACING_WORDS
    dx, dy = DIRECTIONS[FACING_WORDS[state["facing"]]]
    key = tuple(state["key"])
    tile = (state["x"] + dx, state["y"] + dy)
    if state["text_source"] == "sign":
        return ("sign", key, tile)
    obj = next((obj for obj in state["objects"]
                if (obj[2], obj[3]) == tile and (obj[8], obj[9]) == key
                and not obj[6]), None)
    return ("npc", key, obj[1]) if obj is not None else None


def conversations(row: dict) -> list[tuple]:
    """Each conversation of a rollout: (speaker, pages), with each page's
    effects (bag, game flags) attached to the page A was pressed on."""
    from pokellmon.sim.game import Page
    trace = row["trace"]
    states = [entry["before"] for entry in trace] + [row["final"]]
    talks: list[tuple] = []
    current = None
    for index, entry in enumerate(trace):
        state = entry["before"]
        after = states[index + 1]
        if state["situation"] not in ("dialogue", "choice"):
            current = None
            continue
        speaker = speaker_of(state)
        if current is None or current[0] != speaker:
            current = (speaker, [], [])  # speaker, pages, open branch
            talks.append(current)
        pages, branch = current[1], current[2]
        target = branch[-1] if branch else pages
        if state["text_ready"] and (not target
                                    or target[-1].text != state["text"]):
            target.append(Page(text=state["text"],
                               page=state["text_page"] or 1,
                               choice=state["situation"] == "choice",
                               valid=bool(state["text_valid"])))
        page = target[-1] if target else None
        if page is None:
            continue
        gained = bag_gain(state["bag"], after["bag"])
        if gained:
            page.gives = gained
        flags = {key: value for key, value in after["flags"].items()
                 if state["flags"].get(key) != value}
        if flags:
            page.game_flags = flags
        if page.choice and entry["call"] and entry["call"].startswith(
                "choose"):
            answer = page.yes if '"yes"' in entry["call"] else page.no
            branch.append(answer)
    return [(speaker, pages) for speaker, pages, _ in talks]


def bag_gain(before: dict, after: dict) -> tuple | None:
    have = {name: qty for slots in before.values() for name, qty in slots}
    for slots in after.values():
        for name, qty in slots:
            if qty > have.get(name, 0):
                return (name, qty - have.get(name, 0))
    return None


def classify_talk(row: dict) -> str:
    kind = classify(row)
    if kind in ("battle", "unported", "sign_timing") or kind == "scripted" and \
            row["label"][0] not in TALK_KINDS:
        return kind
    trace = row["trace"]
    states = [entry["before"] for entry in trace] + [row["final"]]
    for entry, after in zip(trace, states[1:]):
        # Text that opened after an action that did not interact is a
        # coordinate or map script (GARY's challenge on Oak's lab's
        # coordinate events at (5-7, 8), RivalBattleTrigger*, holds the
        # player while he walks over; pret PalletTown_ProfessorOaksLab):
        # scripted cutscenes are not ported.
        if entry["before"]["situation"] == "free" \
                and after["situation"] in ("dialogue", "choice") \
                and not (entry["result"] or "").startswith("ok: interacted"):
            return "scripted"
    for state, after in zip(states, states[1:]):
        if state["situation"] in ("dialogue", "choice"):
            if speaker_of(state) is None:
                return "scripted"
            if (after["key"], after["x"], after["y"]) != \
                    (state["key"], state["x"], state["y"]):
                return "scripted"
    if [mon[0] for mon in row["final"]["party"]] != \
            [mon[0] for mon in row["start"]["party"]]:
        return "party"  # a Pokemon gift needs the full Pokemon record
    return kind


class TalkQueue:
    """A recorded person's talks in order; the last one repeats."""

    def __init__(self, talks: list) -> None:
        self.talks = list(talks)

    def __call__(self) -> list:
        return self.talks.pop(0) if len(self.talks) > 1 else self.talks[0]


def talk_fixture(game, row: dict) -> None:
    """Give each recorded speaker its recorded pages, talk by talk."""
    by_speaker: dict = {}
    for speaker, pages in conversations(row):
        by_speaker.setdefault(speaker, []).append(pages)
    for speaker, talks in by_speaker.items():
        if speaker[0] == "sign":
            game.signs[(speaker[1], *speaker[2])] = talks[0]
            continue
        for obj in game.objects:
            if (tuple(obj.map_key), obj.local_id) == speaker[1:]:
                obj.pages = TalkQueue(talks)


TALK_FIELDS = ("journal", "clues", "items", "party", "flags")
# Recorded executor routes that approach a point from a tile the recorded
# WorldMemory had never seen. A model executor has enforce_seen on, so the
# approach refuses instead of using that hidden tile and the talk cannot be
# replayed; the row is reported, not failed. A new entry needs the same
# evidence: the replay ends somewhere else and the approach is refused.
TALK_NAV_DIFFERENCES = {
    ("deepseek_flash_v031_newgame_seed1", 48, "N2"):
        "N2 is approached from (6, 3), a tile never seen from (4, 8)",
}


def talk_facts(final: dict, facts: dict) -> dict:
    return {"journal": [entry[1:] for entry in facts["journal"]],
            "clues": facts["clues"], "items": final["bag"],
            "party": final["party"], "flags": final["flags"]}


def check_talks(rows: list[dict], states: dict, maps: dict,
                signs: dict) -> dict:
    """talk_mechanics_match. ``talk_fixture`` gives each speaker its
    recorded pages, and ``conversations`` attaches the recording's own bag
    and flag changes to the page A was pressed on, so the items, party and
    flags compared here come from the fixture: what is gated is that each
    effect lands on the right A press, and the journal and clues; position
    and steps are reported beside them."""
    from pokellmon.sim.runner import read_state as sim_read_state
    from outcome_table import TABLES
    tally: dict = {}
    failures = []
    moving_failures = []
    nav_failures = []
    extra = {"steps": 0, "journal_steps": 0, "recent": 0, "talks": 0,
             "position": 0}
    for row in rows:
        if row["label"][0] not in TALK_KINDS:
            continue
        kind = classify_talk(row)
        counts = tally.setdefault(row["label"][0], {})
        counts[kind] = counts.get(kind, 0) + 1
        if kind not in ("supported", "moving"):
            continue
        stem = TABLES / row["run"] / "snap" / f"step_{row['step']}"
        hook = lambda game, row=row: talk_fixture(game, row)  # noqa: E731
        try:
            sim, facts, _events, _reached, steps = sim_rollout(
                states[(row["run"], row["step"])], maps, stem, row["label"],
                signs, row, hook, replay=kind == "moving")
        except SimUnsupported as exc:
            refused(kind, counts, failures, moving_failures, row, exc)
            continue
        final = brief(sim_read_state(sim.emu))
        want = talk_facts(row["final"], row["harness"])
        got = talk_facts(final, facts)
        wrong = [field for field in TALK_FIELDS if want[field] != got[field]]
        if kind == "moving":
            counts["moving match"] = counts.get("moving match", 0) + (not wrong)
            if wrong:
                moving_failures.append((row["run"], row["step"], row["label"],
                                        wrong))
            continue
        moved = (final["key"], final["x"], final["y"]) != (
            row["final"]["key"], row["final"]["x"], row["final"]["y"])
        ident = (row["run"], row["step"], row["label"])
        if wrong and moved and ident in TALK_NAV_DIFFERENCES:
            counts["nav difference"] = counts.get("nav difference", 0) + 1
            nav_failures.append(ident + (wrong, TALK_NAV_DIFFERENCES[ident]))
            continue
        counts["match"] = counts.get("match", 0) + (not wrong)
        if wrong:
            failures.append((row["run"], row["step"], row["label"], wrong,
                             {field: (want[field], got[field])
                              for field in wrong}))
        extra["steps"] += steps == row["steps"]
        extra["journal_steps"] += facts["journal"] == row["harness"]["journal"]
        extra["recent"] += facts["history"] == row["harness"]["history"]
        extra["talks"] += (facts["talks"], facts["reads"]) == (
            row["harness"]["talks"], row["harness"]["reads"])
        extra["position"] += (final["key"], final["x"], final["y"]) == (
            row["final"]["key"], row["final"]["x"], row["final"]["y"])
    return {"tally": tally, "failures": failures, "extra": extra,
            "moving_failures": moving_failures,
            "nav_failures": nav_failures}


# -- mon gifts (I3) -------------------------------------------------------------

# The recordings the gift's timing was measured on, per frame on the emulator
# (game.py KEY_ITEM_FANFARE_FRAMES); reported apart from the rest.
GIFT_CALIBRATION = {("deepseek_flash_v031_newgame_seed1", 104, "N6"),
                    ("deepseek_flash_v031_seed1", 173, "N5"),
                    ("deepseek_flash_v031_seed1", 173, "N7")}
# Rows the deaf-to-A control fails: of the rows where an A or B press
# speeds a gift page's printer up at a state read, those where a compared
# read or call result shows it (the harness's advance waits for the text to
# be ready, which hides an earlier done frame in the others). Counted on the
# recordings when the control was written; a change means the recordings or
# the printer changed.
GIFT_DEAF_TO_A_ROWS = 59
GIFT_FIELDS = ("situation", "text", "text_ready", "text_page", "text_valid",
               "text_source", "party")


def gift_slice(row: dict) -> tuple[int, int, int] | None:
    """The recorded calls of a starter gift (pret PalletTown_ProfessorOaksLab
    _EventScript_ChoseStarter): the YES to the ask, the A press on the next
    page that runs givemon (the next state has the mon in the party), and
    the nickname question's NO. None when the rollout does not reach the
    NO."""
    trace = row["trace"]
    states = [entry["before"] for entry in trace] + [row["final"]]
    given = next((index for index in range(len(trace))
                  if len(states[index + 1]["party"])
                  > len(states[index]["party"])), None)
    if given is None:
        return None
    yes = max((index for index in range(given)
               if trace[index]["call"] == 'choose("yes")'), default=None)
    end = next((index for index in range(given, len(trace))
                if trace[index]["call"] == 'choose("no")'), None)
    return None if yes is None or end is None else (yes, given, end)


def gift_facts(state: dict) -> dict:
    """The compared fields; the party by name and level (HP comes from the
    mon's IVs, a random draw)."""
    return {"situation": state["situation"], "text": state["text"],
            "text_ready": state["text_ready"], "text_page": state["text_page"],
            "text_valid": state["text_valid"],
            "text_source": state["text_source"],
            "party": [mon[:2] for mon in state["party"]]}


def replay_gift(row: dict, state: dict, maps: dict, fanfare: int) -> list:
    """Replay a recorded gift slice on a fixture game. The giver is a quest
    Person (named PROF. OAK, as the script says) whose ask, page after YES
    and mon are the recorded ones, so game.person_pages and gift_pages build
    the pages as for a world; the ask box is open and typed, and the
    harness's own advance and choose drive it, with ``fanfare`` frames.
    Returns the mismatches."""
    from pokellmon.sim.game import (FACING_WORDS, TEXT_FRAMES_PER_CHAR,
                                    TEXT_START_FRAMES, person_pages)
    from pokellmon.sim.quest import Person
    from pokellmon.sim.runner import SimEmu, read_state as sim_read_state
    from pokellmon.tools import Tools
    yes, given, end = gift_slice(row)
    trace = row["trace"]
    states = [entry["before"] for entry in trace] + [row["final"]]
    ask = trace[yes]["before"]
    name, level = row["final"]["party"][0][:2]
    giver = Person(name="PROF. OAK", lines=[""] * (ask["text_page"] - 1),
                   gives=f"mon:{name}:{level}", needs_flag=None,
                   sets_flag=None, blocks=None, is_trainer=False,
                   asks=ask["text"], accepted=[states[given]["text"]])
    game = fixture_game(state, maps)
    game.key, game.x, game.y = tuple(ask["key"]), ask["x"], ask["y"]
    game.facing = FACING_WORDS[ask["facing"]]
    game.mons, game.frames = [], 10_000
    game.page = person_pages(giver, set(), state["player_name"])[-1]
    game.page.started = (game.frames - TEXT_START_FRAMES
                         - len(game.page.text) * TEXT_FRAMES_PER_CHAR)
    game.page.yes[2].fanfare = fanfare
    tools = Tools(SimEmu(game))
    wrong = []
    for index in range(yes, end + 1):
        mine = gift_facts(brief(sim_read_state(tools.emu)))
        want = gift_facts(states[index])
        if mine != want:
            wrong.append((trace[index]["step"], {
                key: (want[key], mine[key]) for key in GIFT_FIELDS
                if want[key] != mine[key]}))
        call = trace[index]["call"]
        result = (tools.advance() if call == "advance()"
                  else tools.choose(call.split('"')[1]))
        # After the NO the real game runs Oak's lab's rival cutscene; a
        # world's giver has nothing more to say.
        if index < end and result != trace[index]["result"]:
            wrong.append((trace[index]["step"], {"result": (
                trace[index]["result"], result)}))
    final = brief(sim_read_state(tools.emu))
    if [mon[:2] for mon in final["party"]] != \
            [mon[:2] for mon in row["final"]["party"]] or \
            final["situation"] != "free":
        wrong.append(("after NO", final["situation"], final["party"]))
    return wrong


def check_gifts(rows: list[dict], states: dict, maps: dict) -> dict:
    """gift_mechanics_match: every recorded starter gift (the rows
    classify_talk leaves out as "party"), replayed from givemon to the
    nickname NO, with the text pages, the yes/no box and the party equal at
    every recorded call. Red controls: the fanfare frames off by 4 either
    way or none must fail every row; a printer deaf to A must fail
    GIFT_DEAF_TO_A_ROWS rows, all of them rows where an A or B press speeds
    a gift page up at a state read (the printer then differs from the deaf
    one inside ``SimGame.state``)."""
    from pokellmon.sim.game import KEY_ITEM_FANFARE_FRAMES, Page, SimGame
    gifts = [row for row in rows if row["label"][0] in TALK_KINDS
             and [mon[0] for mon in row["final"]["party"]]
             != [mon[0] for mon in row["start"]["party"]]]
    result = {"rows": len(gifts), "sliced": 0, "match": 0, "calibration": 0,
              "calibration_match": 0, "sped": 0, "deaf_within": False,
              "texts": set(), "failures": [], "controls": {}}
    sliced = [row for row in gifts if gift_slice(row) is not None]
    result["sliced"] = len(sliced)
    printer = Page.printer

    def deaf(page, now):
        presses, page.presses = page.presses, []
        try:
            return printer(page, now)
        finally:
            page.presses = presses

    sped_rows, sped, reading = set(), [], []
    game_state = SimGame.state

    def watched(page, now):
        shown = printer(page, now)
        sped.append(bool(reading) and shown != deaf(page, now))
        return shown

    def read(game):
        reading.append(True)
        try:
            return game_state(game)
        finally:
            reading.pop()

    for index, row in enumerate(sliced):
        state = states[(row["run"], row["step"])]
        sped.clear()
        Page.printer, SimGame.state = watched, read
        try:
            wrong = replay_gift(row, state, maps, KEY_ITEM_FANFARE_FRAMES)
        finally:
            Page.printer, SimGame.state = printer, game_state
        if any(sped):
            sped_rows.add(index)
        calibration = (row["run"], row["step"], row["label"]) in GIFT_CALIBRATION
        result["calibration"] += calibration
        result["calibration_match"] += calibration and not wrong
        result["match"] += not wrong
        _, given, _ = gift_slice(row)
        result["texts"].add(row["trace"][given + 2]["before"]["text"])
        if wrong:
            result["failures"].append((row["run"], row["step"], row["label"],
                                       wrong[:3]))
    for fanfare in (KEY_ITEM_FANFARE_FRAMES - 4, KEY_ITEM_FANFARE_FRAMES + 4, 0):
        result["controls"][fanfare] = sum(
            bool(replay_gift(row, states[(row["run"], row["step"])], maps,
                             fanfare)) for row in sliced)
    Page.printer = deaf
    try:
        deaf_rows = {index for index, row in enumerate(sliced)
                     if replay_gift(row, states[(row["run"], row["step"])],
                                    maps, KEY_ITEM_FANFARE_FRAMES)}
    finally:
        Page.printer = printer
    result["controls"]["deaf to A"] = len(deaf_rows)
    result["sped"] = len(sped_rows)
    result["deaf_within"] = deaf_rows <= sped_rows
    return result


# -- the Pokemon Center nurse (I5) --------------------------------------------

# The recorded nurse heal, replayed: a Viridian Pokemon Center snapshot with a
# hurt one-mon party; the run walked to the counter and pressed A until free.
NURSE_SNAPSHOT = ("deepseek_flash_v031_seed1", 417)
NURSE_FIELDS = ("situation", "text", "text_ready", "text_page", "text_valid",
                "text_source", "party")


def nurse_facts(state: dict) -> dict:
    return {
        "situation": state["situation"], "text": state.get("text"),
        "text_ready": state.get("text_ready"),
        "text_page": state.get("text_page"),
        "text_valid": state.get("text_valid"),
        "text_source": state.get("text_source"),
        "party": [[mon["name"], mon["level"], mon["hp"], mon["max_hp"],
                   mon["status"], [[move["pp"], move["max_pp"]]
                                   for move in mon["moves"]]]
                  for mon in state["party"]],
    }


def record_nurse(emu) -> tuple[list[dict], dict, dict]:
    """The real nurse heal: walk to the counter (buttons), talk, then press A
    every 90 frames while dialogue, keeping the state after each call, plus
    the counter state and object homes the sim fixture is built from."""
    from outcome_table import TABLES
    from pokellmon.maps import MAPS
    run, step = NURSE_SNAPSHOT
    emu.load_state_from(str(TABLES / run / "snap" / f"step_{step}.state"))
    nav = Navigator(emu, None, enforce_seen=False, hand_over=True)
    state = read_state(emu)
    key = (state["map_group"], state["map_num"])
    nav._walk_to_tile(MAPS[key], (7, 4), nav._dynamic_objects(state))
    nav.face("up")
    counter = read_state(emu)
    homes = object_homes(emu)
    calls = []

    def take(call: str) -> None:
        after = read_state(emu)
        calls.append({"call": call, "state": nurse_facts(after)})

    take("start")
    nav.interact()
    take("interact")
    for _ in range(40):
        if read_state(emu)["situation"] == "free":
            break
        emu.press("a")
        emu.step(90)
        take("advance")
    return calls, counter, homes


def nurse_game(state: dict, homes: dict, maps: dict,
               control: str | None = None):
    """A fixture game at the recorded counter with the production nurse
    script (worldgen's Person shape) as the nurse's talk."""
    from pokellmon.sim.game import FACING_WORDS, person_pages
    from pokellmon.sim.quest import Person
    game = fixture_game(state | {"object_homes": homes}, maps)
    game.key, game.x, game.y = (
        (state["map_group"], state["map_num"]), state["x"], state["y"])
    player = next(obj for obj in state["object_events"] if obj["is_player"])
    game.facing = FACING_WORDS[player["facing"]]
    nurse = next(obj for obj in game.objects
                 if obj.map_key == game.key and (obj.x, obj.y) == (7, 2))
    person = Person(name="NURSE", lines=["Welcome to our POKéMON CENTER!"],
                    gives=None, needs_flag=None, sets_flag=None, blocks=None,
                    is_trainer=False,
                    asks="Would you like me to heal your\n"
                         "POKéMON back to perfect health?",
                    declined=["We hope to see you again!"], heals=True)
    nurse.person, nurse.pages = person, None
    if control == "choice":
        pages = person_pages(person, set(), game.player_name)
        pages[-1].choice_dialogue = False
        nurse.pages = pages
    elif control == "deaf":
        pages = person_pages(person, set(), game.player_name)
        for page in pages[-1].yes:
            page.exact_typing = False
        nurse.pages = pages
    return game


def replay_nurse(state: dict, homes: dict, maps: dict,
                 control: str | None = None) -> list:
    """The sim side of the nurse heal, call by call, with a control applied."""
    import pokellmon.sim.game as game_module
    saved = (game_module.HEAL_WAIT_FRAMES, game_module.HEAL_WAIT_PER_MON)
    if control == "wait 0":
        game_module.HEAL_WAIT_FRAMES, game_module.HEAL_WAIT_PER_MON = 0, 0
    elif control == "wait 400":
        game_module.HEAL_WAIT_FRAMES, game_module.HEAL_WAIT_PER_MON = 400, 0
    elif control == "wait six mons":
        game_module.HEAL_WAIT_FRAMES, game_module.HEAL_WAIT_PER_MON = 337, 0
    try:
        game = nurse_game(state, homes, maps, control)
        if control == "no heal":
            game._heal_party = lambda: None
        from pokellmon.sim.runner import SimEmu
        sim_emu = SimEmu(game)
        calls = [{"call": "start", "state": nurse_facts(game.state())}]

        def tap() -> None:
            # as the harness's tools: the button held 2 frames, then 90 idle
            sim_emu.press("a")
            sim_emu.step(90)

        tap()
        calls.append({"call": "interact",
                      "state": nurse_facts(game.state())})
        for _ in range(40):
            if game.situation == "free":
                break
            tap()
            calls.append({"call": "advance",
                          "state": nurse_facts(game.state())})
        return calls
    finally:
        game_module.HEAL_WAIT_FRAMES, game_module.HEAL_WAIT_PER_MON = saved


def check_nurse(emu, maps: dict) -> dict:
    """nurse_mechanics_match: the recorded Viridian nurse heal replayed on the
    sim, compared at every call, with red controls."""
    real, counter, homes = record_nurse(emu)
    mine = replay_nurse(counter, homes, maps)
    result = {"calls": len(real), "match": 0, "failures": [], "controls": {}}

    def mismatches(sim_calls: list) -> list:
        wrong = []
        for index, (want, got) in enumerate(zip(real, sim_calls)):
            if want["call"] != got["call"]:
                wrong.append((index, "call", (want["call"], got["call"])))
                continue
            fields = [field for field in NURSE_FIELDS
                      if want["state"][field] != got["state"][field]]
            if fields:
                wrong.append((index, want["call"], {
                    field: (want["state"][field], got["state"][field])
                    for field in fields}))
        if len(sim_calls) != len(real):
            wrong.append(("length", (len(real), len(sim_calls))))
        return wrong

    wrong = mismatches(mine)
    result["match"] = len(real) - len(wrong) if not any(
        item[0] == "length" for item in wrong) else 0
    result["failures"] = wrong
    for control in ("wait 0", "wait 400", "wait six mons", "choice",
                    "deaf", "no heal"):
        result["controls"][control] = len(
            mismatches(replay_nurse(counter, homes, maps, control)))
    return result


# -- arrivals (Track C concern 7) ----------------------------------------------

# Frames the emulator is given after a connection step (the step is 16) and
# held for at a door exit (as Navigator._hold_until_warp).
CROSS_FRAMES = 60
EXIT_HOLD_FRAMES = 150


def arrival_cases(emu, maps: dict, stems: list[tuple[str, Path]]) -> list:
    """One free snapshot per map; from it each building exit (a south arrow
    warp mat, pret TryArrowWarp) that lands on an outdoor door, held south
    from the tile north of it, and one tile on each connected edge."""
    from pokellmon.sim.game import ARROW_WARPS, MB_WARP_DOOR
    snaps: dict = {}
    for run, stem in stems:
        emu.load_state_from(stem.with_suffix(".state"))
        state = read_state(emu)
        key = (state["map_group"], state["map_num"])
        if state["situation"] == "free" and key in maps:
            snaps.setdefault(key, stem)
    cases = []
    for key, stem in sorted(snaps.items()):
        data = maps[key]
        doors = set()
        for warp in data["warps"]:
            target, arrive = tuple(warp["to"]), warp["arrive"]
            if arrive is None or target not in maps or (target, arrive) in doors \
                    or ARROW_WARPS.get(data["behaviors"][warp["y"]][warp["x"]]) \
                    != "down":
                continue
            if maps[target]["behaviors"][arrive[1]][arrive[0]] != MB_WARP_DOOR:
                continue
            doors.add((target, arrive))
            cases.append(("door", key, stem, [(warp["x"], warp["y"] - 1)],
                          "down", (target, arrive[0], arrive[1] + 1)))
        for link in data["connections"]:
            if tuple(link["to"]) not in maps:
                continue
            width, height = data["width"], data["height"]
            edge = {"up": [(x, 0) for x in range(width)],
                    "down": [(x, height - 1) for x in range(width)],
                    "left": [(0, y) for y in range(height)],
                    "right": [(width - 1, y) for y in range(height)]}[
                        link["direction"]]
            cases.append(("connection", key, stem, edge, link["direction"],
                          tuple(link["to"])))
    return cases


def check_arrivals(emu, maps: dict, stems: list[tuple[str, Path]]) -> dict:
    """arrivals_match_emulator: a building exit ends on the tile south of
    the outdoor door once the warp settles, a connection step on the
    matched edge tile of the next map, and SimGame agrees."""
    from pokellmon.runner import settle_after_warp
    from pokellmon.maps import MAPS
    result = {"cases": 0, "ok": 0, "skipped": 0, "failures": []}
    for kind, key, stem, starts, direction, expect in arrival_cases(
            emu, maps, stems):
        start = None
        for tile in starts:
            emu.load_state_from(stem.with_suffix(".state"))
            nav = Navigator(emu, None, enforce_seen=False, hand_over=True)
            state = read_state(emu)
            if nav._walk_to_tile(MAPS[key], tile,
                                 nav._dynamic_objects(state)) == "ok" \
                    and read_state(emu)["situation"] == "free":
                start = tile
                break
        if start is None:
            result["skipped"] += 1  # no free tile reachable on that side
            continue
        state = read_state(emu)
        game = fixture_game(state | {"object_homes": object_homes(emu)}, maps)
        if kind == "door":
            nav._hold_until_warp(direction, expect[0], key, EXIT_HOLD_FRAMES)
            after = settle_after_warp(emu)
            game.hold(direction, EXIT_HOLD_FRAMES // 16)
            game.advance(EXIT_HOLD_FRAMES)
        else:
            emu.hold(direction)
            emu.step(16)
            emu.release(direction)
            emu.step(CROSS_FRAMES)
            after = read_state(emu)
            game.walk(direction)
            game.advance(16 + CROSS_FRAMES)
        real = ((after["map_group"], after["map_num"]), after["x"], after["y"])
        sim = (game.key, game.x, game.y)
        if kind == "door":
            expected = expect
        else:
            width, height = maps[expect]["width"], maps[expect]["height"]
            on_edge = {"up": real[2] == height - 1, "down": real[2] == 0,
                       "left": real[1] == width - 1, "right": real[1] == 0}[
                           direction]
            expected = real if real[0] == expect and on_edge else None
        result["cases"] += 1
        result[kind] = result.get(kind, 0) + 1
        if real == sim == expected:
            result["ok"] += 1
        else:
            result["failures"].append((kind, key, start, direction,
                                       real, sim, expected))
    return result


# -- wild encounters (B2) -------------------------------------------------------

# ---------------------------------------------------------------------------
# Pre-set before encounter_rate_matches first ran.
# 1. Exact, per step: from the emulator's RNG states at the frame a grass
#    step's encounter check runs, SimGame's walk must leave the same wild
#    generator state, rate buff, step count and previous behaviour, and start
#    the same wild mon (species, level, personality, IVs). The overworld
#    advances Random() once a frame before the field input runs, so the
#    check sees the frame-start gRngValue advanced once (ENCOUNTER_FRAME_DRAWS,
#    measured on calibration seeds 0-19, which are not evaluated).
# 2. Rate: the share of seeded walks with an encounter within
#    ENCOUNTER_WINDOW steps, emulator k of n, must lie in the two-sided 99%
#    binomial interval around SimGame's own share p (its sequential RNG,
#    SIM_WALKS walks): |k - n*p| <= Z_99 * sqrt(n*p*(1-p)) + 0.5.
ENCOUNTER_FRAME_DRAWS = 1
ENCOUNTER_SEEDS = range(100, 400)   # emulator walks per pattern
ENCOUNTER_WINDOW = 10               # steps per walk
SIM_WALKS = 20_000
Z_99 = 2.576
# ---------------------------------------------------------------------------
G_RNG_VALUE = 0x03005000            # gRngValue (sim_battle_check.py)
S_WILD_ENCOUNTER_DATA = 0x020386D0  # scratch/pret/BPRE.ld
G_ENEMY_PARTY = 0x0202402C
# Route 1 (deepseek_flash_v031_newgame_seed1 step 192 stands at (13, 39) in
# its grass): A walks north and south on grass, B east and west between
# grass and path (so the behaviour changes and the global dice roll).
ENCOUNTER_SNAPSHOT = ("deepseek_flash_v031_newgame_seed1", 192)
ENCOUNTER_PATTERNS = {"A": ((13, 39), ("up", "down")),
                      "B": ((13, 35), ("right", "left"))}
STEP_FRAMES, HOLD_FRAMES = 36, 16   # Navigator._step


INTERLEAVE_SEARCH = 400  # draws a personality search can take


def interleaved_rng(at: int):
    """An Rng whose draw number ``at`` is preceded by one extra advance (a
    VBlank's Random() landing inside a long loop)."""
    from pokellmon.sim.rng import Rng

    class Interleaved(Rng):
        drawn = 0

        def next(self) -> int:
            self.drawn += 1
            if self.drawn == at:
                super().next()
            return super().next()
    return Interleaved


def hold_battle(game, mon, slot) -> None:
    """The encounter check's battle hook: the battle is left pending
    (``wild_mon`` stays set), as the check reads the started mon."""


def wild_data(emu):
    import struct
    from pokellmon.sim.game import WildEncounterData
    rng, prev, buff, steps = struct.unpack_from(
        "<IHHB", emu.read_bytes(S_WILD_ENCOUNTER_DATA, 9))
    return WildEncounterData(rng, prev, buff, steps)


def check_encounters(emu, maps: dict) -> dict:
    """encounter_rate_matches on Route 1 grass (bound above)."""
    import math
    from mgba._pylib import ffi
    from outcome_table import TABLES
    from pokellmon.maps import MAPS
    from pokellmon.sim.game import TILE_ENCOUNTER_NONE
    from pokellmon.sim.rng import Rng, advance
    from pokellmon.state import parse_mon
    core = emu.core._core
    tables, rates = wild_tables()
    run, step = ENCOUNTER_SNAPSHOT
    emu.load_state_from(TABLES / run / "snap" / f"step_{step}.state")
    result = {"steps": 0, "exact": 0, "encounters": 0, "failures": [],
              "rates": {}, "interleaved": 0, "interleave_at": []}

    def raw() -> bytes:
        return bytes(ffi.buffer(emu.core.save_raw_state()))

    def load(data: bytes) -> None:
        emu.core.load_raw_state(ffi.new("unsigned char[]", data))

    def seed(value: int) -> None:
        core.busWrite32(core, G_RNG_VALUE, (value * 2654435761 + 1)
                        & 0xFFFFFFFF)
        core.busWrite32(core, S_WILD_ENCOUNTER_DATA, (value * 40503 + 7)
                        & 0xFFFFFFFF)
        core.busWrite16(core, S_WILD_ENCOUNTER_DATA + 6, 0)  # rate buff
        core.busWrite8(core, S_WILD_ENCOUNTER_DATA + 8, 0)   # steps

    starts = {}
    origin = raw()
    for name, (tile, _) in ENCOUNTER_PATTERNS.items():
        for attempt in range(50):  # reach the start without a battle
            load(origin)
            seed(attempt)
            nav = Navigator(emu, None, enforce_seen=False, hand_over=True)
            state = read_state(emu)
            if nav._walk_to_tile(MAPS[(3, 19)], tile,
                                 nav._dynamic_objects(state)) == "ok" \
                    and not read_state(emu)["in_battle"]:
                starts[name] = raw()
                break
    for name, (tile, directions) in ENCOUNTER_PATTERNS.items():
        hits = 0
        for value in ENCOUNTER_SEEDS:
            load(starts[name])
            seed(value)
            state = read_state(emu)
            game = fixture_game(state | {"object_homes": object_homes(emu)},
                                maps)
            game.encounters, game.encounter_rates = tables, rates
            game.on_wild_encounter = hold_battle
            hit = False
            for index in range(ENCOUNTER_WINDOW):
                direction = directions[index % 2]
                before = wild_data(emu)
                enemy = emu.read_u32(G_ENEMY_PARTY)
                check_seeds = []  # gRngValue at the start of each check
                seen = (before, enemy)
                emu.hold(direction)
                for frame in range(STEP_FRAMES):
                    if frame == HOLD_FRAMES:
                        emu.release(direction)
                    start = emu.read_u32(G_RNG_VALUE)
                    emu.step(1)
                    now = (wild_data(emu), emu.read_u32(G_ENEMY_PARTY))
                    if now != seen:
                        # A frame that ran past VBlank (the personality
                        # search of a new mon) finishes in the next one.
                        if seen[1] == enemy:
                            check_seeds.append(start)
                        seen = now
                after = read_state(emu)
                real_wild = wild_data(emu)
                real_mon = None
                if emu.read_u32(G_ENEMY_PARTY) != enemy:
                    mon = emu.read_bytes(G_ENEMY_PARTY, 100)
                    parsed = parse_mon(mon)
                    real_mon = (parsed["species"], parsed["level"],
                                emu.read_u32(G_ENEMY_PARTY))
                game.wild = copy.deepcopy(before)
                game.wild_mon = None
                start_state = game.snapshot()
                seeds = list(check_seeds)
                wild_step = type(game)._wild_step
                rng_type = [Rng]

                def seeded_check(game=game, seeds=seeds, wild_step=wild_step):
                    # Each check sees the RNG of the emulator's check frame. A
                    # check off grass that leaves the previous behaviour as it
                    # was changes nothing in RAM, so the emulator shows no
                    # frame for it (it draws nothing either).
                    if game.encounter_type(game.x, game.y) \
                            == TILE_ENCOUNTER_NONE and \
                            game.wild.prev_behavior == game.behavior(
                                game.x, game.y):
                        game.rng = Rng(0)
                    else:
                        game.rng = rng_type[0](advance(
                            seeds.pop(0), ENCOUNTER_FRAME_DRAWS)
                            if seeds else 0)
                    wild_step(game)
                game._wild_step = seeded_check
                game.walk(direction)
                sim_mon = ((game.wild_mon.species, game.wild_mon.level,
                            game.wild_mon.personality)
                           if game.wild_mon is not None else None)
                if real_mon is not None and sim_mon is not None \
                        and real_mon != sim_mon:
                    # The new mon's personality search ran past VBlank,
                    # whose handler draws Random() once: exact if one draw
                    # interleaved somewhere in the search gives the
                    # emulator's mon (as sim_battle_check's
                    # make_wild_matches_emulator).
                    for at in range(1, INTERLEAVE_SEARCH):
                        game.restore(start_state)
                        seeds[:] = check_seeds
                        rng_type[0] = interleaved_rng(at)
                        game.walk(direction)
                        if game.wild_mon is not None and (
                                game.wild_mon.species, game.wild_mon.level,
                                game.wild_mon.personality) == real_mon:
                            result["interleaved"] += 1
                            result["interleave_at"].append(at)
                            break
                    else:
                        game.restore(start_state)
                        seeds[:] = check_seeds
                        rng_type[0] = Rng
                        game.walk(direction)
                del game._wild_step
                sim_mon = ((game.wild_mon.species, game.wild_mon.level,
                            game.wild_mon.personality)
                           if game.wild_mon is not None else None)
                result["steps"] += 1
                same = ((after["x"], after["y"]) == (game.x, game.y)
                        and real_wild == game.wild and real_mon == sim_mon
                        and not seeds)  # as many checks as the emulator
                result["exact"] += same
                if not same and len(result["failures"]) < 10:
                    result["failures"].append(
                        (name, value, index, (after["x"], after["y"]),
                         (game.x, game.y), real_wild, game.wild,
                         real_mon, sim_mon))
                if real_mon is not None:
                    result["encounters"] += 1
                    hit = True
                    break
            hits += hit
        # SimGame alone, its own RNG, from the same start.
        load(starts[name])
        state = read_state(emu)
        homes = object_homes(emu)
        sim_hits = 0
        game = fixture_game(state | {"object_homes": homes}, maps)
        game.encounters, game.encounter_rates = tables, rates
        game.on_wild_encounter = hold_battle
        fresh = game.snapshot()
        for value in range(SIM_WALKS):
            game.restore(fresh)
            game.rng = Rng(value * 2654435761 + 1)
            game.wild = wild_data(emu)
            game.wild.rng_state = (value * 40503 + 7) & 0xFFFFFFFF
            game.wild.rate_buff = game.wild.steps = 0
            for index in range(ENCOUNTER_WINDOW):
                game.walk(directions[index % 2])
                if game.wild_mon is not None:
                    sim_hits += 1
                    break
        n = len(ENCOUNTER_SEEDS)
        p = sim_hits / SIM_WALKS
        bound = Z_99 * math.sqrt(n * p * (1 - p)) + 0.5
        result["rates"][name] = (hits, n, round(p, 4),
                                 abs(hits - n * p) <= bound)
    return result


# -- whiteout (B2) ----------------------------------------------------------------

BLACKOUT_STATE = ROOT / "states/blackout_pending.state"
SB1_MONEY, SB2_MONEY_KEY = 0x0290, 0x0F20   # money is XORed with the key
SB1_LAST_HEAL = 0x1C                          # lastHealLocation: group, num
SB1_FLAGS = 0x0EE0
FLAG_BADGE01_GET = 0x820                      # pret constants/flags.h
WHITEOUT_LOW_MONEY = 10
WHITEOUT_FRAMES = 600


def respawn_point(heal: tuple[int, int]) -> tuple:
    """pret heal_location.c SetWhiteoutRespawnWarpAndHealerNpc for the
    fixture's maps: the last heal location's respawn map, at (8, 5) in the
    player's house and (7, 4) in a Pokemon Center."""
    from pokellmon.maps import MAPS
    data = json.loads((ROOT / "scratch/pret/ref/src/data/heal_locations.json")
                      .read_text())
    by_id = {entry["id"]: key for key, entry in MAPS.items()}
    for entry in data["heal_locations"]:
        if by_id.get(entry["map"]) == tuple(heal):
            key = by_id[entry["respawn_map"]]
            home = entry["respawn_map"] == "MAP_PALLET_TOWN_PLAYERS_HOUSE_1F"
            return (key, 8, 5) if home else (key, 7, 4)
    raise ValueError(f"no heal location for {heal}")


def check_whiteout(emu, maps: dict) -> dict:
    """whiteout_matches: states/blackout_pending.state (a fainted party on
    Route 1) played out on the emulator against SimGame.whiteout()."""
    from pokellmon.state import (SAVE_BLOCK1_PTR, SAVE_BLOCK2_PTR,
                                 read_save_block, u8, u32)

    def facts(state: dict, money: int) -> dict:
        player = next(obj for obj in state["object_events"]
                      if obj["is_player"])
        return {"map": (state["map_group"], state["map_num"]),
                "position": (state["x"], state["y"]),
                "facing": player["facing"], "money": money,
                "party": [(mon["hp"], mon["max_hp"], mon["status"],
                           [(move["pp"], move["max_pp"])
                            for move in mon["moves"]])
                          for mon in state["party"]]}

    def money_of() -> int:
        save1 = read_save_block(emu, SAVE_BLOCK1_PTR)
        save2 = read_save_block(emu, SAVE_BLOCK2_PTR)
        return u32(save1, SB1_MONEY) ^ u32(save2, SB2_MONEY_KEY)

    core = emu.core._core
    results = []
    # The state as saved, then variants written into its save block: the
    # last heal place Viridian City with one badge, and too little money.
    for heal_to, badges, money in ((None, 0, None), ((3, 1), 1, None),
                                   (None, 0, WHITEOUT_LOW_MONEY)):
        emu.load_state_from(BLACKOUT_STATE)
        base1 = emu.read_u32(SAVE_BLOCK1_PTR)
        base2 = emu.read_u32(SAVE_BLOCK2_PTR)
        if heal_to is not None:
            core.busWrite8(core, base1 + SB1_LAST_HEAL, heal_to[0])
            core.busWrite8(core, base1 + SB1_LAST_HEAL + 1, heal_to[1])
        for badge in range(badges):
            flag = FLAG_BADGE01_GET + badge
            address = base1 + SB1_FLAGS + flag // 8
            core.busWrite8(core, address,
                           emu.read_u8(address) | 1 << flag % 8)
        if money is not None:
            core.busWrite32(core, base1 + SB1_MONEY,
                            money ^ emu.read_u32(base2 + SB2_MONEY_KEY))
        before = read_state(emu)
        save1 = read_save_block(emu, SAVE_BLOCK1_PTR)
        heal = (u8(save1, SB1_LAST_HEAL), u8(save1, SB1_LAST_HEAL + 1))
        game = fixture_game(before | {"object_homes": object_homes(emu)},
                            maps)
        game.money = money_of()
        game.respawn = respawn_point(heal)
        start = (before["map_group"], before["map_num"])
        for frame in range(WHITEOUT_FRAMES):  # A taps for text on the way
            emu.press("a") if frame % 20 == 0 else emu.step(1)
            state = read_state(emu)
            if (state["map_group"], state["map_num"]) != start:
                break
        emu.step(20)  # CB2_WhiteOut sets the player facing north
        real = facts(read_state(emu), money_of())
        lost = game.whiteout()
        sim = facts(game.state(), game.money)
        results.append({"real": real, "sim": sim, "lost": lost,
                        "fainted": all(mon["hp"] == 0
                                       for mon in before["party"])})
    return results


def snapshot_states(emu, rows: list[dict]) -> dict:
    from outcome_table import TABLES
    states = {}
    for row in rows:
        key = (row["run"], row["step"])
        if key not in states:
            emu.load_state_from(TABLES / row["run"] / "snap"
                                / f"step_{row['step']}.state")
            states[key] = read_state(emu) | {"object_homes": object_homes(emu)}
    return states


def run_checks(only: str = "", limit: int = 0) -> int:
    from outcome_table import ROM, STATES
    from pokellmon.emu import Emu
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    maps = pret_maps()
    stems = snapshot_stems()
    if limit:
        stems = stems[:limit]
    failed = False
    rows = load_rollouts()
    start_pages = {}
    for row in rows:
        talks = conversations(row)
        if row["start"]["situation"] in ("dialogue", "choice") and talks:
            if talks[0][1]:
                start_pages.setdefault((row["run"], row["step"]),
                                       talks[0][1])
    if only in ("", "prompts"):
        result = check_prompts(emu, maps, stems, start_pages)
        ok = (result["prompt_ok"] == result["prompts"]
              and result["state_ok"] == result["states"])
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} prompts_match_replay: "
              f"{result['prompt_ok']}/{result['prompts']} planner prompts "
              f"line for line ({result['known']} with known differences); "
              f"state() equal on {result['state_ok']}/{result['states']} "
              f"snapshots; skipped: {result['no_planner']} without a planner "
              f"call, {result['battle']} in battle, {result['unported']} on an "
              f"unported screen")
        for failure in result["failures"][:10]:
            print("   ", failure)
    if only in ("", "arrivals"):
        result = check_arrivals(emu, maps, stems)
        ok = result["cases"] > 0 and result["ok"] == result["cases"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} arrivals_match_emulator: "
              f"{result['ok']}/{result['cases']} building exits end south of "
              f"the outdoor door and connection steps on the matched edge "
              f"tile, on the emulator and in SimGame ({result.get('door', 0)} "
              f"exits, {result.get('connection', 0)} connections; "
              f"{result['skipped']} with no reachable start tile)")
        for failure in result["failures"][:10]:
            print("   ", failure)
    if only in ("", "encounters"):
        result = check_encounters(emu, maps)
        ok = (result["steps"] > 0 and result["exact"] == result["steps"]
              and all(entry[3] for entry in result["rates"].values()))
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} encounter_rate_matches: "
              f"{result['exact']}/{result['steps']} Route 1 grass steps leave "
              f"the same wild state and start the same mon from the "
              f"emulator's RNG ({result['encounters']} encounters, "
              f"{result['interleaved']} with a VBlank draw inside the "
              f"personality search, at draws {result['interleave_at']}); walks "
              f"with an encounter in {ENCOUNTER_WINDOW} steps, emulator k/n "
              f"vs SimGame p, in the 99% bound: "
              + ", ".join(f"{name} {hits}/{n} vs {p} "
                          f"{'ok' if inside else 'OUT'}"
                          for name, (hits, n, p, inside)
                          in result["rates"].items()))
        for failure in result["failures"][:10]:
            print("   ", failure)
    if only in ("", "whiteout"):
        results = check_whiteout(emu, maps)
        ok = all(result["fainted"] and result["real"] == result["sim"]
                 for result in results)
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} whiteout_matches: "
              f"blackout_pending.state and 2 variants end at the same map, "
              f"tile, facing, money and healed party on the emulator and in "
              f"SimGame: " + "; ".join(
                  f"{result['real']['map']} {result['real']['position']} "
                  f"lost {result['lost']}" for result in results))
        for result in results:
            if result["real"] != result["sim"]:
                print("    real", result["real"])
                print("    sim ", result["sim"])
    if only in ("", "moves", "talk", "gifts"):
        if limit:
            rows = rows[:limit]
        from outcome_table import ForcedLabel  # noqa: F401
        stale = {row["executor"] for row in rows} - {forced_label_hash()}
        if stale:
            print("FAIL recordings: outcome_table.ForcedLabel changed since "
                  "they were recorded; record again")
            return 1
        states = snapshot_states(emu, rows)
        signs = sign_pages(rows)
    if only in ("", "moves"):
        result = check_moves(rows, states, maps, signs)
        supported = sum(counts.get("supported", 0)
                        for counts in result["tally"].values())
        matched = sum(counts.get("match", 0)
                      for counts in result["tally"].values())
        ok = matched == supported
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} moves_match_outcomes: "
              f"{matched}/{supported} supported door, exit and area rows "
              f"end on the same map, position, visited maps, seen tiles and "
              f"checkpoints")
        for label_kind, counts in sorted(result["tally"].items()):
            print(f"    {label_kind}: {counts}")
        print(f"    also equal: steps {result['extra']['steps']}, RECENT "
              f"{result['extra']['recent']}, thread "
              f"{result['extra']['thread']}, target history "
              f"{result['extra']['history']} of {supported}")
        for failure in result["failures"][:12]:
            print("   ", json.dumps(failure)[:400])
        print(f"    replayed-people tier mismatches: "
              f"{len(result['moving_failures'])}",
              json.dumps(result["moving_failures"][:8]))
    if only in ("", "talk"):
        result = check_talks(rows, states, maps, signs)
        supported = sum(counts.get("supported", 0)
                        for counts in result["tally"].values())
        matched = sum(counts.get("match", 0)
                      for counts in result["tally"].values())
        known = sum(counts.get("nav difference", 0)
                    for counts in result["tally"].values())
        ok = matched + known == supported
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} talk_mechanics_match: "
              f"{matched}/{supported} supported person and sign rows give "
              f"the same journal and clues, with the fixture's items, party "
              f"and flags applied on the same A press (effect timing only: "
              f"the effects come from the recording)")
        for label_kind, counts in sorted(result["tally"].items()):
            print(f"    {label_kind}: {counts}")
        extra = result["extra"]
        print(f"    also equal: position {extra['position']}, steps "
              f"{extra['steps']}, journal with step numbers "
              f"{extra['journal_steps']}, RECENT {extra['recent']}, talk "
              f"and read memory {extra['talks']} of {supported}")
        if result["nav_failures"]:
            print(f"    known navigation differences: "
                  f"{len(result['nav_failures'])}",
                  json.dumps(result["nav_failures"])[:400])
        for failure in result["failures"][:12]:
            print("   ", json.dumps(failure)[:600])
        print(f"    replayed-people tier mismatches: "
              f"{len(result['moving_failures'])}",
              json.dumps(result["moving_failures"][:8]))
    if only in ("", "gifts"):
        result = check_gifts(rows, states, maps)
        ok = (result["sliced"] > result["calibration"] > 0
              and result["match"] == result["sliced"]
              and all(count == result["sliced"]
                      for fanfare, count in result["controls"].items()
                      if fanfare != "deaf to A")
              and result["controls"]["deaf to A"] == GIFT_DEAF_TO_A_ROWS
              and result["deaf_within"])
        failed |= not ok
        others = result["sliced"] - result["calibration"]
        print(f"{'PASS' if ok else 'FAIL'} gift_mechanics_match: "
              f"{result['match']}/{result['sliced']} recorded starter gifts "
              f"({result['calibration_match']}/{result['calibration']} "
              f"measured per frame, {result['match'] - result['calibration_match']}"
              f"/{others} others; of {result['rows']} party rows) give the "
              f"same pages, typing, yes/no boxes, call results and party at "
              f"every call from the YES through givemon to the nickname NO; "
              f"{len(result['texts'])} received texts; red controls, rows "
              f"failing (fanfare frames, each expected {result['sliced']}, "
              f"or a printer deaf to A, expected {GIFT_DEAF_TO_A_ROWS}, all "
              f"among the {result['sped']} rows where A or B speeds a gift "
              f"page up at a read {result['deaf_within']}): "
              f"{result['controls']}")
        for failure in result["failures"][:8]:
            print("   ", json.dumps(failure)[:400])
    if only in ("", "nurse"):
        result = check_nurse(emu, maps)
        ok = (result["match"] == result["calls"]
              and all(count for count in result["controls"].values()))
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} nurse_mechanics_match: "
              f"{result['match']}/{result['calls']} calls of the recorded "
              f"Viridian nurse heal (welcome, question with its multichoice "
              f"read as dialogue, the heal's pages and wait, HP/PP/status "
              f"restored) give the same situation, text, page, readiness and "
              f"party on the sim; red controls, mismatching calls: "
              f"{result['controls']}")
        for failure in result["failures"][:8]:
            print("   ", json.dumps(failure)[:500])
    return 1 if failed else 0


if __name__ == "__main__":
    main()
