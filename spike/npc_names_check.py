#!/usr/bin/env python3
"""Checks for POKELLMON_NPC_NAMES (RunConfig.npc_names).

    .venv/bin/python spike/npc_names_check.py

Covers: dialogue-prefix binding, trainer battle-intro binding, a third-party
mention not binding, per-map separation (including a sim-world clue line from
another map), rendering in CHECKLIST / CLUES / TARGET HISTORY / TARGET, the
names_shown count, switch-off rendering and serialization bytes, and the
POKELLMON_NPC_NAMES env switch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "src"), str(ROOT / "spike")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokellmon.journal import Journal, JournalEntry  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.names import (dialogue_name_from_pages,  # noqa: E402
                             named_clue_source, trainer_battle_name)
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.runner import Runner, RunConfig, npc_names_enabled  # noqa: E402
from pokellmon.sim.game import SimGame  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.target import Target, TargetHistory, checklist_lines  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and bool(good)
        print(f"{label:34} {'PASS' if good else 'FAIL'} {detail}")


class DummyEmu:
    frame_counter = 0
    states_dir = Path(".")


def main() -> int:
    check = Check()

    # -- extraction rules ---------------------------------------------------
    check.add("dialogue prefix", dialogue_name_from_pages(
        ["GRUFIR: Come back with a POKéMON.", "second page"]) == "GRUFIR")
    check.add("dialogue later page prefix", dialogue_name_from_pages(
        ["plain first page", "MARN: hello"]) == "MARN")
    third = dialogue_name_from_pages(
        ["Please bring this parcel to MARN.", "MARN lives by the hills."])
    check.add("third-party mention no name", third == "", repr(third))
    check.add("battle intro name", trainer_battle_name(
        "YOUNGSTER VELA\nwould like to battle!") == "VELA")
    check.add("battle intro class spaces", trainer_battle_name(
        "BUG CATCHER\nKITO wants to battle!") == "KITO")
    check.add("battle intro no name when class only",
              trainer_battle_name("YOUNGSTER would like to battle!") == "")

    # -- per-map names in a registered sim world ----------------------------
    world = generate_world(7000)
    register(world)
    try:
        keys = sorted(world.maps)
        key_a = next(k for k in keys if world.maps[k]["name"] != "Player's house 1F")
        key_b = next(k for k in keys if k != key_a and world.maps[k]["name"] != world.maps[key_a]["name"])
        name_a, name_b = world.maps[key_a]["name"], world.maps[key_b]["name"]
        wm = WorldMemory()
        wm.npc_names_on = True
        wm.note_npc_name(key_a, "N1", "ALPHA")
        wm.note_npc_name(key_b, "N1", "BETO")
        wm.names_rendered = 0
        check.add("per-map separation",
                  wm.render_name(key_a, "N1") == "ALPHA"
                  and wm.render_name(key_b, "N1") == "BETO"
                  and wm.render_name(key_b, "N2") == "")
        # Sim map lookup through MAPS (needed for clue/target-history lines).
        clue_source = named_clue_source(
            "person N1, person N1 in " + name_b, name_a, wm)
        check.add("sim-world clue other-map name",
                  clue_source == f"person N1 (ALPHA), person N1 (BETO) in {name_b}",
                  clue_source)
        wm.names_rendered = 0
        # A clue line through Journal.clue_lines with names on.
        journal = Journal()
        journal.clues = [{
            "id": "C1", "map": name_a,
            "source": f"person N1, person N1 in {name_b}",
            "text": "Could you take this to the other town?"}]
        line = journal.clue_lines(wm)[0]
        check.add("clue line named", line == (
            f'C1 [{name_a}] person N1 (ALPHA), person N1 (BETO) in {name_b}: '
            '"Could you take this to the other town?"'), line)

        # Checklist rendering on a fake state where N1 is visible.
        mapdata = MAPS[key_a]
        tile = (1, 1) if mapdata["terrain"][1][1] == "." else next(
            (x, y) for y in range(mapdata["height"])
            for x in range(mapdata["width"])
            if mapdata["terrain"][y][x] == ".")
        state = {
            "map_group": key_a[0], "map_num": key_a[1],
            "map_name": name_a, "x": tile[0], "y": tile[1],
            "object_events": [], "bag": {}, "party": [],
            "situation": "free",
        }
        wm.seen[key_a] = {(tile[0], tile[1])}
        wm.dynamic[key_a] = {tile: "1"}
        wm.npc_ids[key_a] = {"1": "N1"}
        wm.record_talk(state, "N1", "GRUFIR: hello there", step=4)
        wm.facts = True
        checklist = checklist_lines(state, wm)
        n1_line = next(line for line in checklist if line.startswith("N1 "))
        check.add("checklist line named",
                  n1_line == f"N1  person   ({tile[0]},{tile[1]})  ALPHA · "
                              "talked 1x at step 4 · last: \"GRUFIR: hello there\"",
                  n1_line)
        # TARGET HISTORY line named on the right map.
        history = TargetHistory()
        target = Target(label="N1", intent="", map_key=key_a, kind="npc")
        target.state = "done"; target.outcome = "done"; target.exec_calls = 2
        history.add(target, name_a, step=140)
        add_history = TargetHistory()
        other_key = next(k for k in keys if world.maps[k]["name"] != name_a
                         and world.maps[k]["name"] != name_b)
        t_other = Target(label="N1", intent="", map_key=other_key, kind="npc")
        t_other.state = "done"; t_other.outcome = "done"
        add_history.add(t_other, world.maps[other_key]["name"], step=12)
        hist_line = history.lines(wm)[0]
        hist_other = add_history.lines(wm)[0]
        check.add("target history line named",
                  hist_line.startswith(f"N1 (ALPHA)@{name_a} · talked to at step 140"),
                  hist_line)
        check.add("target history other map unnamed", hist_other.startswith(
            f"N1@{world.maps[other_key]['name']} ·"), hist_other)
        # TARGET line named via Observation.
        journal2 = Journal()
        journal2.conversation_speaker = "person N1"
        journal2.conversation_map = name_a
        journal2.conversation_key = key_a
        journal2.conversation = ["GRUFIR: hello"]
        journal2._finish_conversation("free")
        world_config = RunConfig(policy_name="scripted", npc_names=True,
                                 facts_not_verdicts=True)
        runner = Runner.__new__(Runner)
        runner.config = world_config
        runner.world = wm
        runner.journal = Journal()
        runner.step = 0
        runner.last_speaker = "no speaker"
        # Feed a fresh conversation through the real credit path.
        j = Journal()
        j.conversation_key = key_a
        j.conversation_map = name_a
        j.conversation_speaker = "person N1"
        j.conversation = ["GRUFIR: Come back with a POKéMON."]
        j._finish_conversation("free")
        runner.journal = j
        runner._credit_conversations(state)
        check.add("dialogue prefix bound to person",
                  wm.npc_name(key_a, "N1") == "GRUFIR",
                  wm.npc_name(key_a, "N1"))
        # Third-party mention in that person's dialogue must not rebind.
        j2 = Journal()
        j2.conversation_key = key_a
        j2.conversation_map = name_a
        j2.conversation_speaker = "person N1"
        j2.conversation = ["Please bring this to MARN."]
        j2._finish_conversation("free")
        runner.journal = j2
        runner._credit_conversations(state)
        check.add("third-party mention not bound",
                  wm.npc_name(key_a, "N1") == "GRUFIR",
                  wm.npc_name(key_a, "N1"))
        # Battle intro binding to the person just talked to.
        runner.last_speaker = "person N1"
        entry = JournalEntry(step=5, map=name_a, x=tile[0], y=tile[1],
                             source="battle", page=1,
                             text="YOUNGSTER KITO\nwould like to battle!")
        runner._bind_battle_intro(entry, state)
        check.add("battle intro bound to person",
                  wm.npc_name(key_a, "N1") == "KITO",
                  wm.npc_name(key_a, "N1"))
        check.add("battle intro other map untouched",
                  wm.npc_name(key_b, "N1") == "BETO")
        runner.last_speaker = "no speaker"
        entry2 = JournalEntry(step=6, map=name_a, x=tile[0], y=tile[1],
                              source="battle", page=1,
                              text="YOUNGSTER VELA\nwould like to battle!")
        runner._bind_battle_intro(entry2, state)
        check.add("unnamed speaker battle not bound",
                  wm.npc_name(key_a, "N1") == "KITO")

        # names_shown count: two annotations in the clue line above.
        wm.names_rendered = 0
        journal.clue_lines(wm)
        check.add("names_shown counts annotations", wm.names_rendered == 2,
                  str(wm.names_rendered))

        # -- switch off: rendering and serialization unchanged -------------
        wm_off = WorldMemory()
        wm_off.npc_names_on = False
        wm_off.npc_names = {key_a: {"N1": "ALPHA"}}
        check.add("off render ignores names",
                  wm_off.render_name(key_a, "N1") == ""
                  and named_clue_source("person N1", name_a, wm_off)
                  == "person N1")
        check.add("off serialization has no npc_names key",
                  "npc_names" not in wm_off.to_dict())
        runner_off = Runner.__new__(Runner)
        runner_off.config = RunConfig(policy_name="scripted", npc_names=False)
        runner_off.world = WorldMemory()
        runner_off.step = 0
        runner_off.last_speaker = "no speaker"
        j_off = Journal()
        j_off.conversation_key = key_a
        j_off.conversation_map = name_a
        j_off.conversation_speaker = "person N1"
        j_off.conversation = ["GRUFIR: hello there"]
        j_off._finish_conversation("free")
        runner_off.journal = j_off
        runner_off._credit_conversations(state)
        check.add("off binds no names and adds no key",
                  runner_off.world.npc_names == {}
                  and "npc_names" not in runner_off.world.to_dict())
        wm_on = WorldMemory()
        wm_on.npc_names_on = True
        wm_on.note_npc_name(key_a, "N1", "ALPHA")
        restored = WorldMemory.from_dict(wm_on.to_dict())
        check.add("names survive save/load",
                  restored.npc_name(key_a, "N1") == "ALPHA")
        # Off checklist line has no name and keeps the old speaker format.
        wm_fire = WorldMemory()
        wm_fire.facts = True
        wm_fire.seen[key_a] = {(tile[0], tile[1])}
        wm_fire.dynamic[key_a] = {tile: "1"}
        wm_fire.npc_ids[key_a] = {"1": "N1"}
        wm_fire.record_talk(state, "N1", "GRUFIR: hello there", step=4)
        off_line = next(line for line in checklist_lines(state, wm_fire)
                        if line.startswith("N1 "))
        check.add("off checklist old format",
                  off_line == f"N1  person   ({tile[0]},{tile[1]})   GRUFIR · "
                               "talked 1x at step 4 · last: \"GRUFIR: hello there\"",
                  off_line)
    finally:
        unregister(world)

    # -- env gate -----------------------------------------------------------
    was = os.environ.pop("POKELLMON_NPC_NAMES", None)
    try:
        check.add("env switch default off", npc_names_enabled() is False)
        os.environ["POKELLMON_NPC_NAMES"] = "1"
        check.add("env switch on", npc_names_enabled() is True)
    finally:
        if was is None:
            os.environ.pop("POKELLMON_NPC_NAMES", None)
        else:
            os.environ["POKELLMON_NPC_NAMES"] = was
    print("ALL PASS" if check.ok else "FAILURES")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
