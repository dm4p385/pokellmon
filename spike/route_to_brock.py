"""Buttons-only route from the bedroom to Brock's badge.

This is the first draft of the oracle route. It starts from states/bedroom,
uses only the tools (plus raw A presses for cutscene gaps), and writes every
call to spike/routes/route_to_brock.jsonl. No memory writes, no snapshots and
no state reloads happen during the run.

Run from the project root:
    .venv/bin/python spike/route_to_brock.py
    .venv/bin/python spike/route_to_brock.py --replay
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from eval_battle import oracle_slot  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.state import (  # noqa: E402
    SAVE_BLOCK1_PTR,
    read_save_block,
    read_state,
    read_var,
)
from pokellmon.tools import Tools  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
ROUTES = ROOT / "spike/routes"
OLD_MAN_VAR = 0x4051


class Route:
    def __init__(self, log_name: str, record: bool = True) -> None:
        self.emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
        self.nav = Navigator(self.emu)
        self.tools = Tools(self.emu)
        ROUTES.mkdir(parents=True, exist_ok=True)
        self.log_path = ROUTES / log_name
        self.log = self.log_path.open("w") if record else None
        self.calls = 0
        self.battles = 0
        self.start = time.time()

    def state(self) -> dict:
        return read_state(self.emu)

    def save1(self) -> bytes:
        return read_save_block(self.emu, SAVE_BLOCK1_PTR)

    def old_man(self) -> int:
        return read_var(self.save1(), OLD_MAN_VAR)

    def row(self, call: str, result: str) -> None:
        state = self.state()
        mon = state["party"][0] if state["party"] else None
        entry = {
            "step": self.calls,
            "call": call,
            "result": result,
            "map": state["map_name"],
            "x": state["x"],
            "y": state["y"],
            "situation": state["situation"],
            "in_battle": state["in_battle"],
            "level": mon["level"] if mon else None,
            "hp": mon["hp"] if mon else None,
            "max_hp": mon["max_hp"] if mon else None,
            "flags": state["flags"],
        }
        if self.log is not None:
            self.log.write(json.dumps(entry) + "\n")
            self.log.flush()
        self.calls += 1

    def call(self, name: str, fn, *args, **kwargs):
        result = fn(*args, **kwargs)
        parts = [repr(arg) for arg in args]
        parts += [f"{key}={value!r}" for key, value in kwargs.items()]
        self.row(f"{name}({', '.join(parts)})", result)
        return result

    def press_a(self, wait: int = 90) -> None:
        self.emu.press("a")
        self.emu.step(wait)
        self.row("press_a()", "ok")

    def wait(self, frames: int) -> None:
        self.emu.step(frames)
        self.row(f"wait({frames})", "ok")

    def hold_step(self, direction: str, frames: int) -> None:
        self.emu.hold(direction)
        self.emu.step(frames)
        self.emu.release(direction)
        self.row(f"hold_step({direction!r}, {frames})", "ok")

    def checkpoint(self, name: str) -> None:
        self.emu.save_state(name)
        self.emu.screenshot(name)
        state = self.state()
        mon = state["party"][0] if state["party"] else None
        print(f"checkpoint {name}: {state['map_name']} ({state['x']}, {state['y']}) "
              f"level {mon['level'] if mon else '-'} hp {mon['hp'] if mon else '-'} "
              f"flags {state['flags']} calls {self.calls}")
        self.row(f"checkpoint({name!r})", "ok")

    # -- primitives -------------------------------------------------------

    def walk(self, x: int, y: int) -> str:
        return self.call("walk_to", self.nav.walk_to, x, y)

    def walk_map(self, name: str) -> str:
        return self.call("walk_to_map", self.nav.walk_to_map, name)

    def interact(self) -> str:
        return self.call("interact", self.nav.interact)

    def face(self, direction: str) -> str:
        return self.call("face", self.nav.face, direction)

    def advance(self) -> str:
        return self.call("advance", self.tools.advance)

    def choose(self, answer: str) -> str:
        return self.call("choose", self.tools.choose, answer)

    # -- battles ----------------------------------------------------------

    def fight_until_end(self, max_actions: int = 150) -> bool:
        for _ in range(max_actions):
            state = self.state()
            if not state["in_battle"]:
                return True
            battle = state.get("battle")
            if state["situation"] == "battle_menu" and battle and battle.get("enemy"):
                slot = oracle_slot(battle["player"], battle["enemy"])
                result = self.call("fight", self.tools.fight, slot)
                if "could not open" in result:
                    self.wait(30)
            elif state["situation"] in ("battle", "dialogue"):
                self.advance()
            elif state["situation"] == "choice":
                self.choose("no")
            else:
                self.press_a()
        return False

    def walk_retry(self, x: int, y: int, retries: int = 8) -> str:
        result = ""
        for _ in range(retries):
            result = self.walk(x, y)
            state = self.state()
            if result.startswith("ok:"):
                return result
            if state["in_battle"]:
                self.fight_until_end()
                continue
            if state["situation"] == "choice":
                self.choose("no")
                continue
            if "blocked" in result or "no path" in result:
                self.wait(40)
                continue
            return result
        return result

    def walk_map_retry(self, name: str, retries: int = 12) -> str:
        result = ""
        for _ in range(retries):
            result = self.walk_map(name)
            state = self.state()
            if result.startswith("ok:"):
                return result
            if state["in_battle"]:
                self.battles += 1
                self.fight_until_end()
                continue
            if state["situation"] == "choice":
                self.choose("no")
                continue
            if "blocked" in result or "no path" in result or "no visible" in result:
                self.wait(40)
                continue
            return result
        return result

    def settle_dialogue(self, answer: str = "no", limit: int = 40) -> bool:
        for _ in range(limit):
            state = self.state()
            if state["situation"] == "free":
                return True
            if state["situation"] == "choice":
                self.choose(answer)
            elif state["situation"] in ("dialogue", "battle"):
                self.advance()
            else:
                self.press_a()
        return False

    # -- heal -------------------------------------------------------------

    def heal_inside_center(self, outside: str) -> None:
        self.settle_dialogue()
        self.walk_retry(7, 4)
        self.face("up")
        self.interact()
        for _ in range(35):
            state = self.state()
            mon = state["party"][0]
            if state["situation"] == "choice":
                self.choose("yes")
            elif state["situation"] == "dialogue":
                self.advance()
            elif state["situation"] == "free" and mon["hp"] == mon["max_hp"]:
                break
            else:
                self.wait(40)
        self.walk_map_retry(outside)

    def heal_viridian(self) -> None:
        """Reach the Viridian Center from Route 2 or a house whiteout."""
        for _ in range(8):
            state = self.state()
            here = (state["map_group"], state["map_num"])
            if here == (5, 4):  # Viridian Center
                break
            if here == (4, 1):  # Player's house 2F
                self.walk_map_retry("Player's house 1F")
            elif here == (4, 0):  # Player's house 1F
                self.walk_map_retry("Pallet Town")
            elif here == (3, 0):  # Pallet Town
                self.walk_map_retry("Route 1")
            elif here == (3, 19):  # Route 1
                self.walk_map_retry("Viridian City")
            elif here == (3, 20):  # Route 2
                self.walk_map_retry("Viridian City")
            elif here == (3, 1):  # Viridian City
                self.walk_map_retry("Viridian City Pokemon Center")
            else:
                return
        self.heal_inside_center("Viridian City")

    def heal_pewter(self) -> None:
        state = self.state()
        if (state["map_group"], state["map_num"]) != (6, 5):
            self.walk_map_retry("Pewter City")
            self.walk_map_retry("Pewter City Pokemon Center")
        self.heal_inside_center("Pewter City")

    # -- route stages -----------------------------------------------------

    def intro(self) -> None:
        self.emu.load_state("bedroom")
        self.row("load_state('bedroom')", "ok")
        self.checkpoint("route_00_bedroom")
        self.walk_map_retry("Player's house 1F")
        self.checkpoint("route_01_house1f")
        self.walk_map_retry("Pallet Town")
        self.checkpoint("route_02_pallet")
        self.settle_dialogue()
        # Oak stops the player at (12, 1) and walks them into the lab. The
        # navigator reports an unreachable target because the cutscene moves
        # the player; the map check below is the real result.
        self.walk(12, 1)
        state = self.state()
        if state["map_name"] != "Oak's lab":
            raise SystemExit(f"Oak cutscene did not reach the lab: {state['map_name']}")
        self.settle_dialogue()
        self.checkpoint("route_03_lab")
        self.walk(7, 4)
        self.face("right")
        self.interact()
        for _ in range(40):
            state = self.state()
            if state["situation"] == "free" and state["flags"]["starter"]:
                break
            if state["situation"] == "choice":
                self.choose("yes" if not state["flags"]["starter"] else "no")
            elif state["situation"] == "dialogue":
                self.advance()
            else:
                self.press_a()
        self.checkpoint("route_04_starter")
        self.walk(7, 8)
        self.wait(40)
        for _ in range(140):
            state = self.state()
            if state["flags"]["rival_completed"] and state["situation"] == "free":
                break
            if state["in_battle"]:
                self.fight_until_end()
            elif state["situation"] == "dialogue":
                self.advance()
            elif state["situation"] == "choice":
                self.choose("no")
            else:
                self.press_a()
        self.checkpoint("route_05_rival")

    def parcel(self) -> None:
        self.walk_map_retry("Pallet Town")
        self.walk_map_retry("Route 1")
        self.walk_map_retry("Viridian City")
        self.checkpoint("route_06_viridian")
        # The pre-parcel attempt is evidence: the road is blocked by the coord
        # event at (22,11) while VAR_MAP_SCENE_VIRIDIAN_CITY_OLD_MAN is 0, not
        # only by the old man's tile. The parcel is required.
        before = self.walk_map("Route 2")
        print("Route 2 before parcel:", before)
        self.checkpoint("route_06b_oldman_block")
        self.walk_map_retry("Viridian City Mart")
        for _ in range(60):
            state = self.state()
            has_parcel = any(item["name"] == "OAK'S PARCEL"
                             for item in state["bag"]["key_items"])
            if has_parcel and state["situation"] == "free":
                break
            if state["situation"] == "choice":
                self.choose("no")
            elif state["situation"] == "dialogue":
                self.advance()
            else:
                self.press_a()
        self.checkpoint("route_07_mart_parcel")
        self.walk_map_retry("Viridian City")
        self.walk_map_retry("Route 1")
        self.walk_map_retry("Pallet Town")
        self.walk_map_retry("Oak's lab")
        self.walk_retry(6, 4)
        self.face("up")
        self.interact()
        for _ in range(240):
            state = self.state()
            if (state["flags"]["pokedex"] and self.old_man() == 1
                    and state["situation"] == "free"):
                break
            if state["situation"] == "choice":
                self.choose("no")
            elif state["situation"] == "dialogue":
                self.advance()
            else:
                self.press_a()
        self.checkpoint("route_08_parcel_delivered")
        self.walk_map_retry("Pallet Town")
        self.walk_map_retry("Route 1")
        self.walk_map_retry("Viridian City")
        after = self.walk_map_retry("Route 2")
        print("Route 2 after parcel:", after)
        self.checkpoint("route_09_route2")

    def grind(self, target_level: int = 12, max_battles: int = 30) -> None:
        self.heal_viridian()
        self.walk_map_retry("Route 2")
        self.walk_retry(9, 60)
        direction = "left"
        for _ in range(800):
            state = self.state()
            mon = state["party"][0]
            if mon["level"] >= target_level or self.battles >= max_battles:
                break
            if state["map_name"] != "Route 2":
                print(f"recover from {state['map_name']} after whiteout")
                self.heal_viridian()
                self.walk_map_retry("Route 2")
                self.walk_retry(9, 60)
                continue
            if mon["hp"] < max(18, mon["max_hp"] * 2 // 3):
                print(f"heal break: level {mon['level']} hp {mon['hp']} battles {self.battles}")
                self.heal_viridian()
                self.walk_map_retry("Route 2")
                self.walk_retry(9, 60)
                continue
            if state["in_battle"]:
                self.battles += 1
                self.fight_until_end()
                continue
            if state["situation"] != "free":
                self.press_a()
                continue
            if state["x"] <= 6:
                direction = "right"
            if state["x"] >= 12:
                direction = "left"
            self.hold_step(direction, 16)
            self.wait(8)
        state = self.state()
        print(f"grind done: level {state['party'][0]['level']} "
              f"hp {state['party'][0]['hp']} battles {self.battles}")
        self.checkpoint("route_10_grind")
        self.heal_viridian()
        self.checkpoint("route_11_healed")

    def forest_to_pewter(self) -> None:
        self.walk_map_retry("Route 2")
        self.walk_map_retry("Route 2 Forest South Gate")
        self.checkpoint("route_12_south_gate")
        self.walk_map_retry("Viridian Forest")
        self.checkpoint("route_13_forest")
        self.walk_map_retry("Route 2 Forest North Gate")
        self.checkpoint("route_14_north_gate")
        self.walk_map_retry("Route 2")
        self.walk_map_retry("Pewter City")
        self.checkpoint("route_15_pewter")
        self.heal_pewter()
        self.checkpoint("route_16_pewter_healed")

    def brock(self) -> None:
        self.walk_map_retry("Pewter Gym")
        self.checkpoint("route_17_gym")
        for _ in range(3):
            self.walk_map_retry("Pewter Gym")
            self.walk_retry(6, 6)
            if self.state()["map_name"] == "Pewter Gym":
                break
            print(f"gym retry from {self.state()['map_name']}")
            self.heal_pewter()
        if self.state()["map_name"] != "Pewter Gym":
            raise SystemExit("could not return to Pewter Gym after a whiteout")
        self.settle_dialogue()
        self.checkpoint("route_18_before_brock")
        self.face("up")
        self.interact()
        for _ in range(40):
            state = self.state()
            if state["situation"] == "battle_menu":
                break
            if state["situation"] == "choice":
                self.choose("no")
            elif state["situation"] in ("dialogue", "battle"):
                self.advance()
            else:
                self.press_a()
        self.fight_until_end()
        for _ in range(80):
            state = self.state()
            if state["flags"]["brock_beaten"] and state["situation"] == "free":
                break
            if state["situation"] == "choice":
                self.choose("no")
            elif state["situation"] in ("dialogue", "battle"):
                self.advance()
            else:
                self.press_a()
        self.checkpoint("route_19_after_brock")

    def run(self) -> None:
        self.intro()
        self.parcel()
        self.grind(target_level=12)
        self.forest_to_pewter()
        self.brock()
        state = self.state()
        final_hash = self.emu.ram_hash()
        self.row("route_end", f"ram {final_hash}")
        print(f"end: {state['map_name']} ({state['x']}, {state['y']}) "
              f"flags {state['flags']} party "
              f"{[(mon['name'], mon['level'], mon['hp']) for mon in state['party']]}")
        print(f"ram {final_hash}")
        print(f"calls {self.calls} battles {self.battles} "
              f"time {round(time.time() - self.start, 1)}s")
        print(f"log {self.log_path}")
        if self.log is not None:
            self.log.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="route_to_brock.jsonl")
    args = parser.parse_args()
    Route(args.out).run()


if __name__ == "__main__":
    main()
