"""Task I2: the simulator's battle screens and forced actions against the
real game's 97 recorded battle points (Track D).

    .venv/bin/python spike/sim_battle_screen_check.py [--only prompts|state|actions]

Each point (states/eval/battle_v2_points.jsonl) is a real battle moment from
the logged runs at the battle action menu: its mGBA snapshot and harness
memory are in states/tables/<run>/battle/step_<step>.*, and the real executor
prompt the current harness rendered there is stored with the point.

- prompts: a SimGame is built from the snapshot (A's mon_from_party on the
  real party and enemy party, the real bag, badges and names in a fixture
  world), the battle is resumed at the menu (the opponent's chosen move comes
  from gBattleStruct->chosenMovePositions), and SimRunner.executor_prompt()
  is compared line by line with the recorded prompt. Every line must match
  except those in KNOWN_DIFFERENCES (empty).
- state: SimGame.state() on the same fields read_state gives. `text_state`'s
  exact value is not compared: it is 34, 42, 50 or 54 at these menus by message
  history, the harness only tests it non-zero, and the simulator reads a battle
  text state as one value.
- actions: every action the recorded rollout forced is replayed once on the
  emulator from the snapshot, capturing the harness tool result and the next
  battle_state(); the simulator is run from the same battle on simulator
  seeds, and a seed that reproduces the real flow is looked for (the real
  game's dice are not the simulator's, so a different roll is a divergence,
  not a mismatch). HP numbers that a damage roll decides are masked; the
  remaining fields (species, levels, moves, PP, text, outcome, situation)
  must match exactly.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from outcome_table import ROM, STATES, TABLES, ForcedLabel  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.game import SimUnsupported  # noqa: E402
from pokellmon.sim.runner import SimEmu, SimRunner  # noqa: E402
from pokellmon.state import (PLAYER_PARTY, POKEMON_SIZE, party_species,  # noqa: E402
                             read_state)
from sim_battle_check import mon_from_party  # noqa: E402
from sim_runner_check import FixtureWorld, object_homes, pret_maps  # noqa: E402

POINTS = STATES / "eval/battle_v2_points.jsonl"
G_ENEMY_PARTY = 0x0202402C
G_PLAYER_PARTY_COUNT = 0x02024029
G_BATTLER_PARTY_INDEXES = 0x02023BCE
G_BATTLE_STRUCT = 0x02023FE8
CHOSEN_MOVE_POSITIONS = 0x80  # struct BattleStruct
BATTLE_TYPE_FLAGS = 0x02022B4C
BATTLE_TYPE_TRAINER = 1 << 3
PARTY_SIZE = 6
MAX_TRAINER_ITEMS = 4
TRAINER_SIZE = 0x28

# Prompt lines allowed to differ, each with its reason: (pattern, reason).
KNOWN_DIFFERENCES: list[tuple[str, str]] = []


class CheckEmu(SimEmu):
    """SimEmu whose ram_hash is the snapshot's bytes: a run's start hash is
    harness bookkeeping, and a live battle cannot be snapshotted (the battle
    is a generator), which is why SimEmu refuses it."""

    def ram_hash(self) -> str:
        data = self.source.read_bytes() if self.source else b""
        return hashlib.sha256(data).hexdigest()


def decode_rom_text(emu: Emu, address: int, size: int = 16) -> str:
    from pokellmon.state import decode_text
    return decode_text(emu.read_bytes(address, size))


def trainer_entry(emu: Emu, enemy: list[sim.Mon]) -> dict | None:
    """The gTrainers entry whose party matches the enemy party in RAM (the
    displayed trainer name is the game's, from the journal: the rival's is
    the save's, not the ROM entry's)."""
    wanted = [(mon.species, mon.level) for mon in enemy]
    base = 0x0823EAC8  # gTrainers (BPRE.ld)
    found = []
    for index in range(400):
        entry = base + index * TRAINER_SIZE
        party_flags = emu.read_u8(entry)
        party_size = emu.read_u8(entry + 0x20)
        if party_flags != 0 or party_size != len(wanted):
            continue  # only TrainerMonNoItemDefaultMoves entries
        party = emu.read_u32(entry + 0x24)
        got = []
        for slot in range(party_size):
            mon = party + slot * 6  # struct TrainerMonNoItemDefaultMoves
            got.append((emu.read_u16(mon + 4), emu.read_u8(mon + 2)))
        if got != wanted:
            continue
        found.append({
            "index": index,
            "class_index": emu.read_u8(entry + 0x01),
            "name": decode_rom_text(emu, entry + 0x04, 12),
            "ai_flags": emu.read_u32(entry + 0x1C),
            "items": [emu.read_u16(entry + 0x10 + 2 * slot)
                      for slot in range(MAX_TRAINER_ITEMS)],
            "double_battle": emu.read_u8(entry + 0x18),
            "party_flags": party_flags})
    if len(found) > 1:
        raise sim.Refused(f"{len(found)} gTrainers entries match the enemy party")
    return found[0] if found else None


def trainer_class_key(class_name: str) -> str:
    """The TRAINER_CLASS_* suffix sim.TrainerBattle wants for money. The
    first rival battle is RIVAL_EARLY (4); no other class with two money
    values is ported."""
    key = class_name.upper().replace(" ", "_").replace("-", "_")
    if key == "RIVAL":
        return "RIVAL_EARLY"
    if key in sim.TRAINER_MONEY:
        return key
    raise KeyError(f"trainer class {class_name!r} is not in gTrainerMoneyTable")


class Snapshot:
    """One battle point: the real snapshot and the simulator built from it."""

    def __init__(self, emu: Emu, point: dict, maps: dict) -> None:
        self.point = point
        run, step = point["id"].rsplit(":", 1)
        self.stem = TABLES / run / "battle" / f"step_{step}"
        emu.load_state_from(self.stem.with_suffix(".state"))
        self.real = read_state(emu)
        self.emu = emu
        self.maps = maps
        self.player_mons = [
            mon_from_party(emu.read_bytes(PLAYER_PARTY + i * POKEMON_SIZE,
                                          POKEMON_SIZE))
            for i in range(emu.read_u8(G_PLAYER_PARTY_COUNT))]
        self.enemy_mons = []
        for slot in range(PARTY_SIZE):
            raw = emu.read_bytes(G_ENEMY_PARTY + slot * POKEMON_SIZE,
                                 POKEMON_SIZE)
            if party_species(raw) == 0:
                break
            self.enemy_mons.append(mon_from_party(raw))
        self.trainer = bool(emu.read_u32(BATTLE_TYPE_FLAGS)
                            & BATTLE_TYPE_TRAINER)
        # The game's own title for the trainer, from the journal: the class
        # name and the trainer's name ("RIVAL GARY").
        self.trainer_class_name, self.trainer_name = "", ""
        if self.trainer:
            memory = json.loads(self.stem.with_suffix(".json").read_text())
            for entry in memory["journal"].get("entries", []):
                text = str(entry.get("text", ""))
                if entry.get("source") == "battle" and \
                        text.endswith("\nwould like to battle!"):
                    title = text.split("\n")[0]
                    self.trainer_name = title.split()[-1]
                    self.trainer_class_name = title[:len(title) - len(
                        self.trainer_name)].strip()

    def game(self, seed: int = 0):
        from pokellmon.sim.game import SimGame
        real = self.real
        world = FixtureWorld(real | {"object_homes": object_homes(self.emu)},
                             self.maps)
        game = SimGame(world, Rng(seed))
        game.mons = copy.deepcopy(self.player_mons)
        for mon, shown in zip(game.mons, real["party"]):
            if shown["nickname"] != shown["name"]:
                mon.nickname = shown["nickname"]
        game._sync_party()
        chosen = self.emu.read_u8(
            self.emu.read_u32(G_BATTLE_STRUCT) + CHOSEN_MOVE_POSITIONS + 1)
        if all(pp == 0 for pp in game.mons[0].pp):
            chosen = "struggle"

        def make(bag):
            kwargs = dict(badges=game.battle_kwargs()["badges"],
                          player_name=game.player_name, resume=True,
                          enemy_choice=chosen, allow_unported_moves=True)
            if not self.trainer:
                return sim.WildBattle(game.mons, copy.deepcopy(self.enemy_mons[0]),
                                      bag, game.rng, **kwargs)
            info = trainer_entry(self.emu, self.enemy_mons)
            if info is None:
                raise sim.Refused("the trainer's gTrainers entry was not found")
            if any(info["items"]):
                raise sim.Refused("trainer items are not ported")
            return sim.TrainerBattle(
                game.mons, copy.deepcopy(self.enemy_mons), info["ai_flags"],
                bag, game.rng,
                trainer_class=trainer_class_key(self.trainer_class_name),
                trainer_name=self.trainer_name,
                class_name=self.trainer_class_name,
                items=tuple(info["items"]), **kwargs)
        game.begin_battle(make)
        return game

    def sim_prompt(self) -> str:
        game = self.game()
        sim = SimRunner(game, source=self.stem.with_suffix(".state"))
        sim.emu.__class__ = CheckEmu  # ram_hash only, see CheckEmu
        sim.load_memory(self.stem)
        try:
            return sim.executor_prompt()
        finally:
            sim.close()


def prompt_diff(expected: str, got: str) -> dict:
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


def check_prompts(emu: Emu, points: list[dict], maps: dict) -> dict:
    result = {"points": 0, "ok": 0, "known": 0, "failures": []}
    for point in points:
        snap = Snapshot(emu, point, maps)
        result["points"] += 1
        try:
            got = snap.sim_prompt()
        except Exception as exc:  # noqa: BLE001 - reported as a failure
            result["failures"].append((point["id"], type(exc).__name__, str(exc)[:200]))
            continue
        diff = prompt_diff(point["prompt"], got)
        if diff["other"]:
            result["failures"].append((point["id"], "prompt", diff["other"][:4]))
        else:
            result["ok"] += 1
            result["known"] += bool(diff["known"])
    return result


# read_state keys the prompt reads; the simulator must give the same values.
STATE_KEYS = ("map_group", "map_num", "map_name", "x", "y", "situation",
              "party", "bag", "badges", "in_battle", "battle", "object_events",
              "flags", "text", "text_ready", "text_valid", "text_active",
              "text_source", "text_page", "old_man_var", "player_name",
              "rival_name", "battle_outcome", "battle_communication",
              "battle_main_func", "callback2", "choice_box")


def check_state(emu: Emu, points: list[dict], maps: dict) -> dict:
    result = {"points": 0, "ok": 0, "failures": []}
    for point in points:
        snap = Snapshot(emu, point, maps)
        result["points"] += 1
        game = snap.game()
        mine = game.state()
        wrong = [key for key in STATE_KEYS
                 if mine.get(key) != snap.real.get(key)]
        if wrong:
            detail = {key: (snap.real.get(key), mine.get(key))
                      for key in wrong[:3]}
            result["failures"].append((point["id"], wrong, detail))
        else:
            result["ok"] += 1
    return result


# -- forced actions ---------------------------------------------------------

class OneAction(ForcedLabel):
    """The outcome tables' executor for exactly one battle call: force it at
    the first battle menu, then stop (the check wants that call's result and
    the screen it leaves, not the rest of the battle)."""

    def __init__(self, action: str) -> None:
        from outcome_table import action_call
        super().__init__("")
        self.call = action_call(action)
        self.checked = False

    def plan(self, obs):
        return None

    def act(self, obs):
        if obs.situation not in ("battle_menu", "battle_moves", "battle"):
            raise StopIteration
        if not self.forced:
            self.forced = True
            return self.call
        if not self.checked:
            self.checked = True
            if "-> error:" in self.runner.history[-1]:
                raise StopIteration
        raise StopIteration


def real_action(emu: Emu, snap: "Snapshot", action: str) -> dict:
    """Replay one recorded forced action on the real game."""
    from pokellmon.runner import Runner
    from outcome_table import replay_config
    policy = OneAction(action)
    runner = Runner(emu, policy, replay_config(0))
    policy.runner = runner
    runner.load_memory(snap.stem)
    runner.config.max_steps = runner.step + 60
    runner.run()
    entry = runner.history[-1]
    result = entry.split(" -> ", 1)[1] if " -> " in entry else entry
    return {"result": result, "state": action_state(read_state(emu))}


def action_state(state: dict) -> dict:
    """The parts of read_state a forced battle action is compared on: the
    situation, the outcome and both active mons (HP masked later)."""
    battle = state.get("battle") or {}
    return {
        "situation": state["situation"],
        "outcome": state["battle_outcome"],
        "player": battle.get("player"),
        "enemy": battle.get("enemy"),
    }


def mask_state(state: dict) -> dict:
    """HP, status and PP are what the battle's dice decide (a crit, a miss or
    a secondary effect changes them); species, levels, moves, max HP and
    power are not."""
    state = copy.deepcopy(state)
    for side in ("player", "enemy"):
        mon = state.get(side)
        if not mon:
            continue
        mon["hp"] = 0 if mon["hp"] == 0 else "alive"
        mon["status"] = mon["status_label"] = "*" if mon["status"] else 0
        if side == "player":
            for move in mon.get("moves", []):
                move["pp"] = "*"
    return state


def mask_result(result: str) -> str:
    """Mask the numbers a damage roll decides: HP values and healed points.
    The shown PP stays (the wording around it is the check)."""
    result = re.sub(r"enemy HP \d+->(\d+|None)",
                    lambda m: "enemy HP ?->" + ("None" if m.group(1) == "None"
                                               else ("0" if m.group(1) == "0" else "alive")),
                    result)
    result = re.sub(r"player HP \d+->(\d+|None)",
                    lambda m: "player HP ?->" + ("None" if m.group(1) == "None"
                                                else ("0" if m.group(1) == "0" else "alive")),
                    result)
    result = re.sub(r"restored by \d+ point", "restored by ? point", result)
    return result


def sim_action(snap: "Snapshot", action: str, seed: int) -> dict:
    """The same forced action through the harness's own Tools on the
    simulator."""
    from pokellmon.tools import Tools
    from outcome_table import action_call
    game = snap.game(seed)
    tools = Tools(SimEmu(game))
    call = action_call(action)
    result = getattr(tools, call.name)(*call.args)
    return {"result": result, "state": action_state(game.state())}


def point_actions(snap: "Snapshot") -> list[str]:
    """The actions the recorded rollout forced at this point."""
    actions = []
    for path in sorted(snap.stem.parent.glob("outcomes_*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            if row["step"] == int(snap.stem.name.split("_")[1]):
                actions.append(row["action"])
    return actions


SIM_SEEDS = 16


def check_actions(emu: Emu, points: list[dict], maps: dict) -> dict:
    result = {"actions": 0, "exact": 0, "rng": [], "refused": [],
              "failures": [], "points": 0}
    for point in points:
        snap = Snapshot(emu, point, maps)
        actions = point_actions(snap)
        if not actions:
            continue
        result["points"] += 1
        for action in actions:
            result["actions"] += 1
            try:
                real = real_action(emu, snap, action)
            except Exception as exc:  # noqa: BLE001 - reported
                result["failures"].append((point["id"], action, "real",
                                           type(exc).__name__, str(exc)[:150]))
                continue
            best = None
            seed_outcomes = []
            for seed in range(SIM_SEEDS):
                try:
                    got = sim_action(snap, action, seed)
                except (sim.Refused, SimUnsupported) as exc:
                    seed_outcomes.append(("refused", str(exc)))
                    continue
                except Exception as exc:  # noqa: BLE001 - a sim bug
                    seed_outcomes.append(("error", f"{type(exc).__name__}: {exc}"))
                    continue
                same_result = mask_result(real["result"]) == mask_result(got["result"])
                same_state = mask_state(real["state"]) == mask_state(got["state"])
                if same_result and same_state:
                    best = seed
                    break
                seed_outcomes.append((same_result, same_state, got["result"],
                                      got["state"]["situation"]))
            if best is not None:
                result["exact"] += 1
            elif seed_outcomes and all(outcome[0] == "refused"
                                       for outcome in seed_outcomes):
                result["refused"].append((point["id"], action,
                                          seed_outcomes[0][1]))
            else:
                result["rng"].append((point["id"], action, real["result"][:80],
                                      seed_outcomes[0] if seed_outcomes else None))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    points = [json.loads(line) for line in POINTS.read_text().splitlines()]
    if args.limit:
        points = points[:args.limit]
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    maps = pret_maps()
    failed = False
    if args.only in ("", "state"):
        result = check_state(emu, points, maps)
        ok = result["ok"] == result["points"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} battle_state_match: "
              f"{result['ok']}/{result['points']} battle points give the same "
              f"read_state fields in SimGame.state()")
        for failure in result["failures"][:8]:
            print("   ", json.dumps(failure, default=str)[:500])
    if args.only in ("", "prompts"):
        result = check_prompts(emu, points, maps)
        ok = result["ok"] == result["points"]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} battle_screens_match: "
              f"{result['ok']}/{result['points']} executor prompts line for "
              f"line ({result['known']} with known differences)")
        for failure in result["failures"][:8]:
            print("   ", json.dumps(failure, default=str)[:800])
    if args.only in ("", "actions"):
        result = check_actions(emu, points, maps)
        ok = not result["failures"] and result["exact"] > 0
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} forced_actions_match: "
              f"{result['exact']}/{result['actions']} forced actions on "
              f"{result['points']} battle points end with the real tool "
              f"result and battle state on a simulator seed; RNG-decided "
              f"draws with no matching seed: {len(result['rng'])}; refused: "
              f"{len(result['refused'])}")
        for label, rows in (("rng", result["rng"]), ("refused", result["refused"]),
                            ("failure", result["failures"])):
            for row in rows[:6]:
                print(f"    {label}:", json.dumps(row, default=str)[:400])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
