"""Live FireRed ball-throwing checks (catching port step 4).

    .venv/bin/python spike/live_ball_check.py

Real mGBA emulator, FireRed US v1.0. Checks:

- throw: Tools(emu, battle_balls=True) on states/wild_catch.state (created
  naturally from states/route_09_route2.state: walk into Route 2 grass, three
  Tackles and three idle frames, no memory writes): one POKé BALL is consumed,
  RATTATA is caught (Gotcha / nickname NO / new-species dex screen advanced),
  the battle ends with gBattleOutcome 7, the caught RATTATA joins the party
  with its current HP and the dex owned flag is set in RAM.
- broke free: on states/wild_balls.state (same natural Route 2 encounter) a
  POKé BALL is consumed and the throw ends in "broke free", returning to the
  battle menu.
- full party: states/wild_full.state (built from the existing synthetic
  fixture states/fixture_route7.state by walking into Route 7 grass) has six
  party members; an ULTRA BALL catches MEOWTH, the party stays six and the
  post-catch PC transfer text runs.
- trainer refusal: states/debug_before_brock.state is a trainer battle with
  POKé BALLs; use_item refuses with "the trainer blocks the ball" before
  pressing any button (RAM hash unchanged, ball count unchanged).
- prompt: with RunConfig.show_catch_info the battle prompt shows wild or
  trainer, enemy HP% and status, balls by type/count, party size (full ->
  PC) and whether the species is already caught from the SaveBlock2 owned
  flag (pret include/global.h struct Pokedex owned at SaveBlock2+0x28).
- switches off: a worker in this tree and in a temporary worktree of
  BASE_COMMIT with both RunConfig switches off must produce byte-identical
  prompts and tool results on fixed recorded states (compare style of
  spike/sim_catch_off_check.py).

The new save states are not committed (states/ is gitignored) and are built
without writing game memory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The worker mode imports pokellmon from --root; importing at module load
# would pin the current tree even when comparing against the base worktree.
if "--worker" not in sys.argv:
    sys.path.insert(0, str(ROOT / "src"))
    from pokellmon.emu import Emu
    from pokellmon.journal import Journal
    from pokellmon.observation import Observation
    from pokellmon.state import (SAVE_BLOCK2_PTR, read_state, dex_owned,
                                 national_dex_no)
    from pokellmon.tools import Tools
    from pokellmon.world import WorldMemory

ROM = ROOT / "rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
BASE_COMMIT = "9a63b43"
OFF_STATES = (
    "wild_menu", "wild_moves", "wild_balls", "wild_catch", "wild_full",
    "debug_before_brock", "fixture_route7_menu", "battle_text",
    "dialogue_yesno",
)
OFF_ACTIONS = (
    ("wild_menu", "advance"),
    ("wild_menu", "use_item('POKé BALL')"),
    ("wild_menu", "use_item('POTION')"),
    ("wild_balls", "use_item('POKé BALL')"),
    ("wild_balls", "use_item('POKé BALL', 'enemy')"),
    ("debug_before_brock", "use_item('POKé BALL')"),
    ("dialogue_yesno", "choose('no')"),
    ("battle_text", "advance"),
)
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}"
          + (f": {detail}" if detail else ""))
    return ok


def new_emu() -> Emu:
    return Emu(ROM, states_dir=STATES)


# -- building the natural save states (only if missing) ----------------------

def _to_battle_menu(emu, tools: Tools) -> dict:
    state = read_state(emu)
    for _ in range(600):
        state = read_state(emu)
        if state["situation"] == "battle_menu":
            return state
        if state["situation"] in ("battle", "dialogue"):
            tools.advance()
        elif state["situation"] == "free":
            emu.hold("down")
            emu.step(4)
            emu.release("down")
            emu.hold("up")
            emu.step(4)
            emu.release("up")
        else:
            emu.step(20)
    return read_state(emu)


def build_wild_balls() -> None:
    from pokellmon.navigation import Navigator

    emu = new_emu()
    emu.load_state_from(STATES / "route_09_route2.state")
    world = WorldMemory()
    state = read_state(emu)
    world.update(state)
    nav = Navigator(emu, world, enforce_seen=False, hand_over=False)
    nav.walk_to(10, 58)
    tools = Tools(emu, battle_balls=False)
    state = _to_battle_menu(emu, tools)
    if state["situation"] != "battle_menu":
        raise RuntimeError("could not reach a wild battle from route_09_route2")
    emu.save_state_to(STATES / "wild_balls.state")


def build_wild_catch() -> None:
    """Weaken the foe with usable Tackles, then find an idle frame offset
    where the next POKé BALL catches it; save that exact battle-menu state."""
    emu = new_emu()
    emu.load_state_from(STATES / "wild_balls.state")
    tools = Tools(emu, battle_balls=False)
    for _ in range(3):
        state = read_state(emu)
        enemy = state["battle"]["enemy"] if state.get("battle") else None
        if state["situation"] != "battle_menu" or not enemy or enemy["hp"] <= 1:
            break
        tools.fight(1)
    state = read_state(emu)
    if state["situation"] != "battle_menu":
        raise RuntimeError("could not weaken the wild foe cleanly")
    base = emu.snapshot()
    for frames in range(240):
        emu.restore(base)
        if frames:
            emu.step(frames)
        result = Tools(emu, battle_balls=True).use_item("POKé BALL")
        if "caught" in result:
            emu.restore(base)
            if frames:
                emu.step(frames)
            emu.save_state_to(STATES / "wild_catch.state")
            return
    raise RuntimeError("no caught throw found for wild_catch")


def build_wild_full() -> None:
    from pokellmon.navigation import Navigator

    emu = new_emu()
    emu.load_state_from(STATES / "fixture_route7.state")
    world = WorldMemory()
    state = read_state(emu)
    world.update(state)
    nav = Navigator(emu, world, enforce_seen=False, hand_over=False)
    nav.walk_to(12, 3)
    tools = Tools(emu, battle_balls=False)
    state = _to_battle_menu(emu, tools)
    if state["situation"] != "battle_menu":
        raise RuntimeError("could not reach a wild battle from fixture_route7")
    emu.save_state_to(STATES / "wild_full.state")


def ensure_states() -> None:
    if not (STATES / "wild_balls.state").exists():
        build_wild_balls()
    if not (STATES / "wild_catch.state").exists():
        build_wild_catch()
    if not (STATES / "wild_full.state").exists():
        build_wild_full()


def ball_count(state: dict, item: int = 4) -> int:
    return next((slot["quantity"] for slot in state["bag"]["poke_balls"]
                 if slot["item"] == item), 0)


def render_prompt(state: dict, *, show_catch_info: bool = False) -> str:
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0,
                                 show_catch_info=show_catch_info)
    return obs.render().text


# -- live checks -------------------------------------------------------------

def check_caught() -> None:
    emu = new_emu()
    emu.load_state_from(STATES / "wild_catch.state")
    tools = Tools(emu, battle_balls=True)
    before = read_state(emu)
    enemy = before["battle"]["enemy"]
    result = tools.use_item("POKé BALL")
    after = read_state(emu)
    check("caught: POKé BALL consumed one ball",
          ball_count(before) == 5 and ball_count(after) == 4,
          f"{ball_count(before)}->{ball_count(after)}; {result}")
    check("caught: result says caught and battle ended",
          "caught" in result and "battle ended: you caught" in result,
          result)
    party_names = [mon["name"] for mon in after["party"]]
    check("caught: mon joined the party with its battle HP",
          len(after["party"]) == len(before["party"]) + 1
          and after["party"][-1]["name"] == enemy["name"]
          and after["party"][-1]["hp"] == enemy["hp"]
          and party_names == ["BULBASAUR", "RATTATA"],
          f"{party_names} hp={after['party'][-1]['hp']}")
    check("caught: battle outcome 7 and free movement",
          not after["in_battle"] and after["battle_outcome"] == 7
          and after["situation"] == "free",
          f"situation={after['situation']} outcome={after['battle_outcome']}")
    save2 = emu.read_bytes(emu.read_u32(SAVE_BLOCK2_PTR), 0x100)
    check("caught: dex owned flag set in SaveBlock2+0x28",
          dex_owned(save2, enemy["species"])
          and national_dex_no(enemy["species"]) == 19,
          f"species={enemy['species']} owned={dex_owned(save2, enemy['species'])}")


def check_broke_free() -> None:
    emu = new_emu()
    emu.load_state_from(STATES / "wild_balls.state")
    tools = Tools(emu, battle_balls=True)
    before = read_state(emu)
    result = tools.use_item("POKé BALL")
    after = read_state(emu)
    check("broke free: one ball consumed",
          ball_count(before) == 5 and ball_count(after) == 4,
          f"{ball_count(before)}->{ball_count(after)}")
    check("broke free: result reports broke free and shakes",
          "broke free" in result and "shake" in result
          and "caught" not in result,
          result)
    check("broke free: back at the battle menu, battle continues",
          after["situation"] == "battle_menu" and after["in_battle"]
          and len(after["party"]) == len(before["party"]),
          f"situation={after['situation']}")


def check_full_party_pc() -> None:
    emu = new_emu()
    emu.load_state_from(STATES / "wild_full.state")
    tools = Tools(emu, battle_balls=True)
    before = read_state(emu)
    result = tools.use_item("ULTRA BALL")
    after = read_state(emu)
    check("full party: ULTRA BALL caught the foe and went to the PC",
          "caught MEOWTH" in result and "sent to PC" in result
          and "party full" in result,
          result)
    check("full party: party stayed at six, battle ended caught",
          len(before["party"]) == 6 and len(after["party"]) == 6
          and not after["in_battle"] and after["battle_outcome"] == 7
          and after["situation"] == "free",
          f"party={len(after['party'])} outcome={after['battle_outcome']}")
    check("full party: ball count fell by one",
          ball_count(before, 2) == 65 and ball_count(after, 2) == 64,
          f"{ball_count(before, 2)}->{ball_count(after, 2)}")


def check_trainer_refusal() -> None:
    emu = new_emu()
    emu.load_state_from(STATES / "debug_before_brock.state")
    tools = Tools(emu, battle_balls=True)
    before = read_state(emu)
    hash_before = emu.ram_hash()
    result = tools.use_item("POKé BALL")
    after = read_state(emu)
    check("trainer: ball refused with clear trainer-block error",
          result.startswith("error:") and "trainer" in result
          and "blocks the ball" in result,
          result)
    check("trainer: no button pressed or ball consumed",
          emu.ram_hash() == hash_before
          and ball_count(before) == ball_count(after) == 5
          and after["situation"] == "battle_menu",
          f"hash_same={emu.ram_hash() == hash_before} "
          f"balls={ball_count(after)}")


def check_prompt() -> None:
    emu = new_emu()
    emu.load_state_from(STATES / "wild_balls.state")
    prompt = render_prompt(read_state(emu), show_catch_info=True)
    check("prompt wild: wild, HP%, status, balls, party, not caught",
          "Enemy: RATTATA Lv5 HP 100% OK" in prompt
          and "CATCH: wild battle" in prompt
          and "CATCH balls: POKé BALL x5" in prompt
          and "CATCH party: 1/6 (catches join the party)" in prompt
          and "CATCH enemy: RATTATA not yet caught" in prompt,
          next((line for line in prompt.splitlines()
                if line.startswith("CATCH")), ""))
    emu.load_state_from(STATES / "debug_before_brock.state")
    trainer_prompt = render_prompt(read_state(emu), show_catch_info=True)
    check("prompt trainer: trainer battle and blocked balls",
          "CATCH: trainer battle (balls are blocked)" in trainer_prompt
          and "CATCH balls: POKé BALL x5" in trainer_prompt,
          next((line for line in trainer_prompt.splitlines()
                if line.startswith("CATCH:")), ""))
    emu.load_state_from(STATES / "wild_full.state")
    full_prompt = render_prompt(read_state(emu), show_catch_info=True)
    check("prompt full party: 6/6 goes to PC, already caught from dex",
          "CATCH party: 6/6 (full; catches go to the PC)" in full_prompt
          and "CATCH enemy: MEOWTH already caught" in full_prompt
          and "ULTRA BALL x65" in full_prompt,
          next((line for line in full_prompt.splitlines()
                if line.startswith("CATCH party")), ""))
    # Both switches off: no catch lines, normal situation order.
    off_prompt = render_prompt(read_state(emu))
    check("prompt off: no catch info without show_catch_info",
          "CATCH" not in off_prompt and "CATCH" in prompt)


def check_runner_wiring() -> None:
    from pokellmon.policy import AutoPolicy
    from pokellmon.runner import Runner, RunConfig

    emu = new_emu()
    emu.load_state_from(STATES / "wild_balls.state")
    state = read_state(emu)
    world = WorldMemory().update(state)
    on = RunConfig(policy_name="auto", battle_balls=True,
                   show_catch_info=True)
    off = RunConfig(policy_name="auto")
    runner_on = Runner(emu, AutoPolicy(), on)
    runner_on.world = world
    runner_off = Runner(emu, AutoPolicy(), off)
    runner_off.world = world
    prompt_on = runner_on._observation(state).render().text
    prompt_off = runner_off._observation(state).render().text
    check("RunConfig: battle_balls and show_catch_info default off",
          not off.battle_balls and not off.show_catch_info)
    check("RunConfig: battle_balls reaches Tools",
          runner_on.tools.battle_balls and not runner_off.tools.battle_balls)
    check("RunConfig: show_catch_info reaches the prompt",
          "CATCH: wild battle" in prompt_on and "CATCH" not in prompt_off)


# -- switches-off comparison against the base commit -------------------------

def _state_summary(state: dict) -> dict:
    """Only fields the base commit also has (no new read_state keys)."""
    battle = state.get("battle")
    return {
        "situation": state["situation"],
        "in_battle": state["in_battle"],
        "battle_outcome": state["battle_outcome"],
        "map_name": state["map_name"],
        "x": state["x"], "y": state["y"],
        "text": state["text"],
        "text_ready": state["text_ready"],
        "bag": state["bag"],
        "party": [{key: mon[key] for key in
                   ("species", "name", "level", "hp", "max_hp")}
                  for mon in state["party"]],
        "battle_enemy": (battle.get("enemy") or {}).get("hp")
        if battle else None,
        "battle_player": (battle.get("player") or {}).get("hp")
        if battle else None,
    }


def worker(root: Path) -> dict:
    root = root.resolve()
    sys.path.insert(0, str(root / "src"))
    from pokellmon import tools as tools_module
    from pokellmon.emu import Emu as WorkerEmu
    from pokellmon.journal import Journal as WorkerJournal
    from pokellmon.observation import Observation as WorkerObservation
    from pokellmon.policy import AutoPolicy as WorkerPolicy
    from pokellmon.runner import Runner as WorkerRunner
    from pokellmon.runner import RunConfig as WorkerConfig
    from pokellmon.state import read_state as worker_state
    from pokellmon.world import WorldMemory as WorkerWorld

    cfg = WorkerConfig()
    if getattr(cfg, "battle_balls", False) or \
            getattr(cfg, "show_catch_info", False):
        raise RuntimeError("new switches must default to off")

    states_dir = root / "states"
    emu = WorkerEmu(root / "rom/Pokemon - FireRed Version (USA, Europe).gba",
                    states_dir=states_dir)
    prompts = []
    for name in OFF_STATES:
        emu.load_state_from(states_dir / f"{name}.state")
        state = worker_state(emu)
        world = WorkerWorld().update(state)
        obs = WorkerObservation.from_state(state, world, WorkerJournal(), 0)
        prompts.append([name, obs.render().text])
        # Runner path with default RunConfig (off) renders the same prompt.
        runner = WorkerRunner(emu, WorkerPolicy(), WorkerConfig())
        runner.world = world
        prompts.append([name + ":runner",
                        runner._observation(state).render().text])

    supports_switch = "battle_balls" in inspect.signature(
        tools_module.Tools.__init__).parameters
    actions = []
    for name, call in OFF_ACTIONS:
        emu.load_state_from(states_dir / f"{name}.state")
        tools = (tools_module.Tools(emu, battle_balls=False)
                 if supports_switch else tools_module.Tools(emu))
        call_expr = call if "(" in call else call + "()"
        result = eval("tools." + call_expr)
        after = worker_state(emu)
        actions.append([name, call, result, _state_summary(after)])
    return {"prompts": prompts, "actions": actions}


def first_diff(a, b, path=""):
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(a) ^ set(b))[:5]}"
        for key in sorted(a):
            diff = first_diff(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for index, (left, right) in enumerate(zip(a, b)):
            diff = first_diff(left, right, f"{path}[{index}]")
            if diff:
                return diff
        return ""
    return "" if a == b else f"{path}: {a!r} != {b!r}"


def link_gitignored(root: Path, target: Path) -> None:
    for name in ("states", "scratch", ".venv", "rom", "roms"):
        source = root / name
        if source.exists() and not (target / name).exists():
            (target / name).symlink_to(source.resolve())


def make_base(root: Path) -> Path:
    parent = Path(tempfile.mkdtemp(prefix="pokellmon-base-"))
    worktree = parent / "wt"
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree),
                    BASE_COMMIT], cwd=str(root), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    link_gitignored(root, worktree)
    return worktree


def remove_base(root: Path, worktree: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree)],
                   cwd=str(root), stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    shutil.rmtree(worktree.parent, ignore_errors=True)


def run_worker(script: Path, root: Path, out: Path) -> dict:
    env = os.environ.copy()
    for name in ("POKELLMON_SIM_CATCH", "POKELLMON_BATTLE_BALLS",
                 "POKELLMON_SHOW_CATCH_INFO"):
        env.pop(name, None)
    env["PYTHONHASHSEED"] = "0"
    subprocess.run([sys.executable, str(script), "--worker", str(out),
                    "--root", str(root)], cwd=str(root), env=env, check=True)
    return json.loads(out.read_text())


def check_off() -> None:
    script = Path(__file__).resolve()
    temp = Path(tempfile.mkdtemp(prefix="pokellmon-off-"))
    base_worktree = None
    try:
        base_worktree = make_base(ROOT)
        current = run_worker(script, ROOT, temp / "current.json")
        base = run_worker(script, base_worktree, temp / "base.json")
        for key, label in (("prompts", "prompts with both switches off"),
                           ("actions", "tool behaviour with both switches off")):
            same = current[key] == base[key]
            detail = ("identical" if same
                      else first_diff(base[key], current[key], key))
            check(f"off: {label} ({len(current[key])} cases)",
                  same, detail)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        if base_worktree is not None:
            remove_base(ROOT, base_worktree)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="")
    parser.add_argument("--root", default="")
    args = parser.parse_args()
    if args.worker:
        data = worker(Path(args.root) if args.root else ROOT)
        Path(args.worker).write_text(json.dumps(
            data, sort_keys=True, separators=(",", ":")))
        return 0
    ensure_states()
    check_caught()
    check_broke_free()
    check_full_party_pc()
    check_trainer_refusal()
    check_prompt()
    check_runner_wiring()
    check_off()
    ok = all(passed for _, passed, _ in RESULTS)
    print(f"{'PASS' if ok else 'FAIL'} live_ball: "
          f"{'ALL PASS' if ok else 'FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
