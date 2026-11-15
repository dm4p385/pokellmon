"""Verify H3: Observation renderer, block caps and information rule."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import CAPS, TOTAL_CAP, Observation  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
OUT = ROOT / "spike/observation_samples.txt"
SAMPLES = [
    ("route_00_bedroom", "free"),
    ("route_06_viridian", "navigation"),
    ("debug_grind5", "forest"),
    ("debug_after_brock", "gym"),
    ("wild_menu", "battle menu"),
    ("battle_moves", "move list"),
    ("battle_text", "battle text"),
    ("sign_open", "dialogue"),
    ("dialogue_yesno", "choice"),
    ("menu_start", "menu"),
]
RECENT = [
    "walk_to(13,35) -> ok",
    "walk_to(13,30) -> interrupted: wild battle started",
    "run() -> ok",
    "walk_to(12,30) -> ok",
    "interact() -> ok",
    "advance() -> ok",
]


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    chunks = []
    ok = True
    for name, kind in SAMPLES:
        emu.load_state(name)
        emu.step(4)
        state = read_state(emu)
        world = WorldMemory().update(state)
        journal = Journal()
        journal.add(state, 0)
        obs = Observation.from_state(
            state, world, journal, 0, recent=RECENT,
            failures={"Viridian City": ["walk_to(0,0) blocked"]},
            subgoals=[], plan=[])
        rendered = obs.render()
        over = {block: tokens for block, tokens in rendered.block_tokens.items()
                if tokens > CAPS[block]}
        good = (rendered.total_tokens <= TOTAL_CAP and not over
                and obs.goal == "Earn your first gym badge."
                and obs.prompt_version == "0.1-provisional")
        if state["in_battle"] and obs.enemy:
            good = good and "%" in obs.enemy and "TACKLE" not in obs.enemy
        ok = ok and good
        print(f"{name:20} {kind:12} total={rendered.total_tokens:4} "
              f"blocks={rendered.block_tokens} over={over} good={good}")
        chunks.append(f"### {name} ({kind})\n"
                      f"tokens {rendered.block_tokens} total {rendered.total_tokens}\n\n"
                      f"{rendered.text}\n")

    text = "\n".join(chunks)
    OUT.write_text(f"prompt_version 0.1-provisional\ntotal cap {TOTAL_CAP}\n\n{text}")
    print(f"wrote {OUT} ({len(text)} chars)")

    # Information rule: unvisited exits are not named.
    emu.load_state("route_00_bedroom")
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0)
    unvisited = "unvisited exit" in obs.local_map
    ok = ok and unvisited
    print(f"unvisited exit label: {unvisited}")
    print("H3 observation:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
