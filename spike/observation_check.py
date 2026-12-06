"""Verify H3: Observation renderer, block caps and information rule."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.observation import (CAPS, TOTAL_CAP, Observation,  # noqa: E402
                                   PROMPT_VERSION)
from pokellmon.state import CHARS, parse_mon, pp_with_bonus, read_state  # noqa: E402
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
                and obs.prompt_version == PROMPT_VERSION)
        if state["in_battle"] and obs.enemy:
            good = good and "%" in obs.enemy and "TACKLE" not in obs.enemy
        ok = ok and good
        print(f"{name:20} {kind:12} total={rendered.total_tokens:4} "
              f"blocks={rendered.block_tokens} over={over} good={good}")
        chunks.append(f"### {name} ({kind})\n"
                      f"tokens {rendered.block_tokens} total {rendered.total_tokens}\n\n"
                      f"{rendered.text}\n")

    text = "\n".join(chunks)
    OUT.write_text(f"prompt_version {PROMPT_VERSION}\ntotal cap {TOTAL_CAP}\n\n{text}")
    print(f"wrote {OUT} ({len(text)} chars)")

    # Nickname rendering: the battle screenshot shows AAAAAAAAAA for the
    # BULBASAUR starter, so the party line must be NICK (SPECIES).
    emu.load_state("wild_menu")
    emu.step(30)
    state = read_state(emu)
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0)
    nicknamed = bool(obs.party) and obs.party[0].startswith(
        "AAAAAAAAAA (BULBASAUR) Lv6")
    ok = ok and nicknamed
    print(f"nickname label: {nicknamed}  {obs.party[0] if obs.party else 'none'}")

    # PP Ups: build a valid box with TACKLE 3 PP Ups and GROWL 1 PP Up.
    def encode_name(name: str) -> bytes:
        reverse = {value: key for key, value in CHARS.items()}
        return bytes(reverse[char] for char in name) + b"\xff"

    box = bytearray(0x64)
    box[0x13] |= 0x02  # hasSpecies
    nickname = encode_name("BULBASAUR")
    box[0x08:0x08 + len(nickname)] = nickname
    growth = 0x20  # personality 0 -> growth/attacks/evs/misc order
    box[growth:growth + 2] = (1).to_bytes(2, "little")  # species
    box[growth + 8] = 0x07  # TACKLE 3 PP Ups, GROWL 1 PP Up
    attacks = growth + 12
    for index, move in enumerate((33, 45, 0, 0)):
        box[attacks + index * 2:attacks + index * 2 + 2] = move.to_bytes(2, "little")
    box[attacks + 8:attacks + 12] = bytes((56, 48, 0, 0))
    box[0x54] = 6
    box[0x56:0x58] = (20).to_bytes(2, "little")
    box[0x58:0x5A] = (20).to_bytes(2, "little")
    mon = parse_mon(bytes(box))
    pp_ups = [(move["name"], move["pp_ups"], move["max_pp"])
              for move in mon["moves"]]
    expected = [("TACKLE", 3, 56), ("GROWL", 1, 48)]
    pp_ok = pp_ups == expected
    ok = ok and pp_ok
    print(f"pp ups: {pp_ok}  {pp_ups}  formula={pp_with_bonus(35, 0x07, 0)}")

    emu.load_state("debug_after_brock")
    emu.step(30)
    baseline = read_state(emu)["party"][0]
    base_pp = [(move["name"], move["pp_ups"], move["max_pp"])
               for move in baseline["moves"]]
    base_ok = all(bonus == 0 and max_pp > 0 for _name, bonus, max_pp in base_pp)
    ok = ok and base_ok
    print(f"pp ups baseline: {base_ok}  {base_pp}")

    # Information rule: unvisited exits are not named.
    emu.load_state("route_00_bedroom")
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state)
    obs = Observation.from_state(state, world, Journal(), 0)
    unvisited = "unvisited exit" in obs.local_map
    ok = ok and unvisited
    print(f"unvisited exit label: {unvisited}")

    # Loop hint: two repeated walk_to targets, executor only.
    obs.recent = (["walk_to(11, 12) -> ok: reached (11, 12)"] * 4
                  + ["walk_to(11, 11) -> ok: reached (11, 11)"] * 2)
    hint = ("Pattern: (11, 12) x4, (11, 11) x2 in the last 6 moves - "
            "change target, direction or interact.")
    hint_ok = hint in obs.render().text
    planner_ok = "Pattern:" not in obs.render_planner("start").text
    obs.recent = [f"walk_to({index}, {index}) -> ok" for index in range(1, 7)]
    varied_ok = "Pattern:" not in obs.render().text
    obs.recent = (["walk_to(1, 1) -> ok"] * 3
                  + ["interact() -> ok"] * 3)
    few_ok = "Pattern:" not in obs.render().text
    obs.recent = (["walk_to(11, 12) -> ok"] * 4
                  + ["walk_to(11, 11) -> ok"] * 2)
    obs.caps["recent"] = 40
    capped = obs.render()
    cap_ok = ("Pattern:" in capped.text
              and capped.block_tokens["recent"] <= 40)
    ok = ok and hint_ok and planner_ok and varied_ok and few_ok and cap_ok
    print(f"loop hint: repeated={hint_ok} planner_clean={planner_ok} "
          f"varied={varied_ok} few={few_ok} capped={cap_ok}")

    # A1/A2: truthful exits and remembered edge facts.
    from pokellmon.navigation import Navigator
    emu.load_state("pallet_town")
    emu.step(4)
    nav = Navigator(emu)
    nav.walk_to(7, 14)
    state = read_state(emu)
    world = WorldMemory()
    world.update(state)
    key = (3, 0)
    world.seen.setdefault(key, set()).update({(x, 19) for x in range(7, 11)})
    world.update(state)
    water_obs = Observation.from_state(state, world, Journal(), 0)
    water_ok = ("south edge: water (can't cross)" in water_obs.local_map
                and "down ->" not in water_obs.local_map)
    known_ok = "Pallet Town: south edge water" in water_obs.known
    world.seen[key].update({(12, 0), (13, 0)})
    world.update(state)
    north_obs = Observation.from_state(state, world, Journal(), 0)
    north_ok = "up -> unvisited exit" in north_obs.local_map
    restored = WorldMemory.from_dict(world.to_dict())
    restored_obs = Observation.from_state(state, restored, Journal(), 0)
    roundtrip_ok = ("Pallet Town: south edge water" in restored_obs.known
                    and "south edge: water (can't cross)"
                    in restored_obs.local_map)
    emu.load_state("route_06_viridian")
    emu.step(4)
    viridian_state = read_state(emu)
    viridian_world = WorldMemory().update(viridian_state)
    viridian_obs = Observation.from_state(
        viridian_state, viridian_world, Journal(), 0)
    exits_line = next((line for line in viridian_obs.local_map.splitlines()
                       if line.startswith("exits:")), "")
    viridian_ok = " -> " in exits_line
    ok = (ok and water_ok and known_ok and north_ok and roundtrip_ok
          and viridian_ok)
    print(f"edge facts: water={water_ok} known={known_ok} "
          f"north={north_ok} roundtrip={roundtrip_ok} "
          f"viridian={viridian_ok} [{exits_line}]")

    # C1/C2/C3/C5: POINTS, visit marks, planner parity, progress facts.
    emu.load_state("bedroom")
    emu.step(4)
    bedroom = read_state(emu)
    bedroom_world = WorldMemory().update(bedroom, 0)
    first_points = Observation.from_state(
        bedroom, bedroom_world, Journal(), 0,
        progress="Progress: first visit Player's house 2F (step 0) · "
                 "maps visited 1 · new tiles this step 0 · badges 0")
    labels = {item["label"] for item in first_points.point_items}
    kinds = {item["kind"] for item in first_points.point_items}
    points_ok = ("== CHECKLIST ==" in first_points.render().text
                 and {"region", "door"} <= kinds
                 and any(label.startswith("E") for label in labels)
                 and any(label.startswith("D") for label in labels))
    frontier_gone = "frontier:" not in first_points.local_map
    # Stand on one tile three times, then check the glyph.
    bedroom_world.visits.setdefault((3, 81), {})
    key = (bedroom["map_group"], bedroom["map_num"])
    tile = (bedroom["x"], bedroom["y"] + 1)
    merged = dict(bedroom)
    merged["y"] = tile[1]
    for index in range(3):
        merged["x"] = tile[0] + (index % 2)
        bedroom_world.update(merged, index)
    bedroom_world.visits.setdefault(key, {})[tile] = 3
    bedroom_world.visits[key][(tile[0] + 1, tile[1])] = 1
    visited_obs = Observation.from_state(bedroom, bedroom_world, Journal(), 3)
    visited_ok = ("*" in visited_obs.local_map and
                  "stood 3+" in visited_obs.local_map)
    # Labels do not change when the same point is seen again, or after a
    # memory round-trip.
    again = Observation.from_state(bedroom, bedroom_world, Journal(), 4)
    restored_world = WorldMemory.from_dict(bedroom_world.to_dict())
    restored_points = Observation.from_state(bedroom, restored_world, Journal(), 4)
    labels_ok = ({item["label"] for item in again.point_items} == labels
                 and {item["label"] for item in restored_points.point_items}
                 == labels)
    # Planner sees the map, POINTS, KNOWN and the progress line.
    planner = first_points.render_planner("start")
    planner_ok = all(marker in planner.text for marker in (
        "== CHECKLIST ==", "== KNOWN ==", "map Player's house 2F",
        "Trigger: start", "Progress: first visit",
        "set_target("))
    ok = ok and points_ok and frontier_gone and visited_ok and labels_ok \
        and planner_ok
    print(f"points: shown={points_ok} frontier_gone={frontier_gone} "
          f"labels={sorted(labels)}")
    print(f"visit marks: glyph={visited_ok} planner_parity={planner_ok}")

    # A long clue list keeps its header and the clue just heard.
    many = Journal()
    many.clues = [{"id": f"C{n}", "map": "Oak's lab", "source": f"person N{n}",
                   "text": "A long line of dialogue that fills the budget " * 3,
                   "seen": 1} for n in range(1, 41)]
    crowded = Observation.from_state(state, world, many, 0).render().text
    clues_block = crowded.split("== CLUES ==", 1)[-1]
    newest_ok = ("== CLUES ==" in crowded and "C40 [Oak's lab]" in clues_block
                 and "C1 [Oak's lab]" not in clues_block)
    ok = ok and newest_ok
    print(f"capped clues keep the newest: {newest_ok}")
    print("H3 observation:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
