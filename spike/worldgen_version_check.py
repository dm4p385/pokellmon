"""Checks for the versioned world generator (worldgen_version).

    .venv/bin/python spike/worldgen_version_check.py [--save]

PASS/FAIL lines, exit 1 on any FAIL:

- v1_worlds_unchanged: seeds 0-49, with and without battle gates, generated
  as version 1 give the same canonical world dump as the recorded fixture
  (``spike/worldgen_v1_digests.json``, written from the code before version
  2 existed). Red control: a dump with one field changed must not match.
- v2_gift_before_gym: every version-2 world has a mon gift that is required
  on the quest path (its flag opens a gate) and the first such gate is on
  the first route, before every battle gate and the gym. Red control: the
  same check on a world whose gift is turned into a plain talk must fail.
- v2_leader_size: the gym leader's team is never larger than the party the
  quest path guarantees (the starter plus every required mon gift). Red
  control: one extra mon on the leader's team must fail.
- v2_deterministic: the same seed gives the same dump twice.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.sim.worldgen import generate_world  # noqa: E402

FIXTURE = Path(__file__).parent / "worldgen_v1_digests.json"
SEEDS = range(50)


def _plain(value):
    """A JSON-able copy with every dict key a string (stable sorted)."""
    if dataclasses.is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name))
                for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in
                sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def world_dump(world) -> dict:
    """Everything the generator decides, canonically ordered."""
    return _plain({
        "seed": world.seed,
        "start": world.start,
        "start_party": world.start_party,
        "battle_gates": world.battle_gates,
        "worldgen_version": getattr(world, "worldgen_version", 1),
        "quest_blocks": world.quest.blocks,
        "quest_steps": world.quest.steps,
        "maps": world.maps,
        "people": world.people,
        "signs": world.signs,
        "encounters": world.encounters,
        "encounter_rates": world.encounter_rates,
        "heal": world.heal,
        "arrivals": world.arrivals,
        "respawn": world.respawn,
        "respawns": world.respawns,
        "kinds": world.kinds,
    })


def digest(world) -> str:
    blob = json.dumps(world_dump(world), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def v1(seed: int, gates: bool):
    return generate_world(seed, battle_gates=gates, first_stage_starter=True,
                          worldgen_version=1)


def v2(seed: int, gates: bool):
    return generate_world(seed, battle_gates=gates)


# -- the checks ---------------------------------------------------------------


def required_gifts(world) -> list:
    """Mon givers whose flag is the ``needs_flag`` of a blocking gate."""
    gates = [person for person in world.people.values()
             if person.blocks is not None and not person.is_trainer]
    needed = {gate.needs_flag for gate in gates if gate.needs_flag}
    return [person for person in world.people.values()
            if person.gives and person.gives.startswith("mon:")
            and person.sets_flag in needed]


def gift_before_gym(world) -> tuple[bool, str]:
    """A required mon gift's gate stands on the first route, so the gift
    comes before every battle gate and the gym (all gates are before the
    badge)."""
    gifts = required_gifts(world)
    first_route = min(key for key, kind in world.kinds.items()
                      if kind == "route")
    gates = [(key, x, y) for (key, x, y), person in world.people.items()
             if person.blocks is not None and not person.is_trainer
             and person.needs_flag in {gift.sets_flag for gift in gifts}]
    ok = bool(gates) and any(key == first_route for key, _, _ in gates)
    where = world.maps[gates[0][0]]["name"] if gates else "nowhere"
    return ok, (f"gift gate on {where} "
                f"({'first route' if ok else 'not the first route'}), "
                f"{len(gifts)} required gift(s)")


def guaranteed_party(world) -> int:
    return len(world.start_party) + len(required_gifts(world))


def leader_of(world):
    return next(person for person in world.people.values()
                if person.role == "leader")


def main() -> int:
    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{label:22} {'PASS' if good else 'FAIL'} {detail}")

    if "--save" in sys.argv:
        # Before version 2 existed, generate_world has no version argument.
        records = {}
        for seed in SEEDS:
            for gates in (False, True):
                try:
                    world = generate_world(seed, battle_gates=gates,
                                           first_stage_starter=True,
                                           worldgen_version=1)
                except TypeError:
                    world = generate_world(seed, battle_gates=gates)
                records[f"{seed}:{int(gates)}"] = digest(world)
        FIXTURE.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(records)} digests to {FIXTURE.name}")
        return 0

    expected = json.loads(FIXTURE.read_text())
    got = {f"{seed}:{int(gates)}": digest(v1(seed, gates))
           for seed in SEEDS for gates in (False, True)}
    same = got == expected
    # Red control: one changed byte in one world must break its digest.
    control_world = v1(0, False)
    control_world.maps[next(iter(control_world.maps))]["name"] += "!"
    control_red = digest(control_world) != expected["0:0"]
    check("v1_worlds_unchanged", same and control_red,
          f"{len(expected)} worlds match the fixture; a changed world is "
          f"{'caught' if control_red else 'MISSED'}")

    worlds = [v2(seed, gates) for seed in range(200) for gates in (False, True)]
    results = [gift_before_gym(world) for world in worlds]
    bad = [(world.seed, why) for world, (good, why) in zip(worlds, results)
           if not good]
    broken = v2(0, False)
    for person in broken.people.values():
        if person.gives and person.gives.startswith("mon:"):
            person.gives, person.asks, person.accepted = None, None, []
    red_ok, red_why = gift_before_gym(broken)
    red_ok, red_why = gift_before_gym(broken)
    check("v2_gift_before_gym", not bad and not red_ok,
          f"{len(worlds)} worlds, all with a required gift on route 0"
          if not bad else f"{len(bad)} bad: {bad[:3]}"
          + ("" if not red_ok else "; the red control still passed"))
    sizes = [(world.seed, len(leader_of(world).party),
              guaranteed_party(world)) for world in worlds]
    over = [row for row in sizes if row[1] > row[2]]
    leader = leader_of(broken)
    leader.party = leader.party + (leader.party[0],)
    red_over = len(leader.party) > guaranteed_party(broken)
    check("v2_leader_size", not over and red_over,
          f"leader team vs guaranteed party: "
          f"{sorted(set((size, need) for _, size, need in sizes))}; "
          f"an extra leader mon is {'caught' if red_over else 'MISSED'}")
    repeats = [seed for seed in range(50)
               if digest(v2(seed, False)) != digest(v2(seed, False))]
    check("v2_deterministic", not repeats, f"seeds 0-49, {len(repeats)} differ")

    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
