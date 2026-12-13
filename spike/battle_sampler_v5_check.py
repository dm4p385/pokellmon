"""Checks for the battle scenario sampler v5 (gen_sft_battle.py).

    .venv/bin/python spike/battle_sampler_v5_check.py

No simulation is started: only the sampler is exercised. PASS/FAIL lines,
exit 1 on any FAIL:

- buckets: over seeds 50000-50099 every bucket appears and its scenario meets
  its spec: low-HP heal (active 5-25% HP, a healing item), low-HP run (wild,
  active 5-30% HP, no healing item, foe at or above the player's level),
  partial 0 PP (one or two of the active mon's moves at 0, one usable left),
  trainer (2+ enemy mons, a switch option), ordinary (the original sampler).
- version: seeds below 50000 and the eval seeds keep the original sampler, so
  old scenario files rebuild byte for byte (sft_battle_solver_check replays
  stored prompts to confirm).
- eval_seeds: the generator refuses the held-out eval seeds.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gen_sft_battle as gen  # noqa: E402

CHECK_SEEDS = range(50_000, 50_100)
HEALING = ("POTION", "SUPER POTION")
RESULTS: list[tuple[str, bool]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}"
          f"{': ' + detail if detail else ''}", flush=True)
    return ok


def hp_fraction(spec: dict) -> float:
    return spec["hp"] / gen.mon_from(spec).stats["max_hp"]


def item_names(scenario: dict) -> set[str]:
    from pokellmon.data import ITEMS
    return {ITEMS[int(item)] for item in scenario["bag"]}


def buckets() -> None:
    seen: Counter = Counter()
    problems: list[str] = []
    for seed in CHECK_SEEDS:
        scenario = gen.make_scenario(seed)
        bucket = scenario.get("bucket")
        seen[bucket] += 1
        where = f"seed {seed} ({bucket})"
        if bucket not in {name for name, _ in gen.V5_BUCKETS}:
            problems.append(f"{where}: unknown bucket")
            continue
        if scenario.get("sampler") != gen.SAMPLER_STRATEGIC:
            problems.append(f"{where}: sampler not v5")
        if set(scenario.get("switches") or {}) != {"show_status",
                                                    "show_move_types",
                                                    "run_labels"}:
            problems.append(f"{where}: switches not recorded")
        active = scenario["player"][0]
        if bucket == "low_hp_heal":
            if not 0.05 <= hp_fraction(active) <= 0.25:
                problems.append(f"{where}: HP {hp_fraction(active):.2f}")
            if not item_names(scenario) & set(HEALING):
                problems.append(f"{where}: no healing item")
        elif bucket == "low_hp_run":
            if scenario["trainer"]:
                problems.append(f"{where}: trainer")
            if not 0.05 <= hp_fraction(active) <= 0.30:
                problems.append(f"{where}: HP {hp_fraction(active):.2f}")
            if item_names(scenario) & set(HEALING):
                problems.append(f"{where}: has a healing item")
            if scenario["enemy"][0]["level"] < active["level"]:
                foe = scenario["enemy"][0]["level"]
                problems.append(f"{where}: foe Lv{foe} below player "
                                f"Lv{active['level']}")
        elif bucket == "partial_pp":
            pp = active["pp"]
            if not 1 <= sum(pp_slot == 0 for pp_slot in pp) <= 2:
                problems.append(f"{where}: PP {pp}")
            if not any(pp_slot > 0 for pp_slot in pp):
                problems.append(f"{where}: no usable move {pp}")
        elif bucket == "trainer":
            if not scenario["trainer"] or len(scenario["enemy"]) < 2:
                problems.append(f"{where}: not a 2+ enemy trainer battle")
            if len(scenario["player"]) < 2:
                problems.append(f"{where}: no switch option")
    missing = {name for name, _ in gen.V5_BUCKETS} - set(seen)
    report("buckets", not problems and not missing,
           f"{dict(seen)}"
           + (f"; missing {sorted(missing)}" if missing else "")
           + (f"; {problems[:5]}" if problems else ""))


def version() -> None:
    old = gen._ordinary_scenario(20_000)
    report("version",
           gen.sampler_version(20_000) == gen.SAMPLER_ORDINARY
           and gen.sampler_version(900_000) == gen.SAMPLER_ORDINARY
           and gen.sampler_version(910_000) == gen.SAMPLER_ORDINARY
           and gen.sampler_version(50_000) == gen.SAMPLER_STRATEGIC
           and gen.sampler_version(899_999) == gen.SAMPLER_STRATEGIC
           and gen.make_scenario(20_000) == old,
           "old and eval seeds use the original sampler; 50000-899999 use v5")


def eval_seeds() -> None:
    refused = []
    for seed in (900_000, 900_099, 910_000, 910_499):
        try:
            gen.assert_not_eval_seeds([seed])
        except ValueError:
            refused.append(seed)
    accepted = gen.assert_not_eval_seeds([50_000, 899_999])
    report("eval_seeds", len(refused) == 4 and accepted == [50_000, 899_999],
           f"refused {refused}")


if __name__ == "__main__":
    buckets()
    version()
    eval_seeds()
    failed = [name for name, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
