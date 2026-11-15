"""H5 checkpoint ladder for the live view and logs.

Sticky observation: a checkpoint stays reached once its predicate has been seen.
The definitions follow docs/milestones.md; C9 is the documented full-HP proxy.
"""

from __future__ import annotations

CHECKPOINTS = tuple(f"C{i}" for i in range(15))
MILESTONES = ("H1", "H2", "H3", "H4", "H5")


def observe_checkpoints(state: dict, hit: set[str] | None = None) -> dict:
    """Return sticky checkpoint and milestone booleans plus the highest C."""
    hit = hit if hit is not None else set()
    key = (state["map_group"], state["map_num"])
    flags = state["flags"]
    party = state.get("party", [])
    party_full = bool(party) and all(mon["hp"] == mon["max_hp"] for mon in party)
    values = {
        "C0": key == (4, 1) and not party,
        "C1": key == (4, 0),
        "C2": key == (3, 0) and ("C1" in hit),
        "C3": key == (4, 3),
        "C4": bool(flags.get("starter")),
        "C5": bool(flags.get("rival_completed")),
        "C6": key == (3, 0) and ("C5" in hit),
        "C7": key == (3, 19),
        "C8": key == (3, 1),
        "C9": key == (5, 4) and party_full,
        "C10": key == (1, 0),
        "C11": key == (3, 20) and ("C10" in hit),
        "C12": key == (3, 2),
        "C13": key == (6, 2),
        "C14": bool(flags.get("brock_beaten")),
        "H1": bool(flags.get("starter")),
        "H2": bool(flags.get("rival_completed")),
        "H3": key == (3, 1),
        "H4": key == (3, 2),
        "H5": bool(flags.get("brock_beaten")),
    }
    for name, reached in values.items():
        if reached:
            hit.add(name)
    result = {name: name in hit for name in (*CHECKPOINTS, *MILESTONES)}
    reached = [name for name in CHECKPOINTS if result[name]]
    result["highest"] = reached[-1] if reached else "-"
    return result
