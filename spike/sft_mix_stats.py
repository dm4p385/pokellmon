"""Pure helpers shared by the SFT mix builder and its audit.

    from sft_mix_stats import battle_buckets, strategic_gap, switch_settings

Nothing here reads files: the builder and ``sft_mix_check.py`` pass rows (or
meta dicts and prompts) in, so both use exactly the same definitions of a
strategic battle row, an HP band, a bucket and a switch setting.
"""
from __future__ import annotations

import re
from collections import defaultdict

# The four prompt switches the harness can render with (RunConfig). A row
# with none recorded counts as all off.
SWITCH_KEYS = ("facts_not_verdicts", "show_status", "show_move_types",
               "field_items")


# -- switch settings --------------------------------------------------------

def switch_settings(record: dict | None) -> dict[str, bool]:
    """The four prompt switches recorded on a row (or a folder settings.json).

    Accepted shapes, any of them on the same record:

    - a dict under ``switches``, ``settings`` or ``prompt_settings``;
    - a comma/semicolon separated string there (``"show_status,field_items"``);
    - the four names flat on the record (``{"show_status": true}``).

    Anything missing is False, so a row with no record counts as all off.
    Unknown names are ignored (a misspelling can never turn a switch on).
    """
    record = record or {}
    found: dict = {}
    for container in ("switches", "settings", "prompt_settings"):
        value = record.get(container)
        if isinstance(value, dict):
            found.update(value)
        elif isinstance(value, str):
            for name in re.split(r"[,;]", value):
                if name.strip():
                    found[name.strip()] = True
    for key in SWITCH_KEYS:
        if key in record:
            found[key] = record[key]
    return {key: bool(found.get(key, False)) for key in SWITCH_KEYS}


def settings_key(settings: dict[str, bool]) -> tuple[bool, ...]:
    return tuple(bool(settings.get(key, False)) for key in SWITCH_KEYS)


def settings_label(settings: dict[str, bool]) -> str:
    on = [key for key in SWITCH_KEYS if settings.get(key)]
    return ",".join(on) if on else "all off"


def any_switch_on(settings: dict[str, bool]) -> bool:
    return any(settings.values())


# -- state read from the prompt ---------------------------------------------

PARTY_LINE = re.compile(r"^Party:(.*)$", re.M)
HP_VALUE = re.compile(r"HP\s+(\d+)\s*/\s*(\d+)")
# "TACKLE 35/35", or "TACKLE 35/35 NORMAL" with the move-type switch on.
PP_VALUE = re.compile(r"(\d+)\s*/\s*(\d+)(?:\s+[A-Z?]+)?\s*$")


def party_line(prompt: str) -> str:
    match = PARTY_LINE.search(prompt)
    return match.group(1).strip() if match else ""


def active_hp(prompt: str) -> tuple[int, int] | None:
    """(HP, max HP) of the active (first) Pokémon, from the Party line."""
    head = party_line(prompt).split(";")[0]
    match = HP_VALUE.search(head)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def active_hp_pct(prompt: str) -> float | None:
    hp = active_hp(prompt)
    if hp is None:
        return None
    return 100.0 * hp[0] / max(1, hp[1])


def hp_band(pct: float | None) -> str | None:
    if pct is None:
        return None
    if pct <= 10:
        return "<=10%"
    if pct <= 25:
        return "10-25%"
    if pct <= 50:
        return "25-50%"
    return ">50%"


def active_pp(prompt: str) -> list[tuple[int, int]]:
    """(PP, max PP) of every move the active Pokémon shows."""
    head = party_line(prompt).split(";")[0]
    values = []
    for part in head.split("|")[1:]:
        match = PP_VALUE.search(part.strip())
        if match:
            values.append((int(match.group(1)), int(match.group(2))))
    return values


def pp_bucket(prompt: str) -> str | None:
    """``partial-0-pp`` (some move empty), ``all-0-pp`` (every move empty)
    or None. Read from the prompt's move PP, the same numbers the model sees."""
    values = [current for current, _ in active_pp(prompt)]
    if not values or not any(current == 0 for current in values):
        return None
    return "all-0-pp" if all(current == 0 for current in values) else \
        "partial-0-pp"


def low_hp(prompt: str, meta: dict | None = None, below: float = 25.0
           ) -> bool | None:
    """The low-HP flag: a recorded ``low_hp``/``hp_pct`` when present, else
    the active HP from the prompt at or under ``below`` percent. None when
    neither is known."""
    meta = meta or {}
    if meta.get("low_hp") is not None:
        return bool(meta["low_hp"])
    if meta.get("hp_pct") is not None:
        return float(meta["hp_pct"]) <= below
    pct = active_hp_pct(prompt)
    return None if pct is None else pct <= below


# -- battle strategy ---------------------------------------------------------

def win_rate(score: dict | None) -> float | None:
    """A solver score's win rate: the recorded one, else wins / draws."""
    if not score:
        return None
    if score.get("win_rate") is not None:
        return float(score["win_rate"])
    draws = max(1, score.get("draws") or 0)
    return (score.get("wins") or 0) / draws


def battle_reference(scores: dict) -> str | None:
    """The action the label is compared against: fight:1 when it exists,
    else the fight with the best win rate (ties by remaining HP). The same
    rule as scratch/battle_audit/audit.py."""
    if "fight:1" in scores:
        return "fight:1"
    fights = [action for action in scores if action.startswith("fight:")]
    if not fights:
        return None
    return max(fights, key=lambda action: (win_rate(scores[action]) or 0.0,
                                           (scores[action] or {}).get("hp")
                                           or 0.0))


def strategic_gap(action: str, scores: dict) -> float | None:
    """The label's win rate minus the reference's, in percentage points."""
    reference = battle_reference(scores or {})
    if reference is None or action not in scores:
        return None
    rate, ref = win_rate(scores[action]), win_rate(scores[reference])
    if rate is None or ref is None:
        return None
    return 100.0 * (rate - ref)


def is_strategic(meta: dict, threshold: float = 20.0) -> bool | None:
    """Strategic from a recorded flag (mix meta) or the solver scores."""
    if meta.get("strategic") is not None:
        return bool(meta["strategic"])
    scores = meta.get("scores")
    if not scores:
        return None
    gap = strategic_gap(meta.get("action") or "", scores)
    return None if gap is None else gap >= threshold


# -- buckets -----------------------------------------------------------------

def normalise_bucket(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def parse_minimums(text: str) -> dict[str, int]:
    """``"item=8,run=4,partial_0_pp=8"`` -> normalised bucket -> minimum."""
    out: dict[str, int] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"expected bucket=minimum, got {part!r}")
        name, value = part.split("=", 1)
        out[normalise_bucket(name)] = int(value)
    return out


def battle_buckets(meta: dict, prompt: str, action: str | None = None,
                   below: float = 25.0) -> set[str]:
    """Every bucket a battle row belongs to (a row may be in several).

    Derived from the prompt and label: ``item``, ``run``, ``partial-0-pp``,
    ``all-0-pp``, ``low-hp`` plus ``low-hp-heal`` or ``low-hp-no-heal``,
    ``trainer`` and ``ordinary`` (no other bucket). A recorded ``bucket`` tag
    from a bucketed sampler is added as well (normalised: ``low_hp_heal`` ->
    ``low-hp-heal``).
    """
    action = action if action is not None else (meta.get("action") or "")
    kind = action.split(":")[0]
    names: set[str] = set()
    if kind == "item":
        names.add("item")
    if kind == "run":
        names.add("run")
    pp = pp_bucket(prompt)
    if pp:
        names.add(pp)
    if meta.get("bucket"):
        names.add(normalise_bucket(str(meta["bucket"])))
    if meta.get("trainer"):
        names.add("trainer")
    pct = meta.get("hp_pct")
    if pct is None:
        pct = active_hp_pct(prompt)
    if pct is not None and pct <= below:
        names.add("low-hp")
        names.add("low-hp-heal" if kind == "item" else "low-hp-no-heal")
    if not names:
        names.add("ordinary")
    return names


# -- loss signal -------------------------------------------------------------

def parse_weights(text: str) -> dict[str, float]:
    """``"battle=2,executor=0.5"`` -> ``{"battle": 2.0, "executor": 0.5}``,
    the same grammar as ``train/sft_lora.py --source-weights``."""
    weights: dict[str, float] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"expected source=weight, got {part!r}")
        name, value = part.split("=", 1)
        weights[name.strip()] = float(value)
    return weights


def signal_totals(items: list[dict], weights: dict[str, float],
                  per_row: bool) -> dict[str, float]:
    """Raw loss signal per group, the same arithmetic as the trainer.

    ``items`` carry ``source``, optional ``slice`` and ``tokens`` (supervised
    reply tokens). Token-mean mode: a row's signal is weight x tokens;
    per-row mode: just the weight. Groups are each source and each slice
    (keyed ``slice:<name>``).
    """
    totals: dict[str, float] = defaultdict(float)
    for item in items:
        weight = weights.get(item["source"], 1.0)
        signal = weight if per_row else weight * item.get("tokens", 0)
        totals[item["source"]] += signal
        if item.get("slice"):
            totals[f"slice:{item['slice']}"] += signal
    return dict(totals)


def shares(totals: dict[str, float]) -> dict[str, float]:
    """Each group's share of all signal. Slices are subsets of a source, so
    only the sources make up the total (counting slices too undercounted
    every share)."""
    total = sum(value for key, value in totals.items()
                if not key.startswith("slice:"))
    return {key: value / total if total else 0.0
            for key, value in sorted(totals.items())}
