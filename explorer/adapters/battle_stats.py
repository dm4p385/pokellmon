"""Shared helpers for the battle adapters: stats, titles, doc quotes, judgements.

The statistics here call ``battle_solver_eval.bootstrap`` (the report's own
function: 10,000 resamples, seed 0, 95% percentile) so every interval is the
one ``eval_battle_whole.report`` prints.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .. import paths
from ..paths import rel

import battle_solver_eval as BSE  # noqa: E402
from pokellmon.data import MOVES, SPECIES  # noqa: E402

WIN_UNIT = "rate"
SOLVER_RULE = (
    "Each action's win rate is over N paired RNG draws (the same N draws for every action). Bars are Wilson "
    "95% intervals on that rate; because the draws are paired the difference between two actions is tighter "
    "than the bars suggest. 'wrong' is the pre-registered test (docs/eval-v3.md E1): at least 10 points below "
    "the best AND an exact sign test on the discordant draws at 0.05, or (when both win half their draws) "
    "at least 0.15 lower fought-HP with a paired sign test. An item is never best through the HP tie-break. "
    "Values are CLAIRVOYANT: for each draw the solver keeps the best of 4 leaf policies, i.e. it peeks at "
    "that draw's future, so win rates are optimistic.")
HONEST_RULE = (
    "Honest check (scratch/research/clairvoyance_check.py): depth 1, 200 draws, ONE leaf policy per action "
    "chosen by its mean over all draws (no per-draw peeking), judged by the same rules. It is not like-for-like "
    "with the depth-2 label (depth 1 cannot value two-step plans), so a flag means 'worse under the "
    "honest open-loop value', not 'the label is wrong'.")


def wilson(wins: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def src(path: Path | str, rows: str | None = None, rule: str | None = None, commit: str | None = None,
        note: str | None = None) -> dict:
    out = {"file": rel(path)}
    for key, value in (("rows", rows), ("rule", rule), ("commit", commit), ("note", note)):
        if value:
            out[key] = value
    return out


def stat(value: float, n: int, unit: str, source: dict, lo: float | None = None, hi: float | None = None) -> dict:
    out = {"value": value, "n": n, "unit": unit, "source": source}
    if lo is not None:
        out["lo"] = lo
    if hi is not None:
        out["hi"] = hi
    return out


def rate_stat(values: list[float], source: dict, unit: str = "rate") -> dict:
    """Mean with its bootstrap CI, exactly as the report computes it."""
    result = BSE.bootstrap(values, [0.0] * len(values))
    return stat(result["mean"], result["n"], unit, source, result["lo"], result["hi"])


def diff_stat(a: list[float], b: list[float], source: dict, unit: str = "rate") -> dict:
    """a - b paired, with the report's bootstrap CI."""
    result = BSE.bootstrap(a, [x - y for x, y in zip(a, b)])
    return stat(result["diff"], result["n"], unit, source, result["diff_lo"], result["diff_hi"])


def verdict_words(name_a: str, name_b: str, diff: dict, what: str = "wins") -> str:
    lo, hi = diff.get("lo"), diff.get("hi")
    if lo is None or hi is None:
        return f"{name_a} vs {name_b}: no interval"
    if lo > 0:
        return f"{name_a} {what} more often than {name_b}; the 95% interval excludes 0"
    if hi < 0:
        return f"{name_b} {what} more often than {name_a}; the 95% interval excludes 0"
    return (f"no clear difference between {name_a} and {name_b}: the 95% interval includes 0 "
            f"(point estimate {diff['value']:+.1%})")


def doc_quote(path: Path, start: str, max_lines: int = 12) -> str:
    """The paragraph of ``path`` whose first line starts with ``start`` (quote)."""
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(start):
            out = [line.strip()]
            for follow in lines[i + 1:i + max_lines]:
                if not follow.strip() or follow.lstrip().startswith(("- ", "#")):
                    break
                out.append(follow.strip())
            return " ".join(out)
    return f"(quote not found: {start})"


# -- titles ------------------------------------------------------------------------------

def spec_name(spec: dict) -> str:
    return SPECIES[spec["species"]]["name"]


def case_title(player: list[dict], enemy: list[dict], trainer: bool) -> str:
    me = player[0]
    foe = enemy[0]
    mine = f"Lv{me['level']} {spec_name(me)}" + (f" (party of {len(player)})" if len(player) > 1 else "")
    if trainer:
        theirs = (f"trainer's Lv{foe['level']} {spec_name(foe)}"
                  + (f" (team of {len(enemy)})" if len(enemy) > 1 else ""))
    else:
        theirs = f"wild Lv{foe['level']} {spec_name(foe)}"
    return f"{mine} vs {theirs}"


def case_tags(player: list[dict], enemy: list[dict], trainer: bool) -> list[str]:
    return ["trainer" if trainer else "wild", f"your party {len(player)}", f"foe team {len(enemy)}"]


# -- judgements --------------------------------------------------------------------------------

def action_names(state_party: list[dict], active: int) -> dict[str, str]:
    """action id -> short plain label, from the mons of a step's state."""
    out = {}
    mon = state_party[active] if 0 <= active < len(state_party) else None
    for slot in range(1, 5):
        if mon and slot <= len(mon["moves"]):
            out[f"fight:{slot}"] = f"fight({slot}) {mon['moves'][slot - 1]['name']}"
    for i, other in enumerate(state_party, 1):
        out[f"switch:{i}"] = f"switch({i}) {other['species']}"
    return out


def label_of(action: str, names: dict[str, str]) -> str:
    if action in names:
        return names[action]
    kind, _, rest = action.partition(":")
    if kind == "item":
        name, _, target = rest.partition(":")
        return f"use_item {name}" + (f" on party slot {target}" if target else "")
    if action == "run":
        return "run()"
    return action


def solver_actions(entry: dict, names: dict[str, str]) -> list[dict]:
    out = []
    for action in entry["actions"]:
        s = entry["scores"].get(action)
        if not s:
            continue
        lo, hi = wilson(s["wins"], s["draws"])
        out.append({"action": action, "label": label_of(action, names), "wins": s["wins"],
                    "draws": s["draws"], "win_rate": round(s["wins"] / max(1, s["draws"]), 4),
                    "lo": lo, "hi": hi})
    return out


def verdict_of(entry: dict, chosen: str | None) -> str:
    if chosen is None:
        return "wrong"  # an unparsed / not-offered reply is wrong (eval-v3 common rules)
    if chosen == entry.get("best"):
        return "best"
    if chosen in (entry.get("wrong") or {}):
        return "wrong"
    return "ok"


def solver_judgement(entry: dict, chosen: str | None, names: dict[str, str], rule_extra: str = "",
                     method_name: str = "portfolio") -> dict:
    return {"kind": "solver",
            "method": {"name": method_name, "clairvoyant": True, "draws": entry["draws"],
                       "depth": entry["depth"], "policies": list(entry.get("policies") or [])},
            "actions": solver_actions(entry, names), "best": entry["best"], "chosen": chosen,
            "verdict": verdict_of(entry, chosen), "rule": SOLVER_RULE + (" " + rule_extra if rule_extra else "")}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


class JsonlTable:
    """A JSONL file read once and re-read when it grows (mtime, size)."""

    def __init__(self, path: Path, key) -> None:
        self.path, self.key = path, key
        self._sig = None
        self._rows: dict = {}

    def get(self) -> dict:
        try:
            st = self.path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return {}
        if sig != self._sig:
            self._rows = {self.key(r): r for r in read_jsonl(self.path)}
            self._sig = sig
        return self._rows
