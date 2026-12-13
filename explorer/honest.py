"""Honest (open-loop) action values for the labelled SFT battle decisions.

``scratch/research/clairvoyance_check.py`` recomputed every stored solver label
two ways and kept only the verdicts (``clair_ordinary.json``, ``clair_hard.json``:
honest best, whether the label is significantly worse, regret, inflation). It did
not keep each action's honest win count, so the explorer cannot draw honest bars
from those files alone. This module reruns the same computation (a line-for-line
copy of that script's ``job``) and keeps the per-action counts:

* clairvoyant depth 1: for every draw, the best result over the 4 leaf policies
  (what the solver does, one decision deep);
* honest: per action ONE leaf policy, chosen by its win count over all draws
  (no per-draw peeking), judged with the solver's own rules.

Faithful quirk: the script ranks policies by ``(wins, mean of d.get("hp", 0))``
but draws carry ``fought_hp``, so the second term is always 0 and a tie goes to
the first policy in PORTFOLIO order. Kept as is so the numbers reproduce the
recorded files (checked in explorer/tests).
"""
from __future__ import annotations

import json
import sys
import time

from . import paths

# The SFT battle pools honest values are computed for. The first two are the
# original pools; v4 and v5 are added without touching their recorded rows.
BATTLE_FOLDERS = ("battle_solver", "battle_solver_hard", "battle_solver_v4",
                  "battle_solver_v5")
# A label the honest check calls significantly worse and that also loses this
# much honest win rate is a real mistake (explorer/adapters/audit.py).
BIG_LOSS = 0.10


def honest_jobs() -> list[tuple]:
    """(sid, seed, index, scenario, prefix, stored_label) for every labelled decision."""
    jobs = []
    for folder in BATTLE_FOLDERS:
        sid = f"sft_{folder}"
        for path in sorted((paths.STATES / "sft" / folder / "scenarios").glob("*.jsonl")):
            scenario = None
            decisions = []
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("kind") == "battle":
                    scenario = row["scenario"]
                elif row.get("kind") == "decision" and (row.get("solver") or {}).get("label_best"):
                    decisions.append(row)
            if scenario is None:
                continue
            for row in decisions:
                jobs.append((sid, row["seed"], row["index"], scenario, row["choices_before"],
                             row["solver"]["label_best"]))
    return jobs


def honest_decision(sid: str, seed: int, index: int, scenario: dict, prefix: list[str],
                    stored: str, n: int = 200) -> dict:
    import battle_solver as B
    from gen_sft_battle import action_id, key_offsets
    started = time.monotonic()
    fac = B._ScenarioFactory(scenario)
    prefix = tuple(prefix)
    root = B._open(fac, prefix, 0, ())
    B._to_menu(root)
    raw = list(root.battle.choices())
    names = [action_id(c) for c in raw]
    ctx = B._Ctx(hp_at_decision=[m.hp for m in root.battle.party], policies=B.PORTFOLIO)
    offs = key_offsets(n)
    per: dict[str, dict] = {}
    for c, name in zip(raw, names):
        per[name] = {}
        for p in B.PORTFOLIO:
            ds = []
            for o in offs:
                w = B._open(fac, prefix, o, (c,))
                if w.battle is None:
                    ds.append(B._draw(w, ctx))
                    continue
                B._to_menu(w)
                ds.append(B._draw(w, ctx) if w.battle.outcome is not None
                          else B._playout(w, B.POLICIES[p], ctx))
            per[name][p] = ds
    clair = {a: [None] * len(offs) for a in names}
    for a in names:
        for i in range(len(offs)):
            best = None
            for p in B.PORTFOLIO:
                best = B._better(best, per[a][p][i])
            clair[a][i] = best

    def score(ds):
        wins = sum(B.is_win(d) for d in ds)
        hp = [d.get("hp", 0) for d in ds if B.is_win(d)]  # sic: always 0, see the module docstring
        return (wins, sum(hp) / len(hp) if hp else 0)

    honest, policy = {}, {}
    for a in names:
        p = max(B.PORTFOLIO, key=lambda p: score(per[a][p]))
        honest[a], policy[a] = per[a][p], p
    jc, jh = B.judge(names, clair), B.judge(names, honest)
    wins = lambda ds: sum(B.is_win(d) for d in ds)  # noqa: E731
    return {"v": 1, "sid": sid, "seed": seed, "index": index, "stored": stored, "draws": len(offs),
            "depth": 1, "policies": list(B.PORTFOLIO), "actions": names,
            "honest": {a: {"policy": policy[a], "wins": wins(honest[a])} for a in names},
            "clair1": {a: {"wins": wins(clair[a])} for a in names},
            "honest_best": jh["best"], "clair1_best": jc["best"],
            "honest_wrong": list((jh.get("wrong") or {}).keys()),
            "secs": round(time.monotonic() - started, 2)}


def drop_rows(folders: tuple = BATTLE_FOLDERS, path=None) -> list[list]:
    """``[folder, seed, index]`` for every label the honest check calls
    significantly worse and that loses at least ``BIG_LOSS`` honest win rate
    (the rule ``spike/battle_label_drops.json`` lists). Only precomputed honest
    values are read; a folder without any yields nothing."""
    path = path or paths.PRECOMPUTED / "battle_honest.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        folder = rec["sid"].removeprefix("sft_")
        if folder not in folders:
            continue
        stored, honest = rec["stored"], rec["honest"]
        if stored == "run":
            # The honest check scores wins, not survival, so it cannot judge a
            # run label (Amendment 6 values fleeing by surviving).
            continue
        if (stored not in rec["honest_wrong"]
                or rec["honest_best"] not in honest or stored not in honest):
            continue
        regret = ((honest[rec["honest_best"]]["wins"] - honest[stored]["wins"])
                  / max(1, rec["draws"]))
        if regret >= BIG_LOSS - 1e-12:
            rows.append([folder, rec["seed"], rec["index"]])
    return sorted(rows)


def update_drops(path=None,
                 folders: tuple = ("battle_solver_v4", "battle_solver_v5"),
                 values=None) -> list[list]:
    """Append the new folders' drop rows to the drop list, keeping every
    existing row (so the original pools' results do not change)."""
    path = path or paths.ROOT / "spike" / "battle_label_drops.json"
    data = json.loads(path.read_text())
    existing = {tuple(row) for row in data["rows"]}
    added = [row for row in drop_rows(folders, path=values)
             if tuple(row) not in existing]
    if added:
        data["rows"] = data["rows"] + added
        path.write_text(json.dumps(data, indent=2) + "\n")
    return added


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "drops"
    if command == "update-drops":
        print(json.dumps(update_drops(), indent=2))
    else:
        print(json.dumps(drop_rows(), indent=2))
