"""Potion study over saved key runs (docs/battle-key-potion-study.md).

    .venv/bin/python spike/battle_key_study.py FOLDER [FOLDER...]

Reads the ``play-key`` output of spike/gen_sft_battle.py (one folder per key
variant) and prints, per folder: the action mix, the informative share and,
for item labels, how often every action ties on wins and the fought-HP gap
to the best non-item action. The last section pairs every later folder with
the first: on decisions both wrote (same seed and index), how many labels
change.

Read-only: it never writes a file.
"""
from __future__ import annotations

import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gen_sft_battle as gen  # noqa: E402


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def folder_stats(folder: Path) -> dict:
    name = folder.name
    if (folder / "scenarios").is_dir():
        folder = folder / "scenarios"
    decisions, battles = gen.load_key(folder)
    keyed = sum(b.get("keyed") or 0 for b in battles)
    informative = sum(b.get("informative") or 0 for b in battles)
    written = len(decisions)
    items = [d for d in decisions if d["action"].startswith("item:")]
    all_max = item_max = 0
    hp_gaps, win_gaps, fight_gaps, best_moves = [], [], [], Counter()
    for record in items:
        scores = record["key"]["scores"]
        top = max(stat["wins"] for stat in scores.values())
        if all(stat["wins"] == top for stat in scores.values()):
            all_max += 1
        if scores[record["action"]]["wins"] == top:
            item_max += 1
        others = [a for a in scores if not a.startswith("item:")]
        if not others:
            continue
        alt = max(others, key=lambda a: gen.rank_of(
            scores[a], record["actions"].index(a)))
        best_moves[alt.split(":")[0]] += 1
        hp_gaps.append(scores[record["action"]]["hp"] - scores[alt]["hp"])
        win_gaps.append(scores[record["action"]]["wins"]
                        - scores[alt]["wins"])
        fights = [a for a in scores if a.startswith("fight:")]
        if fights:
            move = max(fights, key=lambda a: gen.rank_of(
                scores[a], record["actions"].index(a)))
            fight_gaps.append(scores[record["action"]]["hp"]
                              - scores[move]["hp"])
    margin = gen.key_margin()
    return {
        "folder": folder, "name": name, "battles": len(battles),
        "written": written,
        "keyed": keyed, "informative": informative,
        "mix": Counter(d["action"].split(":")[0] for d in decisions),
        "items": len(items), "all_max_wins": all_max,
        "item_max_wins": item_max,
        "hp_gap_mean": sum(hp_gaps) / len(hp_gaps) if hp_gaps else 0.0,
        "hp_gap_median": median(hp_gaps),
        "hp_gap_pos": sum(gap > 0 for gap in hp_gaps),
        "hp_gap_n": len(hp_gaps),
        "fight_gap_median": median(fight_gaps),
        "fight_gap_pos": sum(gap > 0 for gap in fight_gaps),
        "fight_gap_n": len(fight_gaps),
        "win_gap_zero": sum(gap == 0 for gap in win_gaps),
        "win_gap_le_margin": sum(0 < gap <= margin for gap in win_gaps),
        "win_gap_gt_margin": sum(gap > margin for gap in win_gaps),
        "win_gap_max": max(win_gaps, default=0),
        "win_gap_mean": sum(win_gaps) / len(win_gaps) if win_gaps else 0.0,
        "margin": margin,
        "alt_kind": dict(best_moves.most_common()),
        "labels": {(d["seed"], d["index"]): d["action"] for d in decisions},
    }


def show(stats: dict) -> None:
    mix = stats["mix"]
    total = sum(mix.values()) or 1
    print(f"\n{stats['folder']}")
    print(f"  battles {stats['battles']}, written {stats['written']}, "
          f"keyed {stats['keyed']}, informative {stats['informative']}")
    print("  action mix:", {a: f"{n} ({n / total:.0%})"
                            for a, n in mix.most_common()})
    print(f"  item labels: {stats['items']}, every action at the max wins "
          f"{stats['all_max_wins']}, item at the max wins "
          f"{stats['item_max_wins']}")
    print(f"  item vs best non-item: HP gap mean "
          f"{stats['hp_gap_mean']:+.3f}, median {stats['hp_gap_median']:+.3f}"
          f", positive {stats['hp_gap_pos']}/{stats['hp_gap_n']}; win gap "
          f"mean {stats['win_gap_mean']:+.1f}, 0 {stats['win_gap_zero']}, "
          f"1..{stats['margin']} {stats['win_gap_le_margin']}, "
          f">{stats['margin']} {stats['win_gap_gt_margin']} "
          f"(max {stats['win_gap_max']}); the non-item is "
          f"{stats['alt_kind']}")
    print(f"  item vs best fight: HP gap median "
          f"{stats['fight_gap_median']:+.3f}, positive "
          f"{stats['fight_gap_pos']}/{stats['fight_gap_n']}")


def changes(base: dict, other: dict) -> None:
    shared = set(base["labels"]) & set(other["labels"])
    changed = [place for place in shared
               if base["labels"][place] != other["labels"][place]]
    kinds = Counter(f"{base['labels'][p].split(':')[0]}->"
                    f"{other['labels'][p].split(':')[0]}" for p in changed)
    item_places = [place for place, action in base["labels"].items()
                   if action.startswith("item:")]
    item_shared = [place for place in item_places if place in shared]
    item_changed = [place for place in item_shared
                    if not other["labels"][place].startswith("item:")]
    print(f"\n{other['name']} against {base['name']}: shared decisions "
          f"{len(shared)}, labels changed {len(changed)} "
          f"({len(changed) / max(1, len(shared)):.0%}) "
          f"{dict(kinds.most_common())}")
    print(f"  {base['name']} item labels {len(item_places)}: shared "
          f"{len(item_shared)}, no longer an item {len(item_changed)}, not "
          f"written by {other['name']} "
          f"{len(item_places) - len(item_shared)}")
    print(f"  only in {base['name']}: {len(set(base['labels']) - shared)}"
          f", only in {other['name']}: {len(set(other['labels']) - shared)}")


def main() -> int:
    folders = [Path(arg) for arg in sys.argv[1:]]
    if not folders:
        print(__doc__)
        return 2
    runs = [folder_stats(folder) for folder in folders]
    for stats in runs:
        show(stats)
    for other in runs[1:]:
        changes(runs[0], other)
    return 0


if __name__ == "__main__":
    sys.exit(main())
