"""A: find stuck stretches in counted runs and dump each for labelling.

A stretch is at least MIN_STUCK consecutive model decisions (auto steps do
not count) with no progress: no new tiles, new text, first visit to a map,
checkpoint, or change of party or bag. Each dump holds the calls, the
planner replies and the first planner prompt of the stretch, so a labeller
can quote the line that shows the information was missing, false or there.

  python spike/eval_attribution.py      writes states/eval/stretches/*.txt
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states" / "pilot"
OUT = ROOT / "states" / "eval" / "stretches"
RUNS = ["v021_seed1", "v021_seed2", "v021_seed3", "v022_seed1", "v023_seed1",
        "v024_seed1", "v024_seed2", "v025_seed1", "v026_seed1", "v027_seed1",
        "v028_seed1", "v029_seed1", "v030_seed1"]
MIN_STUCK = 15
MAX_STRETCHES = 30
SECTIONS = ("GOAL", "NOTES", "YOUR LAST PLANS", "SITUATION", "CHECKLIST",
            "TARGET HISTORY", "KNOWN", "TEXT READ")


def progressed(row: dict, before: dict | None) -> bool:
    if any(event["type"] in ("new_journal", "new_map", "new_item",
                             "new_pokemon", "party_change", "badge")
           for event in row["progress"]):
        return True
    tiles = re.search(r"new tiles this step (\d+)", row.get("prompt") or "")
    if tiles and int(tiles.group(1)) > 0:
        return True
    if before and row["checkpoints"].get("highest") != \
            before["checkpoints"].get("highest"):
        return True
    return False


def sections(prompt: str) -> str:
    keep = []
    for part in re.split(r"\n(?=== [A-Z ]+ ==)", prompt):
        name = re.match(r"== ([A-Z ]+) ==", part)
        if name and name.group(1) in SECTIONS:
            keep.append(part.strip())
    return "\n\n".join(keep)


def stretches(run: str) -> list[list[dict]]:
    rows = [json.loads(line) for line in
            (PILOT / f"qwen35_9b_{run}.jsonl").read_text().splitlines()]
    found, current, before = [], [], None
    for row in rows:
        if row["auto"]:
            current.append(row) if current else None
            before = row
            continue
        if progressed(row, before):
            if sum(not r["auto"] for r in current) >= MIN_STUCK:
                found.append(current)
            current = []
        else:
            current.append(row)
        before = row
    if sum(not r["auto"] for r in current) >= MIN_STUCK:
        found.append(current)
    return found


def dump(run: str, index: int, rows: list[dict]) -> str:
    decisions = [row for row in rows if not row["auto"]]
    maps = sorted({row["map"] for row in rows})
    lines = [f"# {run} stretch {index}: steps {rows[0]['step']}-{rows[-1]['step']}"
             f", {len(decisions)} decisions, maps {maps}", "", "## calls"]
    for row in rows:
        if row["auto"]:
            continue
        target = (row.get("target") or {}).get("label")
        lines.append(f"{row['step']} {row['map']} {tuple(row['position'])} "
                     f"{row['situation']} target={target} {row['call']} -> "
                     f"{row['result'][:110]}")
    lines += ["", "## planner replies"]
    planner_rows = [row for row in rows if row.get("planner_called")]
    for row in planner_rows:
        reply = " / ".join((row.get("planner_raw") or "").splitlines())[:420]
        rejected = row.get("planner_rejected") or ""
        lines.append(f"{row['step']} [{row.get('planner_trigger')}] {reply}"
                     + (f"  REJECTED: {rejected[:160]}" if rejected else ""))
    if planner_rows:
        lines += ["", f"## first planner prompt (step {planner_rows[0]['step']})",
                  sections(planner_rows[0]["planner_prompt"])]
        if len(planner_rows) > 2:
            middle = planner_rows[len(planner_rows) // 2]
            lines += ["", f"## middle planner prompt (step {middle['step']}), "
                      "CHECKLIST and KNOWN only"]
            lines.append("\n\n".join(
                part for part in sections(middle["planner_prompt"]).split("\n\n== ")
                if part.startswith(("CHECKLIST", "KNOWN", "== CHECKLIST"))))
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.txt"):
        old.unlink()
    found = [(run, rows) for run in RUNS for rows in stretches(run)]
    print(f"{len(found)} stretches of {MIN_STUCK}+ decisions in {len(RUNS)} runs")
    # Longest first, at most MAX_STRETCHES, at most 4 per run.
    found.sort(key=lambda item: -sum(not r["auto"] for r in item[1]))
    per_run: dict[str, int] = {}
    kept = []
    for run, rows in found:
        if per_run.get(run, 0) >= 4 or len(kept) >= MAX_STRETCHES:
            continue
        per_run[run] = per_run.get(run, 0) + 1
        kept.append((run, rows))
    for index, (run, rows) in enumerate(kept):
        path = OUT / f"{index:02d}_{run}_{rows[0]['step']}.txt"
        path.write_text(dump(run, index, rows))
        print(f"{path.name}: {sum(not r['auto'] for r in rows)} decisions, "
              f"maps {sorted({r['map'] for r in rows})}")


if __name__ == "__main__":
    main()
