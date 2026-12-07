"""Score each label by what a short greedy continuation reaches, over several
RNG draws: the answer key for decision eval v2.

The one-step scale in table_report.py prefers reading a sign to walking
north. Here each first label is followed by DEPTH more planner calls, each
taking the label with the best one-step tier (ties: most new tiles), and the
label is scored by the best tier reached on that path. The greedy follow-up
makes this a lower bound on a label's value. Each path starts after OFFSET
idle frames, so wild encounters differ between draws; a label's value is the
mean over draws.

    .venv/bin/python spike/lookahead.py RUN STEP [STEP ...]
    .venv/bin/python spike/lookahead.py --states STATES.jsonl --shard 0/6 \
        --out key_0.jsonl
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from outcome_table import (ROM, STATES, TABLES, Emu, labels_at,  # noqa: E402
                           rollout_one)
from table_report import NAMES, tier  # noqa: E402

OFFSETS = (0, 19, 53)
MAX_STEPS = 60
CHECKPOINT = NAMES.index("new checkpoint") - 2


def gain(row: dict) -> tuple[int, int]:
    return tier(row), row["after"]["seen_tiles"] - row["before"]["seen_tiles"]


def follow(emu: Emu, stem: Path, depth: int, work: Path) -> list[tuple]:
    """Greedy continuation from a saved state: (label, tier) per call."""
    path = []
    for level in range(depth):
        rows = {label: rollout_one(emu, stem, label, MAX_STEPS,
                                   save_to=work / f"d{level}_{label}")
                for label in labels_at(emu, stem)}
        if not rows:
            break
        label = max(rows, key=lambda name: gain(rows[name]))
        path.append((label, tier(rows[label])))
        if tier(rows[label]) == CHECKPOINT:
            break  # nothing scores higher, so the rest cannot change the value
        stem = work / f"d{level}_{label}"
    return path


def draw(emu: Emu, stem: Path, label: str, depth: int, offset: int) -> dict:
    work = Path(tempfile.mkdtemp())
    try:
        first = rollout_one(emu, stem, label, MAX_STEPS,
                            save_to=work / "first", offset=offset)
        # A refusal or a blackout ends the path: its value is that tier.
        rest = (follow(emu, work / "first", depth, work)
                if 0 <= tier(first) < CHECKPOINT else [])
    finally:
        shutil.rmtree(work)
    return {"first": tier(first), "best": max([tier(first)]
                                              + [t for _, t in rest]),
            "path": [label] + [name for name, _ in rest]}


def score_state(emu: Emu, stem: Path, depth: int) -> dict:
    labels = {}
    for label in labels_at(emu, stem):
        draws = [draw(emu, stem, label, depth, offset) for offset in OFFSETS]
        labels[label] = {
            "value": sum(d["best"] for d in draws) / len(draws),
            "blackout": sum(d["first"] == -1 for d in draws) / len(draws),
            "draws": draws}
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    parser.add_argument("steps", nargs="*", type=int)
    parser.add_argument("--states", help="table_report.py --json output")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--out")
    parser.add_argument("--depth", type=int, default=3)
    args = parser.parse_args()
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    if args.states:
        index, count = map(int, args.shard.split("/"))
        rows = [json.loads(line) for line in open(args.states)]
        jobs = [row for i, row in enumerate(rows) if i % count == index
                and len(set(row["scores"].values())) > 1]
    else:
        jobs = [{"where": f"{args.run}:{step}"} for step in args.steps]
    if args.out and Path(args.out).exists():
        done = {json.loads(line)["where"] for line in open(args.out)}
        jobs = [job for job in jobs if job["where"] not in done]
    out = open(args.out, "a") if args.out else None
    for job in jobs:
        run, step = job["where"].split(":")
        stem = TABLES / run / "snap" / f"step_{step}"
        labels = score_state(emu, stem, args.depth)
        if out:
            out.write(json.dumps(job | {"key": labels}) + "\n")
            out.flush()
        print(f"== {job['where']}")
        for label, entry in sorted(labels.items(),
                                   key=lambda item: -item[1]["value"]):
            print(f"  {label:4} value {entry['value']:+.1f} blackout "
                  f"{entry['blackout']:.0%}  "
                  + " ".join(NAMES[d["best"] + 2] for d in entry["draws"]))


if __name__ == "__main__":
    main()
