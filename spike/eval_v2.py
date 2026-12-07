"""Decision eval v2: planner prompts from real runs, answered by the game.

Each point is a distinct game state from the outcome tables. Its answer key
comes from spike/lookahead.py: every label is forced, followed by three greedy
planner calls, over five RNG draws, and scored by the best progress tier
reached (checkpoint > party/item > new map > new clue > new tiles > nothing >
blackout > refused). A label is acceptable when its mean value is within
TOLERANCE of the best label's. States where every allowed label is acceptable
carry no signal and are dropped. Rules fixed before any arm runs.

Every point is rendered three ways on the current harness, so the only
difference between them is the mask: plain, masked (FireRed names renamed,
D/N/S labels renumbered; seed 1) and mirrored (masked with seed 2 and flipped
east-west). A masked reply's label is mapped back before scoring. The drop
from plain to masked is how much an arm leans on remembered FireRed.

  build                   write states/eval/v2_points.jsonl
  run ARM VARIANT N       ARM: qwen | qwen_think | deepseek;
                          VARIANT: plain | masked | mirrored
  report                  score every v2 results file, per distinct state
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_decisions import ARMS, OUT, first_label, strip_thinking  # noqa: E402
from outcome_table import ROM, STATES, Emu, snapshot_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEYS = OUT / "key_v2"
POINTS = OUT / "v2_points.jsonl"
TABLES = ROOT / "states" / "tables"
# One lucky draw of three moves a mean by up to 0.67 per rung gap; 0.5 was
# tighter than that noise (2026-12-07, docs/eval-v2.md).
TOLERANCE = 1.0
VARIANTS = {"plain": (None, False), "masked": (1, False), "mirrored": (2, True)}
CHECKLIST_LABEL = re.compile(r"^([DNSEX](?:\d+|[NSEW]))\s", re.MULTILINE)
# Maps every run reaches before Route 1; everything else is held out.
SEEN_MAPS = {"Pallet Town", "Oak's lab", "Rival's house", "Player's house 1F",
             "Player's house 2F"}


def render(emu: Emu, stem: Path) -> dict:
    """Each variant's prompt and the map from its labels back to real ones."""
    variants = {}
    for name, (seed, mirror) in VARIANTS.items():
        prompt, mask = snapshot_prompt(emu, stem, seed, mirror)
        start = prompt.rfind("CHECKLIST ==")
        shown = CHECKLIST_LABEL.findall(prompt[start:prompt.find("\n\n", start)])
        labels = {label: first_label(mask.unmask_reply(f'set_target("{label}")'))
                  if mask else label for label in shown}
        variants[name] = {"prompt": prompt, "labels": labels}
    return variants


def build() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    points = []
    for path in sorted(glob.glob(str(KEYS / "key_*.jsonl"))):
        for line in open(path):
            row = json.loads(line)
            values = {label: entry["value"] for label, entry in row["key"].items()}
            allowed = [label for label, value in values.items() if value > -2]
            best = max(values.values())
            ok = sorted(label for label in allowed
                        if values[label] >= best - TOLERANCE)
            if not ok or len(ok) == len(allowed):
                continue
            run, step = row["where"].split(":")
            try:
                variants = render(emu, TABLES / run / "snap" / f"step_{step}")
            except ValueError as exc:  # the step took a queued plan step
                print(f"skip {row['where']}: {exc}")
                continue
            points.append({
                "id": row["where"], "map": row["map"],
                "split": "seen" if row["map"] in SEEN_MAPS else "held_out",
                "variants": variants, "acceptable": ok, "values": values,
                "logged_picks": row["picks"]})
    POINTS.write_text("".join(json.dumps(p) + "\n" for p in points))
    split = Counter(p["split"] for p in points)
    print(f"{len(points)} points ({dict(split)}) -> {POINTS}")


def score(point: dict, reply: str, arm: str, variant: str) -> dict:
    if arm == "qwen_think" and "</think>" not in reply:
        reply = ""  # cut off mid-thought: no answer was given
    shown = first_label(strip_thinking(reply))
    label = point["variants"][variant]["labels"].get(shown)
    best = max(point["values"].values())
    return {"shown": shown, "answer": label, "parsed": shown is not None,
            "correct": label in point["acceptable"],
            "regret": round(best - point["values"].get(label, -2), 2)}


def run(arm: str, variant: str, samples: int, workers: int) -> None:
    call, thinking = ARMS[arm]
    points = [json.loads(line) for line in POINTS.read_text().splitlines()]
    path = OUT / f"v2_results_{arm}_{variant}.jsonl"
    done = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            # A provider error is not an answer: it is retried, never scored.
            done[row["id"]] += not row["error"]
    jobs = [point for point in points
            for _ in range(samples - done[point["id"]])]

    def one(point: dict) -> dict:
        started = time.monotonic()
        try:
            prompt = point["variants"][variant]["prompt"]
            reply, error = call(prompt, "planner", thinking), ""
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            reply, error = "", str(exc)[:300]
        return {"id": point["id"], "arm": arm, "variant": variant,
                "reply": reply, "error": error,
                "seconds": round(time.monotonic() - started, 1),
                **score(point, reply, arm, variant)}

    with cf.ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(one, jobs), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(jobs):
                print(f"{arm}/{variant}: {index}/{len(jobs)}", flush=True)


def report() -> None:
    points = {p["id"]: p for p in map(json.loads,
                                      POINTS.read_text().splitlines())}
    # The logged pick of the run that produced each state, as a free arm.
    logged = defaultdict(list)
    for point in points.values():
        for run, label in point["logged_picks"]:
            arm = "logged_deepseek" if run.startswith("deepseek") else "logged_9b"
            logged[arm].append((point["id"], label in point["acceptable"]))
    tables = {arm: rows for arm, rows in logged.items()}
    for path in sorted(OUT.glob("v2_results_*.jsonl")):
        name = path.stem.removeprefix("v2_results_")
        # Recompute from the current key, so a key change needs no rerun.
        tables[name] = [(row["id"], row["answer"] in points[row["id"]]["acceptable"])
                        for row in map(json.loads, path.read_text().splitlines())
                        if row["id"] in points and not row["error"]]
    chance = []
    for split in ("seen", "held_out"):
        rates = [len(p["acceptable"]) / sum(v > -2 for v in p["values"].values())
                 for p in points.values() if p["split"] == split]
        chance.append(f"{sum(rates) / len(rates):.0%} n={len(rates)}"
                      if rates else "-")
    print(f"{'arm':28} {'seen':>12} {'held_out':>12}   (mean per state, n states)")
    print(f"{'random pick (expected)':28} {chance[0]:>12} {chance[1]:>12}")
    for arm, rows in tables.items():
        per_state = defaultdict(list)
        for point_id, correct in rows:
            per_state[point_id].append(correct)
        cells = []
        for split in ("seen", "held_out"):
            scores = [sum(v) / len(v) for k, v in per_state.items()
                      if points[k]["split"] == split]
            cells.append(f"{sum(scores) / len(scores):.0%} n={len(scores)}"
                         if scores else "-")
        print(f"{arm:28} {cells[0]:>12} {cells[1]:>12}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "build":
        build()
    elif command == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]),
            int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    else:
        report()
