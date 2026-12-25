"""List a run's planner turns: .venv/bin/python spike/turns.py TAG [-t CHARS of thought] [-n LAST]"""
import argparse, json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("-t", type=int, default=0)
parser.add_argument("-r", type=int, default=260)
parser.add_argument("-n", type=int, default=0)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1] / "states"
path = root / "pilot" / f"{args.tag}.jsonl"
path = path if path.exists() else root / "worlds" / f"{args.tag}.jsonl"
rows = [json.loads(line) for line in path.open()]
for row in [r for r in rows if r.get("planner_called")][-args.n:]:
    print(row["step"], row["map"], "|", row["planner_trigger"], "|",
          row.get("planner_turn", ""), f"{row['planner_latency_ms'] / 1000:.0f}s",
          f"{row['planner_tokens_out']} tok",
          "REFUSED " + row["planner_rejected"][:120] if row["planner_rejected"] else "")
    if args.t and row.get("planner_thought"):
        print("   THOUGHT …", repr(row["planner_thought"][-args.t:]))
    raw = row["planner_raw"]
    print("  ", repr(raw[:args.r]), "→", raw.strip().splitlines()[-1][-80:] if raw.strip() else "")
