"""Send the planner prompts from places where the SFT models got stuck to the
teacher (DeepSeek through OpenCode Go), unchanged, N times each.

The question (2026-12-20): is a stuck state the harness's fault or the
student's? If the teacher gets it right on the exact prompt the student saw,
the prompt carried what was needed and the gap is training data; if the
teacher fails too, the harness or the prompt is the cause.

Each case names a recorded planner prompt and what counts as getting it right:
  delivery  the reply's set_objective mentions the parcel or Oak
  targets   the first set_target label is one of ``good``

    .venv/bin/python spike/teacher_stuck_probe.py -n 10
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))

from subq_client import SubqClient  # noqa: E402

TEACHER = {"providerID": "opencode-go", "id": "deepseek-v4.1-flash"}

CASES = [
    # name, run, step, check, good first targets, what the student did
    ("parcel_mart", "sft_v3e2_r482b", 572, "delivery", (),
     'v3e2: kept "find the gym"; talked to N2'),
    ("parcel_pallet", "sft_v3e2_r482b", 617, "delivery_or_targets", ("D3",),
     "v3e2: in Pallet with the parcel, said fully checked, went back XN"),
    ("parcel_healed", "sft_v3e2_primer5_r360", 534, "delivery", (),
     "v3e2: healed, parcel since 483, back to the gym hunt"),
    ("parcel_blockade", "sft_v3e2_primer5_r360", 595, "delivery", (),
     "v3e2: parcel in bag, retried D4 behind the old man"),
    ("parcel_v2e2", "sft_v2e2_primer1_r890", 1235, "delivery", (),
     'v2e2: "find a way to Indigo Plateau"'),
    ("blockade", "sft_v3e2_primer5_r300c", 646, "targets", ("ES", "XS", "XW"),
     "v3e2: no parcel yet; EE/D4/S4/EN behind the old man ~50 times"),
]


def parse(reply: str) -> tuple[str, list[str]]:
    objective = re.findall(r'set_objective\(\s*"([^"]*)"', reply)
    target_line = re.findall(r"set_target\((.*)\)", reply)
    targets = re.findall(r'"([^"]+)"', target_line[-1]) if target_line else []
    return (objective[-1] if objective else ""), targets


def score(check: str, good: tuple, reply: str) -> bool:
    objective, targets = parse(reply)
    delivery = bool(re.search(r"parcel|oak", objective, re.I))
    on_target = bool(targets) and targets[0] in good
    return {"delivery": delivery, "targets": on_target,
            "delivery_or_targets": delivery or on_target}[check]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="states/pilot/teacher_stuck_probe.jsonl")
    parser.add_argument("--model", default=TEACHER["id"],
                        help="opencode-go model id, e.g. subq-savant-1.4-free")
    args = parser.parse_args()

    prompts = {}
    for name, run, step, *_ in CASES:
        for line in open(ROOT / f"states/pilot/{run}.jsonl"):
            row = json.loads(line)
            if row["step"] == step:
                prompts[name] = row["planner_prompt"]
                break
        if not prompts.get(name):
            raise SystemExit(f"{run} step {step}: no planner_prompt")

    client = SubqClient(cache=None, model=TEACHER | {"id": args.model})  # repeats must be fresh
    jobs = [(case, seed) for case in CASES for seed in range(args.n)]
    out = ROOT / args.out
    results = []
    with futures.ThreadPoolExecutor(args.workers) as pool, open(out, "w") as fh:
        running = {pool.submit(client.reply, prompts[case[0]]): (case, seed)
                   for case, seed in jobs}
        for done in futures.as_completed(running):
            (name, run, step, check, good, student), seed = running[done]
            try:
                reply, error = done.result()["text"], ""
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                reply, error = "", f"{type(exc).__name__}: {exc}"
            objective, targets = parse(reply)
            row = {"case": name, "run": run, "step": step, "seed": seed,
                   "ok": bool(reply) and score(check, good, reply),
                   "objective": objective, "targets": targets,
                   "reply": reply, "error": error}
            results.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{name} #{seed}: ok={row['ok']} targets={targets} "
                  f"objective={objective[:70]!r} {error}", flush=True)

    table = defaultdict(lambda: [0, 0, 0])
    for row in results:
        cell = table[row["case"]]
        cell[0] += row["ok"]
        cell[1] += 1
        cell[2] += bool(row["error"])
    print(f"\n{'case':<16} teacher ok  errors  student")
    for name, *_rest, student in CASES:
        ok, n, err = table[name]
        print(f"{name:<16} {ok:>3}/{n:<6} {err:>6}  {student}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
