"""Clean view of a training run from the files synced to the dev machine.

    .venv/bin/python train/watch_run.py [run]          # one snapshot
    .venv/bin/python train/watch_run.py [run] --follow # refresh every 30 s

Reads states/sft/runs/<run>/{status,metrics,probe}.json[l] and the cost
ledger. The files lag the box by up to 60 s (the sync interval).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def hms(seconds: float | None) -> str:
    if not seconds:
        return "-"
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def snapshot(run: str) -> str:
    base = ROOT / "states" / "sft" / "runs" / run
    lines = [time.strftime("%H:%M:%S") + f"  run {run}"]
    status_file = base / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    if status:
        lines.append(f"state {status.get('state')}  step {status.get('step')}/"
                     f"{status.get('total_steps')}  elapsed {hms(status.get('elapsed_s'))}"
                     f"  eta {hms(status.get('eta_s'))}"
                     + (f"  reason: {status['reason']}" if status.get("reason") else ""))
    metrics = rows(base / "metrics.jsonl")
    train = [m for m in metrics if "loss" in m and "eval_loss" not in m]
    evals = [m for m in metrics if "eval_loss" in m or "val_loss" in m]
    if train:
        lines.append("step   loss    grad   lr        tok/s  gpu_gb")
        for m in train[-6:]:
            lines.append(f"{m.get('step', 0):>4}  {m['loss']:.4f}  {m.get('grad_norm') or 0:5.2f}  "
                         f"{m.get('lr') or 0:.2e}  {m.get('tokens_per_s') or 0:6.0f}  "
                         f"{m.get('gpu_mem_gb') or 0:5.1f}")
    if evals:
        lines.append("val loss: " + "  ".join(
            f"s{m.get('step')}={m.get('eval_loss', m.get('val_loss')):.4f}" for m in evals[-6:]))
    for p in rows(base / "probe.jsonl")[-3:]:
        lines.append("probe: " + json.dumps(p)[:160])
    ledger = rows(ROOT / "states" / "sft" / "runs" / "cost_ledger.jsonl")
    if ledger:
        by_id: dict[str, list[dict]] = {}
        for e in ledger:
            by_id.setdefault(e["instance_id"], []).append(e)
        total = 0.0
        for iid, events in by_id.items():
            start = next((e for e in events if e["event"] == "running"), None)
            end = next((e for e in events if e["event"] == "destroyed"), None)
            if not start:
                continue
            t0 = time.mktime(time.strptime(start["time"], "%Y-%m-%dT%H:%M:%SZ"))
            t1 = (time.mktime(time.strptime(end["time"], "%Y-%m-%dT%H:%M:%SZ"))
                  if end else time.mktime(time.gmtime()))
            cost = (t1 - t0) / 3600 * float(start["usd_per_h"])
            total += cost
            lines.append(f"cost {iid} {start['gpu']}: {hms(t1 - t0)} ${cost:.2f}"
                         + ("" if end else " (running)"))
        lines.append(f"cost total GPU ${total:.2f} (disk and bandwidth not included)")
    return "\n".join(lines)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = args[0] if args else "sft-v1"
    if "--follow" in sys.argv:
        while True:
            print("\033[2J\033[H" + snapshot(run), flush=True)
            time.sleep(30)
    print(snapshot(run))


if __name__ == "__main__":
    main()
