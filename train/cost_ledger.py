#!/usr/bin/env python3
"""Append-only cost ledger shared by the Vast training and eval flows.

Every line in ``states/sft/runs/cost_ledger.jsonl`` is one event:

    {"time": "2026-12-12T05:30:00Z", "instance_id": 123, "gpu": "RTX A6000",
     "usd_per_h": 0.403, "event": "created"}

``event`` is one of ``created``, ``running``, ``paused``, ``resumed`` or
``destroyed``.  The ledger only records what the caller knows: the instance is
created outside these scripts, so the rent step should append ``created`` (see
the vast-ai helper), the run scripts append ``running`` when they start,
``paused``/``resumed`` around an interruptible instance being outbid and
getting it back, and ``destroyed`` after teardown.  ``report`` counts wall time
minus paused intervals (compute only: the disk is still billed while paused).

    python3 train/cost_ledger.py add --instance 123 --gpu "RTX A6000" \
        --usd-per-h 0.403 --event running
    python3 train/cost_ledger.py report            # every instance
    python3 train/cost_ledger.py report --instance 123

No secrets are stored.  The ledger path can be overridden with COST_LEDGER.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path(os.environ.get("COST_LEDGER",
                            ROOT / "states" / "sft" / "runs" /
                            "cost_ledger.jsonl"))


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc)


def cmd_add(args: argparse.Namespace) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": now(), "instance_id": args.instance, "gpu": args.gpu,
           "usd_per_h": args.usd_per_h, "event": args.event}
    with LEDGER.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def read_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            print(f"cost_ledger: skipping bad line: {line[:80]}",
                  file=sys.stderr)
    return rows


def cmd_report(args: argparse.Namespace) -> None:
    rows = read_rows()
    if args.instance is not None:
        rows = [r for r in rows if str(r.get("instance_id")) == str(args.instance)]
    by_instance: dict[str, list[dict]] = {}
    for row in rows:
        by_instance.setdefault(str(row.get("instance_id")), []).append(row)
    if not by_instance:
        print(f"no entries in {LEDGER}")
        return
    total = 0.0
    for instance, events in by_instance.items():
        events.sort(key=lambda r: r.get("time", ""))
        first = events[0]
        start = parse_time(first["time"])
        end = None
        rate = float(first.get("usd_per_h") or 0)
        gpu = first.get("gpu") or "?"
        for event in events:
            if event.get("usd_per_h"):
                rate = float(event["usd_per_h"])
            if event.get("event") == "destroyed":
                end = parse_time(event["time"])
        stop = end or datetime.now(timezone.utc)
        hours = max(0.0, (stop - start).total_seconds() / 3600)
        # An interruptible box bills no compute while it is outbid (disk still
        # bills), so subtract the paused intervals.
        paused_at, paused_s = None, 0.0
        for event in events:
            stamp = parse_time(event["time"])
            name = event.get("event")
            if name == "paused":
                paused_at = stamp
            elif name == "resumed" and paused_at is not None:
                paused_s += (stamp - paused_at).total_seconds()
                paused_at = None
        if paused_at is not None:
            paused_s += (stop - paused_at).total_seconds()
        hours = max(0.0, hours - paused_s / 3600)
        dollars = hours * rate
        total += dollars
        state = "destroyed" if end else "still open"
        print(f"{instance:>12} {gpu:<16} {hours:6.2f} h  "
              f"${dollars:6.2f}  ({state}, ${rate:.3f}/h)")
    print(f"{'total':>12} {'':<16} {'':>6}    ${total:6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", help="append one event")
    add.add_argument("--instance", required=True,
                     help="Vast instance id (or any label)")
    add.add_argument("--gpu", default="", help="GPU name as Vast reports it")
    add.add_argument("--usd-per-h", type=float, default=0.0,
                     help="billed dollars per hour")
    add.add_argument("--event", required=True,
                     choices=("created", "running", "paused", "resumed",
                              "destroyed"))
    add.set_defaults(fn=cmd_add)

    report = sub.add_parser("report", help="elapsed time and dollars")
    report.add_argument("--instance", default=None)
    report.set_defaults(fn=cmd_report)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
