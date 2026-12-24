"""Clean, detailed view of a training run from the files synced to the Mac.

    .venv/bin/python train/watch_run.py [run]            # one snapshot
    .venv/bin/python train/watch_run.py [run] --follow   # refresh every 30 s
    .venv/bin/python train/watch_run.py [run] --no-color

Reads states/sft/runs/<run>/{status.json,metrics.jsonl,probe.jsonl,
driver.log,train.log,checkpoints/} and states/sft/runs/cost_ledger.jsonl.
The files lag the box by up to 60 s (the sync interval).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLOR = "--no-color" not in sys.argv
BAR = "▁▂▃▄▅▆▇█"


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def bold(t): return c(t, "1")
def dim(t): return c(t, "2")
def green(t): return c(t, "32")
def red(t): return c(t, "31")
def yellow(t): return c(t, "33")
def cyan(t): return c(t, "36")


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def hms(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    seconds = int(seconds)
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def section(title: str) -> str:
    return "\n" + bold(cyan(f"── {title} " + "─" * max(0, 60 - len(title))))


def spark(values: list[float], width: int = 48) -> str:
    if not values:
        return ""
    if len(values) > width:  # average into width buckets
        step = len(values) / width
        values = [sum(values[int(i * step):int((i + 1) * step)] or [values[-1]])
                  / max(1, len(values[int(i * step):int((i + 1) * step)]))
                  for i in range(width)]
    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    return "".join(BAR[min(7, int((v - lo) / span * 7.999))] for v in values)


def utc(stamp: str) -> float:
    return time.mktime(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone


def snapshot(run: str) -> str:
    # A run name under states/sft/runs, or any run directory (tests, copies).
    candidate = Path(run)
    base = (candidate if candidate.is_dir()
            else ROOT / "states" / "sft" / "runs" / run)
    out: list[str] = []
    status_file = base / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    metrics = rows(base / "metrics.jsonl")
    train = [m for m in metrics if "loss" in m and "eval_loss" not in m]
    evals = [m for m in metrics if "eval_loss" in m]
    probes = rows(base / "probe.jsonl")
    # Per-source val loss rows (a separate metrics line from eval_loss).
    source_evals: dict[str, list[tuple[int, float]]] = {}
    for m in metrics:
        for key, value in m.items():
            if (key.startswith("eval_") and key.endswith("_loss")
                    and key != "eval_loss"
                    and isinstance(value, (int, float))):
                source_evals.setdefault(key[len("eval_"):-len("_loss")],
                                       []).append((m.get("step", 0), value))

    # -- header / progress -------------------------------------------------
    state = status.get("state", "unknown")
    state_txt = {"running": green, "done": green, "aborted": red}.get(state, yellow)(state.upper())
    out.append(bold(f"pokellmon SFT  ·  run {run}  ·  {time.strftime('%H:%M:%S')}") + f"   {state_txt}")
    if status.get("reason"):
        out.append(red(f"reason: {status['reason']}"))
    step, total = status.get("step") or 0, status.get("total_steps") or 0
    if total:
        frac = step / total
        filled = int(frac * 40)
        epoch = train[-1].get("epoch") if train else 0
        out.append(f"[{green('█' * filled)}{dim('░' * (40 - filled))}] {frac:6.1%}   "
                   f"step {step}/{total}   epoch {epoch or 0:.2f}/3")

    # -- speed / time ------------------------------------------------------
    out.append(section("time"))
    elapsed = status.get("elapsed_s")
    timed = [m for m in train if m.get("elapsed_s")]
    # A --resume restarts the trainer's clock: only time rows since then.
    restart = max((i for i in range(1, len(timed))
                   if timed[i]["elapsed_s"] < timed[i - 1]["elapsed_s"]), default=0)
    recent = timed[restart:][-8:]
    pace = None
    if len(recent) >= 2 and recent[-1]["step"] > recent[0]["step"]:
        pace = ((recent[-1]["elapsed_s"] - recent[0]["elapsed_s"])
                / (recent[-1]["step"] - recent[0]["step"]))
    eta_recent = pace * (total - step) if pace and total else None
    finish = time.strftime("%H:%M", time.localtime(time.time() + eta_recent)) if eta_recent else "-"
    out.append(f"elapsed {hms(elapsed)}   pace {pace or 0:.2f} s/step (last {len(recent)} logs)   "
               f"ETA {bold(hms(eta_recent))} → ~{bold(finish)}")
    out.append(dim(f"trainer's own ETA (average incl. warm-up): {hms(status.get('eta_s'))}; "
                   "evals and probes add a few minutes"))

    # -- loss --------------------------------------------------------------
    out.append(section("loss"))
    if train:
        losses = [m["loss"] for m in train]
        last = losses[-10:]
        out.append(f"train  {spark(losses)}  {losses[0]:.3f} → {bold(f'{losses[-1]:.3f}')}"
                   f"   avg(last 10 logs) {sum(last) / len(last):.3f}")
        out.append(dim("step    loss   grad    lr         tok/s   gpu GB"))
        for m in train[-8:]:
            grad = m.get("grad_norm") or 0
            grad_txt = red(f"{grad:5.2f}") if grad > 10 else f"{grad:5.2f}"
            out.append(f"{m.get('step', 0):>5}  {m['loss']:.4f}  {grad_txt}  {m.get('lr') or 0:.2e}"
                       f"  {m.get('tokens_per_s') or 0:7.0f}  {m.get('gpu_mem_gb') or 0:6.1f}")
    else:
        out.append(dim("no training steps logged yet"))
    if evals:
        vals = [m["eval_loss"] for m in evals]
        best = min(evals, key=lambda m: m["eval_loss"])
        trend = ""
        if len(vals) >= 2:
            trend = green("↓ improving") if vals[-1] < vals[-2] else yellow("↑ rose (3 rises in a row stops the run)")
        out.append(f"val    {spark(vals, 24)}  "
                   + "  ".join(f"s{m['step']}={m['eval_loss']:.4f}" for m in evals[-6:]))
        out.append(f"best val {bold(f'{best['eval_loss']:.4f}')} at step {best['step']}   {trend}")
        order = [s for s in ("planner", "executor", "battle")
                 if s in source_evals]
        order += [s for s in source_evals if s not in order]
        if order:
            for source in order:
                pairs = source_evals[source]
                values = [value for _, value in pairs]
                source_best = min(pairs, key=lambda pair: pair[1])
                out.append(f"  {source:9} {spark(values, 24)}  latest "
                           f"{values[-1]:.4f}  best {source_best[1]:.4f} "
                           f"@ s{source_best[0]}")
        else:
            out.append(dim("  per-source val loss: not logged in this run"))
    else:
        out.append(dim("val loss: first check at step 100"))

    # -- behaviour probe ---------------------------------------------------
    out.append(section("behaviour check (held-out prompts, end of each epoch)"))
    if probes:
        out.append(dim("epoch  step   planner     executor    battle      overall"))
        for p in probes:
            cells = []
            for src in ("planner", "executor", "battle"):
                if f"{src}_match" in p:
                    hit = p[f"{src}_match"]
                    n = p.get(f"{src}_n", 0)
                    txt = f"{round(hit * n)}/{n} {hit:4.0%}"
                    cells.append((green if hit >= 0.7 else yellow if hit >= 0.4 else red)(f"{txt:<11}"))
                else:
                    cells.append(dim(f"{'-':<11}"))
            hits = sum(round(p[f"{src}_match"] * p.get(f"{src}_n", 0))
                       for src in ("planner", "executor", "battle")
                       if f"{src}_match" in p)
            total = sum(p.get(f"{src}_n", 0)
                        for src in ("planner", "executor", "battle")
                        if f"{src}_match" in p)
            if total:
                rate = hits / total
                txt = f"{hits}/{total} {rate:4.0%}"
                cells.append((green if rate >= 0.7 else yellow if rate >= 0.4 else red)(f"{txt:<11}"))
            out.append(f"{p.get('epoch', 0):5.2f}  {p.get('step', 0):>5}   " + " ".join(cells))
    else:
        out.append(dim("not run yet (first at the end of epoch 1, step ~422)"))

    # -- checkpoints / spot events -----------------------------------------
    out.append(section("checkpoints and spot"))
    ckpt_dir = base / "checkpoints"
    ckpts = sorted((p for p in ckpt_dir.glob("checkpoint-*") if (p / "trainer_state.json").exists()),
                   key=lambda p: int(p.name.split("-")[-1])) if ckpt_dir.exists() else []
    if ckpts:
        newest = ckpts[-1]
        age = time.time() - newest.stat().st_mtime
        out.append(f"on this Mac: {', '.join(p.name for p in ckpts)}   newest synced {hms(age)} ago")
    else:
        out.append(dim("no checkpoint synced yet (every 5 min)"))
    if status.get("best_adapter"):
        out.append(f"best adapter on the box: {status['best_adapter']}")
    driver = "\n".join((base / name).read_text(errors="replace")
                       for name in ("driver.log", "finish.log") if (base / name).exists())
    events = [line for line in driver.splitlines()
              if re.search(r"RECLAIMED|resumed|ABORT|destroy|DESTROY|ssh .*failed|FAILED", line)
              and "Ctrl-C pulls logs" not in line]
    out.append("spot: " + (red(f"{len(events)} event(s)") if events else green("no reclaims")))
    for line in events[-4:]:
        out.append("  " + line[:110])

    # -- cost ---------------------------------------------------------------
    out.append(section("cost (GPU time; disk and bandwidth extra, cents)"))
    ledger = rows(ROOT / "states" / "sft" / "runs" / "cost_ledger.jsonl")
    by_id: dict[str, list[dict]] = {}
    for e in ledger:
        by_id.setdefault(e["instance_id"], []).append(e)
    total_cost = 0.0
    for iid, evs in by_id.items():
        start = next((e for e in evs if e["event"] == "running"), None)
        end = next((e for e in evs if e["event"] == "destroyed"), None)
        if not start:
            out.append(dim(f"{iid} {evs[0]['gpu']}: never reached running, $0.00"))
            continue
        if any(e["event"] == "gone" for e in evs):
            out.append(dim(f"{iid} {start['gpu']:<12} destroyed, time not logged "
                           "(cost: see Vast billing)"))
            continue
        t1 = utc(end["time"]) if end else time.time()
        hours = (t1 - utc(start["time"])) / 3600
        cost = hours * float(start["usd_per_h"])
        total_cost += cost
        tag = dim("destroyed") if end else green("running")
        out.append(f"{iid} {start['gpu']:<12} ${float(start['usd_per_h']):.4f}/h  {hms(hours * 3600)}  "
                   f"${cost:.2f}  {tag}")
        if not end and eta_recent:
            out.append(f"   projected at finish: ${cost + eta_recent / 3600 * float(start['usd_per_h']):.2f}")
    out.append(f"total so far {bold(f'${total_cost:.2f}')}")
    out.append(dim("\nlive GPU: ssh -i ~/.ssh/<key> -p <port> root@<host> "
                   "'nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5'"))
    return "\n".join(out)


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
