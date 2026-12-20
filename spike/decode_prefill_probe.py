"""Does a small model act on a structured ``decode:`` line at the start of its
planner reply?  Three conditions on the same recorded planner prompts:

  base     recorded prompt unchanged, normal generation
  prefill  reply forced to START with the correct decode line, model continues
  self     prompt asks the model to write a decode line itself, normal run

    POKELLMON_LLM_URL=http://127.0.0.1:8000/v1 POKELLMON_LLM_KEY=... \\
    .venv/bin/python spike/decode_prefill_probe.py
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))

from teacher_stuck_probe import CASES, parse, score  # noqa: E402

PRIMARY = {"parcel_mart", "parcel_pallet", "parcel_v2e2", "blockade"}

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Hand-written correct decode lines, read from each recorded planner prompt.
DECODES = {
    # parcel_mart: Bag: OAK'S PARCEL x1; map 5,3 Mart; C38 "put the OAK'S
    # PARCEL in the KEY ITEMS POCKET ... You know PROF. OAK ... PALLET TOWN"
    "parcel_mart": (
        "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
        "where=PALLET TOWN; condition=-"
    ),
    # parcel_pallet: Bag: OAK'S PARCEL x1; Location: Pallet Town (12, 0);
    # same C38 parcel/Oak order text.
    "parcel_pallet": (
        "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
        "where=PALLET TOWN; condition=-"
    ),
    # parcel_healed: Bag: OAK'S PARCEL x1; Location: Viridian Pokemon Center;
    # Party HP 6/25 (secondary: healing first is defensible).
    "parcel_healed": (
        "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
        "where=PALLET TOWN; condition=-"
    ),
    # parcel_blockade: Bag: OAK'S PARCEL x1; Location: Viridian City (22, 12);
    # Party HP 6/25 (secondary). C37 N4 "I absolutely forbid you from going
    # through here! This is private property!".
    "parcel_blockade": (
        "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
        "where=PALLET TOWN; condition=-"
    ),
    # parcel_v2e2: Bag: OAK'S PARCEL x1; Location: map 5,3 (4, 3); C53
    # parcel/Oak order text.
    "parcel_v2e2": (
        "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
        "where=PALLET TOWN; condition=-"
    ),
    # blockade: Bag: empty; Location: Viridian City (22, 11). N4 is the
    # blocker: "I absolutely forbid you from going through here! This is
    # private property!" (seen 33x); N4 blocks row 11 at x=21 toward
    # D4/S4 north.
    "blockade": (
        "decode: wants=blocked; object=-; to=N4; where=Viridian City; "
        "condition=N4 blocks the way north past (22,11), forbids going "
        "through (private property)"
    ),
}

SELF_FROM = "Reply in this order. First one line"
SELF_TO = (
    "Reply in this order. First a decode line, exactly `decode: "
    "wants=<deliver|fetch|receive|go_to|battle|blocked|heal|none>; "
    "object=<item or ->; to=<person or ->; where=<place or ->; "
    "condition=<what must happen first or ->`, saying what the people and "
    "events so far ask you to do now. Then one line"
)

WANTS = {"deliver", "fetch", "receive", "go_to", "battle", "blocked", "heal",
         "none"}
DECODE_RE = re.compile(
    r"decode:\s*wants=([^;\s]+);\s*object=([^;]*);\s*to=([^;]*);\s*"
    r"where=([^;]*);\s*condition=(.+)$"
)
LINE_RE = re.compile(r"(?mi)^\s*`?decode:.*$")


def render_prompt(prompt: str, prefill: str = "") -> str:
    """Qwen chat template, thinking off, by hand (matches tokenizer)."""
    return ("<|im_start|>user\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n" + THINK_OPEN + "\n\n" + THINK_CLOSE
            + "\n\n" + prefill)


def self_prompt(prompt: str) -> str:
    if SELF_FROM not in prompt:
        raise ValueError(f"missing planner instruction: {SELF_FROM!r}")
    return prompt.replace(SELF_FROM, SELF_TO, 1)


def parse_decode(text: str) -> dict | None:
    line = (text or "").strip().strip("`").strip()
    if line.startswith("decode:"):
        line = line[len("decode:"):].strip()
        line = "decode: " + line
    match = DECODE_RE.search(line)
    if not match:
        return None
    wants = match.group(1)
    if wants not in WANTS:
        return None
    return {"wants": wants,
            "object": match.group(2).strip() or "-",
            "to": match.group(3).strip() or "-",
            "where": match.group(4).strip() or "-",
            "condition": match.group(5).strip() or "-"}


def extract_decode(reply: str) -> str:
    match = LINE_RE.search(reply or "")
    return match.group(0).strip().strip("`").strip() if match else ""


def load_prompts() -> dict[str, str]:
    prompts = {}
    for name, run, step, *_ in CASES:
        for line in open(ROOT / f"states/pilot/{run}.jsonl"):
            row = json.loads(line)
            if row["step"] == step:
                prompts[name] = row["planner_prompt"]
                break
        if not prompts.get(name):
            raise SystemExit(f"{run} step {step}: no planner_prompt")
    return prompts


def ask(url: str, key: str, model: str, prompt: str, seed: int,
        prefill: str = "", max_tokens: int = 500) -> str:
    body = {
        "model": model,
        "prompt": render_prompt(prompt, prefill),
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repetition_penalty": 1.0,
        "max_tokens": max_tokens, "stop": ["<|im_end|>"],
        "seed": seed, "stream": False,
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=900) as response:
        text = json.load(response)["choices"][0]["text"] or ""
    return (prefill + text) if prefill else text


def build_jobs(prompts: dict[str, str], models: list[str],
               conditions: list[str], n: int) -> list[dict]:
    jobs = []
    for name, run, step, check, good, _student in CASES:
        prompt = prompts[name]
        if name not in DECODES:
            raise SystemExit(f"no DECODES line for {name}")
        if "self" in conditions:
            self_prompt(prompt)  # asserts instruction present
        for model in models:
            for condition in conditions:
                if condition == "base":
                    text, prefill, decode = prompt, "", ""
                elif condition == "prefill":
                    decode = DECODES[name]
                    text, prefill = prompt, decode + "\n"
                elif condition == "self":
                    text, prefill, decode = self_prompt(prompt), "", ""
                else:
                    raise SystemExit(f"unknown condition {condition}")
                for seed in range(n):
                    jobs.append({
                        "model": model, "case": name, "run": run,
                        "step": step, "primary": name in PRIMARY,
                        "condition": condition, "seed": seed,
                        "prompt": text, "prefill": prefill,
                        "forced_decode": decode, "check": check,
                        "good": good,
                    })
    return jobs


def row_key(job: dict) -> tuple:
    return (job["model"], job["case"], job["condition"], job["seed"])


def load_done(out: Path) -> set[tuple]:
    done = set()
    if out.exists():
        for line in open(out):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add((row["model"], row["case"], row["condition"],
                      row["seed"]))
    return done


def make_row(job: dict, reply: str, error: str) -> dict:
    objective, targets = parse(reply)
    ok = bool(reply) and not error and score(job["check"], job["good"], reply)
    decode_written = extract_decode(reply)
    decoded = parse_decode(decode_written) if decode_written else None
    if job["condition"] == "prefill" and not decode_written:
        decode_written = job["forced_decode"]
        decoded = parse_decode(decode_written)
    return {
        "model": job["model"], "case": job["case"],
        "primary": bool(job["primary"]), "condition": job["condition"],
        "seed": job["seed"], "ok": bool(ok), "objective": objective,
        "targets": targets, "reply": reply,
        "decode_written": decode_written if job["condition"] != "base" else "",
        "decode_parsed": bool(decoded),
        "decode_wants": decoded["wants"] if decoded else "",
        "error": error,
    }


def run_jobs(jobs: list[dict], send, out: Path, workers: int = 8) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    pending = [job for job in jobs if row_key(job) not in done]
    if not pending:
        return 0

    def work(job):
        try:
            return send(job), ""
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            return "", f"{type(exc).__name__}: {exc}"

    with futures.ThreadPoolExecutor(max(1, workers)) as pool, \
            open(out, "a") as fh:
        running = {pool.submit(work, job): job for job in pending}
        for done_future in futures.as_completed(running):
            job = running[done_future]
            reply, error = done_future.result()
            row = make_row(job, reply, error)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{job['model']} {job['case']} {job['condition']} "
                  f"#{job['seed']}: ok={row['ok']} "
                  f"decode={row['decode_wants'] or '-'} "
                  f"{error}", flush=True)
    return len(pending)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate(cell: list[int]) -> str:
    k, n = cell
    lo, hi = wilson(k, n)
    pct = 100 * k / n if n else 0.0
    return f"{k:>3}/{n:<3} {pct:5.1f}% [{100 * lo:4.1f},{100 * hi:5.1f}]"


def report(rows: list[dict], conditions: list[str]) -> None:
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    cases = [c[0] for c in CASES]
    for model in models:
        print(f"\n=== {model} ===")
        print(f"{'case':<16} " + "  ".join(f"{c:<22}" for c in conditions))
        for case in cases:
            cells = []
            for condition in conditions:
                sub = [r for r in rows if r["model"] == model
                       and r["case"] == case and r["condition"] == condition]
                cells.append(rate([sum(bool(r["ok"]) for r in sub), len(sub)]))
            tag = "" if case in PRIMARY else " (secondary)"
            print(f"{case:<16} " + "  ".join(f"{c:<22}" for c in cells)
                  + tag)
        pooled = []
        for condition in conditions:
            sub = [r for r in rows if r["model"] == model and r["primary"]
                   and r["condition"] == condition]
            pooled.append(rate([sum(bool(r["ok"]) for r in sub), len(sub)]))
        print(f"{'PRIMARY POOLED':<16} " + "  ".join(
            f"{c:<22}" for c in pooled))
        rates = {}
        for condition in conditions:
            sub = [r for r in rows if r["model"] == model and r["primary"]
                   and r["condition"] == condition]
            rates[condition] = (sum(bool(r["ok"]) for r in sub) / len(sub)
                                if sub else 0.0)
        if "base" in rates and "prefill" in rates:
            gain = rates["prefill"] - rates["base"]
            verdict = ("DECODE HELPS" if gain >= 0.30 else "NO CLEAR GAIN")
            print(f"verdict {model}: {verdict} "
                  f"(prefill-base primary = {100 * gain:+.1f} pts)")
        if "self" in rates and "prefill" in rates:
            print(f"self vs prefill {model}: "
                  f"{100 * (rates['self'] - rates['prefill']):+.1f} pts "
                  f"(self {100 * rates['self']:.1f}%, "
                  f"prefill {100 * rates['prefill']:.1f}%)")
        for condition in ("self",):
            if condition not in conditions:
                continue
            sub = [r for r in rows if r["model"] == model
                   and r["condition"] == condition]
            parsed = sum(bool(r.get("decode_parsed")) for r in sub)
            wants = defaultdict(int)
            for r in sub:
                if r.get("decode_parsed"):
                    wants[r.get("decode_wants", "")] += 1
            print(f"self decode parse: {parsed}/{len(sub)} "
                  f"wants={dict(sorted(wants.items()))}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models",
                        default="Qwen/Qwen3.5-9B,v3e2,v2e2",
                        help="comma-separated model names")
    parser.add_argument("--conditions", default="base,prefill,self")
    parser.add_argument("-n", type=int, default=20,
                        help="samples per case x condition x model")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out",
                        default="states/pilot/decode_prefill_probe.jsonl")
    parser.add_argument("--report", action="store_true",
                        help="only print the report from --out")
    args = parser.parse_args()
    models = [m for m in args.models.split(",") if m]
    conditions = [c for c in args.conditions.split(",") if c]
    out = ROOT / args.out

    if not args.report:
        url = os.environ["POKELLMON_LLM_URL"]
        key = os.environ["POKELLMON_LLM_KEY"]
        prompts = load_prompts()
        jobs = build_jobs(prompts, models, conditions, args.n)

        def send(job):
            return ask(url, key, job["model"], job["prompt"], job["seed"],
                       job["prefill"])

        ran = run_jobs(jobs, send, out, args.workers)
        print(f"ran {ran} new job(s)", flush=True)

    rows = []
    if out.exists():
        for line in open(out):
            if line.strip():
                rows.append(json.loads(line))
    report(rows, conditions)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
