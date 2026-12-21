"""Does a small model act on a structured ``decode:`` line at the start of its
planner reply?  Three conditions on the same recorded planner prompts:

  base     recorded prompt unchanged, normal generation
  prefill  reply forced to START with the correct decode line, model continues
  self     prompt asks the model to write a decode line itself, normal run

    POKELLMON_LLM_URL=http://127.0.0.1:8000/v1 POKELLMON_LLM_KEY=... \\
    .venv/bin/python spike/decode_prefill_probe.py
    .venv/bin/python spike/decode_prefill_probe.py --models v6b-e1 \\
        --base-url http://127.0.0.1:8000/v1 --api-key-file <file> \\
        --conditions base,prefill,self --self-format v2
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
sys.path.insert(0, str(ROOT / "src"))

from teacher_stuck_probe import CASES, parse, score  # noqa: E402
from pokellmon import decode_v2 as dv  # noqa: E402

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

# Correct decode lines in the decode-v2 format (goal/need/step/from/closes).
DECODES_V2 = {
    "parcel_mart": (
        "decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET TOWN; "
        "need=-; step=go PALLET TOWN; from=C38; closes=-"
    ),
    "parcel_pallet": (
        "decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET TOWN; "
        "need=-; step=talk PROF. OAK; from=C38; closes=-"
    ),
    "parcel_healed": (
        "decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET TOWN; "
        "need=-; step=go PALLET TOWN; from=C38; closes=-"
    ),
    "parcel_blockade": (
        "decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET TOWN; "
        "need=-; step=go PALLET TOWN; from=C38; closes=-"
    ),
    "parcel_v2e2": (
        "decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET TOWN; "
        "need=-; step=go PALLET TOWN; from=C53; closes=-"
    ),
    "blockade": (
        "decode: goal=find a way past the blocker; need=-; "
        "step=go ES; from=C33; closes=-"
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
SELF_TO_V2 = (
    "Reply in this order. First a decode line, one line starting with `decode:` "
    "in this exact format: decode: goal=<what the game wants you to do now, in "
    "a few words, or ->; need=<one missing item, move, badge or healthy party "
    "that blocks the goal, or ->; step=<one verb from go, talk, interact, use, "
    "heal, fight, catch, switch, run, answer, pick, name, buy, store, "
    "withdraw, none> <object from the context, or ->; from=<clue id like C38, "
    "or ->; closes=<open quest id, or ->. Then one line"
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


def self_prompt(prompt: str, fmt: str = "v1") -> str:
    if SELF_FROM not in prompt:
        raise ValueError(f"missing planner instruction: {SELF_FROM!r}")
    replacement = SELF_TO_V2 if fmt == "v2" else SELF_TO
    return prompt.replace(SELF_FROM, replacement, 1)


def parse_decode(text: str) -> dict | None:
    line = (text or "").strip().strip("`").strip()
    if line.startswith("decode:"):
        line = line[len("decode:"):].strip()
        line = "decode: " + line
    match = DECODE_RE.search(line)
    if match:
        wants = match.group(1)
        if wants not in WANTS:
            return None
        return {"wants": wants,
                "object": match.group(2).strip() or "-",
                "to": match.group(3).strip() or "-",
                "where": match.group(4).strip() or "-",
                "condition": match.group(5).strip() or "-"}
    parsed = dv.parse(line)
    if parsed is not None:
        return {**parsed, "format": "v2"}
    return None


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
               conditions: list[str], n: int, self_format: str = "v2",
               decode_format: str | None = None) -> list[dict]:
    if decode_format is None:
        decode_format = self_format
    decode_lines = DECODES_V2 if decode_format == "v2" else DECODES
    jobs = []
    for name, run, step, check, good, _student in CASES:
        prompt = prompts[name]
        if name not in decode_lines:
            raise SystemExit(f"no {decode_format} decode line for {name}")
        if "self" in conditions:
            self_prompt(prompt, self_format)  # asserts instruction present
        for model in models:
            for condition in conditions:
                if condition == "base":
                    text, prefill, decode = prompt, "", ""
                elif condition == "prefill":
                    decode = decode_lines[name]
                    text, prefill = prompt, decode + "\n"
                elif condition == "self":
                    text, prefill, decode = self_prompt(
                        prompt, self_format), "", ""
                else:
                    raise SystemExit(f"unknown condition {condition}")
                for seed in range(n):
                    jobs.append({
                        "model": model, "case": name, "run": run,
                        "step": step, "primary": name in PRIMARY,
                        "condition": condition, "seed": seed,
                        "prompt": text, "prefill": prefill,
                        "forced_decode": decode, "check": check,
                        "good": good, "self_format": self_format,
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
        "decode_format": (decoded.get("format") if decoded else "")
        or ("v1" if decoded and "wants" in decoded else
            ("v2" if decoded else "")),
        "decode_wants": decoded.get("wants", "") if decoded else "",
        "decode_verb": decoded.get("verb", "") if decoded else "",
        "decode_object": decoded.get("object", "") if decoded else "",
        "decode_goal": decoded.get("goal", "") if decoded else "",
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
            verbs = defaultdict(int)
            for r in sub:
                if r.get("decode_parsed"):
                    if r.get("decode_wants"):
                        wants[r.get("decode_wants", "")] += 1
                    elif r.get("decode_verb"):
                        verbs[r.get("decode_verb", "")] += 1
            print(f"self decode parse: {parsed}/{len(sub)} "
                  f"wants={dict(sorted(wants.items()))} "
                  f"verbs={dict(sorted(verbs.items()))}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models",
                        default="Qwen/Qwen3.5-9B,v3e2,v2e2",
                        help="comma-separated model / adapter names")
    parser.add_argument("--conditions", default="base,prefill,self")
    parser.add_argument("--self-format", choices=("v1", "v2"), default="v2",
                        help="decode line format asked in the self condition "
                             "(default v2: goal/need/step/from/closes)")
    parser.add_argument("--decode-format", choices=("v1", "v2"), default=None,
                        help="decode line format prefilled in prefill "
                             "(default: same as --self-format)")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible base URL (default env "
                             "POKELLMON_LLM_URL)")
    parser.add_argument("--api-key", default=None,
                        help="API key (default env POKELLMON_LLM_KEY)")
    parser.add_argument("--api-key-file", default=None)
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
        url = args.base_url or os.environ.get("POKELLMON_LLM_URL")
        if not url:
            raise SystemExit("need --base-url or POKELLMON_LLM_URL")
        key = args.api_key
        if args.api_key_file:
            key = Path(args.api_key_file).read_text().strip()
        if key is None:
            key = os.environ.get("POKELLMON_LLM_KEY", "")
        prompts = load_prompts()
        jobs = build_jobs(prompts, models, conditions, args.n,
                          self_format=args.self_format,
                          decode_format=args.decode_format)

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
