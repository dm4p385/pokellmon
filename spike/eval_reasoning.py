"""Run and score the reasoning exam (spike/build_reasoning_exam.py).

Arms:
  subq        SubQ, free route: checks the exam itself can be solved
  off:<name>  a served model, thinking off, sampled as in the live v6b runs
  think:<name> a served model, free to think (no word cap, only a 28,000 token
              safety limit; over 10% of replies at it voids the arm)

A try is right when the live harness's own parser accepts the reply and its
first target is in the question's ``right`` set. Anything else is wrong.
Every reply is appended as it lands, so a stopped run resumes where it was.

    .venv/bin/python spike/eval_reasoning.py run --arm subq --tries 1
    .venv/bin/python spike/eval_reasoning.py run --arm off:v6b-best --tries 8 --url http://127.0.0.1:8000/v1
    .venv/bin/python spike/eval_reasoning.py report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from build_reasoning_exam import ASKED, KNOWN, OUT, habits  # noqa: E402
from eval_decisions import THINK_SAMPLING, THINK_TOKENS  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402

# scratch/serving/live_1222/run_travel.py and live_llm.py's defaults.
LIVE_SAMPLING = {"temperature": 0.7, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0}
LIVE_TOKENS = 400
KEY_FILE = ROOT / "scratch/serving/kaggle_boot/pilot_api_key"
RESULTS = OUT / "results"


def served(url: str, model: str, thinking: bool, prompt: str, seed: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": THINK_TOKENS if thinking else LIVE_TOKENS, "seed": seed,
            **(THINK_SAMPLING if thinking else LIVE_SAMPLING),
            "chat_template_kwargs": {"enable_thinking": thinking}}
    request = urllib.request.Request(
        f"{url}/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {KEY_FILE.read_text().strip()}"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        payload = json.loads(reply.read())
    choice = payload["choices"][0]
    text = choice["message"].get("content") or ""
    thought = (choice["message"].get("reasoning_content")
               or choice["message"].get("reasoning") or "")
    cut = choice.get("finish_reason") == "length"
    if "</think>" in text:
        thought, text = text.rsplit("</think>", 1)
    elif thinking and cut:
        text = ""                 # stopped inside the thought: no answer
    return {"reply": text, "thought": thought, "cut": cut,
            "tokens": payload.get("usage", {}).get("completion_tokens", 0)}


def seed_for(question: str, n: int) -> int:
    return int(hashlib.sha256(f"{question}/{n}".encode()).hexdigest()[:7], 16)


def target(q: dict, reply: str) -> str | None:
    """The first target, as the live harness would read the reply. The parser
    refuses a cited clue that is not on the page, so it gets the page's list."""
    listed = q["prompt"].partition("\n== CLUES ==\n")[2].split("\n== ")[0]
    clues = [{"id": i, "text": ""} for i in re.findall(r"^(C\d+) \[", listed, re.M)]
    plan, _ = validate_planner_reply(reply, points=q["points"], field_items=True,
                                     call_line_hint=True, clues=clues)
    return plan["target"]["label"] if plan else None


def run(arm: str, tries: int, workers: int, url: str) -> None:
    # The stuck FireRed pages are a side note: asked last, reported apart.
    exam = rows(OUT / "exam.jsonl") + rows(OUT / "stuck.jsonl")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / (arm.replace(":", "_").replace("/", "_") + ".jsonl")
    done = {(r["id"], r["try"]) for r in rows(path)}
    # Try 1 of every question first: a run stopped early is still balanced.
    jobs = [(q, n) for n in range(1, tries + 1) for q in exam if (q["id"], n) not in done]
    if arm == "subq":
        from subq_client import SubqClient
        clients = [SubqClient(cache=None) for _ in range(workers)]
        local = threading.local()
    lock = threading.Lock()

    def one(job) -> None:
        q, n = job
        started = time.monotonic()
        try:
            if arm == "subq":
                if not hasattr(local, "client"):
                    with lock:
                        local.client = clients.pop()
                out = {"reply": local.client.reply(q["prompt"]).get("text") or "",
                       "thought": "", "cut": False, "tokens": 0}
            else:
                mode, model = arm.split(":", 1)
                out = served(url, model, mode == "think", q["prompt"], seed_for(q["id"], n))
        except Exception as exc:  # not saved, so the next run asks again
            print(f"{q['id']} try {n}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            return
        label = target(q, out["reply"])
        row = {"id": q["id"], "try": n, "kind": q["kind"], "label": label,
               "right": label in q["right"], "seconds": round(time.monotonic() - started, 1)} | out
        with lock, path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    print(f"{arm}: {len(rows(path))} replies, {time.monotonic() - started:.0f} s")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def interval(shares: list[float]) -> tuple[float, float]:
    """95% bootstrap over questions (tries of one question are not independent)."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(shares, k=len(shares))) / len(shares)
                   for _ in range(2000))
    return means[50], means[1949]


def report() -> None:
    exam = {q["id"]: q for q in map(json.loads, (OUT / "exam.jsonl").read_text().splitlines())}
    arms = {name: {i: [habits(q)[name]] for i, q in exam.items()}
            for name in habits(next(iter(exam.values())))}
    extra = {}
    for path in sorted(RESULTS.glob("*.jsonl")):
        tries, got = defaultdict(list), [r for r in rows(path) if r["id"] in exam]
        for r in got:             # scored from the saved reply, not the saved mark
            r["label"] = target(exam[r["id"]], r["reply"])
            r["right"] = r["label"] in exam[r["id"]]["right"]
            tries[r["id"]].append(float(r["right"]))
        arms[path.stem] = tries
        share = [sum(v) / len(v) for v in tries.values()]
        extra[path.stem] = (
            f"replies {len(got)}, cut {sum(r['cut'] for r in got)}, no target "
            f"{sum(not r['label'] for r in got)}, sometimes right (not always) on "
            f"{sum(0 < s < 1 for s in share)}/{len(share)} questions, never right on "
            f"{sum(s == 0 for s in share)}, known never right "
            f"{sum(not any(v) for i, v in tries.items() if exam[i]['kind'] in KNOWN)}, mean tokens "
            f"{sum(r['tokens'] for r in got) // max(1, len(got))}")
    print(f"{'':28}" + "".join(f"{k:>9}" for k in (*ASKED, "KNOWN", "ALL")) + "   95% (KNOWN)")
    for name, tries in arms.items():
        cells = []
        for kind in (*ASKED, "KNOWN", "ALL"):
            share = [sum(v) / len(v) for i, v in tries.items() if v and (
                kind == "ALL" or exam[i]["kind"] == kind
                or kind == "KNOWN" and exam[i]["kind"] in KNOWN)]
            cells.append(f"{sum(share) / len(share):9.0%}" if share else f"{'-':>9}")
            if kind == "KNOWN" and share:
                low, high = interval(share)
        print(f"{name:28}" + "".join(cells) + f"   {low:.0%}-{high:.0%}")
    for name, line in extra.items():
        print(f"{name}: {line}")
        pages = {q["id"]: q for q in rows(OUT / "stuck.jsonl")}
        stuck = [target(pages[r["id"]], r["reply"]) in pages[r["id"]]["right"]
                 for r in rows(RESULTS / f"{name}.jsonl") if r["id"] in pages]
        if stuck:
            print(f"  side note, stuck FireRed pages: {sum(stuck)}/{len(stuck)}")
    # Paired by question, known kinds only: the numbers the decision reads.
    known = [i for i, q in exam.items() if q["kind"] in KNOWN]
    mean = {n: {i: sum(t[i]) / len(t[i]) for i in known if t.get(i)} for n, t in arms.items()}
    models = [n for n in extra if n != "subq"]
    for one, two in [(m, "random") for m in models] + list(combinations(models, 2)):
        gap = [mean[one][i] - mean[two][i] for i in known if i in mean[one] and i in mean[two]]
        if gap:
            low, high = interval(gap)
            print(f"{one} minus {two}: {sum(gap) / len(gap):+.0%} (95% {low:+.0%} to {high:+.0%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--arm", default="subq")
    parser.add_argument("--tries", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    if args.command == "report":
        return report()
    run(args.arm, args.tries, args.workers, args.url.rstrip("/"))


if __name__ == "__main__":
    main()
