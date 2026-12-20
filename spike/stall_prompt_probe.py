"""Replay recorded planner prompts with and without RunConfig.game_primer.

Takes planner prompts from a live run log (default: sft_v3e2_live1 steps 117
and 182, Oak's lab after "Which one will you choose?", empty party) and sends
each one N times per model in two variants:

  old  the prompt exactly as recorded
  new  the same prompt with the game_primer system block and goal, built by
       prompts.planner_system(..., game_primer=True), so the probe tests the
       code the live run uses

The model's own OBJECTIVE, NOTES and the rest of the state stay as recorded.
A reply counts as a pick when its first set_target label is one of --picks.

    POKELLMON_LLM_URL=http://127.0.0.1:8000/v1 POKELLMON_LLM_KEY=... \
    .venv/bin/python spike/stall_prompt_probe.py --models Qwen/Qwen3.5-9B v3e2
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
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.prompts import GAME_GOAL, GOAL, planner_system  # noqa: E402

SWITCHES = dict(facts=True, show_status=True, field_items=True)


def variants(prompt: str) -> dict[str, str]:
    """The recorded prompt and its game_primer twin; checks the recorded
    system block is the one the code builds, so the swap is exact."""
    head, sep, rest = prompt.partition("\n== GOAL ==\n")
    old_system = "\n".join(planner_system(**SWITCHES))
    if not sep or head.rstrip("\n") != old_system:
        raise SystemExit("recorded system block differs from planner_system"
                         f"({SWITCHES}); refusing to build the new variant")
    if not rest.startswith(GOAL + "\n"):
        raise SystemExit("recorded goal line is not GOAL")
    new_system = "\n".join(planner_system(**SWITCHES, game_primer=True))
    new = (new_system + head[len(old_system):] + sep + GAME_GOAL
           + rest[len(GOAL):])
    return {"old": prompt, "new": new}


def ask(url: str, key: str, model: str, prompt: str, seed: int,
        thinking: bool = False, max_tokens: int = 400) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0,
            "max_tokens": max_tokens, "seed": seed, "stream": False,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=900) as response:
        text = json.load(response)["choices"][0]["message"]["content"] or ""
    # Thinking replies: score only what follows the reasoning block.
    return text.split("</think>")[-1].strip()


def first_target(reply: str) -> str:
    match = re.findall(r'set_target\(\s*"([^"]*)"', reply)
    return match[-1] if match else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="states/pilot/sft_v3e2_live1.jsonl")
    parser.add_argument("--steps", type=int, nargs="+", default=[117, 182])
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--picks", nargs="+", default=["N5", "N6", "N7"])
    parser.add_argument("--out", default="states/pilot/stall_probe.jsonl")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--variants", nargs="+", default=["old", "new"])
    parser.add_argument("--thinking", action="store_true",
                        help="enable_thinking (Qwen3.5 reasoning) on")
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()
    url = os.environ["POKELLMON_LLM_URL"]
    key = os.environ["POKELLMON_LLM_KEY"]

    rows = {}
    for line in open(ROOT / args.run):
        row = json.loads(line)
        if row["step"] in args.steps:
            rows[row["step"]] = row
    jobs = []
    for step in args.steps:
        prompt = rows[step].get("planner_prompt")
        if not prompt:
            raise SystemExit(f"step {step} has no planner_prompt")
        for variant, text in variants(prompt).items():
            if variant not in args.variants:
                continue
            for model in args.models:
                for seed in range(args.n):
                    jobs.append((step, variant, model, seed, text))

    results = []
    with futures.ThreadPoolExecutor(args.workers) as pool:
        running = {pool.submit(ask, url, key, model, text, seed,
                               args.thinking, args.max_tokens):
                   (step, variant, model, seed)
                   for step, variant, model, seed, text in jobs}
        for done in futures.as_completed(running):
            step, variant, model, seed = running[done]
            try:
                reply, error = done.result(), ""
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                reply, error = "", f"{type(exc).__name__}: {exc}"
            target = first_target(reply.splitlines()[-1] if reply else "")
            targets = re.findall(r'"([A-Z]+\d*)"', reply.splitlines()[-1]
                                 if reply else "")
            results.append({"run": args.run, "step": step, "variant": variant,
                            "model": model, "seed": seed, "reply": reply,
                            "error": error, "first_target": targets[0]
                            if targets else target,
                            "pick": bool(targets) and targets[0] in args.picks,
                            "any_pick": any(t in args.picks for t in targets)})
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        for row in sorted(results, key=lambda r: (r["step"], r["model"],
                                                  r["variant"], r["seed"])):
            handle.write(json.dumps(row) + "\n")

    table = defaultdict(lambda: [0, 0, 0, 0])
    for row in results:
        cell = table[(row["step"], row["model"], row["variant"])]
        cell[0] += row["pick"]
        cell[1] += row["any_pick"]
        cell[2] += 1
        cell[3] += bool(row["error"])
    print(f"{'step':>4}  {'model':<18} {'variant':<4}  first-target ball  "
          f"any ball  errors")
    for (step, model, variant), (pick, anyp, n, err) in sorted(table.items()):
        print(f"{step:>4}  {model:<18} {variant:<4}  {pick:>2}/{n:<14} "
              f"{anyp:>2}/{n:<5} {err}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
