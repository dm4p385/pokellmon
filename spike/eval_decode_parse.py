"""Gate 1: decode-line parse rate on planner replies.

Reads planner prompts from an SFT mix split (default: v6b val), sends each to
an OpenAI-compatible chat endpoint for one model / adapter, and checks that
the assistant reply starts with a parseable decode-v2 line:

    decode: goal=<...>; need=<...>; step=<verb> <object>; from=<...>; closes=<...>

    .venv/bin/python spike/eval_decode_parse.py \\
        --mix states/sft/mix/v6b --model v6b-epoch2 \\
        --base-url http://127.0.0.1:8000/v1 \\
        --api-key-file scratch/serving/kaggle_boot/pilot_api_key \\
        --out states/eval/decode_line_parse/v6b_epoch2.jsonl

Resumable: rows already in --out for the same (model, prompt key) are skipped.
The Gate 1 threshold is 95% (--threshold); --strict exits 1 when below it.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

from pokellmon import decode_v2 as dv  # noqa: E402

Z95 = 1.959963984540054


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def load_prompts(mix: Path, split: str, sources: list[str]) -> list[dict]:
    data = [json.loads(line) for line in
            (mix / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    meta = [json.loads(line) for line in
            (mix / "meta.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    meta_split = [m for m in meta if m.get("split") == split]
    if len(meta_split) != len(data):
        raise SystemExit(f"{mix}: {len(data)} {split} rows but "
                         f"{len(meta_split)} meta rows")
    out = []
    for index, (row, m) in enumerate(zip(data, meta_split)):
        if sources and m.get("source") not in sources:
            continue
        out.append({
            "key": f"{split}:{m.get('source')}:{m.get('id')}:"
                   f"{m.get('step')}:{m.get('situation')}:{index}",
            "index": index, "source": m.get("source"),
            "seed": m.get("seed"), "id": m.get("id"),
            "step": m.get("step"), "situation": m.get("situation"),
            "prompt": row["messages"][0]["content"],
        })
    return out


def chat(base_url: str, key: str, model: str, prompt: str,
         max_tokens: int = 400, timeout: float = 300.0, retries: int = 2) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    url = base_url.rstrip("/") + "/chat/completions"
    last = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                body = json.loads(reply.read())
            return body["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            time.sleep(min(30.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"{model} request failed after {retries + 1} tries: "
                       f"{last}")


def parse_reply(reply: str) -> dict:
    text = (reply or "").split("</think>")[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first = lines[0] if lines else ""
    first_starts = first.lower().startswith("decode:")
    first_parsed = dv.parse(first) if first_starts else None
    any_parsed = dv.parse(text)
    return {
        "first_line": first[:200],
        "starts_decode": first_starts,
        "parsed_first": first_parsed,
        "parsed_any": any_parsed,
        "first_parse_ok": first_parsed is not None,
        "any_parse_ok": any_parsed is not None,
    }


def read_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            done.add((row.get("model", ""), row.get("key", "")))
        except ValueError:
            continue
    return done


def report(rows: list[dict], threshold: float) -> dict:
    n = len(rows)
    if not n:
        print("no rows")
        return {"n": 0}
    first_ok = sum(bool(r.get("first_parse_ok")) for r in rows)
    any_ok = sum(bool(r.get("any_parse_ok")) for r in rows)
    errors = sum(1 for r in rows if r.get("error"))
    lo, hi = wilson(first_ok, n)
    rate = first_ok / n
    print(f"decode-line parse on planner replies: {first_ok}/{n} "
          f"({rate:.1%})  95% CI [{lo:.1%}, {hi:.1%}]  errors={errors}")
    print(f"decode line anywhere in reply: {any_ok}/{n} "
          f"({any_ok / n:.1%})")
    models = sorted({r.get("model") for r in rows})
    print(f"models: {models}")
    for source in sorted({r.get("source") for r in rows}):
        sub = [r for r in rows if r.get("source") == source]
        ok = sum(bool(r.get("first_parse_ok")) for r in sub)
        print(f"  source {source}: {ok}/{len(sub)} ({ok / len(sub):.1%})")
    verbs = Counter((r.get("parsed_first") or {}).get("verb", "-")
                    for r in rows)
    print("parsed verbs: " + ", ".join(
        f"{k} {v}" for k, v in verbs.most_common()))
    good = rate >= threshold
    print(f"Gate 1 parse rate >= {threshold:.0%}: "
          f"{'PASS' if good else 'FAIL'}")
    return {"n": n, "first_parse_ok": first_ok, "any_parse_ok": any_ok,
            "rate": round(rate, 4), "wilson_95": [round(lo, 4), round(hi, 4)],
            "errors": errors, "threshold": threshold, "pass": good,
            "models": models,
            "verbs": dict(verbs.most_common())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mix", type=Path,
                        default=ROOT / "states/sft/mix/v6b")
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--sources", default="planner",
                        help="comma-separated meta sources (default planner)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B",
                        help="served model / adapter name")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible base URL (default env "
                             "POKELLMON_LLM_URL)")
    parser.add_argument("--api-key", default=None,
                        help="API key (default env POKELLMON_LLM_KEY)")
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 when the parse rate is below threshold")
    parser.add_argument("--report", action="store_true",
                        help="only report from --out")
    args = parser.parse_args()
    out = args.out or (ROOT / "states/eval/decode_line_parse" /
                       f"{args.mix.name}_{slug(args.model)}_"
                       f"{args.split}.jsonl")

    rows = []
    if args.report:
        if not out.is_file():
            raise SystemExit(f"no output file at {out}")
        rows = [json.loads(line) for line in
                out.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = report(rows, args.threshold)
        print("wrote/read", out)
        return 1 if args.strict and not summary.get("pass") else 0

    url = args.base_url or os.environ.get("POKELLMON_LLM_URL")
    if not url:
        raise SystemExit("need --base-url or POKELLMON_LLM_URL")
    key = args.api_key if args.api_key is not None else \
        os.environ.get("POKELLMON_LLM_KEY", "")
    if args.api_key_file:
        key = Path(args.api_key_file).read_text().strip()
    prompts = load_prompts(args.mix,
                           args.split,
                           [s.strip() for s in args.sources.split(",")
                            if s.strip()])
    if args.limit is not None:
        prompts = prompts[:args.limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out)
    todo = [p for p in prompts if (args.model, p["key"]) not in done]
    print(f"{len(prompts)} prompts, {len(todo)} to run for model "
          f"{args.model} -> {out}", flush=True)
    lock = threading.Lock()

    def work(prompt_row):
        try:
            reply = chat(url, key, args.model, prompt_row["prompt"],
                         args.max_tokens, args.timeout, args.retries)
            error = ""
        except Exception as exc:  # noqa: BLE001
            reply = ""
            error = f"{type(exc).__name__}: {exc}"
        parsed = parse_reply(reply)
        row = {
            "model": args.model, "key": prompt_row["key"],
            "index": prompt_row["index"], "source": prompt_row["source"],
            "seed": prompt_row["seed"], "id": prompt_row["id"],
            "step": prompt_row["step"], "situation": prompt_row["situation"],
            "reply": reply, "error": error, **parsed,
        }
        with lock:
            with open(out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
        return row

    new_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)
                                               ) as pool:
        futures = [pool.submit(work, row) for row in todo]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            new_rows.append(row)
            print(f"[{len(new_rows)}/{len(todo)}] {row['id']} step "
                  f"{row['step']}: first_parse_ok={row['first_parse_ok']} "
                  f"{row['error']}", flush=True)
    rows = [json.loads(line) for line in
            out.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = report(rows, args.threshold)
    (out.with_suffix(".summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    return 1 if args.strict and not summary.get("pass") else 0


if __name__ == "__main__":
    raise SystemExit(main())
