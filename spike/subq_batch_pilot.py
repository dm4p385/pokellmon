#!/usr/bin/env python3
"""Pilot: single-item vs batched decoding calls on FireRed state items.

Writes per-call and per-item rows incrementally to states/pilot/subq_batch_pilot.jsonl.
No token usage is returned by SubqClient, so token counts are estimated as chars/4.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from eval_decode import build_prompt, parse, score, load_items  # noqa: E402
from subq_client import SubqClient  # noqa: E402

OUT_PATH = os.path.join(ROOT, "states", "pilot", "subq_batch_pilot.jsonl")
TEMPLATE = os.path.join(ROOT, "states", "eval", "decode_v1", "template.jsonl")
REWORDED = os.path.join(ROOT, "states", "eval", "decode_v1", "reworded.jsonl")

MODEL = {"providerID": "opencode-go", "id": "subq-savant-1.4-free"}
ARMS = ["B1", "B10", "B25"]
BATCH_SIZES = {"B1": 1, "B10": 10, "B25": 25}
MARKER = "Now decode"
NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)[.)]\s*(.*)$")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_items():
    rng = random.Random(42)
    tmpl = load_items([TEMPLATE])
    rew = load_items([REWORDED])
    tmpl_sample = rng.sample(tmpl, 30)
    # Group reworded items by style, then sample 10 per style.
    by_style = {}
    for it in rew:
        style = it.get("style") or "default"
        by_style.setdefault(style, []).append(it)
    rew_sample = []
    for style in sorted(by_style):
        rew_sample.extend(rng.sample(by_style[style], 10))
    return tmpl_sample + rew_sample


def split_prompt_prefix(item):
    """Return the shared prefix of build_prompt before the per-item section."""
    p = build_prompt(item)
    idx = p.find(MARKER)
    if idx == -1:
        raise ValueError("per-item marker not found in build_prompt output")
    return p[:idx].rstrip()


def render_item_for_batch(item):
    """Render one item the way build_prompt does, dropping the global
    'Now decode this one:' header and the single-item reply-format line."""
    p = build_prompt(item)
    idx = p.find(MARKER)
    if idx == -1:
        raise ValueError("per-item marker not found in build_prompt output")
    block = p[idx:].split("\n", 1)[1]
    block = block.rsplit("\nReply with exactly one line:", 1)[0]
    return block.strip()


def make_batch_prompt(batch):
    prefix = split_prompt_prefix(batch[0])
    n = len(batch)
    lines = [
        prefix.rstrip(),
        "",
        f"Decode each of the following {n} items. Reply with exactly {n} lines, each starting with its number, like `3. decode: wants=...; object=...; to=...; where=...; condition=...`.",
        "",
    ]
    for i, it in enumerate(batch, 1):
        lines.append(f"{i}. {render_item_for_batch(it)}")
    return "\n".join(lines)


def parse_batch(reply, n_expected):
    """Parse a numbered batch reply -> list of length n_expected, each parse() result or None."""
    results = [None] * n_expected
    for line in reply.splitlines():
        m = NUMBERED_LINE_RE.match(line)
        if not m:
            continue
        idx = int(m.group(1))
        if 1 <= idx <= n_expected:
            body = m.group(2).strip()
            try:
                results[idx - 1] = parse(body)
            except Exception:
                results[idx - 1] = None
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    items = sample_items()
    if len(items) != 100:
        print(f"WARNING: expected 100 items, got {len(items)}", file=sys.stderr)

    # Build tasks: (arm, batch_index, items_in_batch)
    tasks = []
    for arm in ARMS:
        bs = BATCH_SIZES[arm]
        bidx = 0
        for i in range(0, len(items), bs):
            batch = items[i:i + bs]
            tasks.append((arm, bidx, batch))
            bidx += 1

    if args.report:
        return print_report()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    done = set()
    if os.path.exists(OUT_PATH):
        for row in load_jsonl(OUT_PATH):
            if row.get("type") == "item" and row.get("id") is not None:
                done.add((row.get("arm"), row.get("id")))

    def make_single_prompt(item):
        return build_prompt(item)

    lock = threading.Lock()
    client = SubqClient(cache=None, model=MODEL)

    def run_task(arm, bidx, batch):
        pending = [it for it in batch if (arm, it.get("id")) not in done]
        if not pending:
            return None
        n = len(batch)
        if arm == "B1":
            prompt = make_single_prompt(batch[0])
        else:
            prompt = make_batch_prompt(batch)
        t0 = time.time()
        error = None
        text = ""
        seconds = None
        try:
            resp = client.reply(prompt)
            if isinstance(resp, dict):
                text = resp.get("text") or ""
                seconds = resp.get("seconds")
            else:
                text = str(resp)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            text = ""
        if seconds is None:
            seconds = time.time() - t0

        if n == 1:
            parsed_list = [parse(text)] if text else [None]
        else:
            parsed_list = parse_batch(text, n)

        n_parsed = sum(1 for p in parsed_list if p is not None)
        call_row = {
            "type": "call",
            "arm": arm,
            "batch_index": bidx,
            "seconds": seconds,
            "prompt_chars": len(prompt),
            "reply_chars": len(text),
            "n_items": n,
            "n_parsed": n_parsed,
            "error": error,
        }
        item_rows = []
        for pos, (it, parsed) in enumerate(zip(batch, parsed_list)):
            if (arm, it.get("id")) in done:
                continue
            final = None
            if parsed is not None:
                try:
                    final = score(it, parsed)
                except Exception:
                    final = None
            item_rows.append({
                "type": "item",
                "arm": arm,
                "batch_index": bidx,
                "id": it.get("id"),
                "position_in_batch": pos,
                "parsed": parsed is not None,
                "score": final,
            })
        with lock:
            with open(OUT_PATH, "a", encoding="utf-8") as f:
                for row in [call_row] + item_rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return call_row

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, arm, bidx, batch) for arm, bidx, batch in tasks]
        done_count = 0
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"task error: {e}", file=sys.stderr)
            done_count += 1
            if done_count % 10 == 0 or done_count == len(futs):
                print(f"completed {done_count}/{len(futs)} tasks", flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (p, max(0.0, center - half), min(1.0, center + half))


def print_report():
    rows = load_jsonl(OUT_PATH)
    calls = [r for r in rows if r.get("type") == "call"]
    items = [r for r in rows if r.get("type") == "item"]
    print("Pilot report (token estimates = chars/4; SubqClient returns no usage)")
    for arm in ARMS:
        acalls = [c for c in calls if c["arm"] == arm]
        aitems = [r for r in items if r["arm"] == arm]
        n = len(aitems)
        correct = 0
        wants_ok = 0
        parse_fail = 0
        for r in aitems:
            if not r.get("parsed"):
                parse_fail += 1
            sc = r.get("score") or {}
            if isinstance(sc, dict) and sc.get("action_correct"):
                correct += 1
            if isinstance(sc, dict) and sc.get("wants_ok"):
                wants_ok += 1
        p, lo, hi = wilson(correct, n)
        in_tok = sum(c["prompt_chars"] for c in acalls) / 4
        out_tok = sum(c["reply_chars"] for c in acalls) / 4
        total_tok = in_tok + out_tok
        per_correct = total_tok / correct if correct else float("inf")
        wall = sum(c.get("seconds") or 0 for c in acalls)
        print(f"\n{arm}: n={n}")
        print(f"  action-correct: {correct}/{n} = {p:.3f}, Wilson 95% CI [{lo:.3f}, {hi:.3f}]")
        print(f"  wants accuracy: {wants_ok}/{n} = {wants_ok/n if n else 0:.3f}")
        print(f"  parse failure rate: {parse_fail}/{n} = {parse_fail/n if n else 0:.3f}")
        print(f"  est tokens total: {total_tok:.0f} (in {in_tok:.0f}, out {out_tok:.0f})")
        print(f"  est tokens per correctly labelled item: {per_correct:.0f}")
        print(f"  wall time sum of call seconds: {wall:.1f}s")
        # action-correct by batch-position thirds
        bs = BATCH_SIZES[arm]
        if bs == 1:
            print(f"  action-correct by batch position: n/a (B1 is one item per call): {correct}/{n}")
        else:
            for label, start, end in [("first", 0, bs // 3),
                                      ("middle", bs // 3, (2 * bs) // 3),
                                      ("last", (2 * bs) // 3, bs)]:
                sub = [r for r in aitems if start <= r.get("position_in_batch", 0) < end]
                k = sum(bool((r.get("score") or {}).get("action_correct")) for r in sub)
                m = len(sub)
                print(f"  action-correct {label} third (pos {start}-{end - 1}): {k}/{m} = {k/m if m else 0:.3f}")


if __name__ == "__main__":
    main()
