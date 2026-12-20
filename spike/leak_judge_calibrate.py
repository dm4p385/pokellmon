"""Run the semantic leak-judge calibration set through check_full().

Reports recall on paraphrased real plots and false-reject rate on originals
and hard negatives, plus prompt tokens (chars/4) and seconds per 25 scenarios.

  .venv/bin/python spike/leak_judge_calibrate.py
  .venv/bin/python spike/leak_judge_calibrate.py --no-cache
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "spike"))

from pokellmon.sim.leak_filter import (  # noqa: E402
    JUDGE_BATCH_SIZE, JUDGE_CACHE_DIR, JUDGE_MODEL, check, check_full,
    load_catalogue, _judge_prompt, _default_client,
)

CAL = os.path.join(ROOT, "states", "corpus", "leak_calibration.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(CAL, encoding="utf-8") if l.strip()]
    texts = [r["text"] for r in rows]
    if args.no_cache:
        from pathlib import Path
        from subq_client import SubqClient
        client = SubqClient(cache=None, model=JUDGE_MODEL)
    else:
        client = _default_client()

    # Token estimate: full prompts actually sent for batches of 25.
    passing = [t for t in texts if check(t)["ok"]]
    cat = load_catalogue()
    batch_tokens = []
    for start in range(0, len(passing), JUDGE_BATCH_SIZE):
        p = _judge_prompt(passing[start:start + JUDGE_BATCH_SIZE], cat)
        batch_tokens.append(len(p) / 4.0)
    tokens_per_25 = sum(batch_tokens) / len(batch_tokens) if batch_tokens else 0
    total_prompt_tokens = sum(batch_tokens)

    t0 = time.perf_counter()
    results = check_full(texts, client=client)
    elapsed = time.perf_counter() - t0
    batches = (len(passing) + JUDGE_BATCH_SIZE - 1) // JUDGE_BATCH_SIZE

    by_kind = {}
    errors = []
    for row, res in zip(rows, results):
        kind = row["kind"]
        by_kind.setdefault(kind, []).append((row, res))
        if kind == "paraphrase":
            ok = (not res["ok"]) and res.get("judge") == "matched"
            if not ok:
                errors.append((row, res))
        else:
            if not res["ok"]:
                errors.append((row, res))

    para = by_kind.get("paraphrase", [])
    orig = by_kind.get("original", [])
    hard = by_kind.get("hard_negative", [])
    p_hit = sum(1 for r, x in para if not x["ok"] and x.get("judge") == "matched")
    o_fr = sum(1 for r, x in orig if not x["ok"])
    h_fr = sum(1 for r, x in hard if not x["ok"])

    print(f"calibration: {len(rows)} items")
    print(f"paraphrase recall: {p_hit}/{len(para)} ({p_hit / len(para):.1%})")
    print(f"original false rejects: {o_fr}/{len(orig)} ({o_fr / len(orig):.1%})")
    print(f"hard-negative false rejects: {h_fr}/{len(hard)} ({h_fr / len(hard):.1%})")
    print(f"prompt tokens per 25 scenarios (chars/4): {tokens_per_25:.0f} "
          f"(total {total_prompt_tokens:.0f} over {batches} batches)")
    print(f"seconds per 25 scenarios: {elapsed / batches * 25:.1f} "
          f"(wall {elapsed:.1f}s, {batches} batches, "
          f"calls={client.stats['calls']} cached={client.stats['cached']})")
    print(f"errors: {len(errors)}")
    for row, res in errors:
        print(f"  {row['id']} {row['kind']} expected={row.get('expected_catalogue')} "
              f"got={res.get('catalogue_id')} judge={res.get('judge')} "
              f"reasons={res.get('reasons')} | {row['text'][:90]}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for row, res in zip(rows, results):
                f.write(json.dumps({"id": row["id"], "kind": row["kind"],
                                    "expected_catalogue": row.get("expected_catalogue"),
                                    "result": res}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
