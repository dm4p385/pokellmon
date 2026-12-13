#!/usr/bin/env python3
"""Score every SFT val row against one or more served models.

For a mix dir (``states/sft/mix/v3`` by default) this reads ``val.jsonl`` and
``meta.jsonl`` (``split == "val"`` rows carry the per-row ``source``), sends
each val prompt (``messages[:-1]``) to an OpenAI-compatible
``/v1/chat/completions`` endpoint, and parses the reply with the SAME probe
logic the trainer uses (``probe_answer`` / ``probe_correct`` imported from
``train/sft_lora.py``).

    .venv/bin/python train/eval_box/val_decisions.py \\
        --base-url http://127.0.0.1:8000/v1 \\
        --api-key-file scratch/serving/kaggle_boot/pilot_api_key \\
        --models Qwen/Qwen3.5-9B,pokellmon-sft \\
        --out states/eval/val_decisions_vast --show-battle

Writes ``replies.jsonl`` (one row per model x val row: model, val index,
source, target, raw reply, parsed, correct, latency), ``summary.json`` and
``summary.md``.  Per model x source it reports accuracy with a Wilson 95% CI
and the invalid/unparseable rate, plus trivial baselines on the same rows
(planner: first CHECKLIST label, and the expected accuracy of a uniform random
CHECKLIST pick; battle: always fight(1); executor: the majority label).

``replies.jsonl`` is resumable: rows already there for (model, target) are
skipped, so a dropped run continues where it stopped.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "spike"))
import eval_switches  # noqa: E402
Z95 = 1.959963984540054


# -- probe logic: imported from the trainer, never copied -------------------

def load_probe():
    path = ROOT / "train" / "sft_lora.py"
    spec = importlib.util.spec_from_file_location("sft_lora_probe", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.probe_answer, module.probe_correct


# -- data -------------------------------------------------------------------

def load_val(mix: Path):
    val_rows = [json.loads(line) for line in
                (mix / "val.jsonl").read_text().splitlines() if line.strip()]
    meta = [json.loads(line) for line in
            (mix / "meta.jsonl").read_text().splitlines() if line.strip()]
    meta_val = [row for row in meta if row.get("split") == "val"]
    if len(meta_val) != len(val_rows):
        raise SystemExit(f"{mix}: {len(val_rows)} val rows but "
                         f"{len(meta_val)} meta rows with split=val")
    rows = []
    for i, (row, meta_row) in enumerate(zip(val_rows, meta_val)):
        messages = row["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise SystemExit(f"{mix}: val row {i} does not end with an "
                             "assistant reply")
        rows.append({
            "index": i,
            "source": meta_row["source"],
            "prompt": messages[:-1],
            "target": messages[-1]["content"],
        })
    return rows


def checklist_labels(prompt: str) -> list[str]:
    """The CHECKLIST labels, in the order the prompt lists them."""
    match = re.search(r"== CHECKLIST ==\n(.*?)(?:\n== |\Z)", prompt, re.S)
    if not match:
        return []
    labels = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        token = line.split()[0]
        if re.fullmatch(r"[A-Z]{1,3}\d*", token):
            labels.append(token)
    return labels


# -- stats ------------------------------------------------------------------

def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + Z95 * Z95 / n
    centre = (p + Z95 * Z95 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def accuracy_row(hits: list[bool]) -> dict:
    n = len(hits)
    correct = sum(1 for hit in hits if hit)
    low, high = wilson(correct, n)
    return {"n": n, "correct": correct,
            "accuracy": round(correct / n, 4) if n else None,
            "wilson_95": [round(low, 4), round(high, 4)]}


# -- HTTP -------------------------------------------------------------------

def chat(base_url: str, key: str, model: str, prompt: list[dict],
         max_tokens: int, timeout: float, retries: int) -> str:
    payload = json.dumps({
        "model": model,
        "messages": prompt,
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
        except Exception as exc:  # timeouts, connection resets, bad JSON
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            time.sleep(min(30.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"{model} val request failed after {retries + 1} "
                       f"tries: {last}")


# -- resume -----------------------------------------------------------------

def read_replies(path: Path) -> dict:
    done = {}
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done[(row["model"], row["index"])] = row
    return done


# -- main -------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Val-set decisions for served models, parses like the "
                    "trainer probe.")
    parser.add_argument("--mix", default="states/sft/mix/v3",
                        help="mix dir with val.jsonl and meta.jsonl")
    parser.add_argument("--models", required=True,
                        help="comma list of served model names")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-file",
                        default="scratch/serving/kaggle_boot/pilot_api_key")
    parser.add_argument("--out", default="states/eval/val_decisions")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--show-battle", action="store_true",
                        help="dump each battle val row (last prompt lines, "
                             "target, every model reply)")
    args = parser.parse_args(argv)

    mix = Path(args.mix)
    if not mix.is_absolute():
        mix = ROOT / mix
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out = eval_switches.out_dir(out)
    out.mkdir(parents=True, exist_ok=True)

    rows = load_val(mix)
    models = [name.strip() for name in args.models.split(",") if name.strip()]
    if not models:
        raise SystemExit("--models is empty")
    key = Path(args.api_key_file).read_text().strip()

    probe_answer, probe_correct = load_probe()

    replies_path = out / "replies.jsonl"
    done = read_replies(replies_path)
    # Drop stale rows whose target changed (e.g. a new mix version).
    by_key = {(row["index"]): row for row in rows}
    for (model, index), row in list(done.items()):
        current = by_key.get(index)
        if current is None or current["target"] != row.get("target"):
            del done[(model, index)]

    pending = [(model, row) for model in models for row in rows
               if (model, row["index"]) not in done]
    print(f"{len(rows)} val rows x {len(models)} models; "
          f"{len(done)} already done, {len(pending)} to run", flush=True)

    def task(model: str, row: dict) -> dict:
        max_tokens = 400 if row["source"] == "planner" else 64
        started = time.time()
        try:
            raw = chat(args.base_url, key, model, row["prompt"], max_tokens,
                       args.timeout, args.max_retries)
            error = None
        except Exception as exc:
            raw, error = "", str(exc)
        latency = round(time.time() - started, 3)
        parsed = probe_answer(row["source"], raw)
        return {
            "model": model,
            "index": row["index"],
            "source": row["source"],
            "target": row["target"],
            "raw": raw,
            "parsed": parsed,
            "correct": probe_correct(row["source"], raw, row["target"]),
            "latency_s": latency,
            "error": error,
            **eval_switches.header(),
        }

    if pending:
        with replies_path.open("a") as handle, \
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(1, args.concurrency)) as pool:
            futures = [pool.submit(task, model, row) for model, row in pending]
            finished = 0
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                done[(result["model"], result["index"])] = result
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                finished += 1
                if finished % 25 == 0 or finished == len(futures):
                    print(f"  {finished}/{len(futures)} replies", flush=True)

    # Rewrite replies in a stable order (all models seen so far).
    model_order = {name: i for i, name in enumerate(models)}
    ordered = sorted(done.values(),
                     key=lambda row: (model_order.get(row["model"], 999),
                                      row["model"], row["index"]))
    with replies_path.open("w") as handle:
        for row in ordered:
            handle.write(json.dumps(row) + "\n")

    summary = build_summary(rows, models, done, probe_answer, probe_correct,
                            mix)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text(render_markdown(summary))

    if args.show_battle:
        show_battle(rows, models, done)

    print(f"wrote {replies_path}, {out / 'summary.json'}, "
          f"{out / 'summary.md'}")
    return 0


def build_summary(rows, models, done, probe_answer, probe_correct, mix):
    sources = ["planner", "battle", "executor"]
    summary = {
        "mix": str(mix),
        "n_val": len(rows),
        "per_source": dict(Counter(row["source"] for row in rows)),
        "models": {},
        "baselines": {},
        "switches": eval_switches.read(),
        "switches_tag": eval_switches.tag(),
    }
    for model in models:
        entry = {"sources": {}}
        hits_all = []
        for source in sources:
            subset = [row for row in rows if row["source"] == source]
            if not subset:
                continue
            replies = [done.get((model, row["index"])) for row in subset]
            hits = [bool(reply and reply["correct"]) for reply in replies]
            invalid = sum(1 for reply in replies
                          if reply and reply["parsed"] is None)
            stats = accuracy_row(hits)
            stats["invalid"] = invalid
            stats["invalid_rate"] = round(invalid / len(subset), 4)
            stats["errors"] = sum(1 for reply in replies
                                  if reply and reply.get("error"))
            stats["mean_latency_s"] = round(
                sum(reply["latency_s"] for reply in replies if reply)
                / max(1, sum(1 for reply in replies if reply)), 3)
            entry["sources"][source] = stats
            hits_all += hits
        entry["overall"] = accuracy_row(hits_all)
        summary["models"][model] = entry

    # Trivial baselines on the same rows.
    planner_rows = [row for row in rows if row["source"] == "planner"]
    first_hits, random_expected = [], []
    for row in planner_rows:
        labels = checklist_labels(row["prompt"][0]["content"])
        target_label = probe_answer("planner", row["target"])
        if labels:
            first_hits.append(
                probe_correct("planner",
                              f'set_target("{labels[0]}")', row["target"]))
            random_expected.append(
                1.0 / len(labels) if target_label in labels else 0.0)
    if planner_rows:
        summary["baselines"]["planner"] = {
            "first_listed_label": accuracy_row(first_hits),
            "random_checklist_expected": round(
                sum(random_expected) / len(random_expected), 4),
        }
    battle_rows = [row for row in rows if row["source"] == "battle"]
    if battle_rows:
        summary["baselines"]["battle"] = {
            "always_fight_1": accuracy_row(
                [probe_correct("battle", "fight(1)", row["target"])
                 for row in battle_rows]),
        }
    executor_rows = [row for row in rows if row["source"] == "executor"]
    if executor_rows:
        targets = [probe_answer("executor", row["target"])
                   for row in executor_rows]
        majority = Counter(t for t in targets if t).most_common(1)[0][0]
        summary["baselines"]["executor"] = {
            "majority_label": {
                "reply": majority,
                **accuracy_row(
                    [probe_correct("executor", majority, row["target"])
                     for row in executor_rows]),
            },
        }
    return summary


def render_markdown(summary: dict) -> str:
    lines = ["# Val decisions", "",
             f"mix `{summary['mix']}` - {summary['n_val']} val rows "
             f"({summary['per_source']})", "",
             f"switches `{summary.get('switches_tag', 'off')}` "
             f"({summary.get('switches')})", ""]
    lines += ["| model | source | n | correct | accuracy [95% CI] | "
              "invalid | mean s |", "|---|---|---|---|---|---|---|"]
    for model, entry in summary["models"].items():
        for source in ("planner", "battle", "executor", "overall"):
            stats = entry["overall"] if source == "overall" \
                else entry["sources"].get(source)
            if not stats:
                continue
            low, high = stats["wilson_95"]
            invalid = (f"{stats['invalid']} ({stats['invalid_rate']:.0%})"
                       if "invalid" in stats else "-")
            latency = stats.get("mean_latency_s", "-")
            lines.append(
                f"| {model} | {source} | {stats['n']} | {stats['correct']} | "
                f"{stats['accuracy']:.3f} [{low:.3f}, {high:.3f}] | "
                f"{invalid} | {latency} |")
    lines += ["", "## Baselines (same rows)", ""]
    for source, entries in summary["baselines"].items():
        for name, value in entries.items():
            if isinstance(value, dict):
                reply = f" `{value['reply']}`" if "reply" in value else ""
                lines.append(
                    f"- **{source} / {name}**{reply}: "
                    f"{value['accuracy']:.3f} "
                    f"({value['correct']}/{value['n']})")
            else:
                lines.append(f"- **{source} / {name}**: {value:.3f}")
    return "\n".join(lines) + "\n"


def show_battle(rows, models, done) -> None:
    for row in rows:
        if row["source"] != "battle":
            continue
        lines = row["prompt"][0]["content"].splitlines()[-25:]
        print("=" * 78)
        print(f"battle val row {row['index']}")
        print("--- last prompt lines ---")
        print("\n".join(lines))
        print(f"--- target ---\n{row['target']}")
        for model in models:
            reply = done.get((model, row["index"]))
            if not reply:
                print(f"--- {model}: (no reply) ---")
                continue
            print(f"--- {model}: correct={reply['correct']} "
                  f"parsed={reply['parsed']!r} ---")
            print(reply["raw"])
    print("=" * 78)


if __name__ == "__main__":
    sys.exit(main())
