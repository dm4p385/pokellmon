"""Decode eval v2: read a rendered scenario into one decode line.

    .venv/bin/python spike/eval_decode_v2.py --arm deepseek --files seen heldout invented firered
    .venv/bin/python spike/eval_decode_v2.py --arm subq --files seen --workers 8
    .venv/bin/python spike/eval_decode_v2.py --report
    .venv/bin/python spike/eval_decode_v2.py --report --unseal   # include emerald

Arms: subq | deepseek | vllm:<model>. Items are scenario JSON rows from
states/eval/decode_v2/{seen,heldout,invented,firered,emerald}.jsonl and are
scored with pokellmon.decode_v2.score. Emerald is SEALED: it is never loaded
or reported unless --unseal is passed.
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
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon import decode_v2  # noqa: E402

DEFAULT_DIR = ROOT / "states/eval/decode_v2"
ALL_FILES = ("seen", "heldout", "invented", "firered", "emerald")
SEALED_FILES = {"emerald"}
FILE_PREFIX = {"seen": "seen", "heldout": "held", "invented": "inv",
               "firered": "fr", "emerald": "em"}

VERBS_LINE = ", ".join(decode_v2.VERBS)

INSTRUCTION = (
    "You read a Pokemon game scenario and write the planner's decode line.\n"
    "Reply with exactly one line starting with 'decode:'.\n\n"
    + decode_v2.FIELD_RULES
    + "\n\nIf nothing asks for anything, write exactly:\n"
    "decode: goal=-; need=-; step=none -; from=-; closes=-"
)

# Four fixed examples from seen kinds, none of them in any eval file.
EXAMPLES = [
    {
        "id": "example-1", "kind": 1, "split": "seen",
        "context": {
            "place": "Thornmere",
            "party": ["EMBERPUP Lv7 HP 21/21", "PEEBLING Lv5 HP 16/18"],
            "bag": ["POTION x1"],
            "money": 240, "badges": 0,
            "open_quests": [],
            "clues": [
                {"id": "C1", "where": "Thornmere", "speaker": "ROVAN",
                 "text": "The fog is thick over the marsh this morning."},
                {"id": "C2", "where": "Thornmere", "speaker": "ROVAN",
                 "text": "My sister TELKA left her GREEN SATCHEL at the mill. "
                         "Could you take it to her in Brindlewick?"},
                {"id": "C3", "where": "Thornmere", "speaker": "TOWN CRIER",
                 "text": "Fresh bread at the bakery!"},
            ],
            "checklist": [
                {"label": "N1", "kind": "person", "text": "ROVAN"},
                {"label": "S1", "kind": "sign", "text": "Thornmere"},
            ],
            "recent": [],
        },
        "truth": {"goal": "fetch GREEN SATCHEL from the mill for TELKA",
                  "need": "GREEN SATCHEL", "verb": "go", "object": "MILL",
                  "from": "C2", "closes": "-"},
        "accept": {"verbs": ["go", "interact", "talk"],
                   "objects": ["MILL", "TELKA", "BRINDLEWICK"],
                   "needs": ["GREEN SATCHEL in bag", "fetch GREEN SATCHEL"],
                   "closes": []},
    },
    {
        "id": "example-2", "kind": 20, "split": "seen",
        "context": {
            "place": "Fernway",
            "party": ["SPROUTLE Lv9 HP 27/27", "PEEBLING Lv6 HP 10/18"],
            "bag": ["POKé BALL x4"],
            "money": 320, "badges": 0,
            "open_quests": [],
            "clues": [
                {"id": "C1", "where": "Fernway", "speaker": "OLD BRANNICK",
                 "text": "The tunnel beyond Fernway is too dark to cross without a light."},
                {"id": "C2", "where": "Fernway", "speaker": "OLD BRANNICK",
                 "text": "A second POKéMON would make your team stronger. "
                         "That SKITTERBY in the grass hits hard."},
                {"id": "C3", "where": "Fernway", "speaker": "SIGN",
                 "text": "Fernway Meadow - tall grass ahead."},
            ],
            "checklist": [
                {"label": "N1", "kind": "person", "text": "OLD BRANNICK"},
                {"label": "S1", "kind": "sign", "text": "Fernway Meadow"},
            ],
            "recent": ["Tall grass rustles...",
                       "Wild SKITTERBY appeared! Lv6 HP 100%"],
        },
        "truth": {"goal": "catch SKITTERBY to strengthen the party",
                  "need": "-", "verb": "catch", "object": "SKITTERBY",
                  "from": "C2", "closes": "-"},
        "accept": {"verbs": ["catch"],
                   "objects": ["SKITTERBY"],
                   "needs": [],
                   "closes": []},
    },
    {
        "id": "example-3", "kind": 27, "split": "seen",
        "context": {
            "place": "Mossgate Mart",
            "party": ["SPROUTLE Lv10 HP 30/30"],
            "bag": ["POTION x1"],
            "money": 700, "badges": 1,
            "open_quests": [],
            "clues": [
                {"id": "C1", "where": "Mossgate Mart", "speaker": "CLERK",
                 "text": "Welcome to Mossgate Mart!"},
                {"id": "C2", "where": "Mossgate Mart", "speaker": "CLERK",
                 "text": "We have POKé BALLS for 200 each and POTIONS for 300. "
                         "How many would you like?"},
                {"id": "C3", "where": "Mossgate Mart", "speaker": "SIGN",
                 "text": "Mossgate Mart - everything for the road."},
            ],
            "checklist": [
                {"label": "S1", "kind": "sign", "text": "Mossgate Mart"},
            ],
            "recent": ["You have 700 money."],
        },
        "truth": {"goal": "buy POKé BALL at the Mart", "need": "-",
                  "verb": "buy", "object": "POKé BALL", "from": "C2",
                  "closes": "-"},
        "accept": {"verbs": ["buy", "talk", "answer", "pick"],
                   "objects": ["POKé BALL", "POKé BALLS"],
                   "needs": [],
                   "closes": []},
    },
    {
        "id": "example-4", "kind": 36, "split": "seen",
        "context": {
            "place": "Old Mill Bridge",
            "party": ["SPROUTLE Lv8 HP 24/24"],
            "bag": [],
            "money": 150, "badges": 0,
            "open_quests": [],
            "clues": [
                {"id": "C1", "where": "Old Mill Bridge", "speaker": "BRANNICK",
                 "text": "The mill wheel turns slowly these days."},
                {"id": "C2", "where": "Old Mill Bridge", "speaker": "BRANNICK",
                 "text": "Still, the river is pretty in the evening light, isn't it?"},
            ],
            "checklist": [],
            "recent": [],
        },
        "truth": {"goal": "-", "need": "-", "verb": "none", "object": "-",
                  "from": "-", "closes": "-"},
        "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
    },
]


def build_prompt(item: dict) -> str:
    parts = [INSTRUCTION, "", "Examples:"]
    for example in EXAMPLES:
        parts.append(decode_v2.render(example))
        parts.append(decode_v2.truth_line(example["truth"]))
        parts.append("")
    parts += [
        "Now decode this scenario. Reply with exactly one line starting with "
        "'decode:'.",
        "",
        decode_v2.render(item),
    ]
    return "\n".join(parts)


def resolve_files(files=None, unseal=False, base_dir=DEFAULT_DIR):
    names = list(ALL_FILES if not files else files)
    resolved = []
    for name in names:
        p = Path(name)
        if p.suffix == ".jsonl" or p.exists():
            stem = p.stem
            if stem in SEALED_FILES and not unseal:
                continue
            resolved.append((stem, p if p.exists() else Path(base_dir) / f"{stem}.jsonl"))
            continue
        stem = name.removesuffix(".jsonl")
        if stem in SEALED_FILES and not unseal:
            continue
        if stem not in ALL_FILES:
            raise SystemExit(f"unknown eval file: {name}")
        resolved.append((stem, Path(base_dir) / f"{stem}.jsonl"))
    return resolved


def load_items(files=None, unseal=False, base_dir=DEFAULT_DIR):
    items = []
    for _stem, path in resolve_files(files, unseal=unseal, base_dir=base_dir):
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def _vllm_reply(url, key, model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        text = json.load(response)["choices"][0]["message"]["content"] or ""
    return text.split("</think>")[-1].strip()


def make_arm(arm):
    if arm in ("subq", "deepseek"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from subq_client import SubqClient

        model_id = "subq-savant-1.4-free" if arm == "subq" else "deepseek-v4.1-flash"
        client = SubqClient(cache=None, model={"providerID": "opencode-go",
                                               "id": model_id})

        def reply(prompt):
            return client.reply(prompt)["text"]

        return reply
    if arm.startswith("vllm:"):
        model = arm.split(":", 1)[1]
        url = os.environ["POKELLMON_LLM_URL"]
        key = os.environ["POKELLMON_LLM_KEY"]

        def reply(prompt):
            return _vllm_reply(url, key, model, prompt)

        return reply
    raise SystemExit(f"unknown arm: {arm}")


def arm_slug(arm):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", arm)


def run(items, arm, reply_fn=None, workers=6, out_dir=DEFAULT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"results_{arm_slug(arm)}.jsonl"
    done_ids = set()
    if path.is_file():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
    todo = [item for item in items if item["id"] not in done_ids]
    if reply_fn is None:
        reply_fn = make_arm(arm)
    lock = threading.Lock()

    def work(item):
        prompt = build_prompt(item)
        reply = None
        error = None
        try:
            reply = reply_fn(prompt)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        parsed = decode_v2.parse(reply) if error is None else None
        scored = decode_v2.score(item, reply) if error is None else {
            "parsed": False, "verb_ok": False, "object_ok": False,
            "need_ok": False, "closes_ok": False, "correct": False,
            "goal_overlap": 0.0,
        }
        truth = item["truth"]
        row = {
            "id": item["id"], "file": item.get("split"), "kind": item.get("kind"),
            "arm": arm, "reply": reply, "parsed": parsed,
            "parsed_ok": scored["parsed"], "verb_ok": scored["verb_ok"],
            "object_ok": scored["object_ok"], "need_ok": scored["need_ok"],
            "closes_ok": scored["closes_ok"], "correct": scored["correct"],
            "goal_overlap": scored["goal_overlap"],
            "truth_verb": truth.get("verb"), "truth_object": truth.get("object"),
            "truth_need": truth.get("need"), "truth_closes": truth.get("closes"),
            "error": error,
        }
        with lock:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
        return row

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(work, item) for item in todo]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
    return rows, path


def wilson(k, n, z=1.96):
    if n == 0:
        return "-"
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (f"{100 * p:.1f}% ({max(0.0, centre - half) * 100:.0f}-"
            f"{min(1.0, centre + half) * 100:.0f})")


def _ci(k, n):
    return f"{k}/{n} {wilson(k, n)}" if n else "0/0 -"


def report(out_dir=DEFAULT_DIR, files=None, unseal=False):
    out_dir = Path(out_dir)
    paths = sorted(out_dir.glob("results_*.jsonl"))
    if not paths:
        print(f"no results files in {out_dir}")
        return
    requested = None
    if files:
        requested = {Path(f).stem.removesuffix(".jsonl") for f in files}
        if not unseal:
            requested -= SEALED_FILES
    allowed = set(ALL_FILES if requested is None else requested)
    if not unseal:
        allowed -= SEALED_FILES
    all_rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if row.get("file") in allowed:
                        all_rows.append(row)
    if not all_rows:
        print("no matching result rows")
        return
    arms = []
    for row in all_rows:
        if row.get("arm") not in arms:
            arms.append(row.get("arm"))
    for arm in arms:
        arm_rows = [r for r in all_rows if r.get("arm") == arm]
        print(f"## {arm} ({len(arm_rows)} rows)\n")
        print("| file | n | parsed | correct | verb | object | need | closes |")
        print("|---|---|---|---|---|---|---|---|")
        for name in ALL_FILES:
            sub = [r for r in arm_rows if r.get("file") == name]
            if not sub:
                continue
            n = len(sub)
            print(f"| {name} | {n} | "
                  f"{_ci(sum(bool(r.get('parsed_ok')) for r in sub), n)} | "
                  f"{_ci(sum(bool(r.get('correct')) for r in sub), n)} | "
                  f"{_ci(sum(bool(r.get('verb_ok')) for r in sub), n)} | "
                  f"{_ci(sum(bool(r.get('object_ok')) for r in sub), n)} | "
                  f"{_ci(sum(bool(r.get('need_ok')) for r in sub), n)} | "
                  f"{_ci(sum(bool(r.get('closes_ok')) for r in sub), n)} |")
        errors = sum(1 for r in arm_rows if r.get("error"))
        print(f"\nerrors: {errors}\n")
        print("| file | kind | n | correct |")
        print("|---|---|---|---|")
        seen_pairs = []
        for r in arm_rows:
            pair = (r.get("file"), r.get("kind"))
            if pair not in seen_pairs:
                seen_pairs.append(pair)
        for name, kind in sorted(seen_pairs, key=lambda p: (ALL_FILES.index(p[0]), p[1])):
            sub = [r for r in arm_rows
                   if r.get("file") == name and r.get("kind") == kind]
            n = len(sub)
            print(f"| {name} | {kind} | {n} | "
                  f"{_ci(sum(bool(r.get('correct')) for r in sub), n)} |")
        print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--files", nargs="*", default=None,
                    help="file names or paths (seen heldout invented firered emerald)")
    ap.add_argument("--arm", default="deepseek")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--unseal", action="store_true",
                    help="allow loading/reporting emerald")
    args = ap.parse_args(argv)
    if args.report:
        report(args.out_dir, files=args.files, unseal=args.unseal)
        return 0
    items = load_items(args.files, unseal=args.unseal, base_dir=args.out_dir)
    if args.limit is not None:
        items = items[:args.limit]
    rows, path = run(items, args.arm, workers=args.workers, out_dir=args.out_dir)
    print(f"ran {len(rows)} new rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
