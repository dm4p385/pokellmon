"""Decode eval: can a model turn a quest line into wants/slots?

    .venv/bin/python spike/eval_decode.py --arm deepseek --limit 4 --out-dir scratch/decode_smoke
    .venv/bin/python spike/eval_decode.py --model v6b-e1 \\
        --base-url http://127.0.0.1:8000/v1 --api-key-file <file> \\
        --out-dir states/eval/decode_v1_v6b_e1
    .venv/bin/python spike/eval_decode.py --report --out-dir scratch/decode_smoke

Arms: subq | deepseek | vllm:<model> (or --model NAME). See docs/eval-decode.md.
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
DEFAULT_DIR = ROOT / "states/eval/decode_v1"
SLOTS = ("object", "to", "where")

WANTS_DOC = """wants values:
- deliver: take an object you have or were given to someone (object, to, optional where)
- fetch: someone wants an object you must get elsewhere (object, to = who wants it, optional where = where to get it)
- receive: someone offers or gives you something (object)
- go_to: go to a person or place (to and/or where)
- battle: you must battle someone to go on (to)
- blocked: you cannot pass until something is done (condition, free text)
- heal: heal your Pokemon
- none: chatter, no request"""

EXAMPLES = [
    """Place: Quillby Crossing
Bag: empty
Earlier lines: none
New line: TOLVANE: My cousin MARN left her LUMEN LENS at the mill. Could you carry it to her in Brindlehollow?
decode: wants=deliver; object=LUMEN LENS; to=MARN; where=Brindlehollow; condition=-""",
    """Place: Brindlehollow
Bag: LUMEN LENS
Earlier lines: none
New line: GUARD: Sorry, the gate stays shut while the fog bell is broken. Fix that first and you may pass.
decode: wants=blocked; object=-; to=-; where=-; condition=fog bell is broken; fix it""",
    """Place: Varrowmere
Bag: empty
Earlier lines: none
New line: PELKA: Here, a fresh SPARK CHARM, just for saying hello!
decode: wants=receive; object=SPARK CHARM; to=-; where=-; condition=-""",
    """Place: Varrowmere
Bag: empty
Earlier lines: none
New line: PELKA: Lovely weather over the bay today, isn't it?
decode: wants=none; object=-; to=-; where=-; condition=-""",
]

FORMAT_LINE = ("Reply with exactly one line: decode: wants=<w>; object=<o>; "
               "to=<t>; where=<p>; condition=<c> (use - for empty).")

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "you", "your", "have", "has",
    "are", "was", "were", "not", "but", "can", "will", "until", "from", "into",
    "youre", "then", "there", "they", "them", "its", "it's", "his", "her",
    "she", "him", "has", "had", "been", "before", "after", "one", "all",
    "theyre", "about", "would", "could", "should", "need", "needs", "make",
    "get", "got", "go", "goes", "going",
}


def load_items(paths=None):
    if paths is None:
        paths = sorted(p for p in DEFAULT_DIR.glob("*.jsonl")
                       if not p.name.startswith("results_"))
    else:
        paths = [Path(p) for p in paths]
    items = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    return items


def build_prompt(item):
    bag = item.get("bag") or []
    bag_text = ", ".join(bag) if bag else "empty"
    context = item.get("context") or []
    if context:
        earlier = "\n".join(f"{c['speaker']}: {c['text']}" for c in context)
    else:
        earlier = "none"
    line = item["line"]
    parts = [
        "You decode a Pokemon NPC quest line into its request meaning.",
        "",
        WANTS_DOC,
        "",
        "Slots: object (item or Pokemon asked for, given, or carried), "
        "to (person to deliver to, ask, go to or battle), "
        "where (place to go or deliver to), "
        "condition (only for blocked; free text). "
        "Use - for unused slots.",
        "",
        "Examples:",
    ]
    for example in EXAMPLES:
        parts.append("")
        parts.append(example)
    parts += [
        "",
        "Now decode this one:",
        f"Place: {item.get('place', '')}",
        f"Bag: {bag_text}",
        f"Earlier lines:{chr(10) + earlier if earlier != 'none' else ' none'}",
        f"New line: {line['speaker']}: {line['text']}",
        FORMAT_LINE,
    ]
    return "\n".join(parts)


def parse(reply):
    if not isinstance(reply, str):
        return None
    text = reply.split("</think>")[-1]
    line = None
    for raw in text.splitlines():
        if raw.strip().lower().startswith("decode:"):
            line = raw.strip()
    if line is None:
        return None
    body = line[len("decode:"):]
    out = {}
    pairs = 0
    for part in body.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if value in ("", "-"):
            out[key] = None
        else:
            out[key] = value
        pairs += 1
    if pairs == 0:
        return None
    if "wants" in out and out["wants"]:
        out["wants"] = out["wants"].lower()
    return out


def norm(s):
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("the "):
        s = s[4:]
    return s


def slot_match(pred, aliases):
    np = norm(pred)
    if not np:
        return False
    for alias in aliases:
        na = norm(alias)
        if not na:
            continue
        if na in np:
            return True
        if len(np) >= 4 and np in na:
            return True
    return False


def score(item, parsed):
    empty = {"wants_ok": False, "slots": {}, "action_correct": False,
             "condition_overlap": None, "none_fp": False}
    if not parsed:
        return empty
    truth = item["truth"]
    aliases = item.get("aliases") or {}
    tw = truth.get("wants")
    alt = item.get("alt_wants") or truth.get("alt_wants") or []
    pw = parsed.get("wants")
    wants_ok = pw == tw or (pw is not None and pw in [str(a).lower() for a in alt])
    slots = {}
    for slot in SLOTS:
        tv = truth.get(slot)
        if tv is None:
            continue
        accepted = aliases.get(slot) or [tv]
        pred = parsed.get(slot)
        if not pred and pw != tw:
            # Read the other way (e.g. "blocked; condition=beat SORVIN" for a
            # battle), the slot's value can sit in the condition text.
            pred = parsed.get("condition")
        slots[slot] = slot_match(pred, accepted)
    # `where` is optional for deliver and fetch (the person is enough to act
    # on); it is required for go_to, or when no person is named.
    required = [slot for slot in slots
                if slot != "where" or tw == "go_to" or truth.get("to") is None]
    action_correct = wants_ok and all(slots[slot] for slot in required)
    cond = truth.get("condition")
    overlap = None
    if cond is not None:
        words = [w for w in re.findall(r"[a-z0-9]+", str(cond).lower())
                 if len(w) >= 3 and w not in STOPWORDS]
        if words:
            pred_cond = norm(parsed.get("condition"))
            pred_words = set(re.findall(r"[a-z0-9]+", pred_cond))
            hit = sum(1 for w in set(words) if w in pred_words or w in pred_cond)
            overlap = hit / len(set(words))
        else:
            overlap = None
    none_fp = (tw == "none" and pw != "none")
    return {"wants_ok": wants_ok, "slots": slots,
            "action_correct": action_correct,
            "condition_overlap": overlap, "none_fp": none_fp}


def _vllm_reply(url, key, model, prompt):
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        text = json.load(response)["choices"][0]["message"]["content"] or ""
    return text.split("</think>")[-1].strip()


def make_arm(arm, base_url: str | None = None, api_key: str | None = None):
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
        url = base_url or os.environ.get("POKELLMON_LLM_URL")
        if not url:
            raise SystemExit("vllm arm needs --base-url or POKELLMON_LLM_URL")
        key = api_key if api_key is not None else os.environ.get(
            "POKELLMON_LLM_KEY", "")

        def reply(prompt):
            return _vllm_reply(url, key, model, prompt)

        return reply
    raise SystemExit(f"unknown arm: {arm}")


def arm_slug(arm):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", arm)


def run(items, arm, reply_fn=None, workers=6, out_dir=DEFAULT_DIR,
        base_url: str | None = None, api_key: str | None = None):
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
        reply_fn = make_arm(arm, base_url=base_url, api_key=api_key)

    lock = threading.Lock()

    def work(item):
        prompt = build_prompt(item)
        reply = None
        error = None
        try:
            reply = reply_fn(prompt)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        parsed = parse(reply) if error is None else None
        scored = score(item, parsed)
        row = {"id": item["id"], "source": item.get("source"),
               "style": item.get("style"), "arm": arm, "reply": reply,
               "parsed": parsed, "wants_ok": scored["wants_ok"],
               "slots": scored["slots"],
               "action_correct": scored["action_correct"],
               "condition_overlap": scored["condition_overlap"],
               "none_fp": scored["none_fp"],
               "truth_wants": item["truth"].get("wants"), "error": error}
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
    return f"{100 * p:.1f}% ({max(0.0, centre - half) * 100:.0f}-{min(1.0, centre + half) * 100:.0f})"


def _row_ci(k, n):
    return f"{k}/{n} {wilson(k, n)}" if n else "0/0 -"


def report(out_dir=DEFAULT_DIR):
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob("results_*.jsonl"))
    if not files:
        print(f"no results files in {out_dir}")
        return
    for path in files:
        rows = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            continue
        arms = []
        for r in rows:
            if r.get("arm") not in arms:
                arms.append(r.get("arm"))
        for arm in arms:
            arm_rows = [r for r in rows if r.get("arm") == arm]
            n = len(arm_rows)
            print(f"## {arm} ({n} rows, {path.name})\n")
            print("| source | action-correct | wants |")
            print("|---|---|---|")
            for source in sorted({r.get("source") for r in arm_rows}):
                sub = [r for r in arm_rows if r.get("source") == source]
                k = sum(bool(r.get("action_correct")) for r in sub)
                wk = sum(bool(r.get("wants_ok")) for r in sub)
                print(f"| {source} | {_row_ci(k, len(sub))} | {_row_ci(wk, len(sub))} |")
            print()
            print("| style | action-correct | wants |")
            print("|---|---|---|")
            for style in sorted({r.get("style") for r in arm_rows}):
                sub = [r for r in arm_rows if r.get("style") == style]
                k = sum(bool(r.get("action_correct")) for r in sub)
                wk = sum(bool(r.get("wants_ok")) for r in sub)
                print(f"| {style} | {_row_ci(k, len(sub))} | {_row_ci(wk, len(sub))} |")
            print()
            print("| overall | value |")
            print("|---|---|")
            k = sum(bool(r.get("action_correct")) for r in arm_rows)
            wk = sum(bool(r.get("wants_ok")) for r in arm_rows)
            print(f"| action-correct | {_row_ci(k, n)} |")
            print(f"| wants accuracy | {_row_ci(wk, n)} |")
            for slot in SLOTS:
                sub = [r for r in arm_rows if slot in (r.get("slots") or {})]
                sk = sum(bool(r["slots"].get(slot)) for r in sub)
                print(f"| slot {slot} | {_row_ci(sk, len(sub))} |")
            cond_vals = [r["condition_overlap"] for r in arm_rows
                         if r.get("condition_overlap") is not None]
            if cond_vals:
                print(f"| mean condition overlap | {sum(cond_vals) / len(cond_vals):.3f} (n={len(cond_vals)}) |")
            else:
                print("| mean condition overlap | n/a |")
            # none false positives: rate over items whose truth wants is none
            base = [r for r in arm_rows if r.get("truth_wants") == "none"]
            if not base:
                try:
                    all_items = load_items()
                    id_to_item = {it["id"]: it for it in all_items}
                    base = [r for r in arm_rows if r.get("id") in id_to_item
                            and id_to_item[r["id"]]["truth"].get("wants") == "none"]
                except Exception:
                    base = []
            if base:
                nfp = sum(bool(r.get("none_fp")) for r in base)
                print(f"| none false positives | {_row_ci(nfp, len(base))} |")
            else:
                print("| none false positives | n/a |")
            errors = sum(1 for r in arm_rows if r.get("error"))
            unparsed = sum(1 for r in arm_rows if r.get("parsed") is None)
            print(f"| errors / unparseable | {errors} / {unparsed} |")
            print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", nargs="+", default=None)
    ap.add_argument("--arm", default="deepseek")
    ap.add_argument("--model", default=None,
                    help="adapter/model name served on the vLLM endpoint "
                         "(overrides --arm as vllm:<model>)")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible base URL, e.g. "
                         "http://127.0.0.1:8000/v1 (default env "
                         "POKELLMON_LLM_URL)")
    ap.add_argument("--api-key", default=None,
                    help="API key (default env POKELLMON_LLM_KEY)")
    ap.add_argument("--api-key-file", default=None,
                    help="file containing the API key")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.report:
        report(args.out_dir)
        return 0
    key = args.api_key
    if args.api_key_file:
        key = Path(args.api_key_file).read_text().strip()
    arm = f"vllm:{args.model}" if args.model else args.arm
    items = load_items(args.items)
    if args.limit is not None:
        items = items[:args.limit]
    rows, path = run(items, arm, workers=args.workers, out_dir=args.out_dir,
                     base_url=args.base_url, api_key=key)
    print(f"ran {len(rows)} new rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
