"""Per-run write-ups by SubQ, for manual review of planner runs.

For each (source, case, arm) the explorer can replay, code builds a digest of
the run from the verified timeline: the world's quest (the grader's view),
every planner decision with the oracle's best pick, refusals, battles, map
changes, quest progress, loops between maps. Facts come from code; SubQ only
writes the review from the digest, citing steps as ``[step N]``. A cited step
that does not exist, or a tag outside TAGS, is caught and asked again once,
then recorded on the meta file.

    .venv/bin/python -m explorer.writeups e3 --arms qwen,subq_http --workers 2
    .venv/bin/python -m explorer.writeups e3_v4 --cases 900004 --arms qwen

Output: states/writeups/<source>/<arm>/<case>.md (+ .json meta) and
states/writeups/<source>/index.md. A write-up is redone only when its digest
or PROMPT_VERSION changes. SubQ replies are cached under
states/writeups/cache, apart from the SFT cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .paths import STATES

OUT = STATES / "writeups"
# Writing is not urgent: hedge late so this never doubles load on SubQ while
# a data run shares it.
os.environ.setdefault("SUBQ_HEDGE_S", "180")
os.environ.setdefault("SUBQ_CACHE", str(OUT / "cache"))

import subq_client  # noqa: E402  (spike/, put on sys.path by .paths)

PROMPT_VERSION = 1
TAGS = (
    "quest-done", "decision-cap", "whiteout", "max-steps", "refused-world",
    "ignored-person-on-screen", "never-found-key-person", "left-too-early",
    "wrong-edge", "map-loop", "revisits-done-target", "invalid-label",
    "empty-reply", "refused-by-harness", "battle-loss", "slow-but-steady",
    "good-recovery", "efficient",
)
MAX_REASON = 260


def short(text: str | None, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def section(prompt: str, name: str) -> str:
    start = prompt.find(f"== {name} ==")
    if start < 0:
        return ""
    end = prompt.find("\n== ", start + 4)
    return prompt[start + len(name) + 7: end if end > 0 else None].strip()


def checklist(prompt: str) -> dict[str, str]:
    out = {}
    for line in section(prompt, "CHECKLIST").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = short(parts[1], 90)
    return out


def ping_pong(maps: list[tuple[int, str]]) -> list[str]:
    """Runs of map changes that alternate between the same two maps."""
    changes = [(s, m) for k, (s, m) in enumerate(maps) if k == 0 or maps[k - 1][1] != m]
    out, k = [], 0
    while k + 3 < len(changes):
        a, b = changes[k][1], changes[k + 1][1]
        j = k + 2
        while j < len(changes) and changes[j][1] == (a if (j - k) % 2 == 0 else b):
            j += 1
        if j - k >= 5:
            out.append(f"{a} <-> {b}: {j - k - 1} crossings, steps "
                       f"{changes[k][0]}-{changes[j - 1][0]}")
            k = j - 1
        else:
            k += 1
    return out


def digest(adapter, case: str, arm: str) -> tuple[str, set[int]]:
    tl = adapter.timeline(case, arm)
    steps = tl["steps"]
    seed = int(tl["case_id"])
    rec = tl.get("recorded") or {}
    version = adapter.params(seed)["worldgen_version"]
    quest = adapter.world(version, seed).get("quest", {})
    flags_end = set()
    for st in steps:
        flags_end |= set(st["state"].get("flags") or [])
    lines = [
        f"SOURCE: {adapter.title} · world {case} · arm {arm}",
        f"OUTCOME: {rec.get('outcome')} · quest progress {rec.get('score')} · "
        f"{rec.get('steps')} harness steps · replay verified: {tl['verified']['ok']}",
        "",
        "QUEST CHAIN (hidden from the agent; the grader's view; [x] = reached):",
    ]
    for flag, plain in zip(quest.get("steps", []), quest.get("steps_plain", [])):
        lines.append(f"  [{'x' if flag in flags_end else ' '}] {plain}")

    decisions = [st for st in steps if st["decision"]]
    agree = sum(1 for st in decisions if (st.get("judgement") or {}).get("best")
                and st["judgement"]["chosen"] == st["judgement"]["best"])
    judged = sum(1 for st in decisions if (st.get("judgement") or {}).get("best"))
    refusals = Counter()
    for st in decisions:
        for rej in re.findall(r"REJECTED: error: ([^)\n]{0,70})", (st.get("reply") or {}).get("raw") or ""):
            refusals[re.sub(r"'[^']*'|\b[A-Z]{1,2}\d?\b", "X", rej)[:60]] += 1
    maps = [(st["i"], st["state"]["map_name"]) for st in steps]
    progress_steps = []
    last = 0.0
    for st in steps:
        q = st["state"].get("quest_progress") or 0.0
        if q > last:
            progress_steps.append(f"step {st['i']}: {last:.2f} -> {q:.2f}")
            last = q
    lines += ["", "COMPUTED FACTS:",
              f"  planner decisions: {len(decisions)}"
              + (f"; chose the oracle's best label {agree} of {judged}" if judged else ""),
              "  quest progress rose at: " + ("; ".join(progress_steps) or "never"),
              "  first-reply refusals by the harness: "
              + ("; ".join(f"{n}x {k}" for k, n in refusals.most_common(6)) or "none"),
              "  back-and-forth between two maps: " + ("; ".join(ping_pong(maps)) or "none")]
    battles = [st["i"] for st in steps if "a battle started" in (st["result"]["text"] or "")]
    lost = [st["i"] for st in steps if re.search(r"battle ended: you (lost|blacked|whited)",
                                                  st["result"]["text"] or "")]
    lines.append(f"  battles started at steps: {battles or 'none'}; lost at: {lost or 'none'}")

    lines += ["", "DECISIONS AND EVENTS (step = harness step; position is after the step):"]
    prev_map = None
    for st in steps:
        text = st["result"]["text"] or ""
        where = f"{st['state']['map_name']} ({st['state'].get('x')},{st['state'].get('y')})"
        if st["decision"]:
            prompt = (st.get("seen") or {}).get("prompt") or ""
            items = checklist(prompt)
            trig = re.search(r"Trigger: (.*)", prompt)
            judge = st.get("judgement") or {}
            chosen = judge.get("chosen") or ""
            reply = st.get("reply") or {}
            raw = reply.get("raw") or ""
            reason = short(raw.split("REJECTED")[-1].split("set_target")[0]
                           .split("NOTES:")[0].split("\n---")[-1], MAX_REASON)
            loc = re.search(r"Location: (.*)", prompt)
            row = [f"[step {st['i']}] DECISION at {loc.group(1) if loc else where}"
                   f" · trigger {trig.group(1) if trig else '?'}"]
            row.append(f"    options: " + "; ".join(f"{k} {v}" for k, v in items.items()))
            exits = re.search(r"\nexits: (.*)", prompt)
            if exits:
                row.append(f"    exits line: {short(exits.group(1), 160)}")
            row.append(f"    chose {chosen or '?'}"
                       + (f" · oracle best {judge['best']}"
                          + ("" if judge['best'] == chosen else " (DIFFERENT)")
                          if judge.get("best") else ""))
            for rej in re.findall(r"REJECTED: (error: [^)\n]{0,150})", raw):
                row.append(f"    first reply refused: {short(rej, 150)}")
            if reason:
                row.append(f"    agent said: {reason}")
            notes = re.search(r"NOTES: (.*)", raw.split("REJECTED")[-1])
            if notes:
                row.append(f"    agent notes: {short(notes.group(1), 160)}")
            row.append(f"    then: {short(text, 160)}")
            lines += row
        else:
            interesting = re.search(r"battle|entered|whiteout|blacked|got item|error|"
                                    r"gave|received", text)
            if interesting or st["state"]["map_name"] != prev_map:
                lines.append(f"[step {st['i']}] {where}: {short(text, 140)}")
        prev_map = st["state"]["map_name"]
    last_prompt = next((((st.get("seen") or {}).get("prompt") or "")
                        for st in reversed(decisions)), "")
    clues = section(last_prompt, "CLUES")
    if clues:
        lines += ["", "TEXT THE AGENT HAD READ BY ITS LAST DECISION:", clues]
    return "\n".join(lines), {st["i"] for st in steps}


INSTRUCTIONS = """You review one recorded run of an AI agent playing a small Pokemon-like game.
A planner picks targets (labels such as N1 person, S1 sign, D1 door, XE edge, EN unseen area)
from a CHECKLIST; scripted code walks there; a battle solver fights battles. The goal is the
first gym badge, reached through a hidden quest chain (people to talk to, gates that open).
The oracle's best label is the grader's view of the shortest way forward; the agent never
saw it, nor the quest chain.

Write a review for a human who will check the run step by step in a viewer. Use ONLY facts in
the RUN DIGEST below. Cite steps as [step N] using step numbers from the digest. Do not invent
steps, people, maps or numbers. Be specific and short (at most 450 words). Use exactly these
sections, in this order, with no preamble:

## Verdict
Two sentences: the outcome and the main reason for it.

## What the world required
The quest chain, saying which parts were reached and when.

## How the run went
4 to 10 bullets in order, each with step citations.

## Where it went wrong
The root cause and the first decisive mistake, with steps. Label each problem as one of:
model decision, harness (a refusal or message), battle, or world design. If the run succeeded,
say what cost it time instead.

## Steps to review
3 to 6 bullets: "[step N] what to look at and why".

## Tags
One line of comma-separated tags chosen only from: {tags}

RUN DIGEST:
{digest}
"""


def check(text: str, steps: set[int]) -> dict:
    cited = set()
    for group in re.findall(r"\[steps? ([\d,\s\-–and]+)\]", text):
        cited |= {int(n) for n in re.findall(r"\d+", group)}
    tag_line = text.split("## Tags")[-1].strip().splitlines()[:1] if "## Tags" in text else []
    tags = [t.strip().strip(".") for t in (tag_line[0].split(",") if tag_line else []) if t.strip()]
    sections = [s for s in ("## Verdict", "## What the world required", "## How the run went",
                            "## Where it went wrong", "## Steps to review", "## Tags")
                if s not in text]
    return {"cited": sorted(cited), "bad_steps": sorted(cited - steps),
            "tags": tags, "bad_tags": [t for t in tags if t not in TAGS],
            "missing_sections": sections}


def write_one(client, adapter, case: str, arm: str, force: bool = False) -> dict:
    folder = OUT / adapter.sid / arm
    md, meta_path = folder / f"{case}.md", folder / f"{case}.json"
    text_digest, steps = digest(adapter, case, arm)
    sig = hashlib.sha256(f"{PROMPT_VERSION}\n{text_digest}".encode()).hexdigest()[:16]
    if not force and meta_path.exists() and md.exists():
        old = json.loads(meta_path.read_text())
        if old.get("sig") == sig:
            return old | {"skipped": True}
    prompt = INSTRUCTIONS.format(tags=", ".join(TAGS), digest=text_digest)
    started = time.monotonic()
    reply = client.reply(prompt)
    text = reply["text"].strip()
    verdict = check(text, steps)
    tries = 1
    if verdict["bad_steps"] or verdict["bad_tags"] or verdict["missing_sections"]:
        fix = (prompt + "\n\nYOUR PREVIOUS REVIEW:\n" + text + "\n\nIt has problems: "
               + "; ".join(p for p in (
                   verdict["bad_steps"] and f"steps not in the digest: {verdict['bad_steps']}",
                   verdict["bad_tags"] and f"tags not in the list: {verdict['bad_tags']}",
                   verdict["missing_sections"] and f"missing sections: {verdict['missing_sections']}")
                   if p)
               + ". Write the whole review again, fixed.")
        again = client.reply(fix)
        tries = 2
        second = check(again["text"], steps)
        if len(second["bad_steps"]) + len(second["bad_tags"]) + len(second["missing_sections"]) <= \
                len(verdict["bad_steps"]) + len(verdict["bad_tags"]) + len(verdict["missing_sections"]):
            text, verdict, reply = again["text"].strip(), second, again
    folder.mkdir(parents=True, exist_ok=True)
    header = (f"<!-- written by {reply['model']} from a code-built digest; "
              f"prompt v{PROMPT_VERSION}; check the cited steps in the explorer -->\n")
    md.write_text(header + text + "\n")
    meta = {"sid": adapter.sid, "case": case, "arm": arm, "sig": sig,
            "prompt_version": PROMPT_VERSION, "model": reply["model"],
            "tries": tries, "seconds": round(time.monotonic() - started, 1),
            "digest_chars": len(text_digest), **verdict,
            "verdict_line": short(text.split("## Verdict")[-1].split("##")[0], 300),
            "written": time.strftime("%Y-%m-%d %H:%M")}
    meta_path.write_text(json.dumps(meta, indent=1))
    (folder / f"{case}.digest.txt").write_text(text_digest)
    return meta


def index(sid: str) -> None:
    root = OUT / sid
    rows = []
    for meta_path in sorted(root.glob("*/*.json")):
        m = json.loads(meta_path.read_text())
        flag = " ⚠ bad citations" if m.get("bad_steps") else ""
        rows.append(f"| {m['case']} | {m['arm']} | {', '.join(m.get('tags', []))} | "
                    f"{m.get('verdict_line', '').replace('|', '/')}{flag} | "
                    f"[{m['arm']}/{m['case']}.md]({m['arm']}/{m['case']}.md) |")
    (root / "index.md").write_text(
        f"# Write-ups: {sid}\n\nWritten by SubQ from code-built digests. Facts in a digest "
        "come from the verified replay; the prose is the model's, so check cited steps.\n\n"
        "| world | arm | tags | verdict | file |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def main(argv: list[str] | None = None) -> None:
    from . import adapters as registry
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sid")
    ap.add_argument("--arms", default="", help="comma list (default: all arms)")
    ap.add_argument("--cases", default="", help="comma list (default: all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--digest-only", action="store_true", help="print one digest, no SubQ call")
    args = ap.parse_args(argv)
    adapter = registry.load()[args.sid]
    arms = [a for a in args.arms.split(",") if a] or [a["id"] for a in adapter.cfg["arms"]]
    data = adapter._load()
    jobs = [(str(seed), arm) for arm in arms for seed in sorted(data.get(arm, {}))
            if not args.cases or str(seed) in args.cases.split(",")]
    if args.digest_only:
        print(digest(adapter, *jobs[0])[0])
        return
    client = subq_client.SubqClient()
    lock = threading.Lock()
    done = Counter()
    print(f"{args.sid}: {len(jobs)} runs, {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(write_one, client, adapter, c, a, args.force): (c, a) for c, a in jobs}
        for fut in as_completed(futures):
            c, a = futures[fut]
            try:
                m = fut.result()
                kind = "skipped" if m.get("skipped") else "written"
                with lock:
                    done[kind] += 1
                    if m.get("bad_steps") or m.get("bad_tags"):
                        done["flagged"] += 1
                print(f"{kind} {a}/{c} tries={m.get('tries')} bad_steps={m.get('bad_steps')} "
                      f"bad_tags={m.get('bad_tags')} {m.get('seconds')}s", flush=True)
            except Exception as exc:  # one broken run must not stop the rest
                done["failed"] += 1
                print(f"FAILED {a}/{c}: {type(exc).__name__}: {exc}", flush=True)
    index(args.sid)
    print(f"done {dict(done)} stats {client.stats}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
