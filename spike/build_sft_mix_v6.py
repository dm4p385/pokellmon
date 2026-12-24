"""Build SFT mix v6a (no decode line) and v6b (with decode line) together.

    .venv/bin/python3.14 spike/build_sft_mix_v6.py \\
        [--allow-missing-v2-hashes] [--v6a-include-decode-bank]

Both arms are built from the same rows and split assignments, so the only
difference is the decode line in the planner replies (and, unless
``--v6a-include-decode-bank`` is given, the decode-bank rows that enter v6b).

Sources
-------
- planner (existing): states/sft/planner_decode_v6/rows.jsonl (mix v5
  planner rows decorated with a decode line; 2,087/2,093 survived).
- planner (new): states/sft/planner_decode_new_v6/rows.jsonl (quest-chain
  worlds; re-read on every build because generation is still scaling).
- battle + executor: read unchanged from states/sft/mix/v5 (train/val/meta),
  so their prompts, replies, rows and split are byte-identical to v5.
- decode bank (v6b, and v6a only with ``--v6a-include-decode-bank``):
  states/sft/decode_bank_v3/rows.jsonl (decode-only rows; pilots are never
  read). Equal shares per kind: every allowed kind contributes
  min(kind counts) rows (or ``--decode-bank-per-kind N`` if smaller).

Caps (docs/decode-v2.md prerequisite 5)
---------------------------------------
- planner share about 45% of the acting mix (planner + battle + executor)
  by default; ``--planner-share-scope all`` applies it to all rows.
- quest planner rows (decorated rows with quest text + all new quest-chain
  rows) at most 35% of planner rows.
- decode-bank rows: equal shares per kind, held-out kinds never included.

Exclusions applied to every source
----------------------------------
- eval seeds 900000-900099 and 910000-910499 (and worldgen.EVAL_SEEDS);
- held-out decode-v2 kinds (9, 13, 21, 22, 29, 32, 35, 38, 39, 43);
- clue text hashes from states/eval/decode_v1/heldout_hashes.txt and, when
  present, states/eval/decode_v2/heldout_hashes.txt.

The v2 hash file is still being built by another job. A build refuses to
write anything without it unless ``--allow-missing-v2-hashes`` is passed
(the refusal is recorded in report.txt/report.json either way).

Splits follow v5: existing rows keep their v5 train/val split (whole worlds /
battles), new planner rows use the v5 ``is_val("planner", seed)`` hash, and
decode-bank scenarios are split by a stable hash of their scenario id. No
(source, seed) or scenario id is ever in both splits. A small val slice of
decode-bank rows is guaranteed with ``--val-min-decode-bank`` (default 40).

Outputs (default): states/sft/mix/v6a and states/sft/mix/v6b, each with
train.jsonl, val.jsonl, meta.jsonl, report.txt and report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPIKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE))
sys.path.insert(0, str(ROOT / "src"))

from pokellmon import decode_v2 as dv  # noqa: E402
from sft_mix_stats import (  # noqa: E402
    SWITCH_KEYS, active_hp_pct, any_switch_on, hp_band, low_hp,
    parse_weights, settings_key, settings_label, shares, signal_totals,
    switch_settings)
from sft_data_check import Scanner, contamination  # noqa: E402
from decode_bank_planner_style import INSTRUCTION as PLANNER_STYLE_INSTRUCTION  # noqa: E402
from sft_gates import gates as prompt_gates  # noqa: E402

CONTEXT_LIMIT = 8192
SOURCE_ORDER = ("planner", "battle", "executor", "decode")
ACTING_SOURCES = ("planner", "battle", "executor")
HELD_OUT_KINDS = {
    9: "event-flag blocker",
    13: "dark cave / Flash",
    21: "special catches (Safari Zone / legendaries)",
    22: "fishing rods",
    29: "hidden items",
    32: "trades",
    35: "puzzles",
    38: "time/day events",
    39: "weather/terrain",
    43: "field abilities",
}
EVAL_SEED_RANGES = ((900000, 900099), (910000, 910499))
EVAL_SEEDS = range(900_000, 1_000_000)
NONE_LINE = "decode: goal=-; need=-; step=none -; from=-; closes=-"
PARTY_HEAL_GOAL = "heal the party"


def is_new_origin(origin) -> bool:
    """Origins from the new quest-chain planner folders (one or several)."""
    return str(origin or "").startswith("planner_decode_new")


# -- io / small helpers -----------------------------------------------------

def read_jsonl(path: Path, optional: bool = False) -> list[dict]:
    """Read JSONL, tolerating a partially written final line.

    Several data jobs append to rows.jsonl while this builder runs. A line
    that fails to parse is skipped only when it is the last non-empty line.
    """
    if not path.exists():
        if optional:
            return []
        raise SystemExit(f"missing input: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            remaining = [x for x in lines[index + 1:] if x.strip()]
            if remaining or index != len(lines) - 1:
                raise SystemExit(f"{path}:{index + 1}: bad JSON line")
            print(f"warning: {path}: skipping a partial final line")
            break
    return rows


def evenly(rows: list, count: int | None) -> list:
    """``count`` items spread evenly over ``rows`` (same rule as v5)."""
    if count is None or len(rows) <= count:
        return list(rows)
    if count <= 0:
        return []
    return [rows[int((i + 0.5) * len(rows) / count)] for i in range(count)]


def is_val(source: str, seed: int, pct: int = 5) -> bool:
    digest = hashlib.sha256(f"pokellmon-sft-mix:{source}:{seed}".encode())
    return int(digest.hexdigest(), 16) % 100 < pct


def norm_text(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def is_eval_seed(seed) -> bool:
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        return False
    return any(lo <= seed <= hi for lo, hi in EVAL_SEED_RANGES) or seed in EVAL_SEEDS


def derived_scenario_seed(scenario_id: str) -> int:
    """Stable integer outside the eval seed ranges for a decode-bank scenario."""
    digest = hashlib.sha256(f"decode-bank:{scenario_id}".encode()).hexdigest()
    return 1_000_000 + int(digest[:10], 16) % 8_000_000


# -- held-out hashes --------------------------------------------------------

def load_heldout_hashes(v1: Path, v2: Path, allow_missing_v2: bool
                        ) -> tuple[set[str], dict]:
    status = {"files": [], "v2_present": v2.is_file(),
              "v2_missing_allowed": bool(allow_missing_v2)}
    hashes: set[str] = set()
    for label, path, required in (("v1", v1, True), ("v2", v2, False)):
        present = path.is_file()
        count = 0
        if present:
            found = {ln.strip().lower() for ln in path.read_text().splitlines()
                     if ln.strip()}
            hashes.update(found)
            count = len(found)
        status["files"].append({"label": label, "path": str(path),
                                "present": present, "hashes": count})
        if required and not present:
            raise SystemExit(f"held-out hash file missing: {path}")
        if label == "v2" and not present and not allow_missing_v2:
            raise SystemExit(
                f"refusing final v6 build: {path} is missing (needed to apply "
                "the decode eval v2 held-out guard). Wait for it, or pass "
                "--allow-missing-v2-hashes for a provisional build.")
    status["total_hashes"] = len(hashes)
    return hashes, status


def clue_texts_from_prompt(prompt: str) -> list[str]:
    """Clue text strings from the prompt's last CLUES section.

    Matches the planner prompt's rendering ``C1 [place] speaker: "text"`` and
    the decode-v2 scenario section. The last CLUES section is used so decode
    bank prompts (which carry worked examples first) keep only the scenario's
    clues.
    """
    marker = "== CLUES =="
    if marker not in prompt:
        return []
    section = prompt.rsplit(marker, 1)[-1]
    # stop at the next section header, if any
    for stop in ("\n== RECENT ==", "\n== OPEN QUESTS ==", "\n== CHECKLIST =="):
        if stop in section:
            section = section.split(stop, 1)[0]
    # collect clue blocks starting with C<n>
    blocks: list[str] = []
    current: list[str] | None = None
    for raw in section.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("C") and line[1:].split(None, 1)[0].isdigit():
            if current is not None:
                blocks.append(" ".join(current))
            current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        blocks.append(" ".join(current))
    texts: list[str] = []
    for block in blocks:
        start = block.find('"')
        end = block.rfind('"')
        if start != -1 and end > start:
            texts.append(block[start + 1:end])
    return texts


def row_heldout_hits(prompt: str, hashes: set[str],
                     structured_clues: list[str] | None = None) -> list[str]:
    texts = list(structured_clues or []) + clue_texts_from_prompt(prompt)
    return sorted({h for h in (text_hash(t) for t in texts) if h in hashes})


# -- source loaders ---------------------------------------------------------

DECODE_LINE_IN_TEXT_RE = re.compile(
    r"decode:\s*goal=.*?;\s*need=.*?;\s*step=.*?;\s*from=.*?;\s*"
    r"closes=[^\"\n]*", re.I)
DECODE_AIMED_CLAUSE_RE = re.compile(
    r"\s*You aimed to:\s*\"decode:[^\"]*\"\.?", re.I)


def strip_decode_from_prompt(prompt: str) -> str:
    """Remove decode lines from a planner prompt's history (v6a only).

    New quest-chain prompts carried the previous reply's first line, a
    ``decode: ...`` line, inside YOUR LAST PLANS as ``You aimed to: "..."``.
    Remove that whole aim clause; any other decode line format is replaced by
    ``(decode line omitted)`` so no ``decode:`` substring remains.
    """
    out = []
    for line in prompt.splitlines():
        if "decode:" in line.lower():
            if line.strip().lower().startswith("decode:"):
                continue
            line = DECODE_AIMED_CLAUSE_RE.sub("", line)
            if "decode:" in line.lower():
                line = DECODE_LINE_IN_TEXT_RE.sub("(decode line omitted)",
                                                  line)
            if "decode:" in line.lower():
                line = re.sub(r"(?i)decode:\s*[^\"\n]*",
                              "(decode line omitted)", line)
        out.append(line)
    return "\n".join(out)


def example_row(*, source: str, origin: str, seed: int, ident: str, step: int,
                situation: str, label_kind: str, prompt: str,
                reply_b: str, reply_a: str | None = None,
                prompt_a: str | None = None,
                meta: dict | None = None, extra: dict | None = None,
                quest: bool = False) -> dict:
    meta = dict(meta or {})
    if prompt_a is None:
        prompt_a = (prompt if source == "decode"
                    else strip_decode_from_prompt(prompt))
    row = {
        "source": source, "origin": origin, "seed": seed, "id": ident,
        "step": step, "situation": situation, "label_kind": label_kind,
        "prompt": prompt, "prompt_b": prompt, "prompt_a": prompt_a,
        "reply_b": reply_b,
        "reply_a": reply_a if reply_a is not None else reply_b,
        "meta": meta, "extra": dict(extra or {}), "quest": bool(quest),
    }
    return row


def strip_decode_lines(reply: str) -> str:
    kept = [line for line in reply.splitlines()
            if not line.strip().lower().startswith("decode:")]
    text = "\n".join(kept).strip()
    # Any mid-line mention of the decode line in a note becomes plan prose.
    return re.sub(r"(?i)decode:\s*", "plan: ", text)


def first_nonempty_line(reply: str) -> str:
    for line in reply.splitlines():
        if line.strip():
            return line.strip()
    return ""


def checklist_kind(prompt: str, label: str | None) -> str:
    if not label:
        return "unknown"
    for raw in prompt.splitlines():
        parts = raw.split()
        if len(parts) >= 2 and parts[0] == label:
            return parts[1]
    return "unknown"


def world_switches(new_dir: Path, seed: int, cache: dict[int, dict]) -> dict:
    """The prompt switches a new planner world was rendered with."""
    if seed in cache:
        return cache[seed]
    settings = {key: False for key in SWITCH_KEYS}
    path = new_dir / "worlds" / f"{seed}.jsonl"
    if path.is_file():
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("kind") == "world" and isinstance(row.get("switches"), dict):
                    settings = switch_settings(row["switches"])
        except (ValueError, OSError):
            pass
    cache[seed] = settings
    return settings


def load_battle_executor(mix_v5: Path, heldout: set[str], exclusions: Counter
                         ) -> list[dict]:
    meta_path = mix_v5 / "meta.jsonl"
    train_path, val_path = mix_v5 / "train.jsonl", mix_v5 / "val.jsonl"
    for path in (meta_path, train_path, val_path):
        if not path.is_file():
            raise SystemExit(f"missing v5 mix file: {path}")
    meta = read_jsonl(meta_path)
    train = read_jsonl(train_path)
    val = read_jsonl(val_path)
    meta_train = [m for m in meta if m.get("split") == "train"]
    meta_val = [m for m in meta if m.get("split") == "val"]
    if len(meta_train) != len(train) or len(meta_val) != len(val):
        raise SystemExit(f"{mix_v5}: meta rows do not align with train/val")
    out: list[dict] = []
    for split, rows, metas in (("train", train, meta_train),
                               ("val", val, meta_val)):
        for example, m in zip(rows, metas):
            source = m.get("source")
            if source not in ("battle", "executor"):
                continue
            if is_eval_seed(m.get("seed")):
                exclusions[f"{source}:eval_seed"] += 1
                continue
            messages = example.get("messages") or []
            if len(messages) != 2:
                raise SystemExit(f"{mix_v5}: {split} row has "
                                 f"{len(messages)} messages")
            prompt, reply = messages[0]["content"], messages[1]["content"]
            hits = row_heldout_hits(prompt, heldout)
            if hits:
                exclusions[f"{source}:heldout_hash"] += 1
                continue
            gated = prompt_gates(prompt)
            if gated:
                exclusions[f"{source}:gate"] += 1
                continue
            mm = dict(m)
            mm["split"] = split
            out.append(example_row(
                source=source, origin=m["origin"], seed=m["seed"],
                ident=m["id"], step=m["step"], situation=m["situation"],
                label_kind=m["label_kind"], prompt=prompt, reply_b=reply,
                meta=mm, extra=dict(m), quest=False))
    return out


def load_decorated_planner(path: Path, heldout: set[str], exclusions: Counter,
                           val_pct: int, scanner: Scanner | None = None) -> list[dict]:
    rows = read_jsonl(path)
    out: list[dict] = []
    for row in rows:
        seed = row.get("seed")
        if is_eval_seed(seed):
            exclusions["planner_decorated:eval_seed"] += 1
            continue
        prompt_b = row.get("prompt_v6b")
        prompt_a = row.get("prompt_v6a")
        if prompt_b is None:
            prompt_b = row.get("prompt", "")
        if prompt_a is None:
            prompt_a = strip_decode_from_prompt(prompt_b)
        hits = row_heldout_hits(prompt_b, heldout)
        if hits:
            exclusions["planner_decorated:heldout_hash"] += 1
            continue
        gated = prompt_gates(prompt_b)
        if gated:
            exclusions["planner_decorated:gate"] += 1
            continue
        reply_b = row.get("reply_v6b")
        if not isinstance(reply_b, str) or not reply_b:
            reply_b = row.get("reply") or ""
        parsed = dv.parse(reply_b)
        if parsed is None or not first_nonempty_line(reply_b).lower().startswith("decode:"):
            exclusions["planner_decorated:decode_invalid"] += 1
            continue
        reply_a = row.get("reply_v6a")
        if not isinstance(reply_a, str) or not reply_a.strip():
            reply_a = row.get("planner_reply")
        if not isinstance(reply_a, str) or not reply_a.strip():
            reply_a = strip_decode_lines(reply_b)
        if not reply_a.strip():
            exclusions["planner_decorated:empty_a_reply"] += 1
            continue
        if scanner is not None and (
                contamination(scanner, prompt_b, reply_b)
                or contamination(scanner, prompt_a, reply_a)):
            exclusions["planner_decorated:real_names"] += 1
            continue
        meta = dict(row.get("meta") or {})
        split = row.get("split") or meta.get("split")
        if split not in ("train", "val"):
            split = "val" if is_val("planner", seed, val_pct) else "train"
        meta["split"] = split
        meta.setdefault("source", "planner")
        meta.setdefault("origin", row.get("origin"))
        meta.setdefault("seed", seed)
        meta.setdefault("id", row.get("id"))
        meta.setdefault("step", row.get("step"))
        meta.setdefault("situation", row.get("situation"))
        meta.setdefault("label_kind", row.get("label_kind"))
        switches = row.get("switches")
        if not isinstance(switches, dict):
            switches = dict(meta.get("switches") or {})
        else:
            switches = dict(switches)
        meta["switches"] = switches
        extra = {
            "names_shown": row.get("names_shown"),
            "history_decode_lines_v6b": row.get("history_decode_lines_v6b"),
            "decode": row.get("decode") or first_nonempty_line(reply_b),
            "decode_present": True,
            "decode_source": row.get("decode_source"),
            "decode_verb": parsed["verb"],
            "decode_goal": row.get("decode_goal", parsed["goal"]),
            "decode_need": row.get("decode_need", parsed["need"]),
            "decode_object": row.get("decode_object", parsed["object"]),
            "decode_from": row.get("decode_from", parsed["from"]),
            "decode_closes": row.get("decode_closes", parsed["closes"]),
            "quest_text": bool(row.get("quest_text")),
            "party_heal": (row.get("decode_goal") == PARTY_HEAL_GOAL)
            or (parsed["goal"] == PARTY_HEAL_GOAL),
            "party_heal_action": row.get("party_heal_action"),
            "relabelled": row.get("relabelled"),
            "acts_on_decode": row.get("acts_on_decode"),
            "decode_kind": row.get("decode_kind"),
            "quest": bool(row.get("quest_text")),
        }
        # meta carries the flags the trainer/check read
        meta.update({k: extra[k] for k in (
            "decode", "decode_present", "decode_source", "decode_verb",
            "decode_goal", "decode_need", "decode_object", "decode_from",
            "decode_closes", "quest_text", "party_heal", "relabelled",
            "acts_on_decode", "names_shown", "history_decode_lines_v6b")})
        if not extra["decode_closes"]:
            extra["decode_closes"] = parsed["closes"]
        out.append(example_row(
            source="planner", origin=row.get("origin", "planner_decode_v6"),
            seed=seed, ident=row.get("id"), step=row.get("step"),
            situation=row.get("situation"), label_kind=row.get("label_kind"),
            prompt=prompt_b, reply_b=reply_b, reply_a=reply_a,
            prompt_a=prompt_a, meta=meta,
            extra=extra, quest=bool(row.get("quest_text"))))
    return out


def load_new_planner(path: Path, new_dir: Path, heldout: set[str],
                     exclusions: Counter, val_pct: int,
                     world_switch_cache: dict[int, dict],
                     scanner: Scanner | None = None,
                     origin: str = "planner_decode_new_v6") -> list[dict]:
    if not path.is_file():
        print(f"warning: no new planner rows yet at {path}; continuing with 0")
        return []
    out: list[dict] = []
    for row in read_jsonl(path):
        if row.get("kept") is False:
            exclusions["planner_new:not_kept"] += 1
            continue
        if row.get("held_out_kind") is not None:
            exclusions["planner_new:held_out_kind"] += 1
            continue
        if row.get("contamination"):
            exclusions["planner_new:contamination"] += 1
            continue
        seed = row.get("seed")
        if is_eval_seed(seed):
            exclusions["planner_new:eval_seed"] += 1
            continue
        prompt_b = row.get("prompt_v6b")
        prompt_a = row.get("prompt_v6a")
        if prompt_b is None:
            prompt_b = row.get("prompt", "")
        if prompt_a is None:
            prompt_a = strip_decode_from_prompt(prompt_b)
        hits = row_heldout_hits(prompt_b, heldout)
        if hits:
            exclusions["planner_new:heldout_hash"] += 1
            continue
        gated = prompt_gates(prompt_b)
        if gated:
            exclusions["planner_new:gate"] += 1
            continue
        reply_b = row.get("reply_v6b")
        if not isinstance(reply_b, str) or not reply_b:
            reply_b = row.get("reply") or row.get("raw") or ""
        parsed = dv.parse(reply_b)
        if parsed is None or not first_nonempty_line(reply_b).lower().startswith("decode:"):
            exclusions["planner_new:decode_invalid"] += 1
            continue
        reply_a = row.get("reply_v6a")
        if not isinstance(reply_a, str) or not reply_a.strip():
            reply_a = row.get("planner_reply")
        if not isinstance(reply_a, str) or not reply_a.strip():
            reply_a = strip_decode_lines(reply_b)
        if not reply_a.strip():
            exclusions["planner_new:empty_a_reply"] += 1
            continue
        if scanner is not None and (
                contamination(scanner, prompt_b, reply_b)
                or contamination(scanner, prompt_a, reply_a)):
            exclusions["planner_new:real_names"] += 1
            continue
        row_switches = row.get("switches")
        if isinstance(row_switches, dict):
            switches = dict(row_switches)
        else:
            switches = world_switches(new_dir, seed, world_switch_cache)
        extra = {
            "names_shown": row.get("names_shown"),
            "history_decode_lines_v6b": row.get("history_decode_lines_v6b"),
            "decode": row.get("decode") or first_nonempty_line(reply_b),
            "decode_present": True,
            "decode_source": row.get("decode_source"),
            "decode_verb": parsed["verb"],
            "decode_goal": parsed["goal"],
            "decode_need": parsed["need"],
            "decode_object": parsed["object"],
            "decode_from": parsed["from"],
            "decode_closes": parsed["closes"],
            "decode_kind": row.get("decode_kind"),
            "decode_kind_name": row.get("decode_kind_name"),
            "quest_text": True,
            "quest": True,
            "party_heal": parsed["goal"] == PARTY_HEAL_GOAL,
            "relabelled": None,
            "acts_on_decode": row.get("acts_on_decode"),
            "worldgen_version": row.get("worldgen_version"),
            "battle_gates": row.get("battle_gates"),
            "map": row.get("map"),
            "label": row.get("label"),
        }
        meta = {
            "split": "val" if is_val("planner", seed, val_pct) else "train",
            "source": "planner", "origin": origin,
            "seed": seed, "id": row.get("id"), "step": row.get("step"),
            "situation": row.get("trigger"),
            "label_kind": checklist_kind(prompt_b, row.get("label")),
            "switches": switches,
            **{k: extra[k] for k in (
                "decode", "decode_present", "decode_source", "decode_verb",
                "decode_goal", "decode_need", "decode_object", "decode_from",
                "decode_closes", "quest_text", "party_heal", "relabelled",
                "acts_on_decode", "decode_kind", "decode_kind_name", "map",
                "label", "names_shown", "history_decode_lines_v6b")},
        }
        out.append(example_row(
            source="planner", origin=origin, seed=seed,
            ident=row.get("id"), step=row.get("step"),
            situation=row.get("trigger"),
            label_kind=meta["label_kind"], prompt=prompt_b,
            reply_b=reply_b, reply_a=reply_a, prompt_a=prompt_a,
            meta=meta, extra=extra, quest=True))
    return out


def load_decode_bank(path: Path, heldout: set[str], exclusions: Counter,
                     val_pct: int, scanner: Scanner | None = None) -> list[dict]:
    if not path.is_file():
        print(f"warning: no decode bank yet at {path}; continuing with 0")
        return []
    out: list[dict] = []
    for row in read_jsonl(path):
        kind = row.get("kind")
        if kind in HELD_OUT_KINDS:
            exclusions["decode:held_out_kind"] += 1
            continue
        messages = row.get("messages") or []
        if len(messages) != 2 or messages[0].get("role") != "user" \
                or messages[1].get("role") != "assistant":
            exclusions["decode:format"] += 1
            continue
        prompt, reply = messages[0]["content"], messages[1]["content"]
        # The planner-style header names the game by design, like the
        # planner system block that contamination() already skips.
        body = prompt.removeprefix(PLANNER_STYLE_INSTRUCTION)
        if scanner is not None and contamination(scanner, body, reply):
            exclusions["decode:real_names"] += 1
            continue
        parsed = dv.parse(reply)
        if parsed is None:
            exclusions["decode:decode_invalid"] += 1
            continue
        context = row.get("context") or {}
        clue_texts = [c.get("text", "") for c in context.get("clues") or []]
        hits = row_heldout_hits(prompt, heldout, clue_texts)
        if hits:
            exclusions["decode:heldout_hash"] += 1
            continue
        scenario = row.get("id")
        seed = derived_scenario_seed(scenario)
        if is_eval_seed(seed):
            exclusions["decode:eval_seed"] += 1
            continue
        split = "val" if is_val("decode", seed, val_pct) else "train"
        extra = {
            "scenario": scenario,
            "kind": kind,
            "split": split,
            "decode_verb": parsed["verb"],
            "decode_goal": parsed["goal"],
            "decode_need": parsed["need"],
            "decode_object": parsed["object"],
            "decode_from": parsed["from"],
            "decode_closes": parsed["closes"],
            "none_line": parsed["verb"] == "none"
            and parsed["goal"] == "-" and parsed["object"] == "-",
            "party_heal": parsed["goal"] == PARTY_HEAL_GOAL,
        }
        meta = {
            "split": split, "source": "decode",
            "origin": "decode_bank_v3", "seed": seed,
            "id": scenario, "step": 0, "situation": "decode_bank",
            "label_kind": "decode", **extra,
        }
        out.append(example_row(
            source="decode", origin="decode_bank_v3", seed=seed,
            ident=scenario, step=0, situation="decode_bank",
            label_kind="decode", prompt=prompt, reply_b=reply,
            reply_a=reply, meta=meta, extra=extra, quest=False))
    return out


# -- caps / splits ----------------------------------------------------------

def sort_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (
        str(r.get("origin")), int(r["seed"]), int(r.get("step") or 0),
        str(r.get("id"))))


def cap_quest_rows(planner: list[dict], max_share: float) -> tuple[list[dict], dict]:
    nonquest = [r for r in planner if not r["quest"]]
    quest = [r for r in planner if r["quest"]]
    if max_share >= 1:
        max_quest = len(quest)
    elif max_share <= 0:
        max_quest = 0
    else:
        max_quest = int(math.floor(max_share * len(nonquest) / (1 - max_share)))
    before = len(quest)
    kept = quest
    dropped = []
    if len(quest) > max_quest:
        kept_list = set(id(r) for r in evenly(sort_rows(quest), max_quest))
        kept = [r for r in quest if id(r) in kept_list]
        dropped = [r for r in quest if id(r) not in kept_list]
    by_origin_before = Counter(r["origin"] for r in quest)
    by_origin_after = Counter(r["origin"] for r in kept)
    rows = nonquest + kept
    stats = {
        "before": before, "after": len(kept), "dropped": len(dropped),
        "nonquest": len(nonquest), "max_share": max_share,
        "share_before": before / max(1, len(planner)),
        "share_after": len(kept) / max(1, len(rows)),
        "by_origin_before": dict(by_origin_before),
        "by_origin_after": dict(by_origin_after),
    }
    return rows, stats


def cap_planner_share(planner: list[dict], other_count: int, share: float
                      ) -> tuple[list[dict], dict]:
    before = len(planner)
    if share >= 1:
        max_planner = before
    elif share <= 0 or other_count <= 0:
        max_planner = 0
    else:
        max_planner = int(math.floor(share * other_count / (1 - share)))
    if len(planner) > max_planner:
        kept_ids = {id(r) for r in evenly(sort_rows(planner), max_planner)}
        kept = [r for r in planner if id(r) in kept_ids]
    else:
        kept = planner
    share_after = len(kept) / max(1, len(kept) + other_count)
    stats = {"before": before, "after": len(kept),
             "dropped": before - len(kept), "max_planner": max_planner,
             "target_share": share, "share_after": share_after,
             "acting_other": other_count}
    return kept, stats


def equal_decode_shares(rows: list[dict], per_kind_cap: int | None
                        ) -> tuple[list[dict], dict]:
    by_kind: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_kind[int(row["extra"]["kind"])].append(row)
    if not by_kind:
        return [], {"per_kind_before": {}, "per_kind_after": {}, "per_kind": 0,
                    "before": 0, "after": 0, "limited_by": None,
                    "kinds": 0}
    counts = {kind: len(group) for kind, group in by_kind.items()}
    take = min(counts.values())
    limited_by = min(counts, key=lambda k: (counts[k], k))
    if per_kind_cap is not None and per_kind_cap >= 0:
        if per_kind_cap < take:
            limited_by = "flag"
        take = min(take, per_kind_cap)
    kept: list[dict] = []
    for kind in sorted(by_kind):
        group = sorted(by_kind[kind],
                       key=lambda r: str(r["extra"].get("scenario")))
        kept += evenly(group, take)
    stats = {
        "before": len(rows), "after": len(kept), "per_kind": take,
        "kinds": len(by_kind),
        "per_kind_before": {str(k): counts[k] for k in sorted(counts)},
        "per_kind_after": {str(k): sum(1 for r in kept
                                       if int(r["extra"]["kind"]) == k)
                           for k in sorted(by_kind)},
        "limited_by": limited_by,
    }
    return kept, stats


def decode_val_min(rows: list[dict], minimum: int, prefix: str
                   ) -> tuple[dict[str, str], dict]:
    """Move whole decode-bank scenarios (one row each) train -> val until val
    holds ``minimum`` rows. Returns the seed->split map and stats."""
    if minimum <= 0 or not rows:
        return {r["id"]: r["meta"]["split"] for r in rows}, {}
    val = {r["id"] for r in rows if r["meta"]["split"] == "val"}
    before = len(val)
    moved = []
    if before < minimum:
        train_scenarios = sorted(
            [r["id"] for r in rows if r["meta"]["split"] == "train"],
            key=lambda sid: hashlib.sha256(
                f"{prefix}:{sid}".encode()).hexdigest())
        for sid in train_scenarios:
            if len(val) >= minimum:
                break
            val.add(sid)
            moved.append(sid)
    for row in rows:
        row["meta"]["split"] = "val" if row["id"] in val else "train"
        row["extra"]["split"] = row["meta"]["split"]
    return {r["id"]: r["meta"]["split"] for r in rows}, {
        "before": before, "after": len(val), "moved": len(moved),
        "min": minimum}


def check_switch_consistency(rows: list[dict], allow_mixed: bool) -> Counter:
    groups: Counter = Counter()
    npc_groups: Counter = Counter()
    for row in rows:
        if row["source"] == "decode":
            continue
        switches = row["meta"].get("switches") or {}
        groups[settings_key(switches)] += 1
        if "npc_names" in switches:
            npc_groups[bool(switches["npc_names"])] += 1
    if len(groups) > 1 and not allow_mixed:
        detail = "; ".join(
            f"{settings_label(dict(zip(SWITCH_KEYS, key)))}: {count} rows"
            for key, count in groups.most_common())
        raise SystemExit(
            "refusing to mix prompts rendered with different switch settings "
            f"among planner/battle/executor rows ({detail}). Regenerate the "
            "off-switch source, or pass --allow-mixed-switches.")
    if len(npc_groups) > 1 and not allow_mixed:
        detail = "; ".join(f"npc_names={key}: {count} rows"
                           for key, count in npc_groups.most_common())
        raise SystemExit(
            "refusing to mix prompts rendered with different NPC_NAMES "
            f"settings ({detail}). Pass --allow-mixed-switches only for a "
            "deliberate comparison.")
    return groups


# -- tokens -----------------------------------------------------------------

def load_tokenizer(name: str, hf_home: Path, thinking: bool):
    import os
    os.environ["HF_HOME"] = str(hf_home)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)

    def encode(messages: list[dict], generation: bool) -> list[int]:
        kwargs = {"add_generation_prompt": generation}
        try:
            out = tokenizer.apply_chat_template(
                messages, enable_thinking=thinking, **kwargs)
        except TypeError:
            out = tokenizer.apply_chat_template(messages, **kwargs)
        ids = out["input_ids"] if hasattr(out, "__getitem__") else out
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    return tokenizer, encode


def token_counts(prompt: str, reply: str, encode, tokenizer) -> dict:
    prompt_ids = encode([{"role": "user", "content": prompt}], True)
    full = encode([{"role": "user", "content": prompt},
                   {"role": "assistant", "content": reply}], False)
    if full[:len(prompt_ids)] == prompt_ids:
        reply_ids = full[len(prompt_ids):]
    else:
        reply_ids = tokenizer(reply, add_special_tokens=False)["input_ids"]
    return {"prompt": len(prompt_ids), "reply": len(reply_ids),
            "total": len(prompt_ids) + len(reply_ids)}


def spread(values: list[int]) -> dict:
    values = sorted(values)
    if not values:
        return {}
    n = len(values)
    return {"min": values[0], "median": values[n // 2],
            "p95": values[min(n - 1, int(0.95 * (n - 1)))], "max": values[-1],
            "sum": sum(values)}


def token_report(rows: list[dict], counts: dict[int, dict]) -> dict:
    values = [counts[id(row)] for row in rows]
    return {"examples": len(values),
            "prompt": spread([c["prompt"] for c in values]),
            "reply": spread([c["reply"] for c in values]),
            "total": spread([c["total"] for c in values]),
            "over_limit": sum(1 for c in values if c["total"] > CONTEXT_LIMIT)}


def line(name: str, stats: dict) -> str:
    if not stats:
        return f"  {name:8} n/a"
    return (f"  {name:8} min {stats['min']:5} median {stats['median']:5} "
            f"p95 {stats['p95']:5} max {stats['max']:5} "
            f"sum {stats['sum']}")


def token_averages(rows: list[dict], counts: dict[int, dict]) -> dict:
    def avg(subset: list[dict]) -> dict | None:
        if not subset:
            return None
        return {
            "n": len(subset),
            "total": round(sum(counts[id(r)]["total"] for r in subset)
                           / len(subset), 2),
            "reply": round(sum(counts[id(r)]["reply"] for r in subset)
                           / len(subset), 2),
        }
    out = {"all": avg(rows)}
    for source in SOURCE_ORDER:
        out[source] = avg([r for r in rows if r["source"] == source])
    planner = [r for r in rows if r["source"] == "planner"]
    out["planner_decorated"] = avg(
        [r for r in planner if not is_new_origin(r["origin"])])
    out["planner_new"] = avg(
        [r for r in planner if is_new_origin(r["origin"])])
    return out


def target_projection(avgs: dict, args, shared_stats: dict) -> dict:
    """Projected target-scale composition and loss-signal shares.

    Assumes --target-new-planner (~600) new quest-chain planner rows and
    --target-decode-rows (~3,400) decode-bank rows, keeping the current
    battle/executor rows and caps. Token averages come from the current build.
    """
    base_weights = (parse_weights(args.source_weights)
                    if args.source_weights else {"battle": 1.5})
    target_new = args.target_new_planner
    target_decode = args.target_decode_rows
    nonquest = int(shared_stats.get("planner_nonquest", 0))
    dec_quest = int(shared_stats.get("planner_decorated_quest", 0))
    battle_n = int(shared_stats.get("battle_count", 0))
    executor_n = int(shared_stats.get("executor_count", 0))
    quest_pool = dec_quest + target_new
    if args.quest_max_share >= 1:
        max_quest = quest_pool
    else:
        max_quest = int(math.floor(
            args.quest_max_share * nonquest / (1 - args.quest_max_share))
        ) if nonquest else 0
    keep_quest = min(quest_pool, max_quest)
    new_part = keep_quest * target_new / max(1, quest_pool)
    dec_q_part = keep_quest - new_part
    pre_planner = nonquest + keep_quest
    other = battle_n + executor_n
    if args.planner_share_scope == "all":
        other += target_decode
    if other > 0 and args.planner_share < 1:
        max_planner = int(math.floor(
            args.planner_share * other / (1 - args.planner_share)))
    else:
        max_planner = pre_planner
    target_planner = min(pre_planner, max_planner)
    scale = target_planner / max(1, pre_planner)
    new_n = new_part * scale
    dec_n = (nonquest + dec_q_part) * scale

    a_dec = avgs.get("planner_decorated") or avgs.get("planner") or avgs.get("all")
    a_new = avgs.get("planner_new") or a_dec
    planner_avg = None
    if a_dec and a_new and target_planner > 0:
        planner_avg = {
            "n": target_planner,
            "total": round((dec_n * a_dec["total"]
                            + new_n * a_new["total"]) / target_planner, 2),
            "reply": round((dec_n * a_dec["reply"]
                            + new_n * a_new["reply"]) / target_planner, 2),
        }
    target_rows = {"planner": target_planner, "battle": battle_n,
                   "executor": executor_n, "decode": target_decode}
    target_avgs = {
        "planner": planner_avg,
        "battle": avgs.get("battle"),
        "executor": avgs.get("executor"),
        "decode": avgs.get("decode"),
    }
    token_totals = {}
    reply_totals = {}
    for source in ("planner", "battle", "executor", "decode"):
        av = target_avgs.get(source) or {}
        token_totals[source] = target_rows[source] * av.get("total", 0.0)
        reply_totals[source] = target_rows[source] * av.get("reply", 0.0)

    def shares_for(weights: dict, totals: dict) -> dict:
        signal = {s: totals[s] * weights.get(s, 1.0)
                  for s in ("planner", "battle", "executor", "decode")}
        denom = sum(signal.values()) or 1.0
        return {s: round(signal[s] / denom, 4) for s in signal}

    by_weight = {}
    for decode_weight in (1.0, 0.5):
        weights = dict(base_weights)
        weights["decode"] = decode_weight
        by_weight[str(decode_weight)] = {
            "weights": weights,
            "reply_tokens_x_weight": shares_for(weights, reply_totals),
            "total_tokens_x_weight": shares_for(weights, token_totals),
            "rows_x_weight": shares_for(
                weights, {s: float(target_rows[s])
                          for s in target_rows}),
        }
    return {
        "assumptions": {
            "target_new_planner": target_new,
            "target_decode_rows": target_decode,
            "battle_rows": battle_n, "executor_rows": executor_n,
            "planner_rows": target_planner,
            "planner_decorated_rows": round(dec_n),
            "planner_new_rows": round(new_n),
            "tokens_total": round(sum(token_totals.values())),
            "tokens_reply": round(sum(reply_totals.values())),
        },
        "by_decode_weight": by_weight,
    }


# -- writing one arm --------------------------------------------------------

def build_arm(out: Path, arm: str, shared_rows: list[dict], include_decode: bool,
              tokenizer_info, args, shared_stats: dict, exclusion_counts: Counter,
              heldout_status: dict, decode_stats: dict, quest_stats: dict,
              planner_stats: dict, switch_groups: Counter,
              aux_token_avgs: dict | None = None) -> dict:
    rows = [r for r in shared_rows
            if include_decode or r["source"] != "decode"]
    # prompt / reply selection
    for row in rows:
        row["_prompt"] = row["prompt_b"] if arm == "b" else row["prompt_a"]
        row["_reply"] = row["reply_b"] if arm == "b" else row["reply_a"]
    prompt_a_differs = [r for r in rows
                        if r["source"] == "planner"
                        and r["prompt_a"] != r["prompt_b"]]
    prompt_a_differs_unique = len({r["prompt_b"] for r in prompt_a_differs})
    order = list(range(len(rows)))
    random.Random(args.shuffle_seed).shuffle(order)
    rows = [rows[i] for i in order]
    train = [r for r in rows if r["meta"]["split"] == "train"]
    val = [r for r in rows if r["meta"]["split"] == "val"]

    out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in split:
                handle.write(json.dumps({"messages": [
                    {"role": "user", "content": row["_prompt"]},
                    {"role": "assistant", "content": row["_reply"]}]},
                    ensure_ascii=False) + "\n")
    with (out / "meta.jsonl").open("w", encoding="utf-8") as handle:
        for split_name, split in (("train", train), ("val", val)):
            for index, row in enumerate(split):
                meta = dict(row["meta"])
                meta["split"] = split_name
                meta["index"] = index
                meta["source"] = row["source"]
                meta["origin"] = row["origin"]
                meta["seed"] = row["seed"]
                meta["id"] = row["id"]
                meta["step"] = row["step"]
                meta["situation"] = row["situation"]
                meta["label_kind"] = row["label_kind"]
                # drop empty / None keys? keep stable; remove private markers
                meta.pop("slice", None)
                # assign slices
                if row["source"] == "decode":
                    meta["slice"] = "decode_bank"
                elif row["source"] == "battle" and row["meta"].get("strategic"):
                    meta["slice"] = "strategic"
                elif row["source"] == "planner" and row["meta"].get("low_hp"):
                    meta["slice"] = "low_hp"
                meta.update({k: v for k, v in row["extra"].items()
                             if k not in ("quest", "split", "index")})
                if arm == "a":
                    # v6a carries no decode line anywhere (provenance fields
                    # such as decode_verb/decode_goal stay for analysis).
                    meta.pop("decode", None)
                handle.write(json.dumps(meta, ensure_ascii=False) + "\n")

    # token counts
    counts: dict[int, dict] = {}
    tokens: dict[str, dict] = {}
    train_tokens = 0
    if tokenizer_info is not None:
        tokenizer, encode = tokenizer_info
        cache: dict[tuple[str, str], dict] = {}
        for row in rows:
            key = (row["_prompt"], row["_reply"])
            if key not in cache:
                cache[key] = token_counts(row["_prompt"], row["_reply"],
                                          encode, tokenizer)
            counts[id(row)] = cache[key]
        tokens["all"] = token_report(rows, counts)
        for source in SOURCE_ORDER:
            part = [r for r in rows if r["source"] == source]
            if part:
                tokens[source] = token_report(part, counts)
        train_tokens = sum(counts[id(r)]["total"] for r in train)
    avgs = token_averages(rows, counts) if counts else {}
    if aux_token_avgs:
        for key in ("planner_decorated", "planner_new", "battle", "executor",
                    "decode"):
            if not avgs.get(key) and aux_token_avgs.get(key):
                avgs[key] = aux_token_avgs[key]
    stats = {
        "arm": arm, "out": str(out), "rows": len(rows),
        "train": len(train), "val": len(val),
        "include_decode_bank": include_decode,
        "sources": {}, "party_heal_share": {}, "none_line_share": {},
        "val_slices": {}, "tokens": tokens,
        "prompt_a_differs_rows": len(prompt_a_differs),
        "prompt_a_differs_unique_prompts": prompt_a_differs_unique,
        "token_avgs": avgs,
        "target_projection": target_projection(avgs, args, shared_stats)
        if avgs else {},
        "train_tokens_per_epoch": train_tokens,
        "estimated_steps": math.ceil(len(train) / max(1, args.grad_accum)),
        "estimated_hours_at_sec_per_step": round(
            math.ceil(len(train) / max(1, args.grad_accum))
            * args.sec_per_step / 3600.0, 2),
        "estimated_usd_at_price": round(
            math.ceil(len(train) / max(1, args.grad_accum))
            * args.sec_per_step / 3600.0 * args.gpu_usd_per_h, 2),
    }
    total = max(1, len(rows))
    for source in SOURCE_ORDER:
        part = [r for r in rows if r["source"] == source]
        if not part:
            continue
        stats["sources"][source] = {
            "rows": len(part),
            "train": sum(r["meta"]["split"] == "train" for r in part),
            "val": sum(r["meta"]["split"] == "val" for r in part),
            "share_all": round(len(part) / total, 4),
        }
    acting = [r for r in rows if r["source"] in ACTING_SOURCES]
    stats["acting_rows"] = len(acting)
    stats["acting_share"] = {
        source: round(sum(r["source"] == source for r in acting)
                      / max(1, len(acting)), 4)
        for source in ACTING_SOURCES}
    planner = [r for r in rows if r["source"] == "planner"]
    if planner:
        stats["party_heal_share"] = {
            "rows": sum(bool(r["extra"].get("party_heal")) for r in planner),
            "n": len(planner),
            "share": round(sum(bool(r["extra"].get("party_heal"))
                               for r in planner) / len(planner), 4),
            "decorated_share": round(
                sum(bool(r["extra"].get("party_heal"))
                    for r in planner if not is_new_origin(r["origin"]))
                / max(1, sum(1 for r in planner
                             if not is_new_origin(r["origin"]))), 4),
            "new_share": round(
                sum(bool(r["extra"].get("party_heal"))
                    for r in planner if is_new_origin(r["origin"]))
                / max(1, sum(1 for r in planner
                             if is_new_origin(r["origin"]))), 4),
        }
        stats["none_line_share"] = {
            "rows": sum(r["extra"].get("decode_verb") == "none"
                        for r in planner),
            "n": len(planner),
            "share": round(sum(r["extra"].get("decode_verb") == "none"
                               for r in planner) / len(planner), 4),
            "decorated_share": round(
                sum(r["extra"].get("decode_verb") == "none"
                    for r in planner if not is_new_origin(r["origin"]))
                / max(1, sum(1 for r in planner
                             if not is_new_origin(r["origin"]))), 4),
            "new_share": round(
                sum(r["extra"].get("decode_verb") == "none"
                    for r in planner if is_new_origin(r["origin"]))
                / max(1, sum(1 for r in planner
                             if is_new_origin(r["origin"]))), 4),
        }
        stats["planner_quest"] = {
            "quest": sum(r["quest"] for r in planner),
            "n": len(planner),
            "share": round(sum(r["quest"] for r in planner) / len(planner), 4),
            "by_origin": dict(Counter(r["origin"] for r in planner)),
        }
        stats["planner_decodes"] = dict(Counter(
            r["extra"].get("decode_verb") for r in planner).most_common())
    decode = [r for r in rows if r["source"] == "decode"]
    if decode:
        kinds = Counter(r["extra"].get("kind") for r in decode)
        stats["decode_kinds"] = {str(k): v for k, v in sorted(kinds.items())}
        stats["decode_none_share"] = round(
            sum(bool(r["extra"].get("none_line")) for r in decode)
            / len(decode), 4)
    for name in ("strategic", "low_hp", "decode_bank"):
        sub = [r for r in rows if (r["source"] == "decode" and name == "decode_bank")
               or (r["source"] == "battle" and name == "strategic"
                   and r["meta"].get("strategic"))
               or (r["source"] == "planner" and name == "low_hp"
                   and r["meta"].get("low_hp"))]
        stats["val_slices"][name] = {
            "all": len(sub),
            "train": sum(r["meta"]["split"] == "train" for r in sub),
            "val": sum(r["meta"]["split"] == "val" for r in sub),
        }
    # prompt switch settings among acting rows
    sw = Counter()
    npc = Counter()
    for row in acting:
        settings = row["meta"].get("switches") or {}
        sw[settings_label(switch_settings(settings))] += 1
        if "npc_names" in settings:
            npc[bool(settings["npc_names"])] += 1
    stats["prompt_switches"] = dict(sw.most_common())
    stats["npc_names_switches"] = {str(k): v for k, v in npc.items()}
    if switch_groups and len(switch_groups) > 1:
        stats["prompt_switch_warning"] = True
    # loss signal with per-row mean and proposed weights (v3 defaults)
    weights = parse_weights(args.source_weights) if args.source_weights else {}
    items = [{"source": r["source"], "slice": None, "tokens": 0}
             for r in train]
    totals = signal_totals(items, weights, per_row=True)
    share = shares(totals)
    stats["loss_signal_per_row"] = {
        "weights": weights,
        "shares": {k: round(v, 4) for k, v in share.items()
                   if not k.startswith("slice:")},
    }
    # write report
    lines = [f"SFT mix v6{arm}: {out}", ""]
    lines += ["inputs / exclusions:",
              f"  heldout hashes: v1/v2 total {heldout_status['total_hashes']} "
              f"(v2 present: {heldout_status['v2_present']}, "
              f"v2 missing allowed: {heldout_status['v2_missing_allowed']})"]
    for name, count in sorted(exclusion_counts.items()):
        lines.append(f"  excluded {name}: {count}")
    lines += ["", "caps:",
              f"  quest rows <= {quest_stats.get('max_share', 0):.0%} of "
              f"planner: {quest_stats.get('before', 0)} -> "
              f"{quest_stats.get('after', 0)} kept "
              f"({quest_stats.get('share_after', 0):.1%} of planner); "
              f"by origin before {quest_stats.get('by_origin_before', {})} "
              f"after {quest_stats.get('by_origin_after', {})}",
              f"  planner share target {planner_stats.get('target_share', 0):.0%} "
              f"of acting mix: {planner_stats.get('before', 0)} -> "
              f"{planner_stats.get('after', 0)} planner rows "
              f"(actual {planner_stats.get('share_after', 0):.1%} of acting)",
              f"  decode-bank equal shares per kind: "
              f"{decode_stats.get('before', 0)} -> {decode_stats.get('after', 0)} "
              f"rows, {decode_stats.get('per_kind', 0)} per kind, "
              f"{decode_stats.get('kinds', 0)} kinds, limited by "
              f"{('kind ' + str(decode_stats['limited_by'])) if isinstance(decode_stats.get('limited_by'), int) else decode_stats.get('limited_by')}"]
    if "val_min_decode_bank" in shared_stats:
        vm = shared_stats["val_min_decode_bank"]
        lines.append(f"  decode-bank val min {vm.get('min')}: "
                     f"{vm.get('before')} -> {vm.get('after')} val rows "
                     f"({vm.get('moved')} scenarios moved)")
    lines += ["", f"{'source':9} {'rows':>6} {'train':>6} {'val':>5} "
              f"{'share_all':>9}"]
    for source in SOURCE_ORDER:
        if source in stats["sources"]:
            s = stats["sources"][source]
            lines.append(f"{source:9} {s['rows']:6} {s['train']:6} "
                         f"{s['val']:5} {s['share_all']:9.1%}")
    lines.append(f"{'total':9} {stats['rows']:6} {stats['train']:6} "
                 f"{stats['val']:5} {1.0:9.1%}")
    lines.append("")
    lines.append("acting mix shares: " + ", ".join(
        f"{k} {v:.1%}" for k, v in stats["acting_share"].items()))
    lines.append("all-row shares: " + ", ".join(
        f"{source} {stats['sources'][source]['share_all']:.1%}"
        for source in SOURCE_ORDER if source in stats["sources"]))
    if planner:
        ph, nl = stats["party_heal_share"], stats["none_line_share"]
        lines.append(f"planner party-heal decode: {ph['rows']}/{ph['n']} "
                     f"({ph['share']:.1%}); decorated "
                     f"{ph['decorated_share']:.1%}, new {ph['new_share']:.1%}")
        lines.append(f"planner none-line share: {nl['rows']}/{nl['n']} "
                     f"({nl['share']:.1%}); decorated "
                     f"{nl['decorated_share']:.1%}, new {nl['new_share']:.1%}")
        pq = stats["planner_quest"]
        lines.append(f"planner quest rows: {pq['quest']}/{pq['n']} "
                     f"({pq['share']:.1%}); origins {pq['by_origin']}")
        lines.append(f"planner decode verbs: {stats['planner_decodes']}")
    if decode:
        lines.append(f"decode-bank kinds ({len(stats['decode_kinds'])}, equal "
                     f"shares): {stats['decode_kinds']}")
        lines.append(f"decode-bank none-line share: "
                     f"{stats['decode_none_share']:.1%}")
    lines.append("val slices: " + ", ".join(
        f"{name} {v['all']} (train {v['train']}, val {v['val']})"
        for name, v in stats["val_slices"].items()))
    lines.append("prompt switches (planner/battle/executor): " + "; ".join(
        f"{k}: {v}" for k, v in stats["prompt_switches"].items()))
    if stats.get("npc_names_switches"):
        lines.append("NPC_NAMES recorded switches: " + "; ".join(
            f"{k}: {v}" for k, v in stats["npc_names_switches"].items()))
    if arm == "a":
        lines.append(
            f"v6a prompts: {stats['prompt_a_differs_rows']} planner rows "
            f"differ from v6b ({stats['prompt_a_differs_unique_prompts']} "
            "unique prompts; re-rendered prompt_v6a, not decode stripping)")
    if stats.get("prompt_switch_warning"):
        lines.append("WARNING: MIXED PROMPT SWITCHES (--allow-mixed-switches); "
                     "the new planner rows must be regenerated with the same "
                     "switches before a final run.")
    lines.append("loss signal (per-row mean, weights "
                 + ", ".join(f"{k}={v:g}" for k, v in
                             stats["loss_signal_per_row"]["weights"].items())
                 + "): " + ", ".join(
                     f"{k} {v:.1%}" for k, v in
                     stats["loss_signal_per_row"]["shares"].items()))
    tp = stats.get("target_projection") or {}
    if tp and include_decode:
        ass = tp["assumptions"]
        lines.append(
            "target-scale projection (assumed rows: planner "
            f"{ass['planner_rows']}, battle {ass['battle_rows']}, executor "
            f"{ass['executor_rows']}, decode {ass['target_decode_rows']}; "
            "current token averages):")
        for mode_label, mode_key in (
                ("reply tokens x weight", "reply_tokens_x_weight"),
                ("total tokens x weight", "total_tokens_x_weight"),
                ("per-row weight", "rows_x_weight")):
            for decode_w in ("1.0", "0.5"):
                sh = tp["by_decode_weight"][decode_w][mode_key]
                lines.append(
                    f"  {mode_label} (decode={decode_w}): "
                    + ", ".join(f"{s} {sh[s]:.1%}" for s in
                                ("planner", "battle", "executor", "decode")))
    lines.append(f"estimated: {stats['train']} train rows / "
                 f"{args.grad_accum} = {stats['estimated_steps']} steps/epoch; "
                 f"{stats['estimated_hours_at_sec_per_step']} h/epoch at "
                 f"{args.sec_per_step:g} s/step; "
                 f"${stats['estimated_usd_at_price']}/epoch at "
                 f"${args.gpu_usd_per_h:g}/h")
    if tokens:
        lines.append("")
        lines.append(f"tokens ({args.tokenizer}, thinking off): "
                     f"train tokens/epoch {train_tokens:,}")
        for key, tstats in tokens.items():
            lines.append(f" {key} ({tstats['examples']} examples):")
            for field in ("prompt", "reply", "total"):
                lines.append(line(field, tstats[field]))
            lines.append(f"  over {CONTEXT_LIMIT}: {tstats['over_limit']}")
    else:
        lines.append("tokens: skipped (--no-tokens)")
    report = "\n".join(lines) + "\n"
    (out / "report.txt").write_text(report, encoding="utf-8")
    stats["shared"] = {
        "exclusions": dict(exclusion_counts),
        "heldout": heldout_status,
        "decode": decode_stats,
        "quest": quest_stats,
        "planner": planner_stats,
        "val_min_decode_bank": shared_stats.get("val_min_decode_bank"),
        "args": {"planner_share": args.planner_share,
                 "planner_share_scope": args.planner_share_scope,
                 "quest_max_share": args.quest_max_share,
                 "val_pct": args.val_pct,
                 "allow_missing_v2_hashes": args.allow_missing_v2_hashes,
                 "allow_mixed_switches": args.allow_mixed_switches,
                 "v6a_include_decode_bank": args.v6a_include_decode_bank},
    }
    (out / "report.json").write_text(json.dumps(stats, indent=2) + "\n",
                                     encoding="utf-8")
    return stats


# -- main -------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", type=Path,
                        default=ROOT / "states" / "sft" / "mix")
    parser.add_argument("--name-a", default="v6a")
    parser.add_argument("--name-b", default="v6b")
    parser.add_argument("--planner-decorated", type=Path,
                        default=ROOT / "states" / "sft"
                        / "planner_decode_v6_names" / "rows.jsonl")
    parser.add_argument(
        "--planner-new", type=Path, nargs="+", action="extend",
        default=None,
        help="one or more new-planner folders (each with rows.jsonl) or "
             "rows.jsonl files; repeatable")
    parser.add_argument("--planner-new-dir", type=Path, default=None,
                        help="folder for a rows.jsonl passed via --planner-new")
    parser.add_argument("--mix-v5", type=Path,
                        default=ROOT / "states" / "sft" / "mix" / "v5")
    parser.add_argument("--decode-bank", type=Path,
                        default=ROOT / "states" / "sft" / "decode_bank_v3"
                        / "rows.jsonl")
    parser.add_argument("--heldout-v1", type=Path,
                        default=ROOT / "states" / "eval" / "decode_v1"
                        / "heldout_hashes.txt")
    parser.add_argument("--heldout-v2", type=Path,
                        default=ROOT / "states" / "eval" / "decode_v2"
                        / "heldout_hashes.txt")
    parser.add_argument("--allow-missing-v2-hashes", action="store_true",
                        help="provisional build while decode eval v2 hashes "
                             "do not exist yet (recorded in report)")
    parser.add_argument("--v6a-include-decode-bank", action="store_true",
                        help="alternative v6a: include the same decode-bank "
                             "rows as v6b (planner decode lines still stripped)")
    parser.add_argument("--planner-share", type=float, default=0.45,
                        help="planner share cap (default 0.45)")
    parser.add_argument("--planner-share-scope", choices=("acting", "all"),
                        default="acting",
                        help="acting = planner+battle+executor (default); "
                             "all = all rows including decode bank")
    parser.add_argument("--quest-max-share", type=float, default=0.35,
                        help="quest rows at most this share of planner rows")
    parser.add_argument("--decode-bank-per-kind", type=int, default=None,
                        help="cap decode-bank rows per kind (default: min "
                             "kind count = equal shares)")
    parser.add_argument("--val-min-decode-bank", type=int, default=40,
                        help="minimum decode-bank val rows (whole scenarios)")
    parser.add_argument("--val-pct", type=int, default=5)
    parser.add_argument("--allow-mixed-switches", action="store_true")
    parser.add_argument("--loss-per-row", action="store_true", default=True,
                        help="report per-row loss shares (v3 default)")
    parser.add_argument("--source-weights", default="battle=1.5",
                        help="weights for the loss-share report")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--hf-home", type=Path,
                        default=ROOT / "scratch" / "hf")
    parser.add_argument("--no-tokens", action="store_true")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--target-new-planner", type=int, default=600,
                        help="target-scale projection: new planner rows")
    parser.add_argument("--target-decode-rows", type=int, default=3400,
                        help="target-scale projection: decode-bank rows")
    parser.add_argument("--sec-per-step", type=float, default=5.6,
                        help="GPU step time used for the estimate (v3: 5.6)")
    parser.add_argument("--gpu-usd-per-h", type=float, default=0.446,
                        help="GPU price used for the estimate")
    args = parser.parse_args()

    heldout, heldout_status = load_heldout_hashes(
        args.heldout_v1, args.heldout_v2, args.allow_missing_v2_hashes)
    exclusions: Counter = Counter()
    switch_cache: dict[int, dict] = {}
    scanner = Scanner()

    decorated = load_decorated_planner(args.planner_decorated, heldout,
                                       exclusions, args.val_pct, scanner)
    new_planner: list[dict] = []
    new_origins = []
    new_entries = args.planner_new or [
        ROOT / "states" / "sft" / "planner_decode_new_v6_names",
        ROOT / "states" / "sft" / "planner_decode_new_v6b2_names",
    ]
    for entry in new_entries:
        entry = Path(entry)
        if entry.is_dir() or entry.name.endswith("_names"):
            folder = entry
            rows_path = entry / "rows.jsonl"
        elif entry.suffix == ".jsonl":
            folder = args.planner_new_dir or entry.parent
            rows_path = entry
        else:
            folder = entry
            rows_path = entry / "rows.jsonl"
        if not rows_path.is_file():
            print(f"warning: no new planner rows at {rows_path}; skipping")
            continue
        folder_name = folder.name
        origin = (folder_name[:-len("_names")]
                  if folder_name.endswith("_names") else folder_name)
        if origin == "planner_decode_new_v6":
            origin = "planner_decode_new_v6"
        new_origins.append(origin)
        new_planner.extend(load_new_planner(
            rows_path, folder, heldout, exclusions, args.val_pct,
            switch_cache, scanner, origin=origin))
    acting_other = load_battle_executor(args.mix_v5, heldout, exclusions)
    battle = [r for r in acting_other if r["source"] == "battle"]
    executor = [r for r in acting_other if r["source"] == "executor"]
    decode_pool = load_decode_bank(args.decode_bank, heldout, exclusions,
                                   args.val_pct, scanner)

    planner_all = decorated + new_planner
    before_counts = {
        "planner_decorated": len(decorated),
        "planner_new": len(new_planner),
        "battle": len(battle),
        "executor": len(executor),
        "decode_bank": len(decode_pool),
    }
    planner_nonquest = sum(1 for r in planner_all if not r["quest"])
    planner_decorated_quest = sum(
        1 for r in planner_all if not is_new_origin(r["origin"])
        and r["quest"])
    planner_all, quest_stats = cap_quest_rows(planner_all,
                                               args.quest_max_share)
    decode_rows, decode_stats = equal_decode_shares(
        decode_pool, args.decode_bank_per_kind)
    decode_split_map, decode_val_stats = decode_val_min(
        decode_rows, args.val_min_decode_bank, "decode-bank-val")
    # if v6a includes decode bank, the planner share scope sees those rows too
    include_decode_in_a = bool(args.v6a_include_decode_bank)
    # resolve splits for all rows now
    for row in planner_all:
        if row["meta"]["split"] not in ("train", "val"):
            raise SystemExit(f"bad planner split {row['meta']['split']}")
    for row in decode_rows:
        row["meta"]["split"] = decode_split_map.get(
            row["id"], row["extra"].get("split", "train"))
        row["extra"]["split"] = row["meta"]["split"]
    # planner share cap: the shared selection is computed on v6b's row set
    # (acting rows + v6b decode bank when scope=all) so both arms have
    # identical planner rows; v6a simply drops decode rows afterwards.
    if args.planner_share_scope == "acting":
        other_count = len(battle) + len(executor)
    else:
        other_count = len(battle) + len(executor) + len(decode_rows)
    planner_all, planner_stats = cap_planner_share(
        planner_all, other_count, args.planner_share)

    shared_rows = planner_all + battle + executor + decode_rows
    switch_groups = check_switch_consistency(shared_rows,
                                              args.allow_mixed_switches)

    # verify no split leakage before writing
    leaks = []
    for key in sorted({(r["source"], r["seed"]) for r in shared_rows}):
        splits = {r["meta"]["split"] for r in shared_rows
                  if (r["source"], r["seed"]) == key}
        if len(splits) > 1:
            leaks.append(key)
    if leaks:
        raise SystemExit(f"split leakage for (source, seed): {leaks[:10]}")
    decode_ids = [r["id"] for r in decode_rows]
    if len(decode_ids) != len(set(decode_ids)):
        raise SystemExit("duplicate decode-bank scenario ids in the mix")

    tokenizer_info = None
    if not args.no_tokens:
        tokenizer_info = load_tokenizer(args.tokenizer, args.hf_home, False)

    shared_stats = {
        "val_min_decode_bank": decode_val_stats,
        "planner_nonquest": planner_nonquest,
        "planner_decorated_quest": planner_decorated_quest,
        "battle_count": len(battle),
        "executor_count": len(executor),
    }
    out_a = args.out_root / args.name_a
    out_b = args.out_root / args.name_b
    stats_b = build_arm(out_b, "b", shared_rows, True, tokenizer_info, args,
                        shared_stats, exclusions, heldout_status, decode_stats,
                        quest_stats, planner_stats, switch_groups)
    stats_a = build_arm(out_a, "a", shared_rows, include_decode_in_a,
                        tokenizer_info, args, shared_stats, exclusions,
                        heldout_status, decode_stats, quest_stats,
                        planner_stats, switch_groups,
                        aux_token_avgs=stats_b.get("token_avgs"))
    print(f"built {out_a} and {out_b}")
    print(f"  v6a: {stats_a['rows']} rows ({stats_a['train']} train, "
          f"{stats_a['val']} val), {stats_a['train_tokens_per_epoch']:,} "
          f"tokens/epoch; prompt_v6a differs from v6b on "
          f"{stats_a['prompt_a_differs_rows']} planner rows "
          f"({stats_a['prompt_a_differs_unique_prompts']} unique prompts)")
    print(f"  v6b: {stats_b['rows']} rows ({stats_b['train']} train, "
          f"{stats_b['val']} val), {stats_b['train_tokens_per_epoch']:,} "
          f"tokens/epoch")
    print(f"  inputs before caps/filters: {before_counts}")
    if new_origins:
        print(f"  new planner origins: {new_origins}")
    print(f"  exclusions: {dict(sorted(exclusions.items()))}")
    print(f"  quest cap: {quest_stats['before']} -> {quest_stats['after']} "
          f"({quest_stats['share_after']:.1%} of planner)")
    print(f"  planner cap: {planner_stats['before']} -> "
          f"{planner_stats['after']} ({planner_stats['share_after']:.1%} of "
          "acting)")
    print(f"  decode bank equal shares: {decode_stats['after']} rows = "
          f"{decode_stats['per_kind']} x {decode_stats['kinds']} kinds "
          f"(from {decode_stats['before']})")
    if len(switch_groups) > 1:
        print("  WARNING: mixed prompt switches among acting rows: "
              + "; ".join(f"{settings_label(dict(zip(SWITCH_KEYS, k)))} "
                          f"{v}" for k, v in switch_groups.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
