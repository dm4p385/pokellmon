#!/usr/bin/env python3
"""Human-friendly HTML viewer for planner training examples.

Reads decision rows from ``states/sft/planner/worlds/*.jsonl`` (``*.tmp``
files are ignored) and writes one self-contained HTML page with inline CSS
and JS: no external requests, fonts or CDNs.

Usage::

    .venv/bin/python spike/sft_viewer.py [--all] [--limit N] [--out PATH]
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLDS_DIR = os.path.join(ROOT, "states", "sft", "planner", "worlds")
DEFAULT_OUT = os.path.join(ROOT, "states", "sft", "planner", "viewer.html")
DEFAULT_LIMIT = 60
SAMPLE_SEED = 20261208

SECTION_RE = re.compile(r"^== (.+?) ==$", re.M)
MAP_POS_RE = re.compile(r"^map (.+) pos \((-?\d+), (-?\d+)\) seen (\d+)%$")
MAP_ROW_RE = re.compile(r"^\s*(-?\d+)\s+((?:\S+\s*)+)$")
COORD_RE = re.compile(r"\((-?\d+),\s*(-?\d+)\)")
CALL_RE = re.compile(r"\b(note|set_objective|set_target)\(")
TARGET_RE = re.compile(r"set_target\(([^)]*)\)")

CHECK_KINDS = (
    "unseen area north",
    "unseen area south",
    "unseen area east",
    "unseen area west",
    "person",
    "door",
    "sign",
    "edge",
    "npc",
    "item",
    "heal",
    "warp",
)
CHECK_KIND_RE = re.compile(
    r"^(" + "|".join(re.escape(k) for k in sorted(CHECK_KINDS, key=len, reverse=True)) + r")\b"
)

CELL_CLASS = {
    ".": "walk",
    "#": "block",
    "G": "grass",
    "W": "water",
    "I": "ice",
    "D": "door",
    "N": "person",
    "S": "sign",
    "P": "player",
    "*": "stood",
    "?": "unseen",
}
CELL_NAME = {
    "P": "you",
    ".": "walk",
    "#": "block",
    "G": "grass",
    "W": "water",
    "I": "ice",
    "D": "door / warp",
    "N": "person",
    "S": "sign",
    "*": "stood 3+",
    "?": "unseen",
}


# ---------------------------------------------------------------------------
# small helpers


def esc(value) -> str:
    """HTML-escape any value (attributes included)."""
    return html.escape("" if value is None else str(value), quote=True)


def fmt_num(value) -> str:
    """Compact number formatting: 5, 2.33, -19.5."""
    if value is None:
        return "\u2013"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == int(number):
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def clean_text(value) -> str:
    return (value or "").replace("\r\n", "\n").replace("\r", "\n").strip()


# ---------------------------------------------------------------------------
# reading the world files


def read_decisions():
    """Return (decision rows sorted by world/step, world file count, errors)."""
    decisions = []
    errors = []
    files = sorted(glob.glob(os.path.join(WORLDS_DIR, "*.jsonl")))
    for path in files:
        name = os.path.basename(path)
        try:
            handle = open(path, encoding="utf-8", errors="replace")
        except OSError as exc:  # file vanished while we were reading
            errors.append((name, 0, f"cannot open: {exc}"))
            continue
        with handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append((name, lineno, f"bad JSON: {exc.msg}"))
                    continue
                if not isinstance(row, dict):
                    errors.append((name, lineno, "not a JSON object"))
                    continue
                if row.get("kind") == "decision":
                    row["_file"] = name
                    decisions.append(row)
    # The stored acceptable lists are the rule at record time; show the
    # current veto and outcome credit (gen_sft_planner.load).
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen_sft_planner
    from pathlib import Path
    current = {(d["seed"], d["step"]): d
               for d in gen_sft_planner.load(Path(WORLDS_DIR))[0]}
    for row in decisions:
        now = current.get((row.get("seed"), row.get("step")), {})
        row.update({key: now[key] for key in
                    ("acceptable", "allowed", "kept", "credited") if key in now})
    decisions.sort(
        key=lambda r: (r.get("seed") or 0, r.get("step") or 0, r.get("_file") or "")
    )
    return decisions, len(files), errors


# ---------------------------------------------------------------------------
# parsing the prompt


def parse_sections(prompt):
    """Split a prompt into {section heading: body}."""
    prompt = prompt or ""
    sections = {}
    matches = list(SECTION_RE.finditer(prompt))
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(prompt)
        sections[match.group(1).strip()] = prompt[start:end].strip()
    return sections


def parse_checklist(text):
    """Parse CHECKLIST lines into entries with label, kind, description, coords."""
    entries = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        label = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""
        match = CHECK_KIND_RE.match(rest)
        if match:
            kind = match.group(1)
            desc = rest[match.end():].strip()
        else:
            kind = ""
            desc = rest
        coord = COORD_RE.search(rest)
        entries.append(
            {
                "label": label,
                "kind": kind,
                "desc": desc,
                "x": int(coord.group(1)) if coord else None,
                "y": int(coord.group(2)) if coord else None,
                "raw": line,
            }
        )
    return entries


def parse_map(situation):
    """Parse the ASCII map out of the SITUATION section."""
    data = {
        "name": None,
        "px": None,
        "py": None,
        "seen": None,
        "rows": [],
        "legend": {},
        "exits": "",
    }
    lines = (situation or "").splitlines()
    i = 0
    while i < len(lines):
        match = MAP_POS_RE.match(lines[i].strip())
        if not match:
            i += 1
            continue
        data["name"] = match.group(1).strip()
        data["px"] = int(match.group(2))
        data["py"] = int(match.group(3))
        data["seen"] = int(match.group(4))
        j = i + 1
        while j < len(lines):
            line = lines[j]
            row_match = MAP_ROW_RE.match(line)
            if row_match:
                cells = row_match.group(2).split()
                # single-character cells, but not the all-digit column header
                if all(len(cell) == 1 for cell in cells) and not all(
                    cell.isdigit() for cell in cells
                ):
                    data["rows"].append((int(row_match.group(1)), cells))
                    j += 1
                    continue
            stripped = line.strip()
            if not stripped or re.match(r"^\d+(\s+\d+)*$", stripped):
                # blank line or the column-digit header row
                j += 1
                continue
            if stripped.startswith("P you"):
                for chunk in re.split(r"\s{2,}", stripped):
                    bits = chunk.split(None, 1)
                    if len(bits) == 2:
                        data["legend"].setdefault(bits[0], bits[1])
            elif stripped.startswith("exits:"):
                data["exits"] = stripped[len("exits:"):].strip()
            else:
                break
            j += 1
        i = j

    # The header row only shows the last digit of x, so derive the x origin
    # from the player marker instead: x0 = px - column of "P" (or "*").
    x0 = 0
    if data["rows"] and data["px"] is not None:
        for y, cells in data["rows"]:
            if y == data["py"]:
                for marker in ("P", "*"):
                    if marker in cells:
                        x0 = data["px"] - cells.index(marker)
                        break
                break
    data["x0"] = x0
    data["width"] = max((len(cells) for _, cells in data["rows"]), default=0)
    data["ymin"] = min((y for y, _ in data["rows"]), default=0)
    data["ymax"] = max((y for y, _ in data["rows"]), default=-1)
    return data


def parse_targets(raw):
    """All labels in the last set_target(...) call."""
    matches = TARGET_RE.findall(raw or "")
    if not matches:
        return []
    args = matches[-1]
    labels = re.findall(r'"([^"]+)"', args)
    if not labels:
        labels = re.findall(r"'([^']+)'", args)
    if not labels:
        labels = [part.strip().strip("\"'") for part in args.split(",") if part.strip()]
    return labels


def _match_paren(text, open_idx):
    """Index of the ')' matching text[open_idx] == '(', quote-aware."""
    depth = 0
    quote = None
    i = open_idx
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(text) - 1


def annotate_reply(raw):
    """Split the teacher reply into lines of {text, class} segments."""
    lines = []
    for line in clean_text(raw).split("\n"):
        line = line.rstrip()
        if not line.strip():
            continue
        segs = []
        pos = 0
        while True:
            match = CALL_RE.search(line, pos)
            if not match:
                break
            if match.start() > pos:
                segs.append({"t": line[pos:match.start()], "c": "plain"})
            end = _match_paren(line, match.end() - 1)
            segs.append({"t": line[match.start():end + 1], "c": match.group(1)})
            pos = end + 1
        if pos < len(line):
            segs.append({"t": line[pos:], "c": "plain"})
        lines.append(segs)
    return lines


# ---------------------------------------------------------------------------
# selecting examples


def separates(row):
    """True when the answer key actually tells the labels apart."""
    key = row.get("key") or {}
    if not key:
        return False
    values = [
        entry.get("value")
        for entry in key.values()
        if isinstance(entry, dict) and entry.get("value") is not None
    ]
    if len(set(values)) <= 1:
        return False
    return set(row.get("allowed") or []) != set(row.get("acceptable") or [])


def sample_evenly(rows, limit):
    """Round-robin across worlds, shuffled inside each world with a fixed seed."""
    by_world = defaultdict(list)
    for row in rows:
        by_world[row.get("seed")].append(row)
    worlds = sorted(by_world, key=lambda w: (w is None, w if w is not None else 0))
    rng = random.Random(SAMPLE_SEED)
    for world in worlds:
        rng.shuffle(by_world[world])
    picked = []
    depth = 0
    while limit is None or len(picked) < limit:
        added = False
        for world in worlds:
            if depth < len(by_world[world]):
                picked.append(by_world[world][depth])
                added = True
                if limit is not None and len(picked) >= limit:
                    break
        if not added:
            break
        depth += 1
    picked.sort(key=lambda r: (r.get("seed") or 0, r.get("step") or 0))
    return picked


# ---------------------------------------------------------------------------
# building one example


def build_choices(row, checklist_by_label):
    key = row.get("key") or {}
    allowed = list(row.get("allowed") or [])
    acceptable = set(row.get("acceptable") or [])
    unsupported = set(row.get("unsupported") or [])
    quest = row.get("quest_scores") or {}
    targets = parse_targets(row.get("raw"))

    labels = []
    for label in allowed + list(key.keys()):
        if label not in labels:
            labels.append(label)

    choices = []
    for label in labels:
        entry = checklist_by_label.get(label) or {}
        value_entry = key.get(label) or {}
        if not isinstance(value_entry, dict):
            value_entry = {}
        value = value_entry.get("value")
        paths = value_entry.get("paths") or []
        paths = [p for p in paths if isinstance(p, list)]
        reason = value_entry.get("unsupported")
        choices.append(
            {
                "label": label,
                "kind": entry.get("kind", ""),
                "desc": entry.get("desc", ""),
                "value": value,
                "blackout": value_entry.get("blackout"),
                "draws": value_entry.get("draws") or [],
                "paths": paths,
                "reason": reason,
                "quest": quest.get(label),
                "acceptable": label in acceptable,
                "unsupported": bool(
                    label in unsupported or reason is not None or (label in key and value is None)
                ),
                "in_allowed": label in allowed,
                "rank": targets.index(label) + 1 if label in targets else 0,
            }
        )
    choices.sort(
        key=lambda c: (
            c["value"] is None,
            -(c["value"] if c["value"] is not None else 0),
            not c["acceptable"],
            c["label"],
        )
    )
    return choices, targets


def build_example(row, index):
    prompt = row.get("prompt") or ""
    sections = parse_sections(prompt)
    checklist = parse_checklist(sections.get("CHECKLIST", ""))
    checklist_by_label = {entry["label"]: entry for entry in checklist}
    game_map = parse_map(sections.get("SITUATION", ""))
    choices, targets = build_choices(row, checklist_by_label)
    acceptable = set(row.get("acceptable") or [])

    seed = row.get("seed")
    step = row.get("step")
    map_name = row.get("map") or game_map["name"] or "?"
    trigger = row.get("trigger") or "?"
    return {
        "index": index,
        "seed": seed,
        "battle_gates": row.get("battle_gates") is True,
        "step": step,
        "map": map_name,
        "trigger": trigger,
        "prompt": prompt,
        "goal": sections.get("GOAL", ""),
        "clues": sections.get("CLUES", ""),
        "text_read": sections.get("TEXT READ", ""),
        "notes": sections.get("NOTES", ""),
        "checklist": checklist,
        "map_data": game_map,
        "choices": choices,
        "targets": targets,
        "reply": annotate_reply(row.get("raw")),
        "partial": any(t not in acceptable for t in targets[1:]),
        "title": f"{seed} \u00b7 step {step} \u00b7 {map_name}",
        "kept": row.get("kept"),
    }


# ---------------------------------------------------------------------------
# rendering one card


def render_map(example):
    game_map = example["map_data"]
    checklist = example["checklist"]
    targets = example["targets"]
    if not game_map["rows"]:
        return '<p class="muted">No map in this prompt.</p>'

    by_coord = defaultdict(list)
    for entry in checklist:
        if entry["x"] is not None and entry["y"] is not None:
            by_coord[(entry["x"], entry["y"])].append(entry["label"])

    targets_at = defaultdict(list)
    for rank, label in enumerate(targets, 1):
        for entry in checklist:
            if entry["label"] == label and entry["x"] is not None:
                targets_at[(entry["x"], entry["y"])].append(rank)

    x0 = game_map["x0"]
    ymin, ymax = game_map["ymin"], game_map["ymax"]
    width = game_map["width"]
    rowmap = {y: cells for y, cells in game_map["rows"]}
    present = {cell for cells in rowmap.values() for cell in cells}
    offgrid = []

    head_cells = "".join(
        f'<th class="axis">{x0 + i}</th>' for i in range(width)
    )
    body_rows = []
    for y in range(ymin, ymax + 1):
        cells = rowmap.get(y, [])
        tds = []
        for i in range(width):
            x = x0 + i
            sym = cells[i] if i < len(cells) else " "
            cls = CELL_CLASS.get(sym, "void")
            labels = by_coord.get((x, y), [])
            ranks = targets_at.get((x, y), [])
            inner = ""
            if labels:
                inner += f'<span class="lbl">{esc("/".join(labels))}</span>'
            if ranks:
                inner += f'<span class="tgt">{esc("".join(str(r) for r in ranks))}</span>'
            tds.append(f'<td class="cell c-{cls}" title="({x}, {y})">{inner}</td>')
        body_rows.append(
            f'<tr><th class="axis">{y}</th>{"".join(tds)}</tr>'
        )

    # markers whose coordinates fall outside the drawn grid
    for (x, y), labels in sorted(by_coord.items()):
        if not (x0 <= x < x0 + width and ymin <= y <= ymax):
            offgrid.append(f"{'/'.join(labels)} ({x}, {y})")

    legend_order = ["P", ".", "#", "G", "W", "I", "D", "N", "S", "*", "?"]
    legend = []
    for sym in legend_order:
        if sym not in present and sym != "P":
            continue
        name = game_map["legend"].get(sym) or CELL_NAME.get(sym, sym)
        legend.append(
            f'<span class="lg"><i class="sw c-{CELL_CLASS.get(sym, "void")}"></i>{esc(name)}</span>'
        )

    info = (
        f'map <b>{esc(game_map["name"] or example["map"])}</b>'
        f' \u00b7 pos ({game_map["px"]}, {game_map["py"]})'
        f' \u00b7 seen {game_map["seen"]}%'
    )
    exits = (
        f'<div class="mapinfo small">exits: {esc(game_map["exits"])}</div>'
        if game_map["exits"]
        else ""
    )
    offgrid_html = (
        f'<div class="mapinfo small">off the grid: {esc(", ".join(offgrid))}</div>'
        if offgrid
        else ""
    )

    target_line = ""
    if targets:
        bits = []
        for rank, label in enumerate(targets, 1):
            bits.append(
                f'<span class="tbadge">{rank}</span> <span class="tname">{esc(label)}</span>'
            )
        target_line = (
            '<div class="tline"><span class="muted">teacher:</span> '
            + ' <span class="arrow">\u2192</span> '.join(bits)
            + "</div>"
        )

    return (
        f'<div class="mapinfo">{info}</div>'
        f"{exits}"
        f'<div class="mapblock">'
        f'<table class="map"><thead><tr><th class="axis"></th>{head_cells}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table>'
        f'<div class="mapside"><div class="legend">{"".join(legend)}</div>{offgrid_html}{target_line}</div>'
        f"</div>"
    )


def render_choices(example):
    rows = []
    for choice in example["choices"]:
        value = choice["value"]
        pct = 0.0
        if value is not None:
            pct = max(0.0, min(1.0, (value + 1.0) / 6.0)) * 100.0
            if value < 0:
                pct = max(pct, 2.0)  # keep a visible red stub
        if value is not None and value < 0:
            fill = "bad"
        elif choice["acceptable"]:
            fill = "good"
        else:
            fill = "mid"

        tags = []
        if choice["rank"]:
            tags.append(f'<span class="tag teacher">teacher #{choice["rank"]}</span>')
        if choice["acceptable"]:
            tags.append('<span class="tag good">acceptable</span>')
        if choice["unsupported"]:
            tags.append('<span class="tag">unsupported</span>')
        if not choice["in_allowed"]:
            tags.append('<span class="tag">not in allowed</span>')
        if choice["blackout"]:
            tags.append(
                f'<span class="tag bad">blackout {esc(fmt_num(choice["blackout"]))}</span>'
            )

        value_text = fmt_num(value) if value is not None else "unsupported"
        quest_text = fmt_num(choice["quest"])
        kind = choice["kind"] or "?"
        desc = choice["desc"]
        desc_html = f' <span class="desc">{esc(desc)}</span>' if desc else ""
        flags_html = "".join(tags) or '<span class="muted">\u2013</span>'

        path_rows = []
        if choice["paths"]:
            for i, path in enumerate(choice["paths"], 1):
                draw = choice["draws"][i - 1] if i - 1 < len(choice["draws"]) else None
                chips = ' <span class="arrow">\u2192</span> '.join(
                    f'<span class="pchip">{esc(step)}</span>' for step in path
                )
                draw_txt = f" \u00b7 draw {esc(fmt_num(draw))}" if draw is not None else ""
                path_rows.append(
                    f'<div class="path"><span class="pnum">lookahead {i}{draw_txt}</span> {chips}</div>'
                )
        else:
            path_rows.append(
                f'<div class="muted">{esc(choice["reason"] or "no lookahead paths recorded")}</div>'
            )

        rows.append(
            f'<tr class="choice">'
            f'<td class="tcell"><span class="tlabel">{esc(choice["label"])}</span><br>'
            f'<button type="button" class="pathbtn">paths \u25b8</button></td>'
            f'<td class="kcell"><span class="kind">{esc(kind)}</span>{desc_html}</td>'
            f'<td class="barcell"><div class="bar" title="key value {esc(value_text)}">'
            f'<div class="fill {fill}" style="width:{pct:.1f}%"></div></div></td>'
            f'<td class="num">{esc(value_text)}</td>'
            f'<td class="num">{esc(quest_text)}</td>'
            f'<td class="flagcell">{flags_html}</td>'
            f"</tr>"
            f'<tr class="detail" hidden><td colspan="6">{"".join(path_rows)}</td></tr>'
        )
    if not rows:
        return '<p class="muted">No scored labels for this decision.</p>'
    return (
        '<table class="choices"><thead><tr>'
        "<th>Target</th><th>Kind / description</th><th>Key value</th>"
        "<th>Value</th><th>Quest</th><th>Flags</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def render_reply(example):
    lines = []
    for segs in example["reply"]:
        parts = []
        for seg in segs:
            if seg["c"] == "plain":
                parts.append(esc(seg["t"]))
            else:
                parts.append(f'<span class="seg seg-{esc(seg["c"])}">{esc(seg["t"])}</span>')
        lines.append(f'<div class="rline">{"".join(parts)}</div>')
    if not lines:
        return '<p class="muted">No reply recorded.</p>'
    return f'<div class="reply">{"".join(lines)}</div>'


def render_panel(title, body):
    body = clean_text(body)
    if not body or body in ("- none yet", "none yet"):
        return ""
    return (
        f'<section class="panel"><h4>{esc(title)}</h4>'
        f'<div class="body">{esc(body)}</div></section>'
    )


def render_panels(example):
    panels = [
        render_panel("Objective / goal", example["goal"]),
        render_panel("Clues", example["clues"]),
        render_panel("Text read", example["text_read"]),
        render_panel("Notes", example["notes"]),
    ]
    panels = [p for p in panels if p]
    if not panels:
        return ""
    return f'<div class="panels">{"".join(panels)}</div>'


def render_card(example):
    gates = "yes" if example["battle_gates"] else "no"
    chips = [
        ("world", example["seed"]),
        ("battle gates", gates),
        ("step", example["step"]),
        ("map", example["map"]),
        ("trigger", example["trigger"]),
    ]
    chip_html = "".join(
        f'<span class="chip">{esc(name)} <b>{esc(value)}</b></span>' for name, value in chips
    )
    prompt_box = (
        '<details class="promptbox"><summary>Full prompt the model saw</summary>'
        f'<pre>{esc(example["prompt"])}</pre></details>'
    )
    partial = "1" if example["partial"] else "0"
    return (
        f'<article class="card" data-partial="{partial}" data-title="{esc(example["title"])}">'
        f'<div class="meta">{chip_html}</div>'
        f'<h3>Map</h3>{render_map(example)}'
        f'<h3>Choices</h3>{render_choices(example)}'
        f'<h3>Teacher\u2019s reply</h3>{render_reply(example)}'
        f"{render_panels(example)}"
        f"{prompt_box}"
        f"</article>"
    )


# ---------------------------------------------------------------------------
# page shell

CSS = """
:root {
  color-scheme: light dark;
  --bg: #f4f6f9;
  --card: #ffffff;
  --fg: #1b2430;
  --muted: #5d6b7a;
  --line: #d9e0e8;
  --soft: #eef2f6;
  --accent: #2563eb;
  --good: #1f9d55;
  --mid: #8a97a6;
  --bad: #d64545;
  --note: #f6d77e;
  --objective: #a9cbf7;
  --target: #a8dfb4;
  --shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 10px 26px rgba(16, 24, 40, .06);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f141a;
    --card: #171e26;
    --fg: #e6ebf1;
    --muted: #98a5b3;
    --line: #2a3440;
    --soft: #1f2833;
    --accent: #6ea0ff;
    --good: #45c07b;
    --mid: #77828f;
    --bad: #ff6b6b;
    --note: #6d5316;
    --objective: #1f4a7c;
    --target: #1d6238;
    --shadow: none;
  }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 15px;
  line-height: 1.45;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 26px 22px 70px; }
header h1 { margin: 0 0 6px; font-size: 27px; letter-spacing: -.01em; }
.counts { color: var(--muted); font-size: 14px; margin-bottom: 12px; }
.counts b { color: var(--fg); }
.explain { max-width: 930px; margin: 0; font-size: 14.5px; line-height: 1.55; }
.explain b { font-weight: 600; }
.controls {
  position: sticky; top: 0; z-index: 10;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  padding: 12px 0; margin: 18px 0 6px;
  background: var(--bg); border-bottom: 1px solid var(--line);
}
button, select {
  font: inherit; font-size: 13px; color: var(--fg); background: var(--card);
  border: 1px solid var(--line); border-radius: 8px; padding: 6px 11px; cursor: pointer;
}
button:hover, select:hover { border-color: var(--accent); }
select { max-width: 320px; }
#counter { min-width: 70px; text-align: center; color: var(--muted); font-variant-numeric: tabular-nums; }
.check { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); cursor: pointer; user-select: none; }
.check input { accent-color: var(--accent); }
.muted { color: var(--muted); }
.small { font-size: 11.5px; }
.card {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 18px 20px 20px; margin: 18px 0; box-shadow: var(--shadow);
}
.card h3 {
  font-size: 11.5px; text-transform: uppercase; letter-spacing: .07em;
  color: var(--muted); margin: 20px 0 8px; font-weight: 600;
}
.card h3:first-of-type { margin-top: 4px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 4px; }
.chip { font-size: 12px; background: var(--soft); border-radius: 999px; padding: 3px 9px; color: var(--muted); }
.chip b { color: var(--fg); font-weight: 600; }
.mapinfo { font-size: 12.5px; color: var(--muted); margin-bottom: 6px; }
.mapinfo b { color: var(--fg); }
.mapblock { display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start; }
.map { border-collapse: separate; border-spacing: 1px; }
.map .axis {
  font-size: 9.5px; color: var(--muted); text-align: center;
  min-width: 16px; height: 14px; font-weight: 500; font-variant-numeric: tabular-nums;
}
.map .cell { width: 24px; height: 24px; border-radius: 3px; position: relative; padding: 0; }
.map .cell .lbl {
  position: absolute; top: 0; left: 1px; font-size: 8px; line-height: 10px;
  font-weight: 700; color: #fff; background: rgba(0, 0, 0, .58);
  border-radius: 2px; padding: 0 2px; white-space: nowrap;
}
.map .cell .tgt {
  position: absolute; bottom: 0; right: 0; width: 10px; height: 10px;
  font-size: 8px; line-height: 10px; font-weight: 700; text-align: center;
  color: #fff; background: #d81b60; border-radius: 50%;
}
.mapside { min-width: 190px; flex: 1 1 220px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 12px; font-size: 11px; color: var(--muted); }
.legend .lg { display: flex; align-items: center; gap: 4px; }
.sw { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.tline { margin-top: 8px; font-size: 12px; color: var(--muted); }
.tbadge {
  display: inline-block; width: 16px; height: 16px; line-height: 16px;
  text-align: center; border-radius: 50%; background: #d81b60; color: #fff;
  font-size: 10px; font-weight: 700;
}
.tname { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: var(--fg); font-size: 12px; }
.arrow { color: var(--muted); }
.c-void { background: transparent; }
.c-walk { background: #e7edf3; }
.c-block { background: #55606e; }
.c-grass { background: #6fbf63; }
.c-water { background: #58a6e8; }
.c-ice { background: #9ed7e6; }
.c-door { background: #c98a3c; }
.c-person { background: #a46fd4; }
.c-sign { background: #d9b93c; }
.c-player { background: #e05252; }
.c-stood { background: #ef9f4e; }
.c-unseen { background: repeating-linear-gradient(45deg, #b9c2cc 0 3px, #ccd3da 3px 6px); }
.c-other { background: #b06f9a; }
.choices { width: 100%; border-collapse: collapse; font-size: 13px; }
.choices th {
  text-align: left; font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em;
  color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--line); padding: 6px 7px;
}
.choices td { border-bottom: 1px solid var(--line); padding: 6px 7px; vertical-align: middle; }
.choices tr.detail td { background: var(--soft); border-bottom: 1px solid var(--line); }
.choices tr.detail[hidden] { display: none; }
.tcell { white-space: nowrap; }
.tlabel { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 700; font-size: 12.5px; }
.pathbtn { padding: 2px 7px; font-size: 10.5px; margin-top: 3px; color: var(--muted); }
.kcell { min-width: 150px; }
.kind { font-weight: 600; }
.desc { color: var(--muted); }
.barcell { width: 16%; min-width: 90px; }
.bar { height: 8px; border-radius: 4px; background: var(--soft); overflow: hidden; }
.bar .fill { height: 100%; border-radius: 4px; }
.fill.good { background: var(--good); }
.fill.mid { background: var(--mid); }
.fill.bad { background: var(--bad); }
.num { font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.flagcell { min-width: 110px; }
.tag {
  display: inline-block; font-size: 9.5px; line-height: 1.5; padding: 1px 6px;
  border-radius: 999px; border: 1px solid var(--line); color: var(--muted);
  margin: 1px 3px 1px 0; white-space: nowrap;
}
.tag.good { color: var(--good); border-color: var(--good); }
.tag.bad { color: var(--bad); border-color: var(--bad); }
.tag.teacher { background: #d81b60; border-color: #d81b60; color: #fff; }
.path { margin: 3px 0; font-size: 12px; }
.pnum { color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: .04em; margin-right: 6px; }
.pchip {
  display: inline-block; border: 1px solid var(--line); border-radius: 5px;
  padding: 0 5px; background: var(--card);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px;
}
.reply {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12.5px; line-height: 1.6; background: var(--soft);
  border-radius: 10px; padding: 10px 12px; overflow-wrap: anywhere;
}
.rline + .rline { margin-top: 3px; }
.seg { border-radius: 3px; padding: 0 2px; }
.seg-note { background: var(--note); }
.seg-set_objective { background: var(--objective); }
.seg-set_target { background: var(--target); }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; margin-top: 14px; }
.panel { background: var(--soft); border-radius: 10px; padding: 10px 12px; min-width: 0; }
.panel h4 {
  margin: 0 0 6px; font-size: 10.5px; text-transform: uppercase; letter-spacing: .06em;
  color: var(--muted); font-weight: 600;
}
.panel .body { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12.5px; line-height: 1.5; }
.promptbox { margin-top: 16px; }
.promptbox summary { cursor: pointer; color: var(--muted); font-size: 12.5px; }
.promptbox summary:hover { color: var(--accent); }
.promptbox pre {
  white-space: pre-wrap; overflow-wrap: anywhere; margin: 8px 0 0;
  background: var(--soft); border-radius: 10px; padding: 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11.5px; line-height: 1.5;
}
.foot { margin-top: 28px; color: var(--muted); font-size: 12px; }
.foot code { font-size: 11.5px; }
@media (max-width: 720px) {
  .wrap { padding: 18px 12px 50px; }
  .card { padding: 14px; }
  .choices th:nth-child(3), .choices td:nth-child(3) { display: none; }
  .map .cell { width: 20px; height: 20px; }
}
"""

JS = """
(function () {
  var cards = Array.prototype.slice.call(document.querySelectorAll('.card'));
  var prev = document.getElementById('prev');
  var next = document.getElementById('next');
  var counter = document.getElementById('counter');
  var jump = document.getElementById('jump');
  var partial = document.getElementById('partial');
  var empty = document.getElementById('empty');
  var visible = [];
  var idx = 0;

  function rebuild() {
    visible = cards.filter(function (c) {
      return !partial.checked || c.dataset.partial === '1';
    });
    jump.textContent = '';
    visible.forEach(function (c, i) {
      var option = document.createElement('option');
      option.value = String(i);
      option.textContent = c.dataset.title;
      jump.appendChild(option);
    });
    empty.hidden = visible.length > 0;
    if (!visible.length) {
      cards.forEach(function (c) { c.hidden = true; });
      counter.textContent = '0 / 0';
      jump.disabled = true;
      return;
    }
    jump.disabled = false;
    idx = Math.min(idx, visible.length - 1);
    show(idx);
  }

  function show(i) {
    if (!visible.length) return;
    idx = (i + visible.length) % visible.length;
    cards.forEach(function (c) { c.hidden = true; });
    visible[idx].hidden = false;
    jump.value = String(idx);
    counter.textContent = (idx + 1) + ' / ' + visible.length;
  }

  prev.addEventListener('click', function () { show(idx - 1); });
  next.addEventListener('click', function () { show(idx + 1); });
  jump.addEventListener('change', function () { show(parseInt(jump.value, 10) || 0); });
  partial.addEventListener('change', function () { idx = 0; rebuild(); });

  document.addEventListener('keydown', function (e) {
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' ||
              t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); show(idx - 1); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); show(idx + 1); }
  });

  Array.prototype.forEach.call(document.querySelectorAll('.pathbtn'), function (btn) {
    btn.addEventListener('click', function () {
      var row = btn.closest('tr');
      var detail = row ? row.nextElementSibling : null;
      if (!detail || !detail.classList.contains('detail')) return;
      detail.hidden = !detail.hidden;
      btn.textContent = detail.hidden ? 'paths \\u25b8' : 'paths \\u25be';
    });
  });

  rebuild();
})();
"""


def render_page(examples, kept_total, file_count):
    cards = "\n".join(render_card(example) for example in examples)
    shown = len(examples)
    worlds = len({example["seed"] for example in examples})
    kept_word = "decision" if kept_total == 1 else "decisions"
    explanation = (
        "The teacher (DeepSeek) plays a generated world as the planner. At each decision it "
        "picks one to three targets. The answer key tries every target three planner calls "
        "ahead in the simulator and scores it: <b>5</b> = quest progress, <b>4</b> = item or "
        "party change, <b>3</b> = new map, <b>2</b> = new clue, <b>1</b> = new tiles, "
        "<b>0</b> = nothing, negative = blackout. Targets within <b>1.0</b> of the best are "
        "acceptable, and only examples whose first target is acceptable are kept."
    )
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Planner training examples</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n<div class=\"wrap\">\n"
        "<header>\n<h1>Planner training examples</h1>\n"
        f'<div class="counts"><b>{shown}</b> examples shown \u00b7 '
        f"<b>{worlds}</b> worlds \u00b7 <b>{kept_total}</b> kept {kept_word} in total</div>\n"
        f'<p class="explain">{explanation}</p>\n</header>\n'
        '<div class="controls">\n'
        '<button type="button" id="prev">\u2190 Prev</button>\n'
        '<span id="counter">0 / 0</span>\n'
        '<button type="button" id="next">Next \u2192</button>\n'
        '<select id="jump" aria-label="Jump to example"></select>\n'
        '<label class="check"><input type="checkbox" id="partial"> '
        "teacher\u2019s 2nd or 3rd target is not acceptable</label>\n"
        "</div>\n"
        '<p id="empty" class="muted" hidden>No examples match this filter.</p>\n'
        f'<main id="cards">\n{cards}\n</main>\n'
        f'<footer class="foot">Generated from <code>states/sft/planner/worlds/*.jsonl</code> '
        f"\u00b7 {file_count} world files \u00b7 everything is inlined, no network requests.</footer>\n"
        "</div>\n"
        f"<script>{JS}</script>\n</body>\n</html>\n"
    )


# ---------------------------------------------------------------------------
# main


def summary(examples, kept_total, errors, out):
    print(f"wrote {out}")
    worlds = len({example["seed"] for example in examples})
    print(f"cards: {len(examples)}  worlds: {worlds}  kept decisions: {kept_total}")
    if examples:
        example = examples[0]
        bits = []
        for choice in example["choices"]:
            value = fmt_num(choice["value"]) if choice["value"] is not None else "unsupported"
            marks = []
            if choice["acceptable"]:
                marks.append("acceptable")
            if choice["rank"]:
                marks.append(f"teacher #{choice['rank']}")
            if choice["unsupported"]:
                marks.append("unsupported")
            suffix = f" [{', '.join(marks)}]" if marks else ""
            bits.append(f"{choice['label']}={value}{suffix}")
        print(
            f"card 1: seed {example['seed']} step {example['step']} "
            f"{example['map']} ({example['trigger']})"
        )
        print("  choices: " + "; ".join(bits))
    if errors:
        print(f"unparsed rows: {len(errors)}", file=sys.stderr)
        for name, lineno, message in errors[:10]:
            print(f"  {name}:{lineno}: {message}", file=sys.stderr)
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more", file=sys.stderr)
    else:
        print("unparsed rows: none")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render planner training examples as one self-contained HTML page."
    )
    parser.add_argument("--all", action="store_true", help="include every kept decision")
    parser.add_argument("--limit", type=int, default=None, help="maximum examples to show")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output HTML path")
    args = parser.parse_args(argv)

    decisions, file_count, errors = read_decisions()
    kept = [row for row in decisions if row.get("kept")]
    pool = kept if args.all else [row for row in kept if separates(row)]
    limit = args.limit if args.limit is not None else (None if args.all else DEFAULT_LIMIT)
    selected = sample_evenly(pool, limit)
    examples = [build_example(row, index) for index, row in enumerate(selected)]

    out = os.path.abspath(os.path.expanduser(args.out))
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    page = render_page(examples, len(kept), file_count)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(page)

    # Sanity check what we just wrote: card count and a closed document.
    with open(out, encoding="utf-8") as handle:
        written = handle.read()
    card_count = written.count('<article class="card"')
    if card_count != len(examples):
        raise SystemExit(f"self-check failed: {card_count} cards in HTML, expected {len(examples)}")
    if not written.rstrip().endswith("</html>"):
        raise SystemExit("self-check failed: output does not close with </html>")
    print(f"self-check: {card_count} cards, document closes cleanly")

    summary(examples, len(kept), errors, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
