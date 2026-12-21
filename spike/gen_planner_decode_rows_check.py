#!/usr/bin/env python3
"""Offline checks for spike/gen_planner_decode_rows.py. Must print ALL PASS.

No network and no real SubQ call: a fake client responds with the decode
step object (or a valid label for none decisions).  Covers prefill/cleanup,
decode-truth validation, planner reply checks, acts-on-decode, seed guards,
selection balance/per-world cap/held-out exclusion, report outputs, an
end-to-end synthetic world, and the repair-drop path.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))
for _var in ("POKELLMON_TARGET_FIXES", "POKELLMON_FACTS_NOT_VERDICTS",
             "POKELLMON_SHOW_STATUS", "POKELLMON_SHOW_MOVE_TYPES",
             "POKELLMON_FIELD_ITEMS"):
    os.environ[_var] = "1"

import gen_planner_decode_rows as g  # noqa: E402
from pokellmon import decode_v2 as dv  # noqa: E402
from pokellmon.output import validate_planner_reply  # noqa: E402

checks: list[bool] = []


def ok(name: str, condition: bool, detail: str = "") -> None:
    checks.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {name}"
          + (f"  ({detail})" if detail and not condition else ""))


def pick_label(prompt: str) -> str:
    if "== REJECTED ==" in prompt:
        match = re.search(r"Valid targets now: ([^\n]+)", prompt)
        toks = re.findall(r"\b(?:[NSD]\d+|[XE][NSEW])\b",
                          match.group(1)) if match else []
        if toks:
            return toks[0]
    base = prompt.split("=== REPLY SO FAR")[0] if "=== REPLY SO FAR" in prompt \
        else prompt
    chk = g.checklist_map(base)
    for want in (lambda k: k.startswith("unseen"), lambda k: k == "door",
                 lambda k: k == "person", lambda k: k == "sign"):
        for label, (kind, line) in chk.items():
            if want(kind) and "done" not in line:
                return label
    return next(iter(chk), "D1")


class FakeClient:
    def __init__(self) -> None:
        self.stats: dict = {}
        self.calls = 0

    def reply(self, prompt: str) -> dict:
        self.calls += 1
        lines = re.findall(
            r"=== REPLY SO FAR \(prefilled\) ===\n(decode: .*)\n", prompt)
        line = lines[-1] if lines else g.NONE_DECODE
        base = prompt.split("=== REPLY SO FAR")[0]
        parsed = dv.parse(line)
        obj = parsed["object"] if parsed else "-"
        if parsed and parsed["verb"] != "none" and obj != "-" \
                and re.search(rf"(?<!\w){re.escape(obj)}(?!\w)", base):
            target = obj
        else:
            target = pick_label(prompt)
        return {"text": f"Now I will {target}.\nset_target(\"{target}\")",
                "transport": "fake", "model": "fake", "cached": False,
                "seconds": 0.01, "attempts": 1}


# 1. seeds and guards --------------------------------------------------------
ok("parse seeds", g.parse_seeds("7000-7002,7010") ==
   [7000, 7001, 7002, 7010])
for bad in (900000, 900099, 910000, 910499):
    try:
        g.validate_seeds([bad], out_dir=Path("/tmp/pdec_check_unused"))
    except SystemExit:
        ok(f"refuse eval seed {bad}", True)
    else:
        ok(f"refuse eval seed {bad}", False)
try:
    g.validate_seeds([5000], out_dir=Path("/tmp/pdec_check_unused"))
except SystemExit:
    ok("refuse earlier planner seed 5000", True)
else:
    ok("refuse earlier planner seed 5000", False)
ok("fresh seed 7000 not used by earlier sets",
   7000 not in g.used_planner_seeds(g.OUT))
ok("fresh seed 7001 accepted",
   g.validate_seeds([7001], out_dir=g.OUT) is None)

# 2. prefill, cleanup, reply checks -----------------------------------------
prompt = ("prompt_version 0.30\n\nYou plan.\n\n== CHECKLIST ==\n"
          "D1  door     (1, 1)\nN1  person   (2, 2)\n")
decode = ("decode: goal=deliver BLUE ORB to NIRA; need=-; "
          "step=talk N1; from=C1; closes=-")
req = g.prefill_request(prompt, decode)
ok("prefill keeps full prompt prefix", req.startswith(prompt))
ok("prefill carries decode line",
   "=== REPLY SO FAR (prefilled) ===\n" + decode in req)
cont = g.clean_continuation(
    "```\n" + decode + "\nNow I will talk.\nset_target(\"N1\")\n```")
ok("clean strips repeated decode and fences",
   cont == "Now I will talk.\nset_target(\"N1\")", repr(cont))
raw = g.combine_reply(decode, cont)
ok("combined reply starts with decode line",
   raw.startswith(decode + "\n") and raw.count(decode) == 1)
spec, err = validate_planner_reply(
    raw, points=[{"label": "N1", "kind": "npc", "tile": (2, 2)}])
ok("existing planner reply validator accepts decode-prefixed reply",
   err is None and spec is not None and spec["target"]["label"] == "N1",
   str(err))
ok("planner_grammar accepts decode-prefixed reply",
   g.planner_grammar(raw) == [])
ok("planner_grammar rejects missing set_target",
   bool(g.planner_grammar(decode + "\nJust prose.")))
ok("planner_grammar rejects decode-only",
   bool(g.planner_grammar(decode)))

# 3. truth validation -------------------------------------------------------
ok("none truth valid",
   g.validate_truth({"goal": "-", "need": "-", "verb": "none",
                     "object": "-", "from": "-", "closes": "-"}, prompt)[0])
good_truth = {"goal": "deliver BLUE ORB to NIRA", "need": "-", "verb": "talk",
              "object": "N1", "from": "C1", "closes": "-"}
prompt_clue = prompt + "\n== CLUES ==\nC1 [Here] person N1: \"Take it.\"\n"
ok("active truth valid",
   g.validate_truth(good_truth, prompt_clue)[0])
ok("reject object absent from prompt",
   not g.validate_truth({**good_truth, "object": "N9"}, prompt_clue)[0])
ok("reject from absent clue",
   not g.validate_truth({**good_truth, "from": "C9"}, prompt_clue)[0])
ok("reject closes without open quests",
   not g.validate_truth({**good_truth, "closes": "Q1"}, prompt_clue)[0])
ok("reject need restating step",
   not g.validate_truth({**good_truth, "need": "N1"}, prompt_clue)[0])
ok("reject action need",
   not g.validate_truth({**good_truth, "need": "talk to N1"}, prompt_clue)[0])
fake_game = SimpleNamespace(
    bag={"items": [{"name": "POTION", "quantity": 1}]},
    party=[{"hp": 10, "max_hp": 10}])
ok("reject need already in bag",
   not g.validate_truth({**good_truth, "need": "POTION"}, prompt_clue,
                        fake_game)[0])
ok("none line has exact format",
   g.truth_line({"goal": "-", "need": "-", "verb": "none", "object": "-",
                 "from": "-", "closes": "-"}) == g.NONE_DECODE)

# 3b. information rule: goal/need names must be in the prompt or mechanics ---
ok("name rule rejects hidden receiver name",
   g.name_rule_check({"goal": "bring STARDUST to BRYFY",
                      "need": "STARDUST"}, prompt_clue)[0] is False)
ok("name rule rejects hidden species/mon name",
   g.name_rule_check({"goal": "get past the blocker",
                      "need": "LONO's NATU"}, prompt_clue)[0] is False)
ok("name rule allows names in prompt",
   g.name_rule_check({"goal": "deliver BLUE ORB to NIRA",
                      "need": "BLUE ORB"},
                     prompt_clue + "\nBLUE ORB NIRA")[0] is True)
ok("name rule allows mechanics words",
   g.name_rule_check({"goal": "earn this gym's badge",
                      "need": "POKé BALL and POTION"},
                     prompt_clue)[0] is True)
history_prompt = ("== YOUR LAST PLANS ==\n"
                  "[step 1] You aimed to: \"decode: goal=-; ...\"\n"
                  "[step 2] You aimed to: \"plain line\"\n"
                  "[step 3] You aimed to: \"decode: goal=go; ...\"\n")
ok("history decode line counter",
   g.history_decode_line_count(history_prompt) == 2
   and g.history_decode_line_count(prompt) == 0)
ok("data switches are all on",
   all(g.DATA_SWITCHES.values()) and
   set(g.DATA_SWITCHES) == {"target_fixes", "facts_not_verdicts",
                            "show_status", "show_move_types", "field_items"})

# 4. acts on decode ---------------------------------------------------------
bundle = {
    "truth": good_truth,
    "ctx": {"scores": {"N1": -2.0, "D1": 0.0}, "stay": -1.0},
}
acts, why = g.reply_acts_on_decode(
    decode + "\nNow.\nset_target(\"N1\")", bundle, prompt_clue)
ok("target equals step object -> acts", acts is True and why == "equals_step",
   f"{acts} {why}")
acts, why = g.reply_acts_on_decode(
    decode + "\nNow.\nset_target(\"D1\")", bundle, prompt_clue)
ok("improving target -> valid step toward need",
   acts is True and why == "valid_step_toward_need", f"{acts} {why}")
acts, why = g.reply_acts_on_decode(
    decode + "\nNow.\nset_target(\"N9\")", bundle, prompt_clue)
ok("non-improving target -> ignores", acts is False, f"{acts} {why}")
none_bundle = {"truth": {"goal": "-", "need": "-", "verb": "none",
                         "object": "-", "from": "-", "closes": "-"}}
acts, why = g.reply_acts_on_decode(
    g.NONE_DECODE + "\nNow.\nset_target(\"D1\")", none_bundle, prompt)
ok("none decode keeps a valid explore reply", acts is None, f"{acts} {why}")

# 5. selection balance / cap / held-out ------------------------------------
records = []
for seed in range(10):
    for step in range(4):
        for kind in (0, 1, 4, 5, 8, 14, 17):
            records.append({
                "kind": "decision", "seed": seed, "step": step + kind * 100,
                "prompt": f"prompt-{seed}-{step}-{kind}",
                "decode_kind": kind, "kept": True,
            })
records.append({"kind": "decision", "seed": 99, "step": 1,
                "prompt": "held-out", "decode_kind": 9, "kept": True})
selected, stats = g.select_rows(records, 20)
ok("selection hits target", len(selected) == 20, str(len(selected)))
ok("selection none about 20%", stats["none_selected"] == 4,
   str(stats["none_selected"]))
ok("selection excludes held-out kind",
   all(r["decode_kind"] != 9 for r in selected))
ok("selection active kind cap <=20%",
   max(stats["kind_counts"].get(k, 0)
       for k in g.ACTIVE_KINDS if k in stats["kind_counts"])
   <= int(stats["active_selected"] * g.KIND_CAP_SHARE),
   str(stats["kind_counts"]))
ok("selection active kinds balanced",
   max(stats["kind_counts"].get(k, 0) for k in (1, 4, 5, 8, 14, 17))
   - min(stats["kind_counts"].get(k, 0) for k in (1, 4, 5, 8, 14, 17)) <= 1,
   str(stats["kind_counts"]))
ok("selection per-world cap",
   max(Counter(r["seed"] for r in selected).values()) <= g.PER_WORLD_CAP)
ok("selection dedupes prompts",
   len({r["prompt"] for r in selected}) == len(selected))
# An unreachable target stops at what the caps allow rather than exceeding them.
few = [r for r in records if r["decode_kind"] in (0, 1, 4, 5, 14, 17)]
sel_few, stats_few = g.select_rows(few, 60)
ok("selection stops at cap-limited count",
   0 < len(sel_few) < 60
   and max(v for k, v in stats_few["kind_counts"].items() if k != 0)
   <= int(stats_few["active_selected"] * g.KIND_CAP_SHARE) + 1,
   f"{len(sel_few)} {stats_few['kind_counts']}")

# 6. end-to-end synthetic world with fake SubQ ------------------------------
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "out"
    client = FakeClient()
    summary = g.play_seed(7001, client=client, out_dir=out / "worlds",
                          log=lambda _s: None, max_decisions=20)
    rows = [json.loads(line) for line in
            (out / "worlds" / "7001.jsonl").read_text().splitlines()]
    decisions = [r for r in rows if r["kind"] == "decision"]
    ok("fake world reaches decision cap",
       summary["stop"] == "decision cap" and len(decisions) == 20,
       f"{summary['stop']} {len(decisions)}")
    ok("fake world has kept active and none rows",
       any(r["kept"] and r["decode_kind"] != 0 for r in decisions)
       and any(r["kept"] and r["decode_kind"] == 0 for r in decisions),
       str(Counter(r["decode_kind"] for r in decisions if r["kept"])))
    active_kept = [r for r in decisions
                   if r["kept"] and r["decode_kind"] != 0]
    ok("kept decode lines parse and equal truth",
       all(dv.parse(r["decode"]) == r["decode_truth"]
           and r["decode"] == g.truth_line(r["decode_truth"])
           for r in decisions if r["kept"]))
    ok("kept replies start with their decode line and parse",
       all(r["raw"].startswith(r["decode"] + "\n")
           and g.planner_grammar(r["raw"]) == []
           for r in decisions if r["kept"]))
    ok("kept prompts re-render from pre-state",
       all(r["prompt_matches"] for r in decisions if r["kept"]))
    ok("active kept rows act on the decode",
       all(r["acts_on_decode"] is True for r in active_kept),
       str([(r["step"], r["act_reason"]) for r in active_kept]))
    ok("active kept objects are in the prompt and from is a clue or -",
       all(g.in_prompt_token(r["decode_truth"]["object"], r["prompt"])
           and (r["decode_truth"]["from"] == "-"
                or r["decode_truth"]["from"] in g.visible_clue_ids(r["prompt"]))
           for r in active_kept))
    ok("held-out kinds never assigned",
       all(r["decode_kind"] not in g.HELD_OUT_KINDS for r in decisions))
    ok("name rule holds on all decisions",
       all(r.get("name_rule_ok") is True for r in decisions))
    ok("every row records the all-on switches",
       all(r.get("switches") == g.DATA_SWITCHES for r in decisions),
       str(decisions[0].get("switches")))
    ok("every row records history decode line count",
       all(r.get("history_decode_lines")
           == g.history_decode_line_count(r["prompt"]) for r in decisions))
    ok("kept iff no drop reasons",
       all(bool(r["kept"]) == (not r["drop_reasons"]) for r in decisions))
    ok("seeds in fresh range",
       all(r["seed"] == 7001 for r in decisions))
    # Add synthetic worlds covering six active kinds for report selection.
    for idx in range(9):
        seed = 91000 + idx
        lines = []
        for kind in (0, 1, 4, 5, 8, 14, 17):
            line = g.NONE_DECODE if kind == 0 else (
                "decode: goal=find someone; need=-; step=go D1; from=C1; "
                "closes=-")
            lines.append({
                "kind": "decision", "seed": seed, "step": kind,
                "prompt": f"synthetic-{seed}-{kind}",
                "raw": line + "\nNow.\nset_target(\"D1\")",
                "planner_reply": "Now.\nset_target(\"D1\")",
                "decode": line,
                "decode_truth": (
                    {"goal": "-", "need": "-", "verb": "none",
                     "object": "-", "from": "-", "closes": "-"} if kind == 0
                    else {"goal": "find someone", "need": "-", "verb": "go",
                          "object": "D1", "from": "C1", "closes": "-"}),
                "decode_kind": kind,
                "decode_kind_name": g.KIND_NAMES.get(kind, str(kind)),
                "decode_phase": "synthetic", "decode_valid": True,
                "map": "Test", "trigger": "start", "label": "D1",
                "acts_on_decode": None if kind == 0 else True,
                "act_reason": "synthetic", "name_rule_ok": True,
                "name_rule_bad_tokens": [], "quest_progress": 0,
                "quest_flags": [], "subq": {}, "prompt_matches": True,
                "valid_first": True, "kept": True, "drop_reasons": [],
            })
        lines.append({"kind": "world", "seed": seed, "stop": "synthetic",
                      "decisions": 7, "kept": 7, "seconds": 0.0,
                      "subq": {}})
        (out / "worlds" / f"{seed}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in lines) + "\n")
    # Report / export artifacts.
    report = g.build_report(20, out, examples=15, write=True)
    ok("report selected rows exist",
       len(report["examples"]) <= 15 and report["selected"] > 0)
    out_rows = [json.loads(line) for line in
                (out / "rows.jsonl").read_text().splitlines()]
    train_rows = [json.loads(line) for line in
                  (out / "train.jsonl").read_text().splitlines()]
    meta_rows = [json.loads(line) for line in
                 (out / "meta.jsonl").read_text().splitlines()]
    ok("rows/train/meta aligned",
       len(out_rows) == len(train_rows) == len(meta_rows)
       == report["selected"])
    ok("train assistant content equals row raw",
       all(t["messages"][0]["content"] == r["prompt"]
           and t["messages"][1]["content"] == r["raw"]
           for t, r in zip(train_rows, out_rows)))
    ok("report text has spot checks and subq stats",
       "decode-truth spot check" in (out / "report.txt").read_text()
       and (out / "report.json").is_file())

    # Repair path: first reply invalid -> LLMPolicy repair -> row dropped.
    class RepairClient:
        def __init__(self) -> None:
            self.calls = 0

        def reply(self, prompt: str) -> dict:
            self.calls += 1
            if self.calls == 1:
                text = "I will not write a tool call."
            else:
                target = pick_label(prompt)
                text = f"Now.\nset_target(\"{target}\")"
            return {"text": text, "transport": "fake", "model": "fake",
                    "cached": False, "seconds": 0.01, "attempts": 1}

    rep_out = Path(td) / "repair"
    rep = RepairClient()
    g.play_seed(7000, client=rep, out_dir=rep_out, log=lambda _s: None,
                max_decisions=1)
    rep_rows = [json.loads(line) for line in
                (rep_out / "7000.jsonl").read_text().splitlines()]
    rd = next(r for r in rep_rows if r["kind"] == "decision")
    ok("repair uses a second SubQ call",
       rep.calls == 2 and bool(rd["repair_raw"]), str(rep.calls))
    ok("repaired row is dropped with repair_used",
       not rd["kept"] and "repair_used" in rd["drop_reasons"],
       str(rd["drop_reasons"]))

print("ALL PASS" if all(checks) else "SOME FAILED")
sys.exit(0 if all(checks) else 1)
