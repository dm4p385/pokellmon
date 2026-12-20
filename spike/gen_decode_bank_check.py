#!/usr/bin/env python3
"""Offline checks for spike/gen_decode_bank.py.  Prints ALL PASS on success."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import gen_decode_bank as g  # noqa: E402
from pokellmon import decode_v2 as dv  # noqa: E402

failures = []


def expect(cond, msg):
    if not cond:
        failures.append(msg)
        print("  FAIL:", msg)


def base_scenario():
    return {
        "id": "test-0001-01", "kind": 1, "split": "seen",
        "context": {
            "place": "Quillby Crossing",
            "party": ["SPROUTLE Lv9 HP 24/27"],
            "bag": ["LUMEN LENS x1", "POTION x1"],
            "money": 240, "badges": 0,
            "open_quests": [],
            "clues": [{
                "id": "C1", "where": "Quillby Crossing", "speaker": "MARN",
                "text": "Take the LUMEN LENS to TOLVANE in Brindlehollow."}],
            "checklist": [{"label": "N2", "kind": "person",
                           "text": "MARN at the mill"}],
            "recent": [],
        },
        "truth": {"goal": "deliver LUMEN LENS", "need": "have LUMEN LENS",
                  "verb": "go", "object": "Brindlehollow",
                  "from": "C1", "closes": "-"},
        "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
    }


def main():
    # 1. batch JSON parsing, including a broken item in the middle
    raw_items = [
        {"id": "s1", "kind": 1, "context": {"place": "A"}, "truth": {"verb": "go"}},
        {"id": "s2", "kind": 1, "context": {"place": "B"}, "truth": {"verb": "go"}},
        {"id": "s3", "kind": 1, "context": {"place": "C"}, "truth": {"verb": "go"}},
    ]
    arr_reply = "```json\n" + json.dumps(raw_items) + "\n```"
    parsed = g.parse_generated_batch(arr_reply, 3)
    expect(len(parsed) == 3 and all(isinstance(x, dict) for x in parsed),
           f"valid JSON array not parsed: {parsed}")
    expect(parsed[1]["context"]["place"] == "B", "array order changed")

    # non-dict item in an otherwise valid array is one broken slot only
    mixed = json.dumps([raw_items[0], "broken", raw_items[2]])
    parsed_mixed = g.parse_generated_batch(mixed, 3)
    expect(parsed_mixed[0] is not None and parsed_mixed[1] is None
           and parsed_mixed[2] is not None,
           f"array with broken item not isolated: {parsed_mixed}")

    # malformed JSON array: salvage valid objects, mark broken s2 as None
    broken_text = (
        "Here you go:\n[" +
        json.dumps(raw_items[0]) + ",\n" +
        '{"id": "s2", "kind": 1, "context": {"place": "B"}, '
        '"truth": {"verb": "go",}} ,\n' +
        json.dumps(raw_items[2]) + "\n]"
    )
    salvaged = g.parse_generated_batch(broken_text, 3)
    expect(salvaged[0] and salvaged[0]["id"] == "s1" and salvaged[1] is None
           and salvaged[2] and salvaged[2]["id"] == "s3",
           f"broken JSON array salvage failed: {[x and x.get('id') for x in salvaged]}")

    # normalize rejects missing context/truth
    bad_sc, err = g.normalize_scenario({"id": "s1", "kind": 1}, 0, 1, 1)
    expect(bad_sc is None and err, "missing context/truth accepted")

    # teacher "-" as the verb for an otherwise empty none scenario -> "none"
    none_raw = {
        "id": "s3", "kind": 14, "split": "seen",
        "context": {"place": "Brindlehollow", "party": [], "bag": [],
                    "clues": [], "checklist": [], "recent": []},
        "truth": {"goal": "-", "need": "-", "verb": "-", "object": "-",
                  "from": "-", "closes": "-"},
    }
    norm_none, err = g.normalize_scenario(none_raw, 0, 1, 14)
    expect(norm_none is not None and norm_none["truth"]["verb"] == "none",
           f"none verb '-' not normalized: {norm_none and norm_none['truth']}")
    bad_verb_raw = {
        "id": "s4", "kind": 14, "split": "seen",
        "context": {"place": "Brindlehollow", "party": [], "bag": [],
                    "clues": [], "checklist": [], "recent": []},
        "truth": {"goal": "dance", "need": "-", "verb": "-", "object": "party",
                  "from": "-", "closes": "-"},
    }
    norm_bad, _ = g.normalize_scenario(bad_verb_raw, 0, 2, 14)
    expect("verb_invalid:-" in g.consistency_failures(norm_bad),
           "non-none scenario with verb '-' was not rejected")

    # 2. consistency rules: valid base passes, one failing example per rule
    sc = base_scenario()
    expect(g.consistency_failures(sc) == [],
           f"valid scenario failed consistency: {g.consistency_failures(sc)}")

    bad_verb = base_scenario()
    bad_verb["truth"]["verb"] = "teleport"
    r = g.consistency_failures(bad_verb)
    expect(any(x.startswith("verb_invalid:") for x in r),
           f"verb outside VERBS not caught: {r}")

    bad_obj = base_scenario()
    bad_obj["truth"]["object"] = "MAGIC ROCK"
    r = g.consistency_failures(bad_obj)
    expect(r == ["object_not_in_render"],
           f"object not in render not caught alone: {r}")

    missing_obj = base_scenario()
    missing_obj["truth"]["object"] = "-"
    r = g.consistency_failures(missing_obj)
    expect(r == ["object_missing"], f"missing object not caught: {r}")

    bad_buy = base_scenario()
    bad_buy["truth"].update({"verb": "buy", "object": "POTION",
                             "goal": "buy POTION"})
    bad_buy["context"]["money"] = 0
    r = g.consistency_failures(bad_buy)
    expect(r == ["buy_needs_money_gt_0"], f"buy with money 0 not caught: {r}")
    bad_buy2 = base_scenario()
    bad_buy2["truth"].update({"verb": "buy", "object": "POTION"})
    bad_buy2["context"]["money"] = None
    expect("buy_needs_money_gt_0" in g.consistency_failures(bad_buy2),
           "buy with money None not caught")
    good_buy = base_scenario()
    good_buy["truth"].update({"verb": "buy", "object": "POTION"})
    expect(g.consistency_failures(good_buy) == [],
           f"valid buy failed: {g.consistency_failures(good_buy)}")

    bad_catch = base_scenario()
    bad_catch["truth"].update({"verb": "catch", "object": "TOLVANE",
                               "goal": "catch wild TOLVANE"})
    bad_catch["context"]["bag"] = ["POTION x1"]
    r = g.consistency_failures(bad_catch)
    expect(r == ["catch_needs_ball_in_bag"], f"catch without ball not caught: {r}")
    good_catch = base_scenario()
    good_catch["truth"].update({"verb": "catch", "object": "TOLVANE"})
    good_catch["context"]["bag"] = ["POKé BALL x3"]
    expect(g.consistency_failures(good_catch) == [],
           f"valid catch failed: {g.consistency_failures(good_catch)}")

    bad_heal = base_scenario()
    bad_heal["truth"].update({"verb": "heal", "object": "POKéMON CENTER",
                              "goal": "heal at POKéMON CENTER"})
    bad_heal["context"]["place"] = "POKéMON CENTER"
    bad_heal["context"]["clues"] = [{
        "id": "C1", "where": "POKéMON CENTER", "speaker": "NURSE",
        "text": "Shall we heal your POKéMON?"}]
    r = g.consistency_failures(bad_heal)
    expect(r == ["heal_center_needs_center_in_clues_or_checklist"],
           f"heal at center without CENTER clue/checklist not caught: {r}")
    good_heal = base_scenario()
    good_heal["truth"].update({"verb": "heal", "object": "POKéMON CENTER"})
    good_heal["context"]["place"] = "POKéMON CENTER"
    good_heal["context"]["clues"] = [{
        "id": "C1", "where": "POKéMON CENTER", "speaker": "NURSE",
        "text": "Shall we heal your POKéMON here at the POKéMON CENTER?"}]
    expect(g.consistency_failures(good_heal) == [],
           f"valid center heal failed: {g.consistency_failures(good_heal)}")
    potion_heal = base_scenario()
    potion_heal["truth"].update({"verb": "heal", "object": "POTION"})
    potion_heal["context"]["bag"] = ["POTION x1"]
    expect(g.consistency_failures(potion_heal) == [],
           f"potion heal wrongly required center: "
           f"{g.consistency_failures(potion_heal)}")

    # 3. chat row format matches truth_line and render
    row = g.build_chat_row(sc)
    msgs = row["messages"]
    expect([m["role"] for m in msgs] == ["user", "assistant"],
           f"wrong message roles: {[m['role'] for m in msgs]}")
    expect(msgs[0]["content"] == g.DECODE_INSTRUCTION + "\n\n" + dv.render(sc),
           "user content is not DECODE_INSTRUCTION + render(scenario)")
    expect(msgs[1]["content"] == dv.truth_line(sc["truth"]),
           "assistant content does not match truth_line(truth)")
    reparsed = dv.parse(msgs[1]["content"])
    expect(reparsed is not None, "truth_line is not parseable by decode_v2.parse")
    if reparsed:
        expect(reparsed["verb"] == sc["truth"]["verb"]
               and reparsed["object"] == sc["truth"]["object"]
               and reparsed["goal"] == sc["truth"]["goal"]
               and reparsed["need"] == sc["truth"]["need"],
               f"parsed truth line differs: {reparsed}")
    none_sc = base_scenario()
    none_sc["truth"] = {"goal": "-", "need": "-", "verb": "none",
                        "object": "-", "from": "-", "closes": "-"}
    none_row = g.build_chat_row(none_sc)
    expect(none_row["messages"][1]["content"] ==
           "decode: goal=-; need=-; step=none -; from=-; closes=-",
           f"none truth line wrong: {none_row['messages'][1]['content']}")
    full = g.accepted_row(sc)
    expect(full["id"] == sc["id"] and full["truth"] == sc["truth"]
           and full["messages"] == msgs,
           "accepted_row does not contain scenario plus messages")

    # 4. numbered blind reply parsing
    blind = "\n".join([
        "2. decode: goal=heal; need=-; step=heal party; from=C2; closes=-",
        "1. decode: goal=deliver; need=have LUMEN LENS; step=go Brindlehollow; "
        "from=C1; closes=-",
        "3. not a decode line",
    ])
    b = g.parse_blind_batch(blind, 3)
    expect(b[0] and b[0]["verb"] == "go" and b[0]["object"] == "Brindlehollow",
           f"blind item 1 not parsed: {b[0]}")
    expect(b[1] and b[1]["verb"] == "heal", f"blind item 2 not parsed: {b[1]}")
    expect(b[2] is None, "invalid blind line should be None")

    # 5. kinds / batch slots / audit sample
    expect(not (set(g.ALLOWED_KINDS) & g.HELDOUT_KINDS),
           "allowed kinds overlap held-out kinds")
    expect(20 in g.ALLOWED_KINDS and 44 not in g.ALLOWED_KINDS,
           "catching missing or Battle Frontier included")
    seen_kinds = set()
    for bi in range(4):
        slots, _, _ = g.batch_slots(bi)
        expect(len(slots) == 25, f"batch {bi} wrong slot count")
        expect(sum(1 for s in slots if s["none"]) == g.NONE_PER_BATCH,
               f"batch {bi} wrong none slot count")
        slots4, _, _ = g.batch_slots(bi, 4)
        expect(sum(1 for s in slots4 if s["none"]) == 4,
               f"batch {bi} explicit none count wrong")
        for s in slots:
            seen_kinds.add(s["kind"])
            expect(s["kind"] in g.ALLOWED_KINDS,
                   f"batch slot kind {s['kind']} not allowed")
    expect(seen_kinds == set(g.ALLOWED_KINDS),
           f"batch slots do not cover all allowed kinds: "
           f"{set(g.ALLOWED_KINDS) - seen_kinds}")
    expect(g.clue_hash("  Hello   WORLD ") == g.clue_hash("hello world"),
           "clue_hash normalization mismatch")

    # audit evenness with synthetic accepted rows
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rows_path = Path(td) / "rows.jsonl"
        with open(rows_path, "w", encoding="utf-8") as fh:
            idx = 0
            for kind in g.ALLOWED_KINDS:
                for j in range(8):
                    idx += 1
                    fh.write(json.dumps({
                        "id": f"x-{idx:04d}", "kind": kind, "split": "seen",
                        "context": {}, "truth": {"verb": "none"},
                        "messages": []}) + "\n")
        sample = g.make_audit_sample(rows_path, Path(td) / "audit.jsonl",
                                     n=50, seed=7)
        counts = {}
        for r in sample:
            counts[r["kind"]] = counts.get(r["kind"], 0) + 1
        expect(len(sample) == 50, f"audit sample size {len(sample)}")
        expect(set(counts) == set(g.ALLOWED_KINDS),
               "audit sample does not include every kind")
        expect(max(counts.values()) - min(counts.values()) <= 1,
               f"audit sample uneven: {counts}")

    if failures:
        print("FAILURES:", len(failures))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
