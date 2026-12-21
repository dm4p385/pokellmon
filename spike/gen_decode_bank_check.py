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
    expect(r == ["object_not_in_render", "object_not_in_context"],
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

    # 2b. decode_v2.validate gate is part of consistency_failures
    bad_need = base_scenario()
    bad_need["truth"].update({"need": "Brindlehollow", "verb": "go",
                              "object": "Brindlehollow"})
    r = g.consistency_failures(bad_need)
    expect("need_restates_step" in r, f"restated-step need not caught: {r}")
    action_need = base_scenario()
    action_need["truth"]["need"] = "talk to MARN"
    expect("need_is_an_action" in g.consistency_failures(action_need),
           "action-as-need not caught")
    bag_need = base_scenario()
    bag_need["truth"]["need"] = "LUMEN LENS"
    expect("need_already_in_bag" in g.consistency_failures(bag_need),
           "need already in bag not caught")
    bad_from = base_scenario()
    bad_from["truth"]["from"] = "MARN"
    expect("from_not_a_clue_id" in g.consistency_failures(bad_from),
           "speaker as from not caught")
    bad_checklist = base_scenario()
    bad_checklist["context"]["checklist"] = [
        {"label": "Q1", "kind": "shop", "text": "(1,1)"}]
    expect("checklist_kind_shop" in g.consistency_failures(bad_checklist),
           "invented checklist kind not caught")
    expect(dv.validate(bad_obj) == ["object_not_in_context", "object_not_in_render"]
           or "object_not_in_context" in dv.validate(bad_obj),
           "validate baseline sanity")

    # 2c. worked examples obey the contract and real prompt format
    for ex in g.EXAMPLE_SCENARIOS:
        expect(dv.validate(ex) == [],
               f"example {ex['id']} fails validate: {dv.validate(ex)}")
        for p in ex["context"]["checklist"]:
            expect(p["kind"] in dv.CHECKLIST_KINDS,
                   f"example checklist kind not real: {p}")
    expect(any(x["truth"].get("need") == "-" for x in g.EXAMPLE_SCENARIOS)
           and any(x["truth"].get("need") != "-" for x in g.EXAMPLE_SCENARIOS),
           "worked examples must show both a missing need and need=-")
    rendered_example = dv.render(g.EXAMPLE_SCENARIOS[1])
    expect("N1  person   (2,3)" in rendered_example,
           f"example checklist not in real format:\n{rendered_example}")
    expect('go_to("D2") -> ok: entered map 5,3' in rendered_example,
           "example recent not in real format")
    expect(dv.FIELD_RULES in g.DECODE_INSTRUCTION,
           "FIELD_RULES missing from DECODE_INSTRUCTION")
    gen_prompt = g.build_generation_prompt(0, g.batch_slots(0)[0])
    expect(dv.FIELD_RULES in gen_prompt,
           "FIELD_RULES missing from generation prompt")
    blind_prompt = g.build_blind_prompt([g.EXAMPLE_SCENARIOS[0]])
    expect(dv.FIELD_RULES in blind_prompt,
           "FIELD_RULES missing from blind prompt")
    expect("Worked example 1" in gen_prompt and "Worked example 2" in gen_prompt,
           "worked examples missing from generation prompt")
    expect("Worked example 1" in blind_prompt
           and "Worked example 2" in blind_prompt,
           "worked examples missing from blind prompt")

    # 2d. fresh name pools per batch and seed offset
    pools_a = g.name_pools(0, seed_offset=111)
    pools_b = g.name_pools(0, seed_offset=222)
    pools_a1 = g.name_pools(1, seed_offset=111)
    expect(g.name_pools(0, seed_offset=111) == pools_a,
           "name_pools not deterministic")
    expect(set(pools_a) == {"starter_species", "wild_species", "people",
                            "places", "key_items", "badges"},
           f"name pools missing categories: {set(pools_a)}")
    expect(all(len(pools_a[c]) == g.NAME_POOL_SIZES[c] for c in pools_a),
           "name pool sizes wrong")
    flat_a = [n for v in pools_a.values() for n in v]
    flat_a1 = [n for v in pools_a1.values() for n in v]
    flat_b = [n for v in pools_b.values() for n in v]
    expect(len(flat_a) == len(set(flat_a)), "duplicate names within batch pool")
    expect(not (set(flat_a) & set(flat_a1)),
           "batches reuse names for same seed offset")
    expect(flat_a != flat_b and not (set(flat_a) & set(flat_b)),
           "seed offset does not change name pools")
    expect(not (set(x.lower() for x in flat_a) & g._reserved_name_tokens()),
           "fresh pool reuses reserved/pilot/real name")
    fresh_prompt = g.build_generation_prompt(0, g.batch_slots(0)[0],
                                             seed_offset=111)
    for name in (pools_a["starter_species"][0], pools_a["people"][0],
                 pools_a["places"][0], pools_a["key_items"][0]):
        expect(name in fresh_prompt, f"pool name {name} missing from gen prompt")
    expect("NAME POOLS FOR THIS BATCH" in fresh_prompt
           and "KIND-SPECIFIC RULES" in fresh_prompt,
           "name pools or kind rules missing from generation prompt")
    for kind_token in ("14 signs/notes", "6 battle challenge",
                       "31 PC storage", "8 gates/blockers", "18 rival/scripted",
                       "23 party state", "28 ground item", "45 Emerald-like"):
        expect(kind_token in fresh_prompt,
               f"weak-kind rule missing from prompt: {kind_token}")

    # 2e. validators: closes, fight objects, shut-gate go step
    q_sc = base_scenario()
    q_sc["context"]["open_quests"] = [
        {"id": "Q1", "goal": "defeat ORVIN", "need": "-", "from": "ORVIN"}]
    q_sc["context"]["clues"] = [{
        "id": "C1", "where": "Quillby Crossing", "speaker": "ORVIN",
        "text": "Beat me in a battle and you may pass."}]
    q_sc["context"]["checklist"] = [
        {"label": "N1", "kind": "person", "text": "(2,3)   ORVIN"}]
    q_sc["truth"] = {"goal": "beat ORVIN", "need": "-", "verb": "fight",
                     "object": "N1", "from": "C1", "closes": "-"}
    r = g.consistency_failures(q_sc)
    expect("closes_missing_quest" in r,
           f"missing closes for completing step not caught: {r}")
    q_sc["truth"]["closes"] = "Q1"
    expect(g.consistency_failures(q_sc) == [],
           f"valid completing closes failed: {g.consistency_failures(q_sc)}")
    wrong_close = base_scenario()
    wrong_close["context"]["open_quests"] = [
        {"id": "Q1", "goal": "ring the bell at the tower", "need": "-",
         "from": "MARN"}]
    wrong_close["truth"] = {"goal": "go toward the tower",
                            "need": "-", "verb": "go",
                            "object": "Brindlehollow", "from": "C1",
                            "closes": "Q1"}
    r = g.consistency_failures(wrong_close)
    expect("closes_not_completing_quest" in r,
           f"wrong closes Q1 not caught: {r}")
    fight_species = base_scenario()
    fight_species["truth"].update({"verb": "fight", "object": "SPROUTLE",
                                   "goal": "fight SPROUTLE"})
    r = g.consistency_failures(fight_species)
    expect("fight_object_is_species" in r,
           f"fight with species object not caught: {r}")
    fight_nonperson = base_scenario()
    fight_nonperson["truth"].update({"verb": "fight", "object": "WATTLOT",
                                     "goal": "fight WATTLOT"})
    r = g.consistency_failures(fight_nonperson)
    expect("fight_object_not_person" in r,
           f"fight with non-person object not caught: {r}")
    fight_person = base_scenario()
    fight_person["truth"].update({"verb": "fight", "object": "MARN",
                                  "goal": "fight MARN"})
    expect(g.consistency_failures(fight_person) == [],
           f"valid fight with person failed: "
           f"{g.consistency_failures(fight_person)}")
    shut = base_scenario()
    shut["context"]["place"] = "Gate"
    shut["context"]["bag"] = ["POTION x1"]
    shut["context"]["clues"] = [{
        "id": "C1", "where": "Gate", "speaker": "GUARD",
        "text": "The north gate stays shut until you show me the FOG BELL."}]
    shut["context"]["checklist"] = [
        {"label": "D1", "kind": "door",
         "text": "(4,7)   -> north gate · visited 0x"},
        {"label": "N1", "kind": "person", "text": "(2,3)   GUARD"}]
    shut["truth"] = {"goal": "cross the north gate", "need": "FOG BELL",
                     "verb": "go", "object": "D1", "from": "C1",
                     "closes": "-"}
    r = g.consistency_failures(shut)
    expect(r == ["go_to_shut_gate_before_need"],
           f"go to shut gate with missing need not caught alone: {r}")
    go_get_item = dict(shut)
    go_get_item["context"] = dict(shut["context"], clues=[{
        "id": "C1", "where": "Gate", "speaker": "GATEKEEPER",
        "text": "The north gate stays shut until you show me the FOG BELL. "
                "MARN at the mill keeps one."}],
        checklist=[{"label": "N1", "kind": "person", "text": "(2,3)   MARN"},
                   {"label": "D1", "kind": "door",
                    "text": "(4,7)   -> north gate · visited 0x"}])
    go_get_item["truth"] = {"goal": "get the FOG BELL from MARN",
                            "need": "FOG BELL", "verb": "talk",
                            "object": "N1", "from": "C1", "closes": "-"}
    expect(g.consistency_failures(go_get_item) == [],
           f"valid go-after-need rejected: "
           f"{g.consistency_failures(go_get_item)}")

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

    # 4b. adjudication parser and decision application
    adj = "\n".join([
        "2. B",
        "1. A",
        "3. AMBIGUOUS",
        "4. maybe",
        "5. a",
        "6. Both are fine",
    ])
    parsed_adj = g.parse_adjudication_batch(adj, 6)
    expect(parsed_adj == ["A", "B", "AMBIGUOUS", None, "A", "AMBIGUOUS"],
           f"adjudication parse failed: {parsed_adj}")
    adj_prompt = g.build_adjudication_prompt([{
        "scenario": sc, "a": dv.truth_line(sc["truth"]),
        "b": "decode: goal=x; need=-; step=go Brindlehollow; from=C1; closes=-"}])
    expect(dv.FIELD_RULES in adj_prompt, "FIELD_RULES missing from adjudication")
    kept, probs = g.apply_adjudication(sc, "A", None)
    expect(kept is not None and probs == [], "A should keep scenario")
    parsed_b = {"goal": "reach Brindlehollow", "need": "SURF",
                "verb": "go", "object": "Brindlehollow",
                "from": "C1", "closes": "-"}
    fixed, probs = g.apply_adjudication(sc, "B", parsed_b)
    expect(fixed is not None and probs == []
           and fixed["truth"]["need"] == "SURF"
           and dv.validate(fixed) == [],
           f"B replacement failed: {probs}")
    bad_b = dict(parsed_b, need="Brindlehollow", object="Brindlehollow")
    dropped, probs = g.apply_adjudication(sc, "B", bad_b)
    expect(dropped is None and any("need_restates_step" in x for x in probs),
           f"invalid B not dropped by validate gate: {probs}")
    dropped, probs = g.apply_adjudication(sc, "AMBIGUOUS", parsed_b)
    expect(dropped is None and probs == ["adjudication_ambiguous"],
           f"AMBIGUOUS not dropped: {probs}")

    # 4c. semantic leak judge prompt is compact (id + abstract only)
    import gen_decode_bank as _g
    from pokellmon.sim import leak_filter as lf
    cat = lf.load_catalogue()
    sem_prompt = _g.build_semantic_judge_prompt(["a short clue"], cat)
    expect(f"{cat[0][0]}: {cat[0][2]}" in sem_prompt,
           "catalogue id + abstract missing from semantic prompt")
    expect(cat[0][0] in sem_prompt and cat[-1][0] in sem_prompt,
           "catalogue incomplete in semantic prompt")
    expect("labels" not in sem_prompt and '"game"' not in sem_prompt,
           "semantic prompt includes extra catalogue prose")
    expect(_g.LEAK_JUDGE_BATCH_SIZE == 50,
           "leak judge batch size not 50")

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

    # 6. name frequency report helper
    pools0 = g.name_pools(0, seed_offset=999)
    freq_rows = []
    for i in range(20):
        freq_rows.append({
            "id": f"db-0000-0{i + 1}", "kind": 1, "split": "seen",
            "context": {
                "place": pools0["places"][i],
                "party": [f"{pools0['starter_species'][i]} Lv9 HP 20/20"],
                "bag": ([f"{pools0['key_items'][i]} x1"]
                        if i < len(pools0["key_items"]) else []),
                "money": 0, "badges": 0, "open_quests": [],
                "clues": [{
                    "id": "C1", "where": pools0["places"][i],
                    "speaker": pools0["people"][i],
                    "text": "Take it to the mill."}],
                "checklist": [], "recent": [],
            },
            "truth": {"goal": "-", "need": "-", "verb": "none",
                      "object": "-", "from": "-", "closes": "-"},
            "accept": {"verbs": [], "objects": [], "needs": [], "closes": []},
        })
    nf = g.name_frequency_stats(freq_rows, seed_offset=999)
    expect(nf["ok"] and not any(nf["violations"].values()),
           f"fresh unique names flagged >5%: {nf['violations']}")
    expect((nf["categories"]["species"]["max_share"] <= 0.05
            and nf["categories"]["person"]["max_share"] <= 0.05
            and nf["categories"]["place"]["max_share"] <= 0.05
            and nf["categories"]["key_item"]["max_share"] <= 0.05),
           f"name frequency shares too high: {nf['categories']}")
    repeated = [dict(freq_rows[0]) for _ in range(3)]
    for r in repeated:
        r["id"] = "db-0000-01"
    nf_bad = g.name_frequency_stats(repeated, seed_offset=999)
    expect(not nf_bad["ok"]
           and any(nf_bad["violations"][c] for c in ("species", "place")),
           "repeated names not flagged above 5%")

    if failures:
        print("FAILURES:", len(failures))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
