"""Checks for the game-text leak filter.  Prints ALL PASS on success."""
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pokellmon.sim.leak_filter import (  # noqa: E402
    check, THRESHOLD, parse_judge_reply, judge_batch,
)

CORPUS = os.path.join(ROOT, "states", "corpus", "game_text.jsonl")
NAMES = os.path.join(ROOT, "states", "corpus", "real_names.json")
SYNTH = [
    os.path.join(ROOT, "states", "eval", "decode_v1", "template.jsonl"),
    os.path.join(ROOT, "states", "eval", "decode_v1", "reworded.jsonl"),
]

failures = []


def expect(cond, msg):
    if not cond:
        failures.append(msg)
        print("  FAIL:", msg)


def main():
    corpus = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    names = json.load(open(NAMES, encoding="utf-8"))

    # 1. Real lines rejected: 50 FireRed + 50 Emerald
    rng = random.Random(42)
    for game in ("firered", "emerald"):
        pool = [r for r in corpus if r["game"] == game]
        sample = rng.sample(pool, 50)
        rejected = sum(1 for r in sample if not check(r["text"])["ok"])
        print(f"real lines rejected [{game}]: {rejected}/50")
        expect(rejected == 50, f"{game} real line sample not all rejected")
        for r in sample[:3]:
            res = check(r["text"])
            expect(bool(res["reasons"]), "real line without reason")

    # 2. Renamed-but-same-plot parcel scenario rejected by (c)
    renamed = (
        "A clerk at the village shop hands you a sealed parcel and asks you to "
        "take it to the professor waiting at the lab."
    )
    res = check(renamed)
    print("renamed parcel scenario:", res["ok"], res["reasons"])
    expect(not res["ok"], "renamed parcel scenario was accepted")
    expect(any(r.startswith("plot_signature:") for r in res["reasons"]),
           "parcel scenario not caught by plot signature")

    # Other plot signatures
    plots = {
        "old_man_blocks_road_until_coffee":
            "An old man is blocking the road. He says he won't move until he gets coffee.",
        "sleeping_snorlax_blocks_route":
            "A sleeping SNORLAX is lying across the route and blocking the way.",
        "ghost_needs_silph_scope":
            "A ghost haunts the tower; you cannot see it without a silph scope.",
        "ship_ticket_for_cruise":
            "The captain will let you board the cruise ship if you have a ticket.",
        "fossil_revived_in_lab":
            "Bring the fossil to the laboratory and the scientist can revive it.",
        "devon_goods_stolen":
            "A thief stole the DEVON shipment from the courier.",
    }
    for sig, text in plots.items():
        res = check(text)
        expect(not res["ok"], f"plot {sig} accepted")
        expect(any(r == f"plot_signature:{sig}" for r in res["reasons"]),
               f"plot {sig} not matched by its rule: {res['reasons']}")
    print("plot signatures matched:", len(plots) + 1, "/", len(plots) + 1)

    # 3. Real name categories spot-check
    for cat, name in [
        ("people", "BROCK"), ("people", "PROFESSOR OAK"), ("people", "ARCHIE"),
        ("places", "PALLET TOWN"), ("places", "SILPH CO."),
        ("places", "S.S. ANNE"), ("places", "MT. MOON"),
        ("key_items", "OAK'S PARCEL"), ("key_items", "SILPH SCOPE"),
        ("key_items", "POKé FLUTE"), ("key_items", "DEVON GOODS"),
        ("badges", "BOULDER BADGE"), ("teams", "TEAM ROCKET"),
    ]:
        expect(name in names[cat], f"missing {cat} name {name}")
        sentence = f"Someone mentioned {name.title()} in passing today."
        res = check(sentence)
        expect(not res["ok"], f"real name {name} not rejected")
    # accent / case insensitive
    expect(not check("Bring the poke flute to the cave.")["ok"], "accent-insensitive name failed")
    expect(not check("i heard about team magma near the volcano")["ok"], "case-insensitive team failed")
    print("names:", {k: len(v) for k, v in names.items()})

    # 4. Clearly original scenarios accepted
    originals = [
        "Tolmoor Village: Elder Fenn at the mill says his brass weathervane snapped "
        "in the storm. Find a spare pinwheel gear at the bazaar in Quill Harbor.",
        "A courier in Marrow Pass lost her ledger near the tide pools. Search the "
        "starfish rocks east of the lighthouse and return it to her.",
        "The ferryman in Vesswick only rows at sunset. Wait on the pier until the "
        "sky turns orange, then pay him three copper coins.",
        "Daxil the gardener asks you to carry a jar of silver seeds to the "
        "greenhouse on the hill. His cousin there will trade you a moon charm.",
        "Inside the crystal cavern, a glowing moss lights the floor. Touch it to "
        "open the stone gate, then walk north to the shrine.",
    ]
    for text in originals:
        res = check(text)
        expect(res["ok"], f"original scenario rejected: {res['reasons']} | {text}")
    print(f"original scenarios accepted: {sum(check(t)['ok'] for t in originals)}/{len(originals)}")

    # 5. Mechanics words alone accepted
    mech = "Heal your POKéMON at the POKéMON CENTER, then buy POKé BALLS"
    res = check(mech)
    expect(res["ok"], f"mechanics sentence rejected: {res['reasons']}")
    mech2 = "Use CUT on the tree, SURF across the water, and teach your POKéMON a TM move before the GYM battle at the MART."
    expect(check(mech2)["ok"], f"mechanics sentence 2 rejected: {check(mech2)['reasons']}")
    print("mechanics sentence accepted:", res["ok"])

    # 6. Synthetic eval set: report pass rate
    total = passed = 0
    for path in SYNTH:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            parts = [row.get("place", "")]
            parts += [c.get("text", "") for c in row.get("context", [])]
            parts.append(row.get("line", {}).get("text", ""))
            text = " ".join(p for p in parts if p)
            total += 1
            if check(text)["ok"]:
                passed += 1
            else:
                print("  synthetic rejected:", row.get("id"), check(text)["reasons"])
    print(f"synthetic eval scenarios accepted: {passed}/{total} ({passed / total:.1%})")
    expect(passed / total >= 0.95, "synthetic pass rate below 95%")

    # 6b. Offline batch parser and missing-line re-ask (no network)
    valid = {"fr_brock_badge", "em_rustboro_gym"}
    parsed = parse_judge_reply(
        "3. fr_brock_badge\n1. NONE\n", [1, 2, 3], valid)
    print("parser out-of-order/missing:", parsed)
    expect(parsed == {3: "fr_brock_badge", 1: None},
           f"parser failed on out-of-order/missing lines: {parsed}")
    expect(2 not in parsed, "missing line should stay absent for unknown/re-ask")

    class FakeClient:
        def __init__(self):
            self.prompts = []

        def reply(self, prompt):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                # Out of order and missing scenario 3's answer.
                return {"text": "2. NONE\n1. NONE\n"}
            # Re-ask for the single missing scenario.
            return {"text": "1. em_rustboro_gym\n"}

    fake = FakeClient()
    judged = judge_batch(["scenario one", "scenario two", "scenario three"],
                         client=fake)
    print("judge_batch offline replay:",
          [(r["judge"], r["catalogue_id"], r["ok"]) for r in judged])
    expect(len(fake.prompts) == 2, "missing item was not re-asked once")
    expect("scenario three" in fake.prompts[1]
           and "scenario one" not in fake.prompts[1],
           "re-ask prompt did not contain only the missing scenario")
    expect(judged[0]["ok"] and judged[1]["ok"], "NONE answers should pass")
    expect(not judged[2]["ok"]
           and judged[2]["catalogue_id"] == "em_rustboro_gym",
           f"re-asked scenario not caught: {judged[2]}")
    expect(judged[2]["reasons"] == ["semantic_match:em_rustboro_gym"],
           f"unexpected reason: {judged[2]['reasons']}")

    # 7. Speed: 10,000 checks under 10 s
    texts = originals + [mech, mech2, renamed]
    t0 = time.perf_counter()
    for i in range(10000):
        check(texts[i % len(texts)])
    dt = time.perf_counter() - t0
    print(f"speed: 10000 checks in {dt:.2f}s (threshold={THRESHOLD})")
    expect(dt < 10.0, f"too slow: {dt:.2f}s")

    if failures:
        print("FAILURES:", len(failures))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
