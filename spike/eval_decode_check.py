"""Offline checks for spike/eval_decode.py (no network)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_decode as ed  # noqa: E402

RESULTS = []


def check(name, cond):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name}")


def item(**kw):
    base = {"id": "x-1", "source": "reworded", "style": "pronoun",
            "place": "Vewick Town", "bag": [], "context": [],
            "line": {"speaker": "clerk", "text": "Can I get you to take it to him?"},
            "truth": {"wants": "deliver", "object": "GLASS BEAD",
                      "to": "SORVIN", "where": "Druholt", "condition": None},
            "aliases": {"object": ["GLASS BEAD", "BEAD"],
                        "to": ["SORVIN"], "where": ["DRUHOLT", "Druholt Town"]}}
    base.update(kw)
    return base


# --- parse ---------------------------------------------------------------
p = ed.parse("decode: wants=deliver; object=GLASS BEAD; to=SORVIN; where=Druholt; condition=-")
check("parse plain line", p == {"wants": "deliver", "object": "GLASS BEAD",
                                "to": "SORVIN", "where": "Druholt",
                                "condition": None})
p = ed.parse("Here is my answer.\ndecode: wants=deliver; object=BEAD; to=SORVIN; where=-; condition=-")
check("parse text before line", p and p["wants"] == "deliver" and p["where"] is None)
p = ed.parse("\u003cthink\u003ehmm\u003c/think\u003e\ndecode: wants=receive; object=PARCEL; to=-; where=-; condition=-")
check("parse think block", p and p["wants"] == "receive" and p["object"] == "PARCEL")
p = ed.parse("DECODE: wants=NONE; object=-; to=-; where=-; condition=-")
check("parse case-insensitive and - slots", p and p["wants"] == "none" and p["object"] is None)
check("parse garbage -> None", ed.parse("I think it is a delivery request.") is None)
check("parse decode with no pairs -> None", ed.parse("decode: nonsense") is None)
check("parse last decode line wins",
      ed.parse("decode: wants=none; object=-; to=-; where=-; condition=-\ndecode: wants=heal; object=-; to=-; where=-; condition=-")["wants"] == "heal")

# --- norm / slot_match ---------------------------------------------------
check("norm strips case/punct/the", ed.norm("The  Glass-Bead!") == "glass bead")
check("slot_match alias in pred", ed.slot_match("the glass bead", ["GLASS BEAD", "BEAD"]))
check("slot_match pred in alias (>=4)", ed.slot_match("Druholt", ["DRUHOLT TOWN"]))
check("slot_match 4-char rule blocks short pred", not ed.slot_match("tow", ["DRUHOLT TOWN"]))
check("slot_match 4-char pred accepted", ed.slot_match("town", ["DRUHOLT TOWN"]))
check("slot_match no match", not ed.slot_match("Cerulean", ["DRUHOLT TOWN"]))
check("slot_match empty pred", not ed.slot_match(None, ["DRUHOLT"]))

# --- score ---------------------------------------------------------------
good = ed.parse("decode: wants=deliver; object=BEAD; to=SORVIN; where=Druholt Town; condition=-")
s = ed.score(item(), good)
check("score action_correct true", s["action_correct"] and s["wants_ok"] and all(s["slots"].values()))
check("score condition_overlap None when truth null", s["condition_overlap"] is None)
check("score none_fp false", s["none_fp"] is False)

bad = ed.parse("decode: wants=deliver; object=BEAD; to=ELM; where=Druholt; condition=-")
s = ed.score(item(), bad)
check("score action_correct false on wrong slot", not s["action_correct"] and s["wants_ok"] and s["slots"]["to"] is False)

s = ed.score(item(), ed.parse("decode: wants=receive; object=BEAD; to=SORVIN; where=Druholt; condition=-"))
check("score action_correct false on wrong wants", not s["action_correct"] and not s["wants_ok"])

# null truth slots not scored
it = item(truth={"wants": "receive", "object": None, "to": None, "where": None, "condition": None},
          aliases={})
s = ed.score(it, ed.parse("decode: wants=receive; object=SOMETHING; to=NOBODY; where=NOWHERE; condition=-"))
check("null truth slots not scored", s["slots"] == {} and s["action_correct"])

# alt_wants
it = item(alt_wants=["fetch"])
s = ed.score(it, ed.parse("decode: wants=fetch; object=BEAD; to=SORVIN; where=Druholt; condition=-"))
check("alt_wants accepted", s["wants_ok"] and s["action_correct"])
s = ed.score(it, ed.parse("decode: wants=fetch; object=BEAD; where=Druholt; condition=-"))
check("alt_wants still needs slots", not s["action_correct"])
s = ed.score(item(), ed.parse("decode: wants=deliver; object=BEAD; to=SORVIN; condition=-"))
check("where optional for deliver", s["action_correct"] and not s["slots"]["where"])
it = item(truth={"wants": "go_to", "object": None, "to": "SORVIN", "where": "Druholt",
                 "condition": None})
s = ed.score(it, ed.parse("decode: wants=go_to; to=SORVIN; condition=-"))
check("where required for go_to", not s["action_correct"])

# none_fp
it = item(truth={"wants": "none", "object": None, "to": None, "where": None, "condition": None},
          aliases={})
s = ed.score(it, ed.parse("decode: wants=none; object=-; to=-; where=-; condition=-"))
check("none item predicted none: no fp", s["action_correct"] and not s["none_fp"])
s = ed.score(it, ed.parse("decode: wants=receive; object=-; to=-; where=-; condition=-"))
check("none false positive flagged", s["none_fp"] and not s["action_correct"])

# condition overlap
it = item(truth={"wants": "blocked", "object": None, "to": None, "where": None,
                 "condition": "fix the fog bell"}, aliases={})
s = ed.score(it, ed.parse("decode: wants=blocked; object=-; to=-; where=-; condition=repair the fog bell"))
check("condition overlap 2/3 content words", s["action_correct"] and abs(s["condition_overlap"] - 2 / 3) < 1e-9)

# unparseable
s = ed.score(item(), None)
check("unparseable scores false",
      not s["wants_ok"] and not s["action_correct"] and not s["none_fp"] and s["condition_overlap"] is None)

# --- prompt --------------------------------------------------------------
prompt = ed.build_prompt(item(context=[{"speaker": "a", "text": "hello"}]))
check("prompt has sections", all(k in prompt for k in
      ("deliver", "fetch", "receive", "go_to", "battle", "blocked", "heal", "none",
       "Place: Vewick Town", "Bag: empty", "Earlier lines:", "New line: clerk: Can I get",
       "Reply with exactly one line: decode:")))
check("prompt has 4 examples", prompt.count("decode: wants=") == 5)

# --- run: resume skips ids, fake reply fn --------------------------------
with tempfile.TemporaryDirectory() as tmp:
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return "decode: wants=deliver; object=BEAD; to=SORVIN; where=Druholt; condition=-"

    items = [item(id="a"), item(id="b")]
    rows, path = ed.run(items, "fake:arm", reply_fn=fake, workers=2, out_dir=tmp)
    check("run wrote 2 rows", len(rows) == 2 and len(calls) == 2 and path.is_file())
    rows2, path2 = ed.run(items, "fake:arm", reply_fn=fake, workers=2, out_dir=tmp)
    check("resume skips already-done ids", len(rows2) == 0 and len(calls) == 2)
    rows3, _ = ed.run(items + [item(id="c")], "fake:arm", reply_fn=fake, workers=2, out_dir=tmp)
    check("resume runs only new id", [r["id"] for r in rows3] == ["c"] and len(calls) == 3)
    with open(path) as handle:
        saved = [json.loads(line) for line in handle]
    check("rows have required fields", all(
        set(r) >= {"id", "source", "style", "arm", "reply", "parsed",
                   "wants_ok", "slots", "action_correct", "condition_overlap",
                   "none_fp", "error"} for r in saved))

# --- report on two tiny fake results files -------------------------------
with tempfile.TemporaryDirectory() as tmp:
    for name, rows in [
        ("results_armA.jsonl", [
            {"id": "1", "source": "template", "style": "plain", "arm": "armA",
             "reply": "x", "parsed": {"wants": "deliver"}, "wants_ok": True,
             "slots": {"object": True, "to": True, "where": True},
             "action_correct": True, "condition_overlap": None,
             "none_fp": False, "truth_wants": "deliver", "error": None},
            {"id": "2", "source": "reworded", "style": "pronoun", "arm": "armA",
             "reply": "x", "parsed": {"wants": "none"}, "wants_ok": False,
             "slots": {"object": False}, "action_correct": False,
             "condition_overlap": 0.5, "none_fp": False,
             "truth_wants": "deliver", "error": None},
        ]),
        ("results_armB.jsonl", [
            {"id": "3", "source": "template", "style": "plain", "arm": "armB",
             "reply": "x", "parsed": {"wants": "receive"}, "wants_ok": False,
             "slots": {}, "action_correct": False, "condition_overlap": None,
             "none_fp": True, "truth_wants": "none", "error": None},
        ]),
    ]:
        with open(Path(tmp) / name, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ed.report(tmp)
    out = buf.getvalue()
    check("report armA contains 1/2", "armA" in out and "1/2" in out)
    check("report armB contains 0/1 and none fp 1/1", "armB" in out and "0/1" in out and "1/1" in out)
    check("report has source and style tables", "| template |" in out and "| pronoun |" in out)
    check("report has condition overlap", "0.500" in out)

print("ALL PASS" if all(RESULTS) else "SOME FAILED")
sys.exit(0 if all(RESULTS) else 1)
