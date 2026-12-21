"""Offline checks for decode_prefill_probe.py. Must print ALL PASS."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))

import decode_prefill_probe as probe  # noqa: E402
from teacher_stuck_probe import score  # noqa: E402

checks = []


def ok(name: str, condition: bool, detail: str = "") -> None:
    checks.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {name}"
          + (f"  ({detail})" if detail and not condition else ""))


# 1. rendering matches the real Qwen tokenizer (skipped if unavailable)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", use_fast=True)
    templated = tok.apply_chat_template(
        [{"role": "user", "content": "hi"}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    ok("rendering matches tokenizer", probe.render_prompt("hi") == templated,
       f"{probe.render_prompt('hi')!r} != {templated!r}")
except Exception as exc:  # noqa: BLE001
    print(f"SKIP  rendering matches tokenizer -> note: {type(exc).__name__}: "
          f"{exc}")


# 2. every case loads a prompt and has a parseable decode line
prompts = probe.load_prompts()
ok("all six prompts load", len(prompts) == 6, str(sorted(prompts)))
for name, run, step, *_ in probe.CASES:
    line = probe.DECODES.get(name, "")
    parsed = probe.parse_decode(line)
    ok(f"decode for {name}", bool(line) and parsed is not None,
       repr(line))
    if parsed:
        if name == "blockade":
            good = (parsed["wants"] == "blocked" and parsed["to"] == "N4")
        else:
            good = (parsed["wants"] == "deliver"
                    and parsed["object"] == "OAK'S PARCEL"
                    and parsed["to"] == "PROF. OAK"
                    and parsed["where"] == "PALLET TOWN")
        ok(f"decode fields for {name}", good, repr(parsed))

# 3. condition C instruction present in all six prompts
for name in prompts:
    ok(f"C instruction present in {name}",
       probe.SELF_FROM in prompts[name])
    changed = probe.self_prompt(prompts[name])
    ok(f"C instruction inserted in {name}",
       probe.SELF_TO in changed and probe.SELF_FROM not in changed)

# 4. scoring of a hand-made delivery reply
reply = ('I will deliver the parcel to Oak.\n'
         'set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
         'set_target("D1")\n')
ok("score delivery true", score("delivery", (), reply) is True)
ok("extract decode from self reply",
   probe.parse_decode(probe.extract_decode(
       "decode: wants=deliver; object=OAK'S PARCEL; to=PROF. OAK; "
       "where=PALLET TOWN; condition=-\nset_objective(\"Deliver OAK's PARCEL\")"
   )) == {"wants": "deliver", "object": "OAK'S PARCEL", "to": "PROF. OAK",
          "where": "PALLET TOWN", "condition": "-"})

# 5. resume skips existing rows (injectable sender, temp output)
jobs = probe.build_jobs(prompts, ["fake-model"], ["base", "prefill"], 1)
calls = []


def fake(job):
    calls.append(probe.row_key(job))
    if job["condition"] == "prefill":
        return (job["forced_decode"] + "\n"
                'set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
                'set_target("D1")\n')
    return ('set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
            'set_target("D1")\n')


with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "probe.jsonl"
    first = probe.run_jobs(jobs, fake, out, workers=1)
    calls_after_first = len(calls)
    second = probe.run_jobs(jobs, fake, out, workers=1)
    rows = [json.loads(l) for l in open(out)]
    ok("resume: first run runs all", first == len(jobs) == 12, str(first))
    ok("resume: second run skips all", second == 0 and
       len(calls) == calls_after_first, str(second))
    ok("resume: rows written once", len(rows) == len(jobs),
       str(len(rows)))
    ok("prefill row starts with decode",
       all(r["decode_parsed"] and r["reply"].startswith("decode:")
           for r in rows if r["condition"] == "prefill"))
    ok("rows have required fields",
       all({"model", "case", "primary", "condition", "seed", "ok",
            "objective", "targets", "reply", "decode_written",
            "error"} <= set(r) for r in rows))

for name in ("parcel_mart", "blockade"):
    line = probe.DECODES_V2[name]
    parsed_v2 = probe.parse_decode(line)
    ok(f"decode v2 for {name} parses",
       parsed_v2 is not None and parsed_v2.get("verb") in ("go", "talk", "use"))
    changed_v2 = probe.self_prompt(prompts[name], "v2")
    ok(f"decode v2 self instruction inserted in {name}",
       probe.SELF_TO_V2 in changed_v2 and probe.SELF_FROM not in changed_v2)
jobs_v2 = probe.build_jobs(prompts, ["fake-model"], ["self"], 1,
                           self_format="v2")
ok("v2 self jobs use the v2 instruction",
   all(probe.SELF_TO_V2 in j["prompt"] for j in jobs_v2))

print("ALL PASS" if all(checks) else "SOME FAILED")
sys.exit(0 if all(checks) else 1)
