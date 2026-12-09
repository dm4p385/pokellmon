"""Red/green check for the executor teacher labels (gen_sft_executor).

    .venv/bin/python spike/sft_executor_teacher_check.py

A fake teacher and a fake replay, so no provider and no simulator:

- a correct reply is kept and recorded (teacher, raw reply, parsed call,
  replay verdict and reason);
- an invalid reply is dropped and recorded with its parse error;
- a valid reply with no progress is dropped and recorded with the replay's
  reason;
- a provider failure is recorded and counted, never turned into a label;
- the default teacher is scripted and leaves the sampled row unchanged;
- export with no fallback drops a failed teacher row, and --fallback scripted
  adds the scripted label only when the scripted call itself was kept.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gen_sft_executor as gen  # noqa: E402


def record(index: int = 0, kept: bool = True,
           call: str = 'go_to("D1")') -> dict:
    return {"id": f"7000-{index:02d}", "seed": 7000, "step": 10 + index,
            "situation": "free", "prompt": "the harness prompt",
            "tools": ["go_to", "talk_to", "explore", "walk_to", "interact",
                      "face", "target_blocked"],
            "named": [], "map": "Route 83", "position": [2, 10], "text": "",
            "target": {"label": "N1", "kind": "npc"},
            "call": call, "snapshot": "snap/7000-00",
            "kept": kept, "kept_reason": "distance dropped"}


def fake_replay(seed: int, stem, call: str) -> dict:
    if call == 'go_to("N1")':
        return {"accepted": True, "progress": True, "correct": True,
                "reason": "target reached"}
    if call == 'explore("up")':
        return {"accepted": True, "progress": False, "correct": False,
                "reason": "no progress (distance 7 -> 7)"}
    return {"accepted": False, "progress": False, "correct": False,
            "reason": "refused"}


def main() -> int:
    failures = []

    def check(name: str, good: bool, detail: str = "") -> None:
        if not good:
            failures.append(name)
        print(f"{name:32} {'PASS' if good else 'FAIL'} {detail}")

    row = gen.label_one(record(0), "subq", lambda _p: 'go_to("N1")',
                        fake_replay)
    check("correct kept",
          row["kept"] and row["label_source"] == "subq"
          and row["teacher_call"] == 'go_to("N1")'
          and row["effect"]["correct"] and row["kept_reason"] ==
          "target reached",
          f"teacher {row['teacher']}, call {row['teacher_call']!r}, "
          f"reason {row['kept_reason']!r}")

    row = gen.label_one(record(1), "subq",
                        lambda _p: "I think you should go north.",
                        fake_replay)
    check("invalid dropped",
          not row["kept"] and row["label_source"] == ""
          and row["teacher_call"] == ""
          and row["parse_error"].startswith("error:")
          and row["kept_reason"] == "unparsed",
          f"parse {row['parse_error']!r}, reason {row['kept_reason']!r}")

    row = gen.label_one(record(2), "subq", lambda _p: 'explore("up")',
                        fake_replay)
    check("no progress dropped",
          not row["kept"] and row["label_source"] == ""
          and row["teacher_call"] == 'explore("up")'
          and row["effect"]["progress"] is False
          and "no progress" in row["kept_reason"],
          f"reason {row['kept_reason']!r}")

    def down(_prompt: str) -> str:
        raise RuntimeError("provider down")

    rows = [gen.label_one(record(3), "subq", down, fake_replay),
            record(4)]
    errors = sum(bool(r.get("teacher_error")) for r in rows)
    failed = rows[0]
    check("provider failure counted",
          errors == 1 and not failed["kept"] and failed["label_source"] == ""
          and failed["teacher_call"] == ""
          and "provider down" in failed["teacher_error"],
          f"{errors} error, teacher_error {failed['teacher_error']!r}, "
          f"labels {sum(bool(r.get('label_source')) for r in rows)}")

    before = record(5)
    same = gen.label_records([before], "scripted")[0]
    check("default teacher unchanged",
          gen.TEACHER == "scripted" and same is before
          and same["call"] == 'go_to("D1")' and same["kept"] is True
          and "teacher" not in same,
          f"TEACHER {gen.TEACHER!r}, call {same['call']!r}")

    failed_teacher = gen.label_one(record(6), "subq",
                                   lambda _p: 'explore("up")', fake_replay)
    dropped = gen.label_of(failed_teacher)
    fallback = gen.label_of(failed_teacher, "scripted")
    unkept = gen.label_of(gen.label_one(record(7, kept=False), "subq",
                                       lambda _p: 'explore("up")',
                                       fake_replay), "scripted")
    check("export fallback",
          dropped == ("", "") and fallback == ('go_to("D1")',
                                              "scripted-fallback")
          and unkept == ("", ""),
          f"none {dropped}, fallback {fallback}, unkept scripted {unkept}")

    saved = gen.OUT, gen.PROMPTS, gen.TEACHER
    gen.OUT = Path("states/sft/executor_v1")
    gen.PROMPTS = gen.OUT / "prompts"
    gen.TEACHER = "subq"
    try:
        gen.label(gen.OUT, workers=1)
    except SystemExit as exc:
        refused = "in place" in str(exc)
    else:
        refused = False
    finally:
        gen.OUT, gen.PROMPTS, gen.TEACHER = saved
    check("refuses in place", refused)

    print("ALL PASS" if not failures else "FAILURES")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
