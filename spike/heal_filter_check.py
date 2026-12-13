#!/usr/bin/env python3
"""Red/green check for the low-HP filter (gen_sft_planner.heal_decision).

Hand-written planner prompts and replies, one per branch of the rule: a
reply that acts (uses a healing item, targets a heal place, or avoids grass
and battles with no item) is kept; one that only mentions the HP in a note
while sweeping, or says nothing about it, is dropped.

    .venv/bin/python spike/heal_filter_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gen_sft_planner import heal_decision  # noqa: E402

PROMPT = """Trigger: start
Situation: free
Location: Testfield Town (5, 5)
Party: PARAS Lv5 HP {hp}/{max_hp}{status} | SCRATCH 35/35
Bag: {bag}
== CHECKLIST ==
EN  unseen area north  6 tiles (8,3)
XE  edge     (8,0)   not crossed yet
S1  sign     (8,10)   read 1x . done
D2  door     (7,8)   -> Testfield Town Pokemon Center
D1  door     (4,8)   -> Testfield Town house
N1  person   (7,3) talked 1x . last: "Welcome to our POKeMON CENTER! Would you like me to heal you"
"""

ITEMS_ON = "use_item(\"<ITEM NAME>\", <party slot 1-6>)\n"


def prompt(hp=6, max_hp=19, bag="POTION x1", status="", field=True):
    text = PROMPT.format(hp=hp, max_hp=max_hp, bag=bag, status=status)
    return text + (ITEMS_ON if field else "")


CASES = [
    ("item used on the hurt lead", prompt(),
     'HP is low.\nuse_item("POTION", 1)\nset_target("EN")', True, "item"),
    ("note only, then sweep", prompt(),
     'note("HP 6/19, I should heal soon.")\nset_target("EN")', False, None),
    ("item in the bag but the plan is a sweep", prompt(),
     'set_target("EN")', False, None),
    ("item in the bag but it targets the nurse", prompt(),
     'set_target("N1")', False, None),
    ("no item: the center door", prompt(bag="empty"),
     'No potion left; go heal.\nset_target("D2")', True, "heal_target"),
    ("no item: home", prompt(bag="empty"),
     'Head home to Mom.\nset_target("D1")', True, "heal_target"),
    ("no item: avoids the grass, targets a sign", prompt(bag="empty"),
     'Avoid the tall grass and battles; read the sign.\nset_target("S1")',
     True, "avoids"),
    ("no item: says avoid but sweeps an unseen area", prompt(bag="empty"),
     'Avoid the grass if I can.\nset_target("EN")', False, None),
    ("no item: says nothing about HP", prompt(bag="empty"),
     'set_target("EN")', False, None),
    ("item used on a fainted slot", prompt(),
     'use_item("POTION", 2)\nset_target("EN")', False, None),
    ("status item with no ailment", prompt(bag="ANTIDOTE x1"),
     'use_item("ANTIDOTE", 1)\nset_target("EN")', False, None),
    ("poisoned lead: ANTIDOTE but still sweeping", prompt(bag="ANTIDOTE x1",
                                                         status=" PSN"),
     'use_item("ANTIDOTE", 1)\nset_target("EN")', False,
     "cured status but kept sweeping"),
    ("poisoned lead: ANTIDOTE then the center", prompt(bag="ANTIDOTE x1",
                                                      status=" PSN"),
     'use_item("ANTIDOTE", 1)\nset_target("D2")', True, "item"),
    ("healthy lead is not a low-HP decision", prompt(hp=19),
     'use_item("POTION", 1)\nset_target("EN")', None, None),
    ("field_items off: the line is prose", prompt(field=False),
     'use_item("POTION", 1)\nset_target("EN")', False, None),
]


def main() -> int:
    failed = 0
    for name, text, reply, want, reason in CASES:
        result = heal_decision(text, reply)
        got = result["passes"] if want is not None else not result["low_hp"]
        ok = got == (want if want is not None else True) and \
            (reason is None or result["reason"] == reason)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: kept={result['passes']} "
              f"low={result['low_hp']} reason={result['reason']!r}")
        failed += not ok
    print(f"\nALL PASS ({len(CASES)} checks)" if not failed
          else f"\nFAILED ({failed} of {len(CASES)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
