#!/usr/bin/env python3
"""Offline checks for batched prompt construction and numbered reply parsing."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import subq_batch_pilot as p  # noqa: E402


def main():
    items = p.sample_items()
    assert len(items) == 100, f"sample size {len(items)}"
    batch = items[:3]
    built = p.make_batch_prompt(batch)

    for i, it in enumerate(batch, 1):
        needle = f"{i}. Place: {it.get('place', '')}"
        assert needle in built, f"missing numbered item {i}: {needle!r}"
        assert p.render_item_for_batch(it) in built
    assert f"Decode each of the following {len(batch)} items." in built
    assert "Reply with exactly one line:" not in built

    # Fake reply: lines 1 and 3 present (out of order), line 2 missing.
    reply = "\n".join([
        "3. decode: wants=none; object=-; to=-; where=-; condition=-",
        "1. decode: wants=deliver; object=GLASS BEAD; to=SORVIN; where=Druholt; condition=-",
    ])
    parsed = p.parse_batch(reply, 3)
    assert len(parsed) == 3, parsed
    assert parsed[0] is not None and parsed[0].get("wants") == "deliver", parsed
    assert parsed[1] is None, parsed
    assert parsed[2] is not None and parsed[2].get("wants") == "none", parsed
    print("ALL PASS")


if __name__ == "__main__":
    main()
