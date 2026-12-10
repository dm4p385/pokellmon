"""Align two arms' timelines on one case and find the first divergence.

Alignment is by decision order: the k-th decision of arm a against the k-th
decision of arm b. Two decisions diverge when their parsed actions differ.
After the first divergence the situations differ, so later pairs are not
like-for-like (the UI says so).
"""
from __future__ import annotations


def compare(adapter, case_id: str, a: str, b: str) -> dict:
    ta = adapter.timeline(case_id, a)
    tb = adapter.timeline(case_id, b)
    da = [s["i"] for s in ta["steps"] if s["decision"]]
    db = [s["i"] for s in tb["steps"] if s["decision"]]
    by_a = {s["i"]: s for s in ta["steps"]}
    by_b = {s["i"]: s for s in tb["steps"]}
    aligned, first = [], None
    for k in range(max(len(da), len(db))):
        ia = da[k] if k < len(da) else None
        ib = db[k] if k < len(db) else None
        aligned.append([ia, ib])
        if first is None and ia is not None and ib is not None:
            if by_a[ia]["reply"]["parsed"] != by_b[ib]["reply"]["parsed"]:
                first = k
    if first is None and len(da) != len(db):
        first = min(len(da), len(db))
    if first is None:
        summary = f"{a} and {b} made the same {len(da)} decisions."
    else:
        summary = (f"{a} and {b} agree on the first {first} decision{'' if first == 1 else 's'} and differ at decision {first + 1}. "
                   f"After that the situations differ, so later decisions are not like-for-like.")
    return {"sid": adapter.sid, "case_id": case_id, "a": a, "b": b, "aligned": aligned,
            "first_divergence": first, "summary": summary,
            "outcome": {a: ta["recorded"], b: tb["recorded"]}}
