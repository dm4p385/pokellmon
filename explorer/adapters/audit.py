"""The solver audit (``solver_audit``, group "audit"): every labelled SFT battle decision.

Is the solver right? For each decision of the two SFT battle datasets the stored
label (the clairvoyant depth-2 solver's best) is set beside the honest open-loop
best (depth 1, 200 draws, one leaf policy per action, no per-draw peeking) from
scratch/research/clair_*.json, with the honest regret of the label and whether
the honest check calls the label significantly worse.

Case ids: ``<sft sid>:<seed>:<decision index>``, e.g. ``sft_battle_solver:20000:3``
(sft sid is sft_battle_solver or sft_battle_solver_hard; the index is the
decision's own ``index`` in the file, 0-based).

To open the decision in the replay UI use the SFT source, not this one:
  tag ``step:<i>``                     the timeline step index i of that decision
  per_arm.label.first_bad_step         the same i, when the label is flagged
  first_divergence["label|honest"]     the same i, when the label differs from honest
  route  #/s/<sft sid>/c/<seed>/a/label/step/<i>
i = number of harness turns before the decision (``len(replies_before)``): scripted
send-out / text turns interleave, so it is not the decision index.
``/api/case/solver_audit/<id>.json`` and ``/api/timeline/solver_audit/<id>/label.json``
also work and serve the SFT case / timeline.
"""
from __future__ import annotations

import json

from .. import cache
from ..paths import ROOT, rel
from . import battle_stats as S
from .base import Adapter, NotFound
from .battle import sft_adapters
from .battle_sft import CLAIR, HONEST_TABLE, honest_record

import gen_sft_battle as GEN  # noqa: E402

CV = "audit-v2"
BIG_LOSS = 0.10  # a label flagged worse that also loses this much honest win rate is a real mistake


def severity(rec: dict) -> str | None:
    """Why the honest check flags a label: a real win-rate loss, or only the HP tiebreak."""
    if not rec["significantly_worse"]:
        return None
    regret = rec.get("regret") or 0.0
    if regret >= BIG_LOSS:
        return "loses >=10 win-rate points"
    if regret == 0:
        return "HP tiebreak only (same win rate)"
    return "small win-rate loss (<10 points)"


def render(action: str) -> str:
    return GEN.render_action(action)


class SolverAudit(Adapter):
    sid = "solver_audit"
    title = "Solver audit"
    group = "audit"
    kind = "battle_point"
    question = ("Is the solver right? For every labelled battle decision: the stored (clairvoyant) label against "
                "the honest open-loop best, and whether the honest check calls the label significantly worse.")
    public = True

    def rows(self) -> list[dict]:
        out = []
        for sid, adapter in sft_adapters().items():
            for seed, row in adapter.labelled():
                rec = honest_record(sid, seed, row["index"])
                label = row["solver"]["label_best"]
                step = len(row["replies_before"])
                out.append({"sid": sid, "seed": seed, "index": row["index"], "step": step, "label": label,
                            "rec": rec, "row": row, "hard": adapter.hard})
        return out

    # -- numbers ----------------------------------------------------------------------------------
    @staticmethod
    def counts(rows: list[dict]) -> dict:
        have = [r for r in rows if r["rec"] is not None]
        sw = sum(1 for r in have if r["rec"]["significantly_worse"])
        big = sum(1 for r in have if severity(r["rec"]) == "loses >=10 win-rate points")
        diff = sum(1 for r in have if r["rec"]["best"] != r["label"])
        regrets = [r["rec"]["regret"] for r in have if r["rec"].get("regret") is not None]
        return {"n": len(rows), "judged": len(have), "sw": sw, "big": big, "diff": diff, "regrets": regrets}

    def _sig(self) -> str:
        return "|".join(f"{sid}:{len(a.labelled())}" for sid, a in sft_adapters().items()) \
            + f"|h{len(HONEST_TABLE.get())}"

    def summary(self) -> dict:
        rows = self.rows()
        c = self.counts(rows)
        arms = [{"id": "label", "label": "Stored label (clairvoyant depth 2)", "role": "label_source",
                 "gloss": "The solver's best action as stored in the SFT data: depth 2, 200 draws, best leaf "
                          "policy per draw (peeks at each draw's future).", "n": len(rows)},
                {"id": "honest", "label": "Honest best (open loop, depth 1)", "role": "reference",
                 "gloss": "Re-valued without peeking: one leaf policy per action chosen by its mean, depth 1, "
                          "200 draws. A reference for sanity-checking labels, not ground truth.", "n": c["judged"]}]
        if c["judged"]:
            lo, hi = S.wilson(c["sw"], c["judged"])
            arms[0]["score"] = S.stat(c["sw"] / c["judged"], c["judged"], "fraction", S.src(
                CLAIR["sft_battle_solver"], f"{c['judged']} decisions with an honest value",
                "significantly worse under the honest check", note="share of labels flagged; lower is better"),
                lo, hi)
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": True, "n_cases": len(rows), "arms": arms}

    def page(self) -> dict:
        return cache.cached(("battle", self.sid, "page", CV, self._sig()), self._build)

    def _build(self) -> dict:
        rows = self.rows()
        breakdowns = []
        groups = [("ordinary", "Ordinary battles (sft_battle_solver)", [r for r in rows if not r["hard"]]),
                  ("hard", "Hard battles (sft_battle_solver_hard)", [r for r in rows if r["hard"]]),
                  ("all", "Both", rows)]

        def per_group(by: str, make) -> dict:
            res = []
            for key, label, rs in groups:
                c = self.counts(rs)
                if not c["judged"]:
                    continue
                res.append({"key": key, "label": f"{label} ({c['judged']} decisions with an honest value)",
                            "per_arm": {"label": make(c)}})
            return {"by": by, "rows": res}

        def sw_stat(c):
            lo, hi = S.wilson(c["sw"], c["judged"])
            return S.stat(c["sw"] / c["judged"], c["judged"], "fraction",
                          S.src(CLAIR["sft_battle_solver"], "labels flagged significantly worse / judged",
                                "honest check: wins test or HP test, depth 1, 200 draws, one policy per action"),
                          lo, hi)

        def big_stat(c):
            lo, hi = S.wilson(c["big"], c["judged"])
            return S.stat(c["big"] / c["judged"], c["judged"], "fraction",
                          S.src(CLAIR["sft_battle_solver"], "labels flagged significantly worse with "
                                "regret_stored >= 0.10 / judged",
                                "the rest of the flagged labels have the same honest win rate (HP tiebreak) "
                                "or lose under 10 points"), lo, hi)

        def diff_stat(c):
            lo, hi = S.wilson(c["diff"], c["judged"])
            return S.stat(c["diff"] / c["judged"], c["judged"], "fraction",
                          S.src(CLAIR["sft_battle_solver"], "honest best != stored label / judged"), lo, hi)

        def regret_stat(c):
            reg = c["regrets"]
            return S.stat(100 * sum(reg) / max(1, len(reg)), len(reg), "points",
                          S.src(CLAIR["sft_battle_solver"], "mean of regret_stored (honest win rate of the honest "
                                "best minus that of the label)"))

        breakdowns.append(per_group("label significantly worse under the honest check", sw_stat))
        breakdowns.append(per_group("label significantly worse AND loses >=10 win-rate points", big_stat))
        breakdowns.append(per_group("honest best differs from the stored label", diff_stat))
        breakdowns.append(per_group("mean honest regret of the label (win-rate points)", regret_stat))
        cases = []
        for r in rows:
            rec, label, sid, seed = r["rec"], r["label"], r["sid"], r["seed"]
            ident = f"{sid}:{seed}:{r['index']}"
            tags = [sid, f"seed:{seed}", f"decision:{r['index']}", f"step:{r['step']}",
                    "hard" if r["hard"] else "ordinary"]
            if rec is None:
                title = f"{sid} seed {seed}, decision {r['index'] + 1}: label {render(label)}; no honest value yet"
                per_arm = {"label": {"outcome": render(label), "ok": None, "steps": 1, "bad_steps": 0,
                                     "flags": ["no honest value yet"]}}
            else:
                best = rec["best"]
                differs = best != label
                sw = rec["significantly_worse"]
                if differs:
                    tags.append("label differs from honest best")
                if sw:
                    tags += ["significantly worse", severity(rec)]
                title = (f"{sid} seed {seed}, decision {r['index'] + 1}: label {render(label)}, honest best "
                         f"{render(best)}" + (f" (label significantly worse: {severity(rec)})" if sw else
                                              " (label differs, not significantly worse)" if differs else
                                              " (they agree)"))
                lab = {"outcome": render(label), "ok": not sw, "steps": 1, "bad_steps": int(sw),
                       "flags": (["significantly worse under the honest check"] if sw else [])}
                if rec.get("regret") is not None:
                    lab["score"] = round(rec["regret"], 4)
                if sw:
                    lab["first_bad_step"] = r["step"]
                per_arm = {"label": lab, "honest": {"outcome": render(best), "ok": True, "steps": 1,
                                                    "bad_steps": 0, "flags": []}}
            row = {"case_id": ident, "title": title, "tags": tags, "situation": "battle", "per_arm": per_arm}
            if rec is not None and rec["best"] != label:
                row["first_divergence"] = {"label|honest": r["step"]}
            cases.append(row)
        quote = S.doc_quote(ROOT / "docs" / "writeup-notes.md", "- Clairvoyance check, ordinary battle set")
        explain = {
            "what": ("Every labelled battle decision of the two SFT datasets, with the stored label (the depth-2 "
                     "clairvoyant solver's best action) beside the honest open-loop best. score on the label arm "
                     "is the honest regret in win-rate points (honest win rate of the honest best minus the "
                     "label's), 'ok' is false when the honest check calls the label significantly worse. "
                     "Open a row in the SFT source at its step to see the prompt and the solver's bars."),
            "scoring_rule": S.HONEST_RULE, "rule_source": S.src(ROOT / "docs" / "writeup-notes.md",
                                                                "2026-12-10, solver clairvoyance check", quote),
            "cannot_show": [
                "The honest value is not ground truth: depth 1 cannot value two-step plans, so a flag marks a label "
                "to re-check, not a wrong label.",
                "Only decisions in clair_ordinary.json / clair_hard.json (and those recomputed by "
                "explorer.precompute_battle) have an honest value; others say so.",
                "Win rates come from 200 paired draws of the simulator: a sampling estimate, with the wrong-action "
                "test's own significance level (0.05, no correction over many actions)."]}
        return {"summary": self.summary(), "explain": explain, "comparisons": [], "breakdowns": breakdowns,
                "cases": cases}

    # -- case / timeline: the SFT ones ----------------------------------------------------------------
    def _split(self, case_id: str) -> tuple[str, str, int]:
        try:
            sid, seed, index = case_id.rsplit(":", 2)
            return sid, seed, int(index)
        except ValueError:
            raise NotFound(f"bad audit case id {case_id} (expected <sft sid>:<seed>:<index>)")

    def case(self, case_id: str) -> dict:
        sid, seed, index = self._split(case_id)
        adapter = sft_adapters().get(sid)
        if adapter is None:
            raise NotFound(f"unknown dataset {sid}")
        detail = adapter.case(seed)
        detail = dict(detail, sid=self.sid, case_id=case_id,
                      title=f"{detail['title']}: decision {index + 1} (audit)")
        return detail

    def timeline(self, case_id: str, arm: str) -> dict:
        sid, seed, index = self._split(case_id)
        adapter = sft_adapters().get(sid)
        if adapter is None:
            raise NotFound(f"unknown dataset {sid}")
        return adapter.timeline(seed, "label")


def adapters() -> list:
    return [SolverAudit()]
