"""SFT battle datasets: ``sft_battle_solver`` (seeds 20000+) and ``sft_battle_solver_hard`` (30000+).

Files: states/sft/<folder>/scenarios/<seed>.jsonl: kind=decision rows (full prompt,
replies_before, choices_before, offered actions, the solver's per-action scores
and the label) and one kind=battle row with the scenario. A seed is a case; the
arm is ``label`` (the solver's label, the SFT target). Only the first
KEY_MAX_DECISIONS (8) decisions of each battle are labelled: the dataset never
plays a battle to its end.

Honest values: scratch/research/clair_ordinary.json / clair_hard.json (verdicts only)
plus the per-action counts in states/explorer/precomputed/battle_honest.jsonl
(explorer.precompute_battle / explorer.honest). Both are joined into
``judgement.honest``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from .. import cache, paths
from ..paths import PRECOMPUTED, ROOT, STATES, rel
from . import battle_engine as E
from . import battle_stats as S
from .base import Adapter, NotFound

import gen_sft_battle as GEN  # noqa: E402

CV = "sft-v7"

CLAIR = {"sft_battle_solver": ROOT / "scratch" / "research" / "clair_ordinary.json",
         "sft_battle_solver_hard": ROOT / "scratch" / "research" / "clair_hard.json"}
HONEST_METHOD = {"name": "open loop, one leaf policy per action", "clairvoyant": False, "draws": 200, "depth": 1}

_clair_cache: dict[str, tuple] = {}


def clair_table(sid: str) -> dict:
    """{(seed, index): record} from scratch/research/clair_*.json (verdicts only)."""
    path = CLAIR[sid]
    try:
        sig = (path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        return {}
    if _clair_cache.get(sid, (None,))[0] != sig:
        rows = json.loads(path.read_text())
        _clair_cache[sid] = (sig, {(r["seed"], r["index"]): r for r in rows if "err" not in r})
    return _clair_cache[sid][1]


HONEST_TABLE = S.JsonlTable(PRECOMPUTED / "battle_honest.jsonl", lambda r: (r["sid"], r["seed"], r["index"]))


def honest_record(sid: str, seed: int, index: int, names: dict[str, str] | None = None) -> dict | None:
    """The honest side of one labelled decision, or None when no value exists.

    Combines the recorded verdicts (clair_*.json) with the recomputed per-action
    counts (battle_honest.jsonl) when both exist.
    """
    ref = clair_table(sid).get((seed, index))
    pre = HONEST_TABLE.get().get((sid, seed, index))
    if ref is None and pre is None:
        return None
    out: dict = {"source": []}
    if ref is not None:
        out["best"] = ref["honest"]
        out["stored"] = ref["stored"]
        out["significantly_worse"] = bool(ref["stored_wrong_honest"])
        out["regret"] = ref.get("regret_stored")
        out["inflation"] = ref.get("inflation")
        out["policy"] = ref.get("policy")
        out["source"].append(rel(CLAIR[sid]))
    if pre is not None:
        if ref is None:
            out["best"] = pre["honest_best"]
            out["stored"] = pre["stored"]
            out["significantly_worse"] = pre["stored"] in pre["honest_wrong"]
            h = pre["honest"]
            out["regret"] = ((h[pre["honest_best"]]["wins"] - h[pre["stored"]]["wins"]) / pre["draws"]
                             if pre["stored"] in h else None)
        out["actions_raw"] = pre
        out["source"].append(rel(PRECOMPUTED / "battle_honest.jsonl"))
    return out


def honest_block(rec: dict, names: dict[str, str], label: str) -> dict:
    pre = rec.get("actions_raw")
    actions = []
    if pre:
        for action in pre["actions"]:
            h = pre["honest"][action]
            lo, hi = S.wilson(h["wins"], pre["draws"])
            actions.append({"action": action, "label": S.label_of(action, names), "wins": h["wins"],
                            "draws": pre["draws"], "win_rate": round(h["wins"] / pre["draws"], 4),
                            "lo": lo, "hi": hi})
    best = rec["best"]
    if best == label:
        verdict = "best"
    elif rec["significantly_worse"]:
        verdict = "wrong"
    else:
        verdict = "ok"
    block = {"method": dict(HONEST_METHOD), "actions": actions, "best": best, "verdict": verdict,
             "significantly_worse": bool(rec["significantly_worse"]),
             "rule": S.HONEST_RULE}
    if not actions:
        block["actions_missing"] = ("per-action honest win counts not recorded in clair_*.json (it keeps only "
                                    "the verdicts); they are recomputed by explorer.precompute_battle and "
                                    "appear here once that job has reached this decision")
    if rec.get("regret") is not None:
        block["regret"] = round(rec["regret"], 4)
    if rec.get("inflation"):
        block["inflation"] = {a: round(v, 4) for a, v in rec["inflation"].items()}
    return block


class SftAdapter(Adapter):
    group = "dataset"
    kind = "battle"
    public = True

    def __init__(self, sid: str, title: str, question: str, folder: str, hard: bool) -> None:
        self.sid, self.title, self.question = sid, title, question
        self.dir = STATES / "sft" / folder / "scenarios"
        self.hard = hard
        self._data = None
        self._sig = None

    # -- data ------------------------------------------------------------------------------------
    def _signature(self) -> str:
        parts = []
        for path in sorted(self.dir.glob("*.jsonl")):
            st = path.stat()
            parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]

    def data(self) -> dict:
        sig = self._signature()
        if self._data is not None and sig == self._sig:
            return self._data
        cases = {}
        for path in sorted(self.dir.glob("*.jsonl")):
            decisions, battle = [], None
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("kind") == "decision":
                    decisions.append(row)
                elif row.get("kind") == "battle":
                    battle = row
            if battle is None or "scenario" not in battle:
                continue  # an unfinished file: no scenario, so no replay
            decisions.sort(key=lambda r: r["index"])
            cases[battle["seed"]] = {"path": path, "scenario": battle["scenario"], "battle": battle,
                                     "decisions": decisions}
        self._data = {"cases": cases, "sig": sig}
        self._sig = sig
        return self._data

    def labelled(self) -> list[tuple[int, dict]]:
        out = []
        for seed, c in self.data()["cases"].items():
            for row in c["decisions"]:
                if (row.get("solver") or {}).get("label_best"):
                    out.append((seed, row))
        return out

    # -- summary / page ----------------------------------------------------------------------------
    def _flag_counts(self) -> dict:
        n_sw = n_diff = n_ok = n_none = 0
        for seed, row in self.labelled():
            rec = honest_record(self.sid, seed, row["index"])
            if rec is None:
                n_none += 1
            elif rec["significantly_worse"]:
                n_sw += 1
            elif rec["best"] != row["solver"]["label_best"]:
                n_diff += 1
            else:
                n_ok += 1
        return {"sw": n_sw, "diff": n_diff, "same": n_ok, "none": n_none}

    def _label_arm(self, with_score: bool = True) -> dict:
        labelled = self.labelled()
        arm = {"id": "label", "label": "Solver label (the SFT target)", "role": "label_source",
               "gloss": "The solver's best action at each decision (depth 2, 200 paired draws, 4-policy "
                        "portfolio; clairvoyant). n counts labelled decisions, not battles.",
               "n": len(labelled)}
        if with_score:
            c = self._flag_counts()
            judged = c["sw"] + c["diff"] + c["same"]
            if judged:
                lo, hi = S.wilson(c["sw"], judged)
                arm["score"] = S.stat(c["sw"] / judged, judged, "fraction",
                                      S.src(CLAIR[self.sid], f"{judged} labelled decisions with an honest value",
                                            "label counted when it is significantly worse than the honest best",
                                            note="the share of labels the honest open-loop check calls "
                                                 "significantly worse (lower is better); Wilson 95% interval"),
                                      lo, hi)
        return arm

    def summary(self) -> dict:
        d = self.data()
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": True, "n_cases": len(d["cases"]),
                "arms": [self._label_arm()]}

    def page(self) -> dict:
        key = ("battle", self.sid, "page", CV, self.data()["sig"], self._honest_sig())
        return cache.cached(key, self._build_page)

    def _honest_sig(self) -> str:
        n = len(HONEST_TABLE.get())
        return f"h{n}"

    def _build_page(self) -> dict:
        d = self.data()
        labelled = self.labelled()
        file_src = S.src(self.dir / "*.jsonl", f"{len(d['cases'])} scenario files, {len(labelled)} labelled decisions")
        arm = self._label_arm()
        doc = ROOT / "docs" / "eval-v3.md"
        quote = S.doc_quote(doc, "- **Solver key.**", max_lines=16)
        c = self._flag_counts()
        kinds = Counter(row["label"].partition("(")[0] for _, row in labelled)
        bd = []
        total = len(labelled)

        def count_row(key: str, label: str, n: int, note: str) -> dict:
            return {"key": key, "label": label, "per_arm": {"label": S.stat(float(n), total, "count",
                                                                              S.src(self.dir / "*.jsonl", note))}}

        bd.append({"by": "label action", "rows": [
            count_row(k, f"{k}(...)", kinds.get(k, 0), "decision rows grouped by the first word of `label`")
            for k in ("fight", "switch", "use_item", "run") if kinds.get(k, 0) or k in ("fight", "switch")]
            + [count_row(k, k, n, "other label kinds") for k, n in kinds.items()
               if k not in ("fight", "switch", "use_item", "run")]})
        keyed = sum(b["battle"].get("keyed", 0) for b in d["cases"].values())
        informative = sum(b["battle"].get("informative", 0) for b in d["cases"].values())
        written = sum(b["battle"].get("written", 0) for b in d["cases"].values())
        bd.append({"by": "informative / kept", "rows": [
            {"key": "keyed", "label": "Decisions valued by the solver (keyed)", "per_arm": {
                "label": S.stat(float(keyed), keyed, "count", S.src(self.dir / "*.jsonl", "sum of battle rows' keyed"))}},
            {"key": "informative", "label": "Informative: some action is significantly wrong (kept for training)",
             "per_arm": {"label": S.stat(float(informative), max(keyed, 1), "count",
                                         S.src(self.dir / "*.jsonl", "sum of battle rows' informative"))}},
            {"key": "written", "label": "Written to the file (the rows in this explorer)",
             "per_arm": {"label": S.stat(float(written), max(keyed, 1), "count",
                                         S.src(self.dir / "*.jsonl", "sum of battle rows' written"))}}]})
        bd.append({"by": "honest check of the label", "rows": [
            count_row("same", "Label = honest best", c["same"], "clair_*.json / battle_honest.jsonl"),
            count_row("diff", "Differs from honest best, not significantly worse", c["diff"], "ditto"),
            count_row("sw", "Label significantly WORSE under the honest check", c["sw"], "ditto"),
            count_row("none", "No honest value yet", c["none"], "decisions absent from clair_*.json and not "
                                                                 "yet recomputed")]})
        stops = Counter(b["battle"].get("stop", "?") for b in d["cases"].values())
        bd.append({"by": "why the battle's labelling stopped", "rows": [
            {"key": k, "label": k, "per_arm": {"label": S.stat(float(v), len(d["cases"]), "count",
                                                                 S.src(self.dir / "*.jsonl", "battle rows' stop"))}}
            for k, v in stops.most_common()]})
        trainer = sum(1 for b in d["cases"].values() if b["scenario"]["trainer"])
        bd.append({"by": "battle type", "rows": [
            {"key": "trainer", "label": "Trainer battles", "per_arm": {"label": S.stat(
                float(trainer), len(d["cases"]), "count", file_src)}},
            {"key": "wild", "label": "Wild battles", "per_arm": {"label": S.stat(
                float(len(d["cases"]) - trainer), len(d["cases"]), "count", file_src)}}]})
        explain = {
            "what": ("Standalone synthetic battles whose menu decisions are labelled by the battle solver: "
                     "these labels are the SFT training targets. Each battle is labelled for at most 8 "
                     "decisions (it is not played to its end). "
                     + ("The hard set comes from the strategy-rich sampler (battles where the plan matters)."
                        if self.hard else "") +
                     " The 'arm' here is the label itself; nothing is scored against an outcome."),
            "scoring_rule": quote, "rule_source": S.src(doc, "Amendment 1, Solver key", quote),
            "cannot_show": [
                "Labels are solver outputs, not human-verified: the solver is clairvoyant (it keeps the best "
                "leaf policy per RNG draw), so its win rates are optimistic.",
                "The honest check (depth 1, 200 draws, one policy per action) is not like-for-like with the "
                "depth-2 label; 'significantly worse' flags need a second look, not an automatic verdict.",
                "No battle is played to the end here, so nothing says whether following the labels wins battles "
                "(that is E5).",
                "Only informative decisions are kept: easy decisions are absent, so the label mix is not "
                "the mix a model sees in play."]}
        cases = self._case_rows(d)
        summary = {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                   "question": self.question, "public": True, "n_cases": len(d["cases"]), "arms": [arm]}
        return {"summary": summary, "explain": explain, "comparisons": [], "breakdowns": bd, "cases": cases}

    def _case_rows(self, d: dict) -> list[dict]:
        out = []
        for seed, c in sorted(d["cases"].items()):
            sc = c["scenario"]
            decisions = c["decisions"]
            n_sw = n_diff = 0
            first_bad = None
            have = 0
            for row in decisions:
                rec = honest_record(self.sid, seed, row["index"])
                if rec is None:
                    continue
                have += 1
                if rec["significantly_worse"]:
                    n_sw += 1
                    if first_bad is None:
                        first_bad = len(row["replies_before"])
                elif rec["best"] != row["solver"]["label_best"]:
                    n_diff += 1
            steps = (len(decisions[-1]["replies_before"]) + 1) if decisions else 0
            cs = {"outcome": f"{len(decisions)} labelled decisions, stopped: {c['battle'].get('stop')}",
                  "ok": (None if not have else n_sw == 0), "steps": steps, "bad_steps": n_sw,
                  "flags": [f"informative {c['battle'].get('informative')}/{c['battle'].get('keyed')}"]}
            if first_bad is not None:
                cs["first_bad_step"] = first_bad
            if n_diff:
                cs["flags"].append(f"{n_diff} label(s) differ from the honest best")
            if n_sw:
                cs["flags"].append(f"{n_sw} label(s) significantly worse under the honest check")
            if have < len(decisions):
                cs["flags"].append(f"{len(decisions) - have} decision(s) without an honest value")
            specs_p, specs_e = sc["player"], sc["enemy"]
            tags = S.case_tags(specs_p, specs_e, sc["trainer"])
            if sc.get("sampler"):
                tags.append(f"sampler {sc['sampler']}")
            out.append({"case_id": str(seed), "title": S.case_title(specs_p, specs_e, sc["trainer"]),
                        "tags": tags, "situation": "battle", "per_arm": {"label": cs}})
        return out

    # -- one case ----------------------------------------------------------------------------------
    def _case(self, case_id: str) -> dict:
        try:
            seed = int(case_id)
        except ValueError:
            raise NotFound(f"bad case id {case_id}")
        c = self.data()["cases"].get(seed)
        if c is None:
            raise NotFound(f"no case {case_id} in {self.sid}")
        return c

    def case(self, case_id: str) -> dict:
        c = self._case(case_id)
        sc = c["scenario"]
        trainer = f"{GEN.TRAINER_CLASS_NAME} {sc['trainer_name']}" if sc["trainer"] else None
        setup = {"kind": "battle", "seed": sc["seed"], "trainer": trainer,
                 "player": [E.spec_json(s) for s in sc["player"]], "enemy": [E.spec_json(s) for s in sc["enemy"]],
                 "bag": E.bag_json({int(k): v for k, v in sc["bag"].items()})}
        return {"sid": self.sid, "case_id": str(sc["seed"]),
                "title": S.case_title(sc["player"], sc["enemy"], sc["trainer"]), "setup": setup, "arms": ["label"]}

    def timeline(self, case_id: str, arm: str) -> dict:
        if arm != "label":
            raise NotFound(f"unknown arm {arm}")
        c = self._case(case_id)
        base = cache.cached(("battle", self.sid, case_id, arm, CV), lambda: self._build_timeline(c))
        timeline = copy.deepcopy(base)
        self._join(timeline)
        for step in timeline["steps"]:
            step.pop("_actions", None)
        timeline.pop("_decisions", None)
        return timeline

    def _build_timeline(self, c: dict) -> dict:
        sc = c["scenario"]
        decisions = c["decisions"]
        rep = E.replay_sft(sc, decisions, rel(c["path"]))
        sidecar = rep["decisions"]
        ok_prompts = rep["result"]["prompt_ok"]
        total = len(decisions)
        offered_ok = sum(1 for r in sidecar if r["offered"] == r["actions"])
        prefix_ok = sum(1 for r in sidecar if r["prefix"] == r["row"]["choices_before"])
        res = rep["result"]
        checks = [
            {"name": "stored decisions found as decision steps", "recorded": f"{total} rows",
             "replayed": f"{len(sidecar)} steps", "ok": len(sidecar) == total},
            {"name": "prompts byte-identical to the stored prompt", "recorded": f"{total}",
             "replayed": f"{ok_prompts} identical", "ok": ok_prompts == total},
            {"name": "decision counter equals the stored `index` (unstored decisions are skipped)",
             "recorded": f"{res['index_total']}", "replayed": f"{res['index_ok']} equal",
             "ok": res["index_ok"] == res["index_total"] == total},
            {"name": "offered actions equal the stored `actions`", "recorded": f"{total}",
             "replayed": f"{offered_ok} equal", "ok": offered_ok == total},
            {"name": "battle prefix equals stored choices_before", "recorded": f"{total}",
             "replayed": f"{prefix_ok} equal", "ok": prefix_ok == total},
            self._stop_check(c["battle"].get("stop") or "", res)]
        last = decisions[-1] if decisions else None
        steps = len(last["replies_before"]) + 1 if last else 0
        n_unstored = res["decisions"] - total
        recorded = {"outcome": f"{len(decisions)} labelled decisions, stopped: {c['battle'].get('stop')}",
                    "ok": None, "steps": steps, "bad_steps": 0, "flags": []}
        notes = ["Rebuilt with gen_sft_battle.replay_prompt's settings: the stored scenario, then the stored "
                 "replies fed through the harness (scripted turns included); each decision's prompt is compared "
                 "byte for byte with the stored one. The stub world behind the prompt uses worldgen version 1 "
                 "(these sets predate version 2, which only renames the stub room).",
                 "The label is the solver's best action; nothing here is a model's reply. The generator labels "
                 "every menu decision (at most 8) and follows the label, but WRITES only informative ones: "
                 f"{n_unstored} decision(s) in this replay were labelled and played but not stored (their prompt "
                 "is rebuilt, and no solver values exist). After the last recorded reply the replay continues "
                 "with the scripted rule's replies until the next unstored decision, the end, or a refusal "
                 f"(recorded stop: {c['battle'].get('stop')}); the battle is never played to its end here.",
                 "screen_text is composed from the simulator's text box and HUD (no pixel renderer). Reasoning: "
                 "none (a solver label has no reasoning)."]
        for step in rep["steps"]:
            if step["decision"]:
                step["reply"]["reasoning_missing"] = "none: the label comes from the solver, not a model"
        return {"sid": self.sid, "case_id": str(sc["seed"]), "arm": "label",
                "verified": {"ok": all(x["ok"] for x in checks), "checks": checks}, "commit": None,
                "recorded": recorded, "steps": rep["steps"], "notes": notes, "_decisions": sidecar}

    @staticmethod
    def _stop_check(stop: str, result: dict) -> dict:
        """Where the replay ends against the generator's recorded stop reason.

        The generator stops on: a refusal ("refused: X"), the battle ending ("battle over (n)"), the harness
        asking its planner ("runner planner"), the decision cap, or a wall-clock cap. The replay can only
        follow the recorded replies (plus scripted ones): if it reaches an end, that end must agree with the
        recorded stop; if it first meets a decision whose label was not stored, the end is beyond what the
        data holds and the check passes as 'not verifiable' (said so in the row)."""
        end, error = result["end"], result["error"]
        kind = end["kind"]
        replayed = end.get("text") or kind
        beyond = kind == "next decision not stored"
        if stop.startswith("refused: "):
            want = stop[len("refused: "):]
            ok = (kind in ("refused", "error") and want in error) or beyond
            expect = f"a refusal containing '{want}'"
        elif stop.startswith("battle over"):
            ok = (kind == "battle over" and f"({end.get('outcome')})" in stop) or beyond
            expect = f"the battle over ({stop})"
        elif stop.startswith("runner "):
            ok = (kind == "planner" and not error) or beyond
            expect = f"the harness's {stop.split()[1]} turn"
        elif stop == "decision cap":
            ok = kind == "decision cap" or beyond
            expect = "the decision cap"
        else:
            ok = beyond
            expect = f"a decision beyond the stored ones ({stop}: wall-clock, not replayable)"
        if beyond and ok:
            replayed += " (end not verifiable from the stored data)"
        return {"name": f"end of the replay vs the recorded stop '{stop}'", "recorded": expect,
                "replayed": replayed, "ok": bool(ok)}

    def _join(self, timeline: dict) -> None:
        """Judgements (stored solver scores + honest values) joined at request time."""
        by_step = {r["step"]: r for r in timeline.get("_decisions", [])}
        n_honest = 0
        for step in timeline["steps"]:
            rec = by_step.get(step["i"])
            if rec is None:
                continue
            row = rec["row"]
            solver = row["solver"]
            names = S.action_names(step["state"]["player"]["party"], step["state"]["player"]["active"])
            entry = {"actions": row["actions"], "scores": solver["scores"], "draws": solver["draws"],
                     "depth": solver["depth"], "policies": solver.get("policies"), "best": solver["label_best"],
                     "wrong": solver.get("wrong") or {}}
            j = S.solver_judgement(entry, solver["label_best"], names,
                                   f"Stored margin {solver.get('margin')} draws; informative: "
                                   f"{row.get('informative')}.", method_name="portfolio (stored with the label)")
            rec_h = honest_record(self.sid, row["seed"], row["index"])
            if rec_h is not None:
                j["honest"] = honest_block(rec_h, names, solver["label_best"])
                n_honest += 1
                if rec_h.get("inflation"):
                    step["hidden"].append({"label": "Clairvoyance inflation (clair_*.json)", "value": "clairvoyant minus "
                                           "honest win rate per action at depth 1: " + ", ".join(
                                               f"{a} {v * 100:+.1f} pts" for a, v in rec_h["inflation"].items())})
            step["judgement"] = j
        timeline["notes"] = [n for n in timeline["notes"] if not n.startswith("Honest values:")]
        timeline["notes"].append(
            f"Honest values joined for {n_honest} of {len(by_step)} decisions "
            f"({rel(CLAIR[self.sid])} for the verdicts; battle_honest.jsonl for the per-action counts where "
            "recomputed).")
