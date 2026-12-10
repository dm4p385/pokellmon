"""Executor-point sources: E7 and the executor SFT prompt sets.

One case = one executor prompt (case id = the point id, e.g. ``900100-03``):
the game paused at a moment where the model must make the next tool call.
One arm = one way of answering. A call is correct when the harness accepts it
and it makes progress on the target (docs/eval-v3.md, E7), judged by replaying
the call from the saved state.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from .. import cache, paths
from .. import world_replay as wr
from ..world_common import (CV, signature, doc_section, head_commit, ref, rel, short, stat,
                            verdict, wilson)
from ..world_data import build_world, world_json
from .base import Adapter, NotFound

import eval_executor as ex  # noqa: E402
import gen_sft_executor as gse  # noqa: E402
from pokellmon.sim.worldgen import register, unregister  # noqa: E402

ARM_LABEL = {"qwen": "Qwen 3.5 9B (prompted)", "subq": "SubQ (teacher)",
             "subq_http": "SubQ (teacher, HTTP)",
             "qwen_sft": "Qwen 3.5 9B (fine-tuned)",
             "scripted": "Scripted executor", "random": "Random valid call"}
ARM_ROLE = {"qwen": "model", "subq": "teacher", "subq_http": "teacher",
            "qwen_sft": "model", "scripted": "reference", "random": "baseline"}
ARM_GLOSS = {
    "qwen": "Qwen 3.5 9B as the executor, thinking off: it reads the prompt "
            "and answers with one tool call.",
    "subq": "The teacher LLM (SubQ) as the executor, answering the same prompt.",
    "subq_http": "The teacher LLM (SubQ) as the executor, one raw HTTP request "
                 "per prompt (the transport the final training data used).",
    "qwen_sft": "Qwen 3.5 9B with the SFT LoRA adapter, same server, template "
                "and sampling as the prompted arm.",
    "scripted": "The scripted executor: the code that carried the plan out when "
                "the data was generated; its own call at this moment.",
    "random": "A uniformly random call from those the harness would accept here.",
}


class ExecutorPoints(Adapter):
    kind = "executor_point"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.sid = cfg["sid"]
        self.title = cfg["title"]
        self.group = cfg["group"]
        self.question = cfg["question"]
        self.public = True
        self._loaded = False
        self._loaded_sig = ""
        self._checked = 0.0
        self.points: dict[str, dict] = {}
        self.arm_rows: dict[str, dict[str, dict]] = {}
        self.worlds: dict[int, dict] = {}
        self._summary = None
        self._page = None
        self._point_index: dict[tuple, str] = {}
        self._point_index_sig = None

    # -- registry --------------------------------------------------------------
    @classmethod
    def make_all(cls) -> list["ExecutorPoints"]:
        s = paths.STATES
        out = []
        for sid, folder, arms, title, ver in (
                ("e7", "executor_v5", ["qwen", "qwen_sft", "subq_http", "scripted", "random"],
                 "Executor decisions (E7, final harness)", 2),
                ("e7_v3b", "executor_v3b", ["qwen", "subq", "scripted", "random"],
                 "Executor decisions (E7 v3b, before the target fixes)", 1)):
            out.append(cls({
                "sid": sid, "title": title, "group": "eval",
                "question": "Given a target, does the model make the right next tool call?",
                "layout": "e7", "root": s / "eval" / folder,
                "prompts": s / "eval" / folder / "prompts",
                "snap": s / "eval" / folder / "snap",
                "results": s / "eval" / folder / "results",
                "arms": arms, "version": ver}))
        for v, ver in (("v4", 2), ("v3", 2), ("v2", 1), ("v1", 1)):
            out.append(cls({
                "sid": f"sft_executor_{v}",
                "title": f"Executor training prompts ({v}, scripted vs SubQ labels)",
                "group": "dataset",
                "question": "Where does the teacher's executor call fail the replay check, "
                            "compared with the scripted call?",
                "layout": "sft", "root": s / "sft" / f"executor_subq_{v}",
                "prompts": s / "sft" / f"executor_subq_{v}" / "prompts",
                "snap": s / "sft" / f"executor_{v}" / "snap",
                "arms": ["scripted", "subq"], "version": ver}))
        return out

    # -- loading ------------------------------------------------------------------
    def _load(self) -> None:
        """Load; reload when the files changed (checked every 5 s) so a source
        still being written never serves old data."""
        now = time.monotonic()
        if self._loaded and now - self._checked < 5:
            return
        sig = self._signature()
        self._checked = now
        if self._loaded and sig == self._loaded_sig:
            return
        self._loaded_sig = sig
        cfg = self.cfg
        points = {}
        for path in sorted(cfg["prompts"].glob("*.jsonl")):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            end = next((r for r in rows if r.get("kind") == "world"), {})
            for row in rows:
                if row.get("kind") == "world":
                    continue
                row["_file"] = path
                row["_world"] = end
                row["_exec_situation"] = gse.exec_situation(row)
                points[row["id"]] = row
            if end:
                self.worlds[int(end["seed"])] = end
        self.points = points
        arm_rows: dict[str, dict[str, dict]] = {}
        if cfg["layout"] == "e7":
            for arm in cfg["arms"]:
                file = cfg["results"] / f"results_{arm}.jsonl"
                rows = {}
                if file.exists():
                    for line in file.read_text().splitlines():
                        r = json.loads(line)
                        if r["id"] in points and r.get("sample", 0) == 0:
                            rows[r["id"]] = r
                arm_rows[arm] = rows
        else:
            scripted, subq = {}, {}
            for pid, r in points.items():
                scripted[pid] = {
                    "id": pid, "arm": "scripted", "reply": r.get("scripted_call", r.get("call")),
                    "call": r.get("scripted_call", r.get("call")), "error": "",
                    "parse_error": None, "correct": bool(r.get("scripted_kept")),
                    "reason": r.get("scripted_reason", ""),
                    "accepted": None, "progress": None}
                eff = r.get("effect") or {}
                subq[pid] = {
                    "id": pid, "arm": "subq", "reply": r.get("reply", ""),
                    "call": r.get("teacher_call", ""),
                    "error": r.get("teacher_error", ""),
                    "parse_error": r.get("parse_error"),
                    "correct": bool(eff.get("correct")), "reason": eff.get("reason", ""),
                    "accepted": eff.get("accepted"), "progress": eff.get("progress")}
            arm_rows = {"scripted": scripted, "subq": subq}
        self.arm_rows = {a: r for a, r in arm_rows.items() if r}
        self._loaded = True

    def arms(self) -> list[str]:
        self._load()
        return [a for a in self.cfg["arms"] if a in self.arm_rows]

    def ids(self) -> list[str]:
        self._load()
        return sorted(self.points, key=lambda i: (int(i.split("-")[0]), int(i.split("-")[1])))

    def version_of(self, row: dict) -> int:
        w = row.get("_world") or {}
        return row.get("worldgen_version", w.get("worldgen_version", self.cfg["version"]))

    def snapshot_stem(self, row: dict) -> Path:
        return self.cfg["snap"] / row["id"]

    def find_point(self, seed: int, step: int, prompt: str) -> str | None:
        """The point id for a (seed, harness step, exact prompt) triple.

        This is the join the SFT mix uses (its meta row names the world seed and
        step, not the point id). The prompt must match exactly so two prompts of
        one world at the same step are never confused.
        """
        self._load()
        if self._point_index_sig != self._loaded_sig:
            self._point_index = {(row["seed"], row.get("step"), row["prompt"]): pid
                                 for pid, row in self.points.items()}
            self._point_index_sig = self._loaded_sig
        return self._point_index.get((seed, step, prompt))

    # -- per-arm outcome ----------------------------------------------------------------
    @staticmethod
    def outcome(r: dict) -> tuple[str, bool]:
        if r.get("error"):
            return "provider error", False
        if not r.get("call"):
            return "unparsed reply", False
        if r.get("correct"):
            return "correct", True
        if r.get("accepted") is False:
            return "refused by the harness", False
        return "no progress", False

    def arm_case(self, pid: str, arm: str) -> dict | None:
        r = self.arm_rows.get(arm, {}).get(pid)
        if r is None:
            return None
        outcome, ok = self.outcome(r)
        out = {"outcome": outcome, "ok": ok, "steps": 1, "bad_steps": 0 if ok else 1,
               "flags": []}
        if not ok:
            out["first_bad_step"] = 0
            out["error"] = r.get("reason") or r.get("parse_error") or r.get("error") or ""
        row = self.points[pid]
        if arm != "scripted" and r.get("call") and r["call"] != row.get("call"):
            out["flags"].append("differs from the scripted call")
        return out

    # -- summary / page -----------------------------------------------------------------
    def _by_prompt(self, arm: str, ids=None, key=None) -> dict[str, list[float]]:
        out = defaultdict(list)
        for pid, r in self.arm_rows[arm].items():
            if ids is not None and pid not in ids:
                continue
            if key is not None and not key(self.points[pid]):
                continue
            out[pid].append(1.0 if r.get("correct") else 0.0)
        return out

    def _arm_stat(self, arm: str, ids=None, key=None, rows_note: str = "") -> dict | None:
        res = ex.bootstrap(self._by_prompt(arm, ids, key))
        if res is None:
            return None
        n = len(self._by_prompt(arm, ids, key))
        value, lo, hi = res
        file = (self.cfg["results"] / f"results_{arm}.jsonl"
                if self.cfg["layout"] == "e7" else self.cfg["prompts"])
        return stat(value, n, "rate",
                    ref(file, rows=rows_note or f"{n} prompts",
                        rule="fraction of prompts where the call is accepted and "
                             "progresses, 95% bootstrap CI over prompts "
                             "(eval_executor.bootstrap)"), lo, hi)

    def _signature(self) -> str:
        files = list(self.cfg["prompts"].glob("*.jsonl"))
        if self.cfg["layout"] == "e7":
            files += list(self.cfg["results"].glob("results_*.jsonl"))
        return signature(files)

    def summary(self) -> dict:
        self._load()
        sig = self._loaded_sig
        if self._summary is None or self._summary.get("_sig") != sig:
            out = cache.cached((f"summary-{CV}", self.sid, sig), self._build_summary)
            self._summary = dict(out, _sig=sig)
        return {k: v for k, v in self._summary.items() if k != "_sig"}

    def _build_summary(self) -> dict:
        self._load()
        arms = []
        for arm in self.arms():
            arms.append({"id": arm, "label": ARM_LABEL[arm], "role": ARM_ROLE[arm],
                         "gloss": ARM_GLOSS[arm], "n": len(self.arm_rows[arm]),
                         "score": self._arm_stat(arm)})
        return {"id": self.sid, "title": self.title, "group": self.group,
                "kind": self.kind, "question": self.question,
                "public": True, "n_cases": len(self.points), "arms": arms}

    def page(self) -> dict:
        self._load()
        sig = self._loaded_sig
        if self._page is None or self._page.get("_sig") != sig:
            out = cache.cached((f"page-{CV}", self.sid, sig), lambda: {
                "summary": self.summary(), "explain": self.cfg_explain(),
                "comparisons": self._comparisons(), "breakdowns": self._breakdowns(),
                "cases": self._cases()})
            self._page = dict(out, _sig=sig)
        return {k: v for k, v in self._page.items() if k != "_sig"}

    def cfg_explain(self) -> dict:
        if self.cfg["layout"] == "e7":
            rule = doc_section("- **E7. Executor decisions** (simulator", "- **E6. FireRed episodes**")
            return {
                "what": ("The model is the executor in live runs: after the planner picks "
                         "a target, it makes every walking call and answers every dialogue, "
                         "menu and yes/no box. This eval pauses scripted episodes at 400 "
                         "such moments on held-out worlds, shows each arm the exact prompt "
                         "the harness would send, and replays its answer from the saved "
                         "game to see whether it worked."),
                "scoring_rule": rule,
                "rule_source": ref("docs/eval-v3.md", rows="Amendment 1, E7",
                                   rule="a reply is correct when the harness accepts it "
                                        "and it makes progress on the current target"),
                "cannot_show": [
                    "Battles (they have their own evals) and multi-step play: each prompt is one call.",
                    "Whether a correct call is the best call: progress is a low bar, not an optimum.",
                    "One sample per arm per prompt, so a model's variance is not shown.",
                    "Only 4 prompts per world, evenly spaced: rare moments (a failed call to recover from) are rare here.",
                    "Whether the world generator's version matters: this set is version 1 worlds (version 2 crashes the saved states).",
                ],
            }
        return {
            "what": ("Executor training prompts: moments in generated worlds where the "
                     "executor must make the next call, with two labels for each: the "
                     "scripted executor's call and the teacher's (SubQ). Both are replayed "
                     "from the saved game; the teacher's call is kept as a training label "
                     "only when the replay shows it was accepted and made progress. This "
                     "page shows where the teacher fails, by situation."),
            "scoring_rule": ("A label is KEPT when the harness accepted the call and it made "
                             "progress on the target (spike/gen_sft_executor.py label_reply, "
                             "the same replay check as E7): the target was reached, or the "
                             "walking distance to it over seen tiles dropped, or the "
                             "dialogue/menu advanced as the screen asks."),
            "rule_source": ref("spike/gen_sft_executor.py", rows="label_reply; eval_executor.replay"),
            "cannot_show": [
                "Held-out performance: these are training seeds, not E7.",
                "Why the teacher chose a call: only the final reply is stored.",
                "Whether a kept label is the best call, only that it worked.",
            ],
        }

    def sit(self, row: dict) -> str:
        return row["_exec_situation"]

    def _breakdowns(self) -> list[dict]:
        arms = self.arms()
        out = []
        for by, key in (("situation", lambda r: self.sit(r)),
                        ("screen", lambda r: r.get("situation", "?"))):
            if by == "screen" and self.cfg["layout"] != "e7":
                continue
            values = sorted({key(r) for r in self.points.values()})
            rows = []
            for v in values:
                per = {}
                for arm in arms:
                    s = self._arm_stat(arm, key=lambda r, v=v, key=key: key(r) == v)
                    if s:
                        per[arm] = s
                rows.append({"key": v, "label": sit_words(v), "per_arm": per})
            out.append({"by": by if by == "situation" else "screen situation", "rows": rows})
        # by tool the arm called
        tools = sorted({(r.get("call") or "(none)").split("(")[0]
                        for arm in arms for r in self.arm_rows[arm].values()})
        rows = []
        for tool in tools:
            per = {}
            for arm in arms:
                rs = [r for r in self.arm_rows[arm].values()
                      if (r.get("call") or "(none)").split("(")[0] == tool]
                if not rs:
                    continue
                k = sum(bool(r.get("correct")) for r in rs)
                v, lo, hi = wilson(k, len(rs))
                per[arm] = stat(v, len(rs), "rate",
                                ref(self.cfg["prompts"], rows=f"{len(rs)} replies that called {tool}",
                                    rule="share of that arm's calls of this tool that were correct"),
                                lo, hi)
            rows.append({"key": tool, "label": f"calls to {tool}", "per_arm": per})
        out.append({"by": "tool called", "rows": rows})
        return out

    def _comparisons(self) -> list[dict]:
        arms = self.arms()
        pairs = [("subq", "scripted"), ("subq", "random"), ("qwen", "scripted"),
                 ("qwen", "random"), ("qwen", "subq")] if self.cfg["layout"] == "e7" \
            else [("subq", "scripted")]
        out = []
        for a, b in pairs:
            if a not in arms or b not in arms:
                continue
            ids = sorted(set(self.arm_rows[a]) & set(self.arm_rows[b]))
            both = sum(self.arm_rows[a][i]["correct"] and self.arm_rows[b][i]["correct"] for i in ids)
            oa = sum(self.arm_rows[a][i]["correct"] and not self.arm_rows[b][i]["correct"] for i in ids)
            ob = sum(self.arm_rows[b][i]["correct"] and not self.arm_rows[a][i]["correct"] for i in ids)
            neither = len(ids) - both - oa - ob
            diffs = {i: [float(bool(self.arm_rows[a][i]["correct"]))
                         - float(bool(self.arm_rows[b][i]["correct"]))] for i in ids}
            value, lo, hi = ex.bootstrap(diffs)
            la, lb = ARM_LABEL[a], ARM_LABEL[b]
            words = (f"Of {len(ids)} prompts, both got it right on {both}, only {la} on "
                     f"{oa}, only {lb} on {ob}, neither on {neither}.")
            out.append({
                "a": a, "b": b, "metric": "correct", "n": len(ids), "both": both,
                "only_a": oa, "only_b": ob, "neither": neither,
                "diff": stat(value, len(ids), "rate",
                             ref(self.cfg["prompts"], rows=f"{len(ids)} shared prompts",
                                 rule="paired bootstrap over prompts of the per-prompt "
                                      "difference, 10,000 resamples, seed 0 "
                                      "(eval_executor.bootstrap)"), lo, hi),
                "verdict": words + " " + verdict(la, lb, value, lo, hi, "correct calls"),
            })
        return out

    def title_of(self, row: dict) -> str:
        return point_title(row, self.sit(row))

    def _cases(self) -> list[dict]:
        out = []
        arms = self.arms()
        for pid in self.ids():
            row = self.points[pid]
            per = {a: self.arm_case(pid, a) for a in arms if pid in self.arm_rows[a]}
            out.append({"case_id": pid, "title": self.title_of(row),
                        "tags": [self.sit(row), row.get("situation", "")],
                        "situation": self.sit(row), "per_arm": per})
        return out

    # -- case ----------------------------------------------------------------------------
    def _row(self, case_id: str) -> dict:
        self._load()
        if case_id not in self.points:
            raise NotFound(f"no point {case_id} in {self.sid}")
        return self.points[case_id]

    def case(self, case_id: str) -> dict:
        row = self._row(case_id)
        version = self.version_of(row)
        t = row.get("target") or {}
        note = (f"{sit_words(self.sit(row))}. Screen: {row.get('situation')}; "
                f"target {t.get('label', 'none')} ({t.get('kind', '-')}); player at "
                f"{tuple(row.get('position', []))} in {row.get('map')}; harness step "
                f"{row.get('step')}. The saved game is "
                f"{rel(self.snapshot_stem(row))}.state.")
        return {"sid": self.sid, "case_id": case_id, "title": self.title_of(row),
                "setup": {"kind": "point", "seed": row["seed"], "note": note},
                "arms": [a for a in self.arms() if case_id in self.arm_rows[a]],
                "world_ref": f"/api/world/{self.sid}/{version}/{row['seed']}.json"}

    def world(self, version: int, seed: int) -> dict:
        self._load()
        if seed not in {r["seed"] for r in self.points.values()}:
            raise NotFound(f"no world {seed} in {self.sid}")
        return cache.cached((f"world-{CV}", self.sid, version, seed),
                            lambda: world_json(seed, battle_gates=seed % 2 == 1,
                                               first_stage_starter=True,
                                               worldgen_version=version))

    # -- timeline -------------------------------------------------------------------------
    def timeline(self, case_id: str, arm: str) -> dict:
        row = self._row(case_id)
        if arm not in self.arm_rows or case_id not in self.arm_rows[arm]:
            raise NotFound(f"arm {arm} has no answer for {case_id}")
        return cache.cached((f"timeline-{CV}", self.sid, case_id, arm),
                            lambda: self._build_timeline(row, arm))

    def _build_timeline(self, row: dict, arm: str) -> dict:
        started = time.monotonic()
        r = self.arm_rows[arm][row["id"]]
        version = self.version_of(row)
        seed = row["seed"]
        stem = self.snapshot_stem(row)
        checks, notes = [], []
        state = None
        restored_prompt = None
        effects: dict[str, dict] = {}
        calls = []
        if r.get("call"):
            calls.append(r["call"])
        sc = row.get("call")
        if sc and sc not in calls:
            calls.append(sc)
        for c in (row.get("candidates") or {}) if isinstance(row.get("candidates"), dict) else []:
            if c not in calls:
                calls.append(c)
        failure = ""
        with wr.REPLAY_LOCK:
            world = build_world(seed, battle_gates=seed % 2 == 1,
                                first_stage_starter=True, worldgen_version=version)
            register(world)
            try:
                try:
                    info = wr.exec_restore(world, stem, seed)
                    state, restored_prompt = info["world_state"], info["prompt"]
                except Exception as exc:  # noqa: BLE001 - a stale pickle is a cache problem
                    failure = f"{type(exc).__name__}: {exc}"
                if not failure:
                    for c in calls:
                        try:
                            effects[c] = ex.replay(seed, stem, c, world, version)
                        except Exception as exc:  # noqa: BLE001
                            effects[c] = {"accepted": False, "progress": False,
                                          "correct": False,
                                          "reason": f"replay failed: {exc}", "result": ""}
            finally:
                unregister(world)
        stored_prompt = row["prompt"]
        if failure:
            checks.append({"name": "saved game restores", "recorded": "a pickled game state",
                           "replayed": failure, "ok": False})
            notes.append("The pickled state could not be restored (the pickle is tied to the "
                         "code at build time); the stored prompt and stored verdicts are "
                         "shown, with no replayed state.")
            state = {"kind": "world", "map": "", "map_name": row.get("map", ""),
                     "x": row["position"][0], "y": row["position"][1], "path": [],
                     "flags": [], "party": [], "situation": row.get("situation", "")}
        else:
            checks.append({"name": "prompt re-rendered from the saved game equals the stored prompt",
                           "recorded": f"{len(stored_prompt)} chars",
                           "replayed": f"{len(restored_prompt)} chars",
                           "ok": wr.stable(stored_prompt) == wr.stable(restored_prompt)})
            call = r.get("call")
            if call:
                e = effects[call]
                for name, stored, now in (
                        ("call is correct (accepted and progresses)", r.get("correct"), e.get("correct")),
                        ("reason for the verdict", r.get("reason"), e.get("reason"))):
                    if name.startswith("call") or stored is not None:
                        checks.append({"name": name, "recorded": str(stored),
                                       "replayed": str(now), "ok": stored == now})
                for key in ("accepted", "progress"):
                    if r.get(key) is not None:
                        checks.append({"name": f"call is {key}", "recorded": str(r[key]),
                                       "replayed": str(effects[call].get(key)),
                                       "ok": r[key] == effects[call].get(key)})
            else:
                checks.append({"name": "an unparsed reply has no call to replay",
                               "recorded": "no call", "replayed": "no call", "ok": True})
        step = self._step(row, arm, r, effects, state, stored_prompt)
        recorded = self.arm_case(row["id"], arm)
        notes += [
            "The game is restored from the saved snapshot of this moment "
            f"({rel(stem)}.state) and every call is replayed from it.",
            "The reference panel lists the calls the grader tried (each is replayed "
            "from the same saved game); the model never saw these effects.",
            f"Replayed with worldgen version {version} (recorded for this source; "
            "the files themselves do not store a version)."
            if "worldgen_version" not in row else f"Worldgen version {version}.",
            "Commit not recorded in this file; explorer code HEAD: "
            f"{head_commit() or 'unknown'}.",
            f"replayed in {round(time.monotonic() - started, 1)} s",
        ]
        return {"sid": self.sid, "case_id": row["id"], "arm": arm,
                "verified": {"ok": all(c["ok"] for c in checks), "checks": checks},
                "commit": None, "recorded": recorded, "steps": [step], "notes": notes}

    def _step(self, row, arm, r, effects, state, stored_prompt) -> dict:
        call = r.get("call") or None
        effect = effects.get(call) if call else None
        cands = []
        for c, e in effects.items():
            cands.append({"call": c, "accepted": bool(e.get("accepted")),
                          "progress": bool(e.get("progress")),
                          "correct": bool(e.get("correct")),
                          "reason": e.get("reason", "")})
        sc = row.get("call")
        judgement = {"kind": "candidates", "candidates": cands,
                     "chosen": call, "correct": (bool(effect.get("correct")) if effect else
                                                 (False if not call else None))}
        events = []
        if effect:
            events.append({"type": "effect", "text": effect.get("reason", "")})
            if effect.get("situation_before") != effect.get("situation_after"):
                events.append({"type": "situation",
                               "text": f"screen went from {effect.get('situation_before')} "
                                       f"to {effect.get('situation_after')}"})
            if effect.get("distance_before") is not None:
                events.append({"type": "distance",
                               "text": f"walking distance to the target over seen tiles: "
                                       f"{effect.get('distance_before')} before, "
                                       + (f"{effect.get('distance_after')} after"
                                          if effect.get('distance_after') is not None
                                          else "none after (target reached or left the map)")})
            if effect.get("position_after"):
                events.append({"type": "position",
                               "text": f"player ends at {tuple(effect['position_after'])}"})
        result_text = (effect.get("result") or effect.get("reason") or "") if effect else (
            r.get("parse_error") or r.get("error") or "no call to run")
        error = r.get("parse_error") or r.get("error") or None
        reasoning_missing = {
            "scripted": "not a model: the scripted executor's own call",
            "random": "not a model: a random valid call",
        }.get(arm, "not recorded: only the final reply was stored")
        text = row.get("text") or ""
        return {
            "i": 0, "t_label": f"point {row['id']}",
            "role": "scripted" if arm == "scripted" else "executor", "decision": True,
            "seen": {"prompt": stored_prompt, **({"screen_text": text} if text else {})},
            "reply": {"raw": r.get("reply") or None, "reasoning": None,
                      "reasoning_missing": reasoning_missing,
                      "parsed": call, "valid": bool(call),
                      **({"error": str(error)} if error else {})},
            "result": {"text": result_text, "events": events},
            "state": state, "hidden": [], "judgement": judgement,
            "source": ref(self.cfg["results"] / f"results_{arm}.jsonl"
                          if self.cfg["layout"] == "e7" else row["_file"],
                          rows=f"id={row['id']}"),
        }


def sit_words(key: str) -> str:
    return {
        "person": "walk to a person and talk (target is a person)",
        "sign": "walk to a sign and read it",
        "door": "walk to a door and go through",
        "edge": "leave the map through an edge",
        "area": "explore toward an unseen area",
        "choice": "answer a yes/no box",
        "dialogue": "dialogue text on screen",
        "menu": "a menu is open",
        "party_menu": "the party menu is open",
        "naming": "a nickname prompt",
        "intro_menu": "an intro menu",
        "bag_menu": "the bag menu is open",
        "free": "free walking",
        "free_failed": "free walking after a failed call (recovery)",
        "choice_failed": "yes/no box after a failed call",
        "other": "other target",
    }.get(key, key)


def point_title(row: dict, sit: str) -> str:
    t = row.get("target") or {}
    where = row.get("map", "?")
    label = t.get("label", "")
    text = short(row.get("text") or "", 50)
    base = {
        "person": f"talk to {label} in {where}",
        "sign": f"read sign {label} in {where}",
        "door": f"walk to door {label} in {where}",
        "edge": f"leave {where} through edge {label}",
        "area": f"explore toward unseen area {label} in {where}",
        "choice": f"yes/no box in {where}: \"{text}\"",
        "dialogue": f"dialogue in {where}: \"{text}\"",
        "free_failed": f"recover after a failed call in {where} (target {label or 'none'})",
    }.get(sit)
    if base is None:
        base = f"{sit_words(sit)} in {where}" + (f" (target {label})" if label else "")
    return base[0].upper() + base[1:]
