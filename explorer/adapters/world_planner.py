"""World-episode sources: E3 and the planner SFT worlds.

One case = one generated world (case id = the seed). One arm = one planner
(a model, a rule, or the quest oracle). A timeline is rebuilt by replaying the
world from its seed with the arm's recorded replies (model arms) or by running
the cheap arm itself, then verified against the recorded run.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from .. import cache, paths
from .. import world_replay as wr
from ..world_common import (CV, cached_if, read_cached, doc_section, head_commit, ref, rel, short, stat,
                            verdict, wilson)
from ..world_data import chain_length, map_key, world_json, build_world
from .base import Adapter, NotFound

import eval_episodes as ee  # noqa: E402

GLOSS = {
    "oracle": "A scripted player that knows the quest's exact answer: it always "
              "picks the label with the best true score, and stops when none "
              "beats staying put. The ceiling, not a perfect player.",
    "explorer": "A scripted player that explores systematically: first a person, "
                "then a sign, a door not yet entered, an edge not yet crossed, "
                "then an unseen area.",
    "random": "Picks uniformly among the labels the game would accept.",
    "qwen": "Qwen 3.5 9B as the planner, thinking off (the model being trained).",
    "subq": "The teacher LLM (SubQ) as the planner.",
    "deepseek": "The first teacher LLM (DeepSeek) as the planner.",
}
ROLE = {"oracle": "reference", "explorer": "baseline", "random": "baseline",
        "qwen": "model", "subq": "teacher", "deepseek": "teacher"}
LABEL = {"oracle": "Quest oracle", "explorer": "Systematic explorer",
         "random": "Random label", "qwen": "Qwen 3.5 9B (prompted)",
         "subq": "SubQ (teacher)", "deepseek": "DeepSeek (teacher)"}
CHEAP = ("oracle", "explorer", "random")


def sha(items) -> str:
    return hashlib.sha1(json.dumps(items, sort_keys=True, default=str)
                        .encode()).hexdigest()[:8]


class PlannerWorlds(Adapter):
    kind = "world"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.sid = cfg["sid"]
        self.title = cfg["title"]
        self.group = cfg["group"]
        self.question = cfg["question"]
        self.public = True
        self._data: dict | None = None
        self._checked = 0.0
        self._loaded_sig = ""
        self._unverified: dict = {}
        self._summary: dict | None = None
        self._page: dict | None = None
        self._meta: dict[int, dict] = {}

    # -- loading ------------------------------------------------------------
    def _folder(self, arm: dict) -> Path:
        root = self.cfg["root"]
        return root / arm["dir"] if self.cfg["layout"] == "e3" else root / "worlds"

    def _load(self) -> dict:
        """Read the files; re-read when they changed (checked every 5 s), so a
        still-running source (E3 SubQ, planner_subq_v3) never serves old data."""
        now = time.monotonic()
        if self._data is not None and now - self._checked < 5:
            return self._data
        sig = self._signature()
        self._checked = now
        if self._data is not None and sig == self._loaded_sig:
            return self._data
        data: dict[str, dict[int, dict]] = {}
        for arm in self.cfg["arms"]:
            worlds: dict[int, dict] = {}
            folder = self._folder(arm)
            for path in sorted(folder.glob("*.jsonl")):
                if path.name.endswith(".provider_failed.jsonl"):
                    continue
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                end = next((r for r in rows if r.get("kind") == "world"), None)
                if end is None:
                    continue
                decisions = []
                for row in rows:
                    if row.get("kind") != "decision":
                        continue
                    decisions.append({k: v for k, v in row.items()
                                      if k not in ("prompt", "key")})
                worlds[int(end["seed"])] = {"world": end, "decisions": decisions,
                                            "file": path}
            data[arm["id"]] = worlds
        self._data, self._loaded_sig = data, sig
        return data

    def _arms(self) -> list[dict]:
        data = self._load()
        return [a for a in self.cfg["arms"] if data.get(a["id"])]

    def seeds(self) -> list[int]:
        data = self._load()
        return sorted({s for worlds in data.values() for s in worlds})

    def _signature(self) -> str:
        parts = []
        for arm in self.cfg["arms"]:
            folder = self._folder(arm)
            files = [p for p in folder.glob("*.jsonl")
                     if not p.name.endswith(".provider_failed.jsonl")]
            parts.append((arm["id"], len(files),
                          max((p.stat().st_mtime_ns for p in files), default=0)))
        return sha(parts)

    # -- per-world metadata ---------------------------------------------------
    def params(self, seed: int) -> dict:
        data = self._load()
        end = next((w[seed]["world"] for w in data.values() if seed in w), {})
        d = self.cfg["defaults"]
        return {"worldgen_version": end.get("worldgen_version", d["worldgen_version"]),
                "first_stage_starter": end.get("first_stage_starter",
                                               d["first_stage_starter"]),
                "battle_gates": end.get("battle_gates", seed % 2 == 1),
                "battle_name": end.get("battle_player", d["battle_name"])}

    def meta(self, seed: int) -> dict:
        if seed not in self._meta:
            p = self.params(seed)
            world = build_world(seed, battle_gates=p["battle_gates"],
                                first_stage_starter=p["first_stage_starter"],
                                worldgen_version=p["worldgen_version"])
            self._meta[seed] = {
                "chain": len(world.quest.steps),
                "start_map": world.maps[world.start[0]]["name"],
                "steps": list(world.quest.steps),
                "n_maps": len(world.maps), **p}
        return self._meta[seed]

    def final_progress(self, seed: int, end: dict) -> int:
        """Quest steps done at the end; older world lines store only the flags."""
        if "final_progress" in end:
            return end["final_progress"]
        steps = set(self.meta(seed)["steps"])
        return sum(f in steps for f in end.get("quest_flags") or [])

    def progress_of(self, seed: int, end: dict) -> float:
        if "progress_fraction" in end:
            return end["progress_fraction"]
        chain = self.meta(seed)["chain"]
        return self.final_progress(seed, end) / chain if chain else 0.0

    @staticmethod
    def cause_of(end: dict) -> str:
        return end.get("stop_cause") or ee.stop_cause(end.get("stop", "error"))

    @staticmethod
    def bad_decisions(entry: dict) -> list[dict]:
        return [d for d in entry["decisions"] if ee.refused(d)]

    # -- arm/case summaries ---------------------------------------------------
    def arm_case(self, seed: int, arm: str) -> dict | None:
        entry = self._load().get(arm, {}).get(seed)
        if entry is None:
            return None
        end = entry["world"]
        bad = self.bad_decisions(entry)
        cause = self.cause_of(end)
        flags = []
        if cause == "whiteout":
            flags.append("whiteout")
        if end.get("provider_errors"):
            flags.append("provider errors retried")
        out = {"outcome": cause, "ok": bool(self.badge(end)),
               "score": self.progress_of(seed, end), "steps": end.get("steps", 0),
               "bad_steps": len(bad), "flags": flags}
        if bad:
            out["first_bad_step"] = bad[0].get("step", 0)
        if cause == "refusal":
            out["error"] = end.get("stop", "")
        return out

    @staticmethod
    def badge(end: dict) -> bool:
        if "badge" in end:
            return bool(end["badge"])
        return "badge" in (end.get("quest_flags") or []) or end.get("stop") == "quest done"

    # -- summary ----------------------------------------------------------------
    def _progress_stat(self, arm: str) -> dict:
        worlds = self._load()[arm]
        fractions = [self.progress_of(s, e["world"]) for s, e in sorted(worlds.items())]
        value, lo, hi = ee.bootstrap_ci(fractions)
        folder = self._folder(next(a for a in self.cfg["arms"] if a["id"] == arm))
        commits = sorted({e["world"].get("commit", "")[:7] for e in worlds.values()
                          if e["world"].get("commit")})
        return stat(value, len(fractions), "fraction",
                    ref(folder, rows=f"{len(fractions)} world lines",
                        rule="mean quest progress fraction over worlds, 95% "
                             "bootstrap CI (10,000 resamples, seed 0)",
                        commit=", ".join(commits) or None), lo, hi)

    def summary(self) -> dict:
        self._load()
        sig = self._loaded_sig
        if self._summary is not None and self._summary.get("_sig") == sig:
            return {k: v for k, v in self._summary.items() if k != "_sig"}
        out = cache.cached((f"summary-{CV}", self.sid, sig), self._build_summary)
        self._summary = dict(out, _sig=sig)
        return out

    def _build_summary(self) -> dict:
        arms = []
        for arm in self._arms():
            worlds = self._load()[arm["id"]]
            arms.append({"id": arm["id"], "label": LABEL.get(arm["id"], arm["id"]),
                         "role": ROLE.get(arm["id"], "model"),
                         "gloss": arm.get("gloss") or GLOSS.get(arm["id"], ""),
                         "n": len(worlds), "score": self._progress_stat(arm["id"])})
        return {"id": self.sid, "title": self.title, "group": self.group,
                "kind": self.kind, "question": self.question, "public": True,
                "n_cases": len(self.seeds()), "arms": arms}

    # -- page ---------------------------------------------------------------------
    def page(self) -> dict:
        self._load()
        sig = self._loaded_sig
        if self._page is not None and self._page.get("_sig") == sig:
            return {k: v for k, v in self._page.items() if k != "_sig"}
        page = cache.cached((f"page-{CV}", self.sid, sig), self._build_page)
        self._page = dict(page, _sig=sig)
        return page

    def _build_page(self) -> dict:
        arms = [a["id"] for a in self._arms()]
        return {"summary": self.summary(),
                "explain": self.cfg["explain"](self),
                "comparisons": self._comparisons(arms),
                "breakdowns": self._breakdowns(arms),
                "cases": self._cases(arms)}

    def _comparisons(self, arms: list[str]) -> list[dict]:
        data = self._load()
        out = []
        pairs = []
        if self.cfg["layout"] == "e3":
            for name in arms:
                for base in ("random", "explorer"):
                    if name != base and base in arms:
                        pairs.append((name, base))
            for a, b in (("oracle", "explorer"),):
                pass
        else:
            return []
        seen = set()
        for name, base in pairs:
            if (name, base) in seen:
                continue
            seen.add((name, base))
            for excl in (False, True):
                seeds = sorted(set(data[name]) & set(data[base]))
                if excl:
                    seeds = [s for s in seeds
                             if not self.refused_world(data[name][s])
                             and not self.refused_world(data[base][s])]
                diffs = [self.progress_of(s, data[name][s]["world"])
                         - self.progress_of(s, data[base][s]["world"]) for s in seeds]
                value, lo, hi = ee.bootstrap_ci(diffs)
                ahead = sum(d > 1e-12 for d in diffs)
                behind = sum(d < -1e-12 for d in diffs)
                tie_pos = sum(abs(d) <= 1e-12 and
                              self.progress_of(s, data[name][s]["world"]) > 0
                              for d, s in zip(diffs, seeds))
                tie_zero = len(diffs) - ahead - behind - tie_pos
                na, nb = LABEL.get(name, name), LABEL.get(base, base)
                tag = " (worlds where neither arm was refused)" if excl else ""
                words = (f"{na} got further than {nb} in {ahead} of {len(diffs)} "
                         f"worlds, {nb} got further in {behind}; "
                         f"{tie_pos + tie_zero} tied ({tie_zero} of them with no "
                         f"quest step by either).")
                out.append({
                    "a": name, "b": base,
                    "metric": "progress" + (" (neither refused)" if excl else ""),
                    "n": len(diffs), "both": tie_pos, "only_a": ahead,
                    "only_b": behind, "neither": tie_zero,
                    "diff": stat(value, len(diffs), "fraction",
                                 ref(self.cfg["root"], rows=f"{len(diffs)} shared worlds{tag}",
                                     rule="paired bootstrap over worlds, 10,000 "
                                          "resamples, seed 0 (eval_episodes.paired)"),
                                 lo, hi),
                    "verdict": words + " " + verdict(na, nb, value, lo, hi,
                                                     "quest progress"),
                })
        return out

    @staticmethod
    def refused_world(entry: dict) -> bool:
        return ee.refused_world(entry)

    def _breakdowns(self, arms: list[str]) -> list[dict]:
        data = self._load()
        out = []
        src = lambda arm: ref(self._folder(next(a for a in self.cfg["arms"] if a["id"] == arm)),
                              rows="world lines")
        causes = []
        for arm in arms:
            for e in data[arm].values():
                c = self.cause_of(e["world"])
                if c not in causes:
                    causes.append(c)
        rows = []
        for cause in sorted(causes):
            per = {}
            for arm in arms:
                n = len(data[arm])
                k = sum(self.cause_of(e["world"]) == cause for e in data[arm].values())
                v, lo, hi = wilson(k, n)
                per[arm] = stat(v, n, "rate", src(arm), lo, hi)
            rows.append({"key": cause, "label": cause_words(cause), "per_arm": per})
        out.append({"by": "stop cause", "rows": rows})
        # quest step reached (at least k steps)
        longest = max((self.meta(s)["chain"] for arm in arms for s in data[arm]),
                      default=0)
        rows = []
        for k in range(1, longest + 1):
            per = {}
            for arm in arms:
                n = len(data[arm])
                hit = sum(self.final_progress(sd, e["world"]) >= k
                          for sd, e in data[arm].items())
                v, lo, hi = wilson(hit, n)
                per[arm] = stat(v, n, "rate", src(arm), lo, hi)
            rows.append({"key": f"step{k}", "label": f"reached at least quest step {k}",
                         "per_arm": per})
        out.append({"by": "quest step reached", "rows": rows})
        # by planner trigger: how often the harness refused the plan
        triggers = sorted({d.get("trigger", "?") for arm in arms
                           for e in data[arm].values() for d in e["decisions"]})
        rows = []
        for trig in triggers:
            per = {}
            for arm in arms:
                ds = [d for e in data[arm].values() for d in e["decisions"]
                      if d.get("trigger", "?") == trig]
                if not ds:
                    continue
                k = sum(ee.refused(d) for d in ds)
                v, lo, hi = wilson(k, len(ds))
                per[arm] = stat(v, len(ds), "rate", src(arm),
                                lo, hi)
            if per:
                rows.append({"key": trig, "label": f"planner asked because: {trig}"
                             " (share refused by the harness)", "per_arm": per})
        out.append({"by": "trigger", "rows": rows})
        # first rejection reasons
        reasons: Counter = Counter()
        for arm in arms:
            for e in data[arm].values():
                for d in e["decisions"]:
                    if d.get("first_rejected"):
                        reasons[reason_key(d["first_rejected"])] += 1
        rows = []
        for key, _ in reasons.most_common(12):
            per = {}
            for arm in arms:
                n = sum(len(e["decisions"]) for e in data[arm].values())
                k = sum(reason_key(d["first_rejected"]) == key
                        for e in data[arm].values() for d in e["decisions"]
                        if d.get("first_rejected"))
                v, lo, hi = wilson(k, n)
                per[arm] = stat(v, n, "rate", src(arm), lo, hi)
            rows.append({"key": key, "label": key, "per_arm": per})
        out.append({"by": "first rejection", "rows": rows})
        return out

    def _cases(self, arms: list[str]) -> list[dict]:
        data = self._load()
        rows = []
        for seed in self.seeds():
            m = self.meta(seed)
            per = {arm: self.arm_case(seed, arm) for arm in arms if seed in data[arm]}
            tags = [f"{m['chain']} quest steps",
                    "trainer gates" if m["battle_gates"] else "no trainer gates"]
            row = {"case_id": str(seed),
                   "title": f"{m['start_map']} start, {m['chain']} quest steps, "
                            f"{'with' if m['battle_gates'] else 'no'} trainer gates "
                            f"(seed {seed})",
                   "tags": tags, "per_arm": per}
            div = {}
            names = [a for a in arms if seed in data[a]]
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    k = first_label_difference(data[a][seed]["decisions"],
                                               data[b][seed]["decisions"])
                    if k is not None:
                        div[f"{a}|{b}"] = data[a][seed]["decisions"][k].get("step", 0) \
                            if k < len(data[a][seed]["decisions"]) else 0
            if div:
                row["first_divergence"] = div
            rows.append(row)
        return rows

    # -- case ---------------------------------------------------------------------
    def case(self, case_id: str) -> dict:
        seed = self._seed(case_id)
        data = self._load()
        m = self.meta(seed)
        arms = [a["id"] for a in self._arms() if seed in data[a["id"]]]
        world = world_json(seed, battle_gates=m["battle_gates"],
                           first_stage_starter=m["first_stage_starter"],
                           worldgen_version=m["worldgen_version"])
        return {"sid": self.sid, "case_id": case_id,
                "title": f"{m['start_map']} start, {m['chain']} quest steps, "
                         f"{'with' if m['battle_gates'] else 'no'} trainer gates "
                         f"(seed {seed})",
                "setup": {"kind": "world", "seed": seed,
                          "worldgen_version": m["worldgen_version"],
                          "quest_steps": world["quest"]["steps_plain"],
                          "start_map": m["start_map"]},
                "arms": arms,
                "world_ref": f"/api/world/{self.sid}/{m['worldgen_version']}/{seed}.json"}

    def _seed(self, case_id: str) -> int:
        try:
            seed = int(case_id)
        except ValueError as exc:
            raise NotFound(f"bad case id {case_id}") from exc
        if seed not in self.seeds():
            raise NotFound(f"no world {seed} in {self.sid}")
        return seed

    def world(self, version: int, seed: int) -> dict:
        if seed not in self.seeds():
            raise NotFound(f"no world {seed} in {self.sid}")
        p = self.params(seed)
        return cache.cached((f"world-{CV}", self.sid, version, seed),
                            lambda: world_json(seed, battle_gates=p["battle_gates"],
                                               first_stage_starter=p["first_stage_starter"],
                                               worldgen_version=version))

    # -- timeline -----------------------------------------------------------------
    def timeline(self, case_id: str, arm: str) -> dict:
        seed = self._seed(case_id)
        entry = self._load().get(arm, {}).get(seed)
        if entry is None:
            raise NotFound(f"arm {arm} has no episode for world {seed}")
        return cached_if((f"timeline-{CV}", self.sid, case_id, arm),
                         lambda: self._build_timeline(seed, arm, entry),
                         keep=lambda t: t["verified"]["ok"], memory=self._unverified)

    def stored_replies(self, entry: dict) -> list[dict]:
        out = []
        for d in entry["decisions"]:
            out.append({"reply": d.get("reply", d.get("raw", "")),
                        "repair_reply": d.get("repair_reply", d.get("repair_raw", ""))})
        return out

    def _build_timeline(self, seed: int, arm: str, entry: dict) -> dict:
        started = time.monotonic()
        p = self.params(seed)
        end = entry["world"]
        is_cheap = arm in CHEAP
        replies = None if is_cheap else self.stored_replies(entry)
        max_decisions = end.get("max_decisions") or (
            end["decisions"] if end.get("stop") == "decision cap" else 100)
        best = None
        attempts = 0
        log_parts = (f"battlelog-{CV}", self.sid, str(seed), arm)
        stored = read_cached(log_parts)
        stored_log = list(stored["calls"]) if stored and stored.get("calls") else None
        if stored_log is None and end.get("battle_calls"):
            stored_log = list(end["battle_calls"])  # logged by the data run itself
        for attempt in range(2):
            attempts += 1
            # A verified earlier run's battle calls are fed back exactly, which
            # makes every later rebuild deterministic (record, then replay).
            res = wr.run_planner_world(
                seed, arm, replies=replies,
                worldgen_version=p["worldgen_version"],
                first_stage_starter=p["first_stage_starter"],
                battle_name=p["battle_name"], max_decisions=max_decisions,
                battle_log=list(stored_log) if stored_log and attempt == 0 else None,
                uncapped=attempt == 0,
                target_fixes=bool(end.get("target_fixes")))
            verified = self.verify(entry, res)
            score = sum(c["ok"] for c in verified["checks"])
            if best is None or score > best[0]:
                best = (score, res, verified)
            if verified["ok"] or not (res["battle_log"] and p["battle_name"] == "solver_fast"):
                break  # exact, or no wall-clock-capped battle: another attempt cannot differ
            stored_log = None  # a stale log that no longer fits: record afresh
        _, res, verified = best
        world = build_world(seed, battle_gates=p["battle_gates"],
                            first_stage_starter=p["first_stage_starter"],
                            worldgen_version=p["worldgen_version"])
        drows = [r for r in res["rows"] if r.get("kind") == "decision"]
        if self.cfg["layout"] == "sft":
            for row, stored in zip(drows, self.full_rows(entry)):
                if stored.get("prompt") and stored.get("step") == row.get("step"):
                    row["prompt"] = stored["prompt"]
        source_file = rel(entry["file"])
        steps = wr.contract_steps(res["steps"], drows, world, arm=arm,
                                  hide_oracle=(arm == "oracle"),
                                  source_file=source_file)
        harness_steps = [raw["harness_step"] for raw in res["steps"]]
        indexes = [st["i"] for st in steps]
        ok_numbering = indexes == harness_steps == list(range(len(steps)))
        verified["checks"].append({
            "name": "step numbering equals harness steps",
            "recorded": f"{len(harness_steps)} harness steps, first {harness_steps[:1]}, "
                        f"last {harness_steps[-1:]}",
            "replayed": f"{len(indexes)} Steps, first {indexes[:1]}, last {indexes[-1:]}",
            "ok": ok_numbering})
        verified["ok"] = verified["ok"] and ok_numbering
        if res["battle_log"] and verified["ok"]:
            # only a run that matched the recording may become the record
            cache.cached(log_parts, lambda: {"calls": res["battle_log"]})
        notes = self._notes(arm, p, res, entry)
        if attempts > 1:
            notes.append(
                "The replay was run twice, first without the fast battle solver's "
                "wall-clock cap (so CPU load cannot change it), then with the cap "
                "as recorded"
                + (": the last matched the recording." if verified["ok"] else
                   ". Neither matched: the solver's wall-clock cap (0.3 s a decision) "
                   "makes a run on a busy machine differ, and no battle calls were "
                   "stored when this one was recorded, so it cannot be reproduced "
                   "exactly. The closest replay is shown with a red banner: a faithful "
                   "simulation, but not the recorded run."))
        failed = [c["name"] for c in verified["checks"] if not c["ok"]]
        if failed and set(failed) <= {"planner prompt text of each decision"}:
            notes.append("NOT FULLY VERIFIED: the replay played the same decisions to "
                         "the same end as the recording; only the re-rendered prompt "
                         "text differs. The recorded prompts are the ones shown.")
        elif failed:
            notes.append("NOT THE RECORDED RUN: the replay left the recorded trajectory "
                         f"(failed checks: {', '.join(failed)}). Everything shown is "
                         "re-simulated by today's code and the recorded replies; the "
                         f"recorded episode itself is in {rel(entry['file'])}.")
        recorded = self.arm_case(seed, arm)
        commit = end.get("commit")
        return {"sid": self.sid, "case_id": str(seed), "arm": arm,
                "verified": verified, "commit": commit, "recorded": recorded,
                "steps": steps, "notes": notes + [
                    f"replayed in {round(time.monotonic() - started, 1)} s"]}

    def _notes(self, arm: str, p: dict, res: dict, entry: dict) -> list[str]:
        notes = [f"Rebuilt from seed {entry['world']['seed']} (worldgen version "
                 f"{p['worldgen_version']}, trainer gates "
                 f"{'on' if p['battle_gates'] else 'off'}); battles are played by "
                 f"the simulator's {p['battle_name']}, not by the arm."]
        if arm in CHEAP:
            notes.append(f"The {arm} arm is code, so it was re-run on the world; its "
                         "choices are not read from a file.")
        else:
            notes.append("The recorded planner replies were fed back in order; "
                         "the game, the scripted executor and the battles were "
                         "re-simulated.")
        if arm == "oracle":
            notes.append("Hidden from a real player: the oracle reads the exact "
                         "quest score of every label. The prompt shown on its "
                         "decisions is what a model would have seen; the oracle "
                         "never reads it.")
        else:
            notes.append("Nothing hidden from a player reaches this arm: it sees "
                         "only the prompt shown on each decision. The oracle "
                         "scores in the reference panel are the grader's view.")
        notes.append("One Step per harness step: Step.i is the harness step number. "
                     "The position, party and flags are those AFTER the step; the path "
                     "is the tiles walked during it (starting at the tile the player "
                     "stood on when the prompt was rendered; a step that ends on another "
                     "map shows only the tiles on that map). The prompt is the text the "
                     "arm saw BEFORE the step.")
        if res["battle_log"] and p["battle_name"] == "solver_fast":
            notes.append(f"{len(res['battle_log'])} battle calls were logged on this "
                         "replay (a verified replay's log is reused so that rebuilding "
                         "it later gives the same run).")
        if entry["world"].get("provider_errors"):
            notes.append(f"{len(entry['world']['provider_errors'])} provider errors "
                         "were retried while recording (never scored).")
        notes.append("Commit this episode was recorded at: "
                     f"{entry['world'].get('commit') or 'not recorded in this file'}; "
                     f"explorer code HEAD: {head_commit() or 'unknown'}.")
        return notes

    # -- verification -------------------------------------------------------------
    def verify(self, entry: dict, res: dict) -> dict:
        end = entry["world"]
        stored = entry["decisions"]
        rows = [r for r in res["rows"] if r.get("kind") == "decision"]
        summary = next((r for r in res["rows"] if r.get("kind") == "world"), {})
        checks = []

        def check(name, recorded, replayed):
            checks.append({"name": name, "recorded": str(recorded),
                           "replayed": str(replayed), "ok": recorded == replayed})

        def seq(name, key, a, b):
            ra, rb = [key(x) for x in a], [key(x) for x in b]
            if ra == rb:
                check(name, f"{len(ra)} values, sha {sha(ra)}", f"{len(rb)} values, sha {sha(rb)}")
                return
            k = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y),
                     min(len(ra), len(rb)))
            check(name, f"{len(ra)} values; first difference at decision {k + 1}: "
                        f"{short(str(ra[k]) if k < len(ra) else 'none', 60)}",
                  f"{len(rb)} values; at decision {k + 1}: "
                  f"{short(str(rb[k]) if k < len(rb) else 'none', 60)}")
            checks[-1]["ok"] = False

        check("planner decisions", len(stored), len(rows))
        if res.get("overrun"):
            check("planner asked beyond the recording", 0, res["overrun"])
        seq("label per decision", lambda d: d.get("label"), stored, rows)
        seq("valid / repaired per decision",
            lambda d: (bool(d.get("valid_first")), bool(d.get("final_rejected"))),
            stored, rows)
        seq("harness step of each decision", lambda d: d.get("step"), stored, rows)
        if all("quest_progress" in d for d in stored):
            seq("quest progress at each decision",
                lambda d: d.get("quest_progress"), stored, rows)
        if self.cfg["layout"] == "sft":
            full = self.full_rows(entry)
            seq("planner prompt text of each decision",
                lambda d: hashlib.sha1((d.get("prompt") or "").encode()).hexdigest()[:10],
                full, rows)
            if not checks[-1]["ok"]:
                self.explain_prompt_drift(checks[-1], full, rows)
            if all("quest_scores" in d for d in full):
                seq("exact quest scores at each decision",
                    lambda d: json.dumps(d.get("quest_scores"), sort_keys=True),
                    full, rows)
        for name, key in (("final stop", "stop"), ("harness steps", "steps"),
                          ("battles", "battles")):
            check(name, end.get(key), summary.get(key))
        check("final quest progress", self.final_progress(int(end["seed"]), end),
              summary.get("final_progress"))
        check("quest flags at the end", sorted(end.get("quest_flags") or []),
              sorted(summary.get("quest_flags") or []))
        return {"ok": all(c["ok"] for c in checks), "checks": checks}

    @staticmethod
    def explain_prompt_drift(check: dict, full: list[dict], rows: list[dict]) -> None:
        """Name the first differing prompt line: the recorded prompt is what is
        shown, but the current code renders it differently, so the replay is
        not the recorded run's byte-for-byte."""
        for k, (a, b) in enumerate(zip(full, rows)):
            old_lines, new_lines = (a.get("prompt") or "").splitlines(), \
                (b.get("prompt") or "").splitlines()
            line = next((i for i, (x, y) in enumerate(zip(old_lines, new_lines))
                         if x != y), min(len(old_lines), len(new_lines)))
            if old_lines != new_lines:
                got = new_lines[line] if line < len(new_lines) else "(no such line)"
                was = old_lines[line] if line < len(old_lines) else "(no such line)"
                col = next((i for i, (x, y) in enumerate(zip(was, got)) if x != y),
                           min(len(was), len(got)))
                start = max(0, col - 30)  # show from just before the first differing character
                check["recorded"] += (f"; decision {k + 1} line {line + 1}: "
                                      f"...{short(was[start:], 80)}")
                check["replayed"] += (f"; same line now: ...{short(got[start:], 80)} (the code that "
                                      "renders the prompt changed since it was recorded; "
                                      "the recorded text is what the timeline shows)")
                return

    def full_rows(self, entry: dict) -> list[dict]:
        rows = [json.loads(line) for line in entry["file"].read_text().splitlines()]
        return [r for r in rows if r.get("kind") == "decision"]


def cause_words(cause: str) -> str:
    return {"badge": "reached the badge (quest done)",
            "whiteout": "party fainted (whiteout)",
            "decision cap": "ran out of the 60-decision budget",
            "exhausted": "the planner could not name a valid target any more",
            "step cap": "ran out of harness steps",
            "refusal": "the simulator refused a move it cannot model"}.get(cause, cause)


def reason_key(text: str) -> str:
    import re
    text = re.sub(r"\b[A-Z]{1,2}\d?\b", "<label>", text)
    text = re.sub(r"\d+", "N", text)
    return short(text, 70)


def first_label_difference(a: list[dict], b: list[dict]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if (x.get("label") or None) != (y.get("label") or None):
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None
