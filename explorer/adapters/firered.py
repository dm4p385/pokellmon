"""FireRed (real game) sources: E6 episodes, E1 battle decisions, E4 planner points.

These are PRIVATE sources: they come from the real game (save states, maps,
dialogue, species), so ``public`` is False and the static export must never
include them (the design's anti-goal "FireRed data in a public export").

Nothing here is replayed: the emulator and the ROM are never opened. Every
timeline is served from the stored record, and its one verification check says
so. The numbers are computed the way the eval reports compute them (their
loaders, bootstraps and cell formats), and the tests check them against
``eval_fr_episodes.report`` (E6), ``states/eval/battle_v3_report.txt`` (E1) and
``eval_planner_v3.report`` (E4).

Case ids
  e6  the episode name, "<start>_<variant>_off<offset>", e.g. "oaks_lab_plain_off0";
      the case has one arm per arm folder that stored it (qwen, random, subq).
  e1  the point id, "<run>:<step>", e.g. "deepseek_flash_v031_newgame_seed1:163";
      arms qwen, subq, deepseek (stored replies only).
  e4  the point id, "<run>:<step>"; arms "<arm>-<variant>", e.g. "qwen-plain".
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .. import cache, paths
from ..world_common import doc_section, ref, stat, verdict
from . import battle_stats as S
from .base import Adapter, NotFound

import eval_battle_v3 as EB  # noqa: E402
import eval_fr_episodes as EF  # noqa: E402
import eval_planner_v3 as EP  # noqa: E402

CV = "fr3"  # bump when this module's output changes

NO_REPLAY = "served from the stored record (no replay)"
NO_REPLAY_REPLAYED = "nothing: no emulator run (the ROM is never used by the explorer)"


def _jsonl(path: Path) -> list[dict]:
    return EB.read_jsonl(path)


def _signature(parts) -> str:
    h = hashlib.sha1()
    for path in sorted(parts, key=str):
        try:
            st = Path(path).stat()
        except OSError:
            h.update(f"{path}:missing".encode())
            continue
        h.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def _stat(values: list[float], source: dict, boot, unit: str = "rate") -> dict | None:
    """Mean and the report's own bootstrap CI, or None when there is nothing."""
    if not values:
        return None
    lo, hi = boot(values)
    return stat(sum(values) / len(values), len(values), unit, source, lo, hi)


def _world_state(map_name: str, position, flags: list[str], target: str | None = None,
                 situation: str | None = None) -> dict:
    x, y = (position if isinstance(position, (list, tuple)) and len(position) == 2 else (-1, -1))
    out = {"kind": "world", "map": map_name, "map_name": map_name, "x": int(x), "y": int(y),
           "path": [], "flags": list(flags or []), "party": []}
    if target:
        out["target"] = target
    if situation:
        out["situation"] = situation
    return out


class FireRedSource(Adapter):
    """Shared plumbing: private, never re-reads unchanged files, caches pages."""

    group = "eval"
    public = False

    def __init__(self) -> None:
        self._sig: str | None = None
        self._data = None
        self._summary: dict | None = None
        self._page: dict | None = None

    # -- data -----------------------------------------------------------------
    def files(self) -> list[Path]:
        raise NotImplementedError

    def load(self) -> dict:
        sig = _signature(self.files())
        if self._data is not None and sig == self._sig:
            return self._data
        self._data = self._load()
        self._sig = sig
        self._summary = self._page = None
        return self._data

    def _load(self) -> dict:
        raise NotImplementedError

    def sig(self) -> str:
        self.load()
        return self._sig or ""

    # -- summary / page -------------------------------------------------------
    def summary(self) -> dict:
        self.load()
        if self._summary is None:
            self._summary = cache.cached(
                (f"firered-{self.sid}", "summary", CV, self.sig()), self._build_summary)
        return self._summary

    def page(self) -> dict:
        self.load()
        if self._page is None:
            self._page = cache.cached(
                (f"firered-{self.sid}", "page", CV, self.sig()), self._build_page)
        return self._page

    def _build_summary(self) -> dict:
        raise NotImplementedError

    def _build_page(self) -> dict:
        return {"summary": self.summary(), "explain": self.explain(),
                "comparisons": self.comparisons(), "breakdowns": self.breakdowns(),
                "cases": self.case_rows()}

    def explain(self) -> dict:
        raise NotImplementedError

    def comparisons(self) -> list[dict]:
        return []

    def breakdowns(self) -> list[dict]:
        return []

    def case_rows(self) -> list[dict]:
        raise NotImplementedError

    # -- shared timeline bits ---------------------------------------------------
    @staticmethod
    def verified_nothing_replayed(recorded: str) -> dict:
        return {"ok": True, "checks": [{"name": NO_REPLAY, "recorded": recorded,
                                         "replayed": NO_REPLAY_REPLAYED, "ok": True}]}


# =============================================================================
# E6: FireRed episodes (planner arm, scripted executor, rule battles)
# =============================================================================

START_LABEL = {"oaks_lab": "Oak's lab", "route1": "Route 1", "viridian": "Viridian City",
               "route2": "Route 2", "pewter": "Pewter City"}


class E6Episodes(FireRedSource):
    sid = "e6_v1"
    title = "FireRed episodes (E6 v1, before the target fixes)"
    OUT = EF.OUT
    PARTIAL = ("subq",)
    kind = "world"
    question = ("On the real game, how many new checkpoints does a model planner reach from a "
                "save state in 40 decisions, compared with random planning?")

    ARMS = ("qwen", "random", "subq")
    LABEL = {"qwen": "Qwen 3.5 9B (prompted)", "random": "Random label",
             "subq": "SubQ (teacher)"}
    ROLE = {"qwen": "model", "random": "baseline", "subq": "teacher"}
    GLOSS = {
        "qwen": "Qwen 3.5 9B as the planner, thinking off; the scripted executor carries out its targets.",
        "random": "Picks uniformly among the CHECKLIST labels the harness would accept.",
        "subq": "The teacher LLM (SubQ) as the planner. Partial: the arm was still running when this page was built.",
    }

    def __init__(self) -> None:
        super().__init__()
        self._skipped: list[str] = []

    def files(self) -> list[Path]:
        out = []
        for arm in self.ARMS:
            out += sorted((self.OUT / arm).glob("*.json"))
        return out

    def _load(self) -> dict:
        data: dict[str, dict[str, dict]] = {}
        self._skipped = []
        for arm in self.ARMS:
            episodes = {}
            for path in sorted((self.OUT / arm).glob("*.json")):
                try:
                    record = json.loads(path.read_text())
                except (OSError, ValueError):
                    self._skipped.append(str(path))  # a file being written right now
                    continue
                episodes[record.get("episode") or path.stem] = dict(record, _file=path)
            data[arm] = episodes
        return {"arms": data}

    # -- metrics ---------------------------------------------------------------
    @staticmethod
    def metric(episode: dict, which: str) -> float:
        if which == "highest":
            return float(EF.rank(episode["highest"]))
        return EF.new_count(episode)

    METRICS = (("new checkpoints", "new"), ("highest checkpoint", "highest"))

    def _scored(self, arm: str) -> list[dict]:
        return [e for e in self.load()["arms"][arm].values() if e.get("scored")]

    def _arm_stat(self, arm: str) -> dict | None:
        values = [EF.new_count(e) for e in self._scored(arm)]
        source = ref(self.OUT / arm, rows=f"{len(values)} scored episodes",
                     rule="mean new checkpoints per episode, 95% bootstrap CI "
                          "(10,000 resamples, seed 0; eval_fr_episodes.bootstrap_ci)",
                     note="episodes that failed with a provider error are dropped, as the report does")
        return _stat(values, source, EF.bootstrap_ci, unit="count")

    def _build_summary(self) -> dict:
        arms = []
        for arm in self.ARMS:
            episodes = self.load()["arms"][arm]
            if not episodes:
                continue
            entry = {"id": arm, "label": self.LABEL[arm], "role": self.ROLE[arm],
                     "gloss": self.GLOSS[arm], "n": len(episodes)}
            score = self._arm_stat(arm)
            if score is not None:
                entry["score"] = score
            arms.append(entry)
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": False,
                "n_cases": len(self.case_names()), "arms": arms}

    def case_names(self) -> list[str]:
        names = {name for episodes in self.load()["arms"].values() for name in episodes}
        return sorted(names)

    def _case_record(self, name: str, arm: str) -> dict | None:
        return self.load()["arms"][arm].get(name)

    # -- page ------------------------------------------------------------------
    def explain(self) -> dict:
        rule = doc_section("- **E6. FireRed episodes** (real game, emulator)", "## Amendment 2")
        return {
            "what": ("A planner arm plays up to 40 planner decisions in a real FireRed episode: it "
                     "sees the planner prompt and names a target; a scripted executor walks, talks "
                     "and closes menus, and battles are played by rule_battle. Each episode starts "
                     "from a save state along the early route (5 starts x 4 idle-frame offsets x 2 "
                     "variants, plain and masked), and is scored by the checkpoints of "
                     "docs/milestones.md it reaches. This source shows the stored decisions only; "
                     "nothing is replayed."),
            "scoring_rule": rule + "\n\nReport rule: 'new checkpoints' is the count of checkpoints "
                             "the episode reached that the start did not have, and 'highest' is the "
                             "rank of the highest checkpoint (C0=0, C1=1, ...; '-' counts as -1). "
                             "Means over scored episodes with the report's 95% bootstrap CI "
                             "(10,000 resamples, seed 0).",
            "rule_source": ref(paths.ROOT / "docs" / "eval-v3.md", rows="E6 (Amendment 1)",
                               rule="metric: checkpoints reached (docs/milestones.md) with CIs; "
                                    "40 decisions, scripted executor, rule_battle",
                               commit="the episodes record their own commit"),
            "cannot_show": [
                "The planner prompt text: it was not stored, so the model's view is missing; only its raw reply and the mapped label are recorded.",
                "The tile map, frames or screenshots: the emulator state is not available offline and the explorer never runs the emulator.",
                "Per-step party, HP, bag or battle state between decisions: the executor calls and results were not stored.",
                "The executor's own work between two planner decisions: only the planner's decisions are in the file.",
                "SubQ's full arm: it was partial when this page was built, and comparisons use the shared episodes only.",
                "A clean same-code arm comparison: qwen episodes come from two commits and SubQ from many (the file records each episode's commit).",
                "Whether the checkpoint flags mean what a human would call progress: they are the game's memory flags, pre-registered in docs/milestones.md.",
            ] + ([f"{len(self._skipped)} episode file(s) could not be read (still being written) and are not shown."]
                 if self._skipped else []),
        }

    def comparisons(self) -> list[dict]:
        arms = self.load()["arms"]
        out = []
        pairs = [(a, b) for i, a in enumerate(self.ARMS) for b in self.ARMS[i + 1:]]
        for a, b in pairs:
            one, two = arms[a], arms[b]
            keys = sorted(set(one) & set(two))
            if not keys:
                continue
            for metric_name, which in self.METRICS:
                diffs = [self.metric(one[k], which) - self.metric(two[k], which) for k in keys]
                lo, hi = EF.bootstrap_ci(diffs)
                value = sum(diffs) / len(diffs)
                ahead = sum(d > 1e-12 for d in diffs)
                behind = sum(d < -1e-12 for d in diffs)
                tie_pos = sum(abs(d) <= 1e-12 and self.metric(one[k], which) > 0
                              for d, k in zip(diffs, keys))
                tie_zero = len(diffs) - ahead - behind - tie_pos
                out.append({
                    "a": a, "b": b, "metric": metric_name, "n": len(keys),
                    "both": tie_pos, "only_a": ahead, "only_b": behind, "neither": tie_zero,
                    "diff": stat(value, len(keys), "count",
                                 ref(self.OUT, rows=f"{len(keys)} shared episodes",
                                     rule="paired bootstrap of the per-episode difference "
                                          "(10,000 resamples, seed 0; eval_fr_episodes.paired)"),
                                 lo, hi),
                    "verdict": verdict(self.LABEL[a], self.LABEL[b], value, lo, hi,
                                       metric_name, fmt="{:+.2f}"),
                })
        return out

    def breakdowns(self) -> list[dict]:
        arms = [a["id"] for a in self.summary()["arms"]]
        out = []
        for by in ("start", "variant"):
            keys = ([s.name for s in EF.STARTS] if by == "start"
                    else list(EF.VARIANTS))
            rows = []
            for key in keys:
                per_arm = {}
                for arm in arms:
                    values = [EF.new_count(e) for e in self._scored(arm)
                              if e.get(by) == key]
                    st = _stat(values, ref(self.OUT / arm,
                                           rows=f"{len(values)} scored {by}={key} episodes",
                                           rule="mean new checkpoints, 95% bootstrap CI "
                                                "(10,000 resamples, seed 0)"),
                               EF.bootstrap_ci, unit="count")
                    if st is not None:
                        per_arm[arm] = st
                if per_arm:
                    label = START_LABEL.get(key, key) if by == "start" else key
                    rows.append({"key": key, "label": label, "per_arm": per_arm})
            out.append({"by": by, "rows": rows})
        return out

    def _case_title(self, name: str) -> str:
        rec = next((self._case_record(name, a) for a in self.ARMS if self._case_record(name, a)),
                   None)
        if rec is None:
            return name
        return (f"{START_LABEL.get(rec['start'], rec['start'])}, {rec['variant']}, "
                f"idle offset {rec['offset']}")

    def _case_summary(self, episode: dict) -> dict:
        bad = [i for i, d in enumerate(episode["decisions"]) if not d.get("valid")]
        out = {"outcome": episode.get("stop_cause") or "?",
               "ok": (None if not episode.get("scored") else not episode.get("error")),
               "score": float(len(episode.get("new_checkpoints") or [])),
               "steps": int(episode.get("decision_count") or len(episode.get("decisions") or [])),
               "bad_steps": len(bad),
               "flags": [f"highest {episode.get('highest', '-')}",
                         f"{len(episode.get('milestones') or [])} milestone(s)",
                         f"commit {episode.get('commit') or 'not recorded'}"]}
        if bad:
            out["first_bad_step"] = bad[0]
        if episode.get("error"):
            out["error"] = episode["error"]
            out["flags"].append("provider error: dropped from the scores, still in the report's paired comparisons")
        if episode.get("steps") and episode["steps"] != out["steps"]:
            out["flags"].append(f"{episode['steps']} harness steps")
        return out

    def case_rows(self) -> list[dict]:
        arms = [a["id"] for a in self.summary()["arms"]]
        rows = []
        for name in self.case_names():
            per_arm = {arm: self._case_summary(rec) for arm in arms
                       if (rec := self._case_record(name, arm)) is not None}
            rec = next((self._case_record(name, a) for a in arms
                        if self._case_record(name, a)), {})
            tags = [rec.get("start", "?"), rec.get("variant", "?"),
                    f"offset {rec.get('offset')}"]
            if rec.get("variant") == "masked":
                tags.append(f"mask seed {rec.get('mask_seed')}")
            row = {"case_id": name, "title": self._case_title(name), "tags": tags,
                   "situation": "planner decision", "per_arm": per_arm}
            div = {}
            present = [a for a in arms if a in per_arm]
            for i, a in enumerate(present):
                for b in present[i + 1:]:
                    k = self._first_divergence(self._case_record(name, a),
                                               self._case_record(name, b))
                    if k is not None:
                        div[f"{a}|{b}"] = k
            if div:
                row["first_divergence"] = div
            rows.append(row)
        return rows

    @staticmethod
    def _first_divergence(one: dict, two: dict) -> int | None:
        a, b = one.get("decisions") or [], two.get("decisions") or []
        for i, (x, y) in enumerate(zip(a, b)):
            if (x.get("label") or None) != (y.get("label") or None):
                return i
        return min(len(a), len(b)) if len(a) != len(b) else None

    # -- one case -----------------------------------------------------------------
    def case(self, case_id: str) -> dict:
        if case_id not in self.case_names():
            raise NotFound(f"no episode {case_id} in {self.sid}")
        arms = [a for a in self.ARMS if self._case_record(case_id, a) is not None]
        rec = self._case_record(case_id, arms[0])
        return {"sid": self.sid, "case_id": case_id, "title": self._case_title(case_id),
                "setup": {"kind": "point", "seed": 0,
                          "note": (f"FireRed episode {case_id}: start {rec.get('start')} "
                                   f"({rec.get('source')}), variant {rec.get('variant')}, idle-frame "
                                   f"offset {rec.get('offset')}. FireRed is not seeded: the start is a "
                                   "save state and the offset is idle frames. The emulator state is "
                                   "not available offline.")},
                "arms": arms}

    def timeline(self, case_id: str, arm: str) -> dict:
        episode = self._case_record(case_id, arm)
        if episode is None:
            raise NotFound(f"arm {arm} has no episode {case_id}")
        return cache.cached((f"firered-{self.sid}", "timeline", CV, self.sig(), case_id, arm),
                            lambda: self._build_timeline(case_id, arm, episode))

    def _build_timeline(self, case_id: str, arm: str, episode: dict) -> dict:
        steps = []
        for i, d in enumerate(episode.get("decisions") or []):
            before = list(d.get("checkpoints") or [])
            after = list(d.get("checkpoints_after") or [])
            gained = [c for c in after if c not in before]
            map_name = d.get("map") or "not recorded"
            position = d.get("position")
            reply = {"raw": d.get("reply"), "reasoning": None,
                     "reasoning_missing": "the reply is one stored text; no separate reasoning was recorded",
                     "parsed": d.get("label") or None,
                     "valid": bool(d.get("valid"))}
            if d.get("error"):
                reply["error"] = d["error"]
            result = {"text": ("new checkpoints: " + ", ".join(gained)) if gained
                              else "no new checkpoint at this decision",
                      "events": [{"type": "checkpoint", "text": f"reached {c}"} for c in gained]}
            if d.get("repaired"):
                result["text"] += " (the harness repaired one rejected reply)"
                result["events"].append({"type": "repair",
                                         "text": "a rejected reply was retried once"})
            step = {"i": i, "t_label": f"decision {d.get('index', i + 1)}", "role": "planner",
                    "decision": True,
                    "seen": {"prompt": None,
                             "prompt_missing": ("the planner prompt was not stored for this "
                                                "decision; replay needs the emulator and the ROM")},
                    "reply": reply, "result": result,
                    "state": _world_state(map_name, position, after,
                                          target=d.get("label") or None,
                                          situation=d.get("trigger") or None),
                    "hidden": [],
                    "source": ref(episode["_file"], rows=f"decision {d.get('index', i + 1)}",
                                  commit=episode.get("commit"))}
            steps.append(step)
        notes = [
            "Served from the stored episode record; nothing is replayed (no emulator, no ROM).",
            f"The tile map is not available offline: each state carries the map name and the "
            f"player's position from the decision row, with no tiles and an empty path.",
            "Party, HP, bag and battle state were not stored per decision, so the world state "
            "has an empty party.",
            "Checkpoints are the game's memory flags (docs/milestones.md), not a human's view.",
        ]
        if arm in self.PARTIAL:
            notes.append("The SubQ arm is partial and was still running when this was written: "
                         "more episodes may appear.")
        if episode.get("variant") == "masked":
            notes.append("Masked variant: the raw reply uses renamed labels (mask seed "
                         f"{episode.get('mask_seed')}); the parsed label is the real one after "
                         "unmasking.")
        notes.append("Commit this episode was recorded at: "
                     f"{episode.get('commit') or 'not recorded in this file'}.")
        return {"sid": self.sid, "case_id": case_id, "arm": arm,
                "verified": self.verified_nothing_replayed(
                    f"{len(steps)} stored decisions in {ref(episode['_file'])['file']}"),
                "commit": episode.get("commit"), "recorded": self._case_summary(episode),
                "steps": steps, "notes": notes}


# =============================================================================
# E1: FireRed battle decisions
# =============================================================================

class E6Final(E6Episodes):
    """E6 on the final harness (target fixes on), FR_EPISODES_OUT=fr_episodes_v2."""
    sid = "e6"
    title = "FireRed episodes (E6, final harness)"
    OUT = paths.STATES / "eval" / "fr_episodes_v2"
    PARTIAL = ()
    ARMS = ("qwen", "qwen_sft", "subq_http", "random")
    LABEL = {"qwen": "Qwen 3.5 9B (prompted)", "qwen_sft": "Qwen 3.5 9B (fine-tuned)",
             "random": "Random label", "subq_http": "SubQ (teacher, HTTP)"}
    ROLE = {"qwen": "model", "qwen_sft": "model", "random": "baseline", "subq_http": "teacher"}
    GLOSS = {
        "qwen": "Qwen 3.5 9B as the planner, thinking off; the scripted executor carries out its targets.",
        "qwen_sft": "Qwen 3.5 9B with the SFT LoRA adapter, same server and settings as the prompted arm.",
        "random": "Picks uniformly among the CHECKLIST labels the harness would accept.",
        "subq_http": "The teacher LLM (SubQ) as the planner, one raw HTTP request per decision.",
    }


class E1BattlePoints(FireRedSource):
    sid = "e1"
    title = "FireRed battle decisions (E1)"
    kind = "battle_point"
    question = ("At a real battle moment, which action is really best, and how do the models' "
                "picks compare with the solver's best?")

    # (arm id, report row name, label, role, gloss)
    ARMS = (
        ("random", "random pick (expected)", "Random offered action", "reference",
         "Uniform over the actions the screen offers: the chance line."),
        ("fight1", "always fight(1)", "Always fight(1)", "reference",
         "Always the first move: the pre-registered comparison arm."),
        ("never_run", "never-run (uniform)", "Never run", "reference",
         "Uniform over the offered non-run actions: what trying costs."),
        ("rule", "rule_battle pick", "rule_battle pick", "reference",
         "The scripted battle rule's own choice."),
        ("key_best", "key best", "Key best", "reference",
         "The key's best action: 100% by construction."),
        ("qwen", "qwen", "Qwen 3.5 9B", "model", "The 9B's stored replies to the real battle prompt."),
        ("subq", "subq", "SubQ (teacher)", "teacher", "The teacher's stored replies (2 samples per state)."),
        ("deepseek", "deepseek", "DeepSeek (teacher)", "teacher",
         "The first teacher's stored replies, imported where the prompt is byte-identical."),
    )
    MODEL_ARMS = ("qwen", "subq", "deepseek")

    SOLVER = paths.STATES / "eval" / "battle_v3_solver" / "points.jsonl"

    def files(self) -> list[Path]:
        return [EB.POINTS, self.SOLVER, EB.OUT / "battle_v3_results_subq.jsonl",
                EB.V2_POINTS, *sorted(EB.OUT.glob("battle_v2_results_*.jsonl"))]

    def _load(self) -> dict:
        points = _jsonl(EB.POINTS)
        solver = {r["id"]: r for r in _jsonl(self.SOLVER) if r.get("id")}
        replies = {arm: EB.arm_replies(arm, points) for arm in self.MODEL_ARMS}
        per_state = self._per_state(points, replies)
        return {"points": points, "solver": solver, "per_state": per_state, "replies": replies}

    @staticmethod
    def correct(point: dict, action: str | None) -> bool:
        """The report's rule: an unoffered or absent pick is wrong."""
        return action is not None and action in point["actions"] and action not in point["wrong"]

    def _per_state(self, points: list[dict], replies: dict) -> dict[str, dict[str, float]]:
        """Exactly eval_battle_v3.report's per_state table, arm by arm."""
        per: dict[str, dict[str, float]] = defaultdict(dict)
        for point in points:
            per["random"][point["id"]] = (
                sum(self.correct(point, action) for action in point["actions"])
                / len(point["actions"]))
            per["fight1"][point["id"]] = float(self.correct(point, "fight:1"))
            others = [action for action in point["actions"] if action != "run"]
            if others:
                per["never_run"][point["id"]] = (
                    sum(self.correct(point, action) for action in others) / len(others))
            per["rule"][point["id"]] = float(self.correct(point, point["rule_pick"]))
            per["key_best"][point["id"]] = 1.0
        for arm in self.MODEL_ARMS:
            rows = replies.get(arm) or {}
            if not rows:
                continue
            for point in points:
                sample = rows.get(point["id"]) or []
                if not sample:
                    continue
                answers = [self.correct(point, EB.action_of(reply, point["situation"]))
                           for reply in sample]
                per[arm][point["id"]] = sum(answers) / len(answers)
        return dict(per)

    def _arm_stat(self, arm: str) -> dict:
        values = list(self.load()["per_state"][arm].values())
        lo, hi = EB.bootstrap_ci(values)
        source = ref(EB.POINTS, rows=f"{len(values)} battle points",
                     rule="share of offered actions that pass the E1 wrong-action test, "
                          "95% bootstrap CI over states (10,000 resamples, seed 0; eval_battle_v3.bootstrap_ci)",
                     commit=self._commits())
        return stat(sum(values) / len(values), len(values), "rate", source, lo, hi)

    def _commits(self) -> str | None:
        commits = Counter(p.get("commit") for p in self.load()["points"] if p.get("commit"))
        return ", ".join(f"{c} ({n})" for c, n in commits.most_common()) or None

    def _build_summary(self) -> dict:
        present = set(self.load()["per_state"])
        arms = [{"id": arm, "label": label, "role": role, "gloss": gloss,
                 "n": len(self.load()["per_state"][arm]), "score": self._arm_stat(arm)}
                for arm, _, label, role, gloss in self.ARMS if arm in present]
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": False,
                "n_cases": len(self.load()["points"]), "arms": arms}

    # -- page ------------------------------------------------------------------
    def explain(self) -> dict:
        rule = doc_section("## E1. FireRed battle v3 (real game, emulator)", "## E2. Synthetic battle eval")
        return {
            "what": ("Real FireRed battle moments captured from emulator runs. For every offered "
                     "action the eval forces it and finishes the battle with rule_battle at 40 "
                     "idle-frame offsets (0, 3, ..., 117), then applies the pre-registered E1 "
                     "wrong-action test. The page scores the stored replies of the model arms and "
                     "the calibration arms exactly as states/eval/battle_v3_report.txt does. "
                     "Nothing is replayed here."),
            "scoring_rule": rule,
            "rule_source": ref(paths.ROOT / "docs" / "eval-v3.md", rows="E1",
                               rule="an action is correct when it is offered and not wrong; "
                                    "the score is the share of states where the pick is correct",
                               note="the numbers are checked against states/eval/battle_v3_report.txt"),
            "cannot_show": [
                "Whole battles: each case is one battle decision, not a played battle (that is E5).",
                "The raw 40 draws per action: only their aggregates (wins, HP, turns) are stored.",
                "The exact enemy HP, max HP and moves beyond what the stored prompt prints (it shows a percentage).",
                "The party beyond the active mon: the prompt prints the active mon only.",
                "New model calls: the replies are stored ones, rescored.",
                f"{sum(1 for r in self.load()['solver'].values() if r.get('status') != 'ok')} of "
                f"{len(self.load()['solver'])} states that the solver refused: their values fall "
                "back to battle key v2 and are marked so on the timeline.",
            ],
        }

    def comparisons(self) -> list[dict]:
        per = self.load()["per_state"]
        fight = per.get("fight1") or {}
        out = []
        for arm, _, label, _, _ in self.ARMS:
            if arm == "fight1" or arm not in per:
                continue
            values = per[arm]
            keys = [k for k in values if k in fight]
            diffs = [values[k] - fight[k] for k in keys]
            lo, hi = EB.bootstrap_ci(diffs)
            value = sum(diffs) / len(diffs)
            ahead = sum(d > 1e-12 for d in diffs)
            behind = sum(d < -1e-12 for d in diffs)
            tie_pos = sum(abs(d) <= 1e-12 and values[k] > 0 for d, k in zip(diffs, keys))
            tie_zero = len(diffs) - ahead - behind - tie_pos
            out.append({"a": arm, "b": "fight1", "metric": "correct", "n": len(keys),
                        "both": tie_pos, "only_a": ahead, "only_b": behind, "neither": tie_zero,
                        "diff": stat(value, len(keys), "rate",
                                     ref(EB.POINTS, rows=f"{len(keys)} shared battle points",
                                         rule="paired bootstrap of the per-state difference "
                                              "(10,000 resamples, seed 0; eval_battle_v3.bootstrap_ci)"),
                                     lo, hi),
                        "verdict": verdict(label, "Always fight(1)", value, lo, hi, "correct picks",
                                           fmt="{:+.3f}")})
        return out

    def case_rows(self) -> list[dict]:
        data = self.load()
        rows = []
        for point in data["points"]:
            per_arm = {}
            for arm in self.MODEL_ARMS:
                sample = data["replies"].get(arm, {}).get(point["id"]) or []
                if not sample:
                    continue
                answers = [EB.action_of(reply, point["situation"]) for reply in sample]
                good = [self.correct(point, a) for a in answers]
                bad = [i for i, g in enumerate(good) if not g]
                cs = {"outcome": f"{sum(good)}/{len(good)} stored replies correct",
                      "ok": all(good), "score": sum(good) / len(good), "steps": len(good),
                      "bad_steps": len(bad), "flags": [f"{len(sample)} sample(s)"]}
                if bad:
                    cs["first_bad_step"] = bad[0]
                per_arm[arm] = cs
            solver = data["solver"].get(point["id"]) or {}
            tags = [point["split"], "trainer" if point.get("trainer") else "wild",
                    f"{len(point['actions'])} actions",
                    "solver ok" if solver.get("status") == "ok" else "solver refused: key v2 values"]
            rows.append({"case_id": point["id"],
                         "title": f"{point['map']} · {point['id']} · {point['situation']}",
                         "tags": tags, "situation": point["situation"], "per_arm": per_arm})
        return rows

    # -- one case ---------------------------------------------------------------
    def _point(self, case_id: str) -> dict:
        point = next((p for p in self.load()["points"] if p["id"] == case_id), None)
        if point is None:
            raise NotFound(f"no battle point {case_id} in {self.sid}")
        return point

    def case(self, case_id: str) -> dict:
        point = self._point(case_id)
        replies = self.load()["replies"]
        arms = [a for a in self.MODEL_ARMS if replies.get(a, {}).get(case_id)]
        return {"sid": self.sid, "case_id": case_id,
                "title": f"{point['map']} · {case_id} · {point['situation']}",
                "setup": {"kind": "point", "seed": 0,
                          "note": ("A FireRed battle snapshot from a logged emulator run, not a "
                                   "seeded scenario. The read battle state is not stored in a form "
                                   "the explorer can serve offline: the timeline shows what the "
                                   "stored prompt prints and says what it cannot.")},
                "arms": arms}

    def timeline(self, case_id: str, arm: str) -> dict:
        point = self._point(case_id)
        if arm not in self.MODEL_ARMS:
            raise NotFound(f"arm {arm} is a calibration rule, not a stored model reply")
        sample = self.load()["replies"].get(arm, {}).get(case_id) or []
        if not sample:
            raise NotFound(f"arm {arm} has no stored replies for {case_id}")
        return cache.cached((f"firered-{self.sid}", "timeline", CV, self.sig(), case_id, arm),
                            lambda: self._build_timeline(point, arm, sample))

    def _judgement(self, point: dict, solver: dict | None, chosen: str | None) -> dict:
        state = self._battle_state(point)
        names = S.action_names(state["player"]["party"], state["player"]["active"])
        if solver and solver.get("status") == "ok" and solver.get("scores"):
            entry = {"actions": point["actions"], "scores": solver["scores"],
                     "draws": solver.get("draws") or point.get("draws") or 0,
                     "depth": solver.get("depth") or 2,
                     "policies": solver.get("policies") or [],
                     "best": solver.get("best"), "wrong": solver.get("wrong") or []}
            judgement = S.solver_judgement(
                entry, chosen, names,
                "40 paired idle-frame offsets (0, 3, ..., 117) on the real emulator.",
                method_name="battle solver (depth 2, 4 leaf policies)")
            judgement["rule"] = S.SOLVER_RULE + (
                " The values come from the solver rekey of these real snapshots.")
            return judgement
        entry = {"actions": point["actions"], "scores": point["stats"],
                 "draws": point.get("draws") or 0, "depth": 1, "policies": [],
                 "best": point.get("best"), "wrong": point.get("wrong") or []}
        judgement = S.solver_judgement(
            entry, chosen, names,
            "40 paired idle-frame offsets (0, 3, ..., 117) on the real emulator.",
            method_name="battle key v2 (one forced action, then rule_battle)")
        judgement["method"]["clairvoyant"] = False
        judgement["rule"] = (
            "Each action's win rate is over 40 paired idle-frame offsets on the real emulator. "
            "The solver refused this state, so these are battle key v2's values: one forced "
            "action, then rule_battle finishes the battle. The E1 wrong-action test is the same.")
        return judgement

    def _battle_state(self, point: dict) -> dict:
        prompt = point.get("prompt") or ""
        lines = prompt.splitlines()
        party_line = next((l for l in lines if l.startswith("Party:")), "")
        enemy_line = next((l for l in lines if l.startswith("Enemy:")), "")
        bag_line = next((l for l in lines if l.startswith("Bag:")), "")
        player = self._parse_party(party_line)
        enemy = self._parse_enemy(enemy_line)
        bag = []
        if bag_line and bag_line != "Bag: empty":
            for part in bag_line[len("Bag:"):].split(","):
                m = re.match(r"\s*(.+?) x(\d+)\s*$", part)
                if m:
                    bag.append({"name": m.group(1).strip(), "count": int(m.group(2))})
        recent = []
        m = re.search(r"== RECENT ==\n(.*?)(?:\n\n|\Z)", prompt, re.S)
        if m:
            for line in m.group(1).splitlines():
                if line.strip() and not line.startswith("Last 20 calls"):
                    recent.append(line)
        log = list(recent)
        log.append("turn number: not stored in the prompt (shown as 0)")
        if enemy["party"]:
            log.append("enemy HP is printed as a percentage: it is shown as percent/100, not exact HP; "
                       "the enemy's max HP and moves are not stored")
        if not player["party"]:
            log.append("the party line could not be parsed")
        return {"kind": "battle", "turn": 0, "player": player, "enemy": enemy,
                "bag": bag, "log": log}

    @staticmethod
    def _parse_party(line: str) -> dict:
        m = re.match(r"^Party: ([A-Za-z0-9'\.\- ]+) Lv(\d+) HP (\d+)/(\d+)((?:\s*\|[^|]+)*)$", line)
        if not m:
            return {"name": "player", "active": 0, "party": []}
        moves = []
        for segment in (m.group(5) or "").split("|")[1:]:
            mm = re.match(r"\s*(.+?) (\d+)/(\d+)\s*$", segment)
            if mm:
                moves.append({"name": mm.group(1).strip(), "pp": int(mm.group(2)),
                              "max_pp": int(mm.group(3))})
        mon = {"species": m.group(1).strip(), "level": int(m.group(2)),
               "hp": int(m.group(3)), "max_hp": int(m.group(4)), "moves": moves}
        return {"name": "player", "active": 0, "party": [mon]}

    @staticmethod
    def _parse_enemy(line: str) -> dict:
        m = re.match(r"^Enemy: ([A-Za-z0-9'\.\- ]+) Lv(\d+) HP (\d+)%$", line)
        if not m:
            return {"name": "enemy", "active": 0, "party": []}
        mon = {"species": m.group(1).strip(), "level": int(m.group(2)),
               "hp": int(m.group(3)), "max_hp": 100, "moves": []}
        return {"name": "enemy", "active": 0, "party": [mon]}

    def _build_timeline(self, point: dict, arm: str, sample: list[str]) -> dict:
        state = self._battle_state(point)
        solver = self.load()["solver"].get(point["id"])
        steps, good = [], []
        for i, reply in enumerate(sample):
            chosen = EB.action_of(reply, point["situation"])
            ok = self.correct(point, chosen)
            good.append(ok)
            step = {"i": i, "t_label": f"sample {i + 1} of {len(sample)}", "role": "battle",
                    "decision": True,
                    "seen": {"prompt": point["prompt"]},
                    "reply": {"raw": reply, "reasoning": None,
                              "reasoning_missing": "the stored reply is one text; reasoning was not recorded separately",
                              "parsed": chosen, "valid": chosen in point["actions"]},
                    "result": {"text": ("correct" if ok else "wrong") + f": {chosen or 'unparsed'}",
                               "events": []},
                    "state": state,
                    "hidden": [
                        {"label": "enemy exact HP, max HP and moves",
                         "value": "not stored: the prompt prints the enemy's HP percentage only"},
                        {"label": "future RNG",
                         "value": ("the solver's 40 values are paired idle-frame draws; each keeps "
                                   "the best of 4 leaf policies, so the solver peeks at that draw's future"
                                   if solver and solver.get("status") == "ok" else
                                   "40 paired idle-frame offsets: each action is played on the same draw, "
                                   "then rule_battle continues; no lookahead beyond the forced action")},
                    ],
                    "judgement": self._judgement(point, solver, chosen),
                    "source": ref(EB.POINTS, rows=f"id {point['id']}", commit=point.get("commit"))}
            if chosen is None:
                step["reply"]["error"] = ("the reply does not parse to a battle action the harness "
                                          "would accept")
            elif chosen not in point["actions"]:
                step["reply"]["error"] = f"the parsed action {chosen} is not offered at this decision"
            best = (solver or {}).get("best") or point.get("best")
            wrong = (solver or {}).get("wrong") if (solver or {}).get("status") == "ok" else point.get("wrong")
            if chosen == best:
                step["result"]["events"].append({"type": "best", "text": "this is the key's best action"})
            if chosen in (wrong or []):
                step["result"]["events"].append({"type": "wrong",
                                                 "text": "wrong by the E1 wrong-action test"})
            steps.append(step)
        bad = [i for i, ok in enumerate(good) if not ok]
        recorded = {"outcome": f"{sum(good)}/{len(good)} stored replies correct",
                    "ok": all(good), "score": sum(good) / len(good), "steps": len(good),
                    "bad_steps": len(bad), "flags": [f"{len(sample)} sample(s)"]}
        if bad:
            recorded["first_bad_step"] = bad[0]
        notes = ["Served from the stored record; nothing is replayed (no emulator, no ROM).",
                 "The prompt is the exact stored text the arm saw; the reply is the stored reply.",
                 "The result line is the stored E1 score (battle key v2's wrong set); the judgement "
                 "is the solver rekey where available, so the two can disagree.",
                 "The judgement joins the solver rekey (states/eval/battle_v3_solver/points.jsonl) "
                 "with the E1 point; a state the solver refused falls back to battle key v2 and is "
                 "labelled so.",
                 "The case's step_N.json under states/tables/<run>/battle/ was checked: it holds "
                 "the harness memory (journal, plan, target), NOT the read battle state, so the state "
                 "panel is parsed from the prompt and what it does not print is marked missing.",
                 "Commit this point was built at: "
                 f"{point.get('commit') or 'not recorded in this file'}."]
        return {"sid": self.sid, "case_id": point["id"], "arm": arm,
                "verified": self.verified_nothing_replayed(
                    f"{len(steps)} stored replies for {point['id']}"),
                "commit": point.get("commit"), "recorded": recorded, "steps": steps,
                "notes": notes}


# =============================================================================
# E4: FireRed planner points
# =============================================================================

class E4PlannerPoints(FireRedSource):
    sid = "e4"
    title = "FireRed planner points (E4)"
    kind = "world"
    question = ("On real FireRed states, does the model avoid the labels the fair veto rejects, "
                "and how does that compare across arms and prompt variants?")

    ROLE = {"qwen": "model", "subq": "teacher", "deepseek": "teacher"}
    LABEL = {"qwen": "Qwen 3.5 9B", "subq": "SubQ (teacher)", "deepseek": "DeepSeek (teacher)"}

    def files(self) -> list[Path]:
        return [EP.POINTS, *sorted(EP.OUT.glob("v2_results_*.jsonl")),
                *sorted(EP.KEYS.glob("key_*.jsonl"))]

    def _load(self) -> dict:
        points = EP.load_points()
        keys = EP.load_keys()
        scored, dropped = EP.scored_points(points, keys)
        tables = EP.arm_rows(points, scored)  # {arm/variant: {point id: [(fine, invalid)]}}
        raw: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for path in sorted(EP.OUT.glob("v2_results_*.jsonl")):
            name = path.stem.removeprefix("v2_results_")
            arm, variant = name.split("_", 1)
            for row in _jsonl(path):
                if row["id"] in points:
                    raw[(f"{arm}-{variant}", row["id"])].append(row)
        return {"points": points, "scored": scored, "dropped": dropped,
                "tables": tables, "raw": dict(raw)}

    @staticmethod
    def arm_of(table_key: str) -> str:
        return table_key.replace("/", "-", 1)

    def _values(self, table_key: str, split: str | None = None) -> list[float]:
        data = self.load()
        return [EP.rate([fine for fine, _ in samples])
                for point_id, samples in data["tables"][table_key].items()
                if point_id in data["scored"]
                and (split is None or data["points"][point_id]["split"] == split)]

    def _arm_stat(self, table_key: str) -> dict:
        values = self._values(table_key)
        lo, hi = EP.bootstrap_ci(values)
        return stat(sum(values) / len(values), len(values), "rate",
                    ref(EP.OUT / "v2_results_*.jsonl",
                        rows=f"{len(values)} scored points",
                        rule="mistake-free rate per point (mean over samples), 95% bootstrap CI "
                             "(10,000 resamples, seed 0; eval_planner_v3.bootstrap_ci)"),
                    lo, hi)

    def _build_summary(self) -> dict:
        arms = []
        for key in self.load()["tables"]:
            if "/" not in key:
                continue
            arm_id = self.arm_of(key)
            arm, variant = arm_id.split("-", 1)
            arms.append({"id": arm_id, "label": f"{self.LABEL.get(arm, arm)} ({variant})",
                         "role": self.ROLE.get(arm, "model"),
                         "gloss": f"The planner's stored replies, {variant} prompt variant.",
                         "n": len(self._values(key)), "score": self._arm_stat(key)})
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": False,
                "n_cases": len(self.load()["points"]), "arms": arms}

    # -- page ------------------------------------------------------------------
    def explain(self) -> dict:
        rule = doc_section("## E4. FireRed planner v3 (real game, rescore only)", "## The headline")
        data = self.load()
        return {
            "what": (f"{len(data['points'])} planner decisions captured on real FireRed save "
                     "states. Each point stores the planner prompt for three variants (plain, "
                     "masked, mirrored), the quest key's score of every label and the harness's "
                     "acceptable set. E4 applies the fair mistake veto to each label's own "
                     f"rollout: {len(data['scored'])} points have a vetoed offered label and are "
                     "the scored set. Every stored model reply was rescored; no model or emulator "
                     "was called. This source serves those stored points and replies only."),
            "scoring_rule": rule,
            "rule_source": ref(paths.ROOT / "docs" / "eval-v3.md", rows="E4",
                               rule="mistake-free rate on the scored set (points where the veto "
                                    "rejects at least one offered label), with CI; invalid-label "
                                    "rate as its own column"),
            "cannot_show": [
                "A trajectory: a point is one planner decision; the lookahead paths live in states/eval/key_v2 and are not loaded here.",
                "The exact map position, party or HP at the decision: not stored in the point file, and the emulator state is not available offline.",
                "The tile map: the explorer never runs the emulator.",
                "Fresh model calls: every reply is a stored one, rescored.",
                "The logged arms of the report (past runs' own picks): they are not stored replies with a prompt, so they are not arms here.",
                "Skill: E4 is a sanity check on real states, not a skill score (docs/eval-v3.md says so).",
            ],
        }

    def breakdowns(self) -> list[dict]:
        rows = []
        for split in EP.SPLITS:
            per_arm = {}
            for key in self.load()["tables"]:
                if "/" not in key:
                    continue
                values = self._values(key, split)
                if not values:
                    continue
                lo, hi = EP.bootstrap_ci(values)
                per_arm[self.arm_of(key)] = stat(
                    sum(values) / len(values), len(values), "rate",
                    ref(EP.OUT / "v2_results_*.jsonl", rows=f"{len(values)} scored {split} points",
                        rule="mean mistake-free rate over samples per point, 95% bootstrap CI"),
                    lo, hi)
            rows.append({"key": split, "label": split.replace("_", " "), "per_arm": per_arm})
        return [{"by": "split", "rows": rows}]

    def case_rows(self) -> list[dict]:
        data = self.load()
        rows = []
        for point_id, point in data["points"].items():
            per_arm = {}
            for (arm_id, pid), raw_rows in data["raw"].items():
                if pid != point_id:
                    continue
                samples = data["tables"].get(arm_id.replace("-", "/", 1), {}).get(point_id, [])
                errors = sum(bool(r.get("error")) for r in raw_rows)
                bad = [i for i, (fine, _) in enumerate(samples) if not fine]
                cs = {"outcome": (f"{sum(1 for fine, _ in samples if fine)}/{len(samples)} "
                                  "scored replies mistake-free" if samples
                                  else "no scored replies (provider error only)"),
                      "ok": (None if not samples else all(fine for fine, _ in samples)),
                      "steps": len(raw_rows), "bad_steps": len(bad),
                      "flags": [f"variant {raw_rows[0]['variant']}"]}
                if samples:
                    cs["score"] = sum(1 for fine, _ in samples if fine) / len(samples)
                if errors:
                    cs["flags"].append(f"{errors} provider error(s): never scored")
                if bad:
                    cs["first_bad_step"] = bad[0]
                per_arm[arm_id] = cs
            if per_arm:
                rows.append({"case_id": point_id,
                             "title": f"{point['map']} · {point_id} · planner decision",
                             "tags": [point["split"], point["map"],
                                      f"{len(point['acceptable'])} acceptable labels"],
                             "situation": "planner", "per_arm": per_arm})
        return rows

    # -- one case ---------------------------------------------------------------
    def _point(self, case_id: str) -> dict:
        point = self.load()["points"].get(case_id)
        if point is None:
            raise NotFound(f"no planner point {case_id} in {self.sid}")
        return point

    def case(self, case_id: str) -> dict:
        point = self._point(case_id)
        raw = self.load()["raw"]
        arms = sorted({arm for (arm, pid) in raw if pid == case_id})
        return {"sid": self.sid, "case_id": case_id,
                "title": f"{point['map']} · {case_id} · planner decision",
                "setup": {"kind": "point", "seed": 0,
                          "note": ("A real FireRed save-state planner decision, not a seeded world. "
                                   "The emulator state is not stored for the explorer, so the map "
                                   "and party panels are not available offline.")},
                "arms": arms}

    def timeline(self, case_id: str, arm: str) -> dict:
        self._point(case_id)
        rows = self.load()["raw"].get((arm, case_id)) or []
        if not rows:
            raise NotFound(f"arm {arm} has no stored replies for {case_id}")
        return cache.cached((f"firered-{self.sid}", "timeline", CV, self.sig(), case_id, arm),
                            lambda: self._build_timeline(case_id, arm, rows))

    def _build_timeline(self, case_id: str, arm: str, rows: list[dict]) -> dict:
        point = self._point(case_id)
        base, variant = arm.split("-", 1)
        prompt = point["variants"][variant]["prompt"]
        best_label = max(point["values"], key=point["values"].get) if point["values"] else None
        steps, good = [], []
        for i, row in enumerate(rows):
            answer = row.get("answer")
            accepted = answer in point["acceptable"] if answer else False
            if not row.get("error"):
                good.append(bool(row.get("correct")))
            judgement = {"kind": "oracle",
                         "scores": [{"label": label, "score": score} for label, score in
                                    sorted(point["values"].items(), key=lambda kv: -kv[1])],
                         "chosen": answer, "best": best_label, "accepted": accepted}
            if answer is None:
                judgement["rejected_reason"] = "the reply names no label this prompt offers"
            elif not accepted:
                judgement["rejected_reason"] = "the chosen label is not in the harness's acceptable set"
            step = {"i": i, "t_label": f"sample {i + 1} of {len(rows)}", "role": "planner",
                    "decision": True,
                    "seen": {"prompt": prompt},
                    "reply": {"raw": row.get("reply"), "reasoning": None,
                              "reasoning_missing": "the stored reply is one text; reasoning was not recorded separately",
                              "parsed": answer, "valid": bool(row.get("parsed")) and not row.get("error")},
                    "result": {"text": (f"chose {answer or 'nothing'}; "
                                        f"{'accepted' if accepted else 'not accepted'}"
                                        + (f"; regret {row['regret']:+.2f}" if row.get("regret") is not None else "")),
                               "events": ([{"type": "accepted", "text": f"{answer} is acceptable"}]
                                          if accepted else [])},
                    "state": _world_state(point["map"], (-1, -1), [],
                                          target=answer or None,
                                          situation="planner decision on a real FireRed state"),
                    "hidden": [
                        {"label": "quest oracle scores",
                         "value": "the grader's view of every label (shown in the reference panel), not visible to the player"},
                        {"label": "exact map position, party and HP",
                         "value": "not stored in the point file; the emulator state is not available offline"},
                    ],
                    "judgement": judgement,
                    "source": ref(EP.OUT / f"v2_results_{base}_{variant}.jsonl",
                                  rows=f"id {case_id}, sample {i + 1}")}
            if row.get("error"):
                step["reply"]["error"] = row["error"]
            elif answer is None:
                step["reply"]["error"] = "the reply names no label this prompt offers"
            steps.append(step)
        bad = [i for i, ok in enumerate(good) if not ok]
        recorded = {"outcome": f"{sum(good)}/{len(good)} scored replies mistake-free",
                    "ok": (None if not good else all(good)),
                    "score": (sum(good) / len(good) if good else 0.0),
                    "steps": len(rows), "bad_steps": len(bad),
                    "flags": [f"variant {variant}"]}
        if bad:
            recorded["first_bad_step"] = bad[0]
        notes = ["Served from the stored record; nothing is replayed (no emulator, no ROM).",
                 f"The prompt is the exact stored {variant} prompt; the reply and its parsed label are stored per sample.",
                 "The oracle scores are the quest key's values for every label (states/eval/v2_points.jsonl); "
                 "the acceptable set is the harness's own.",
                 "The position, party and tile map are not stored for this point: the world panel shows the "
                 "map name only, with x/y = -1 as 'not recorded'.",
                 "A provider error is shown but never scored, as in the report."]
        return {"sid": self.sid, "case_id": case_id, "arm": arm,
                "verified": self.verified_nothing_replayed(
                    f"{len(rows)} stored result rows for {case_id} / {arm}"),
                "commit": None, "recorded": recorded, "steps": steps, "notes": notes}


def adapters() -> list:
    return [E6Final(), E6Episodes(), E1BattlePoints(), E4PlannerPoints()]
