"""E2: battle decision points, scored on the battle solver's key.

Files
  states/eval/battle_sim_points.jsonl             449 points, id "<seed>:<index>": the
                                                  full harness prompt, offered actions, the
                                                  battle-key v2 scores, best, wrong,
                                                  wrong_detail, rule_pick, best_move
  states/eval/battle_sim_results_{qwen,subq}.jsonl  2 replies per point (reply, action, correct
                                                  under the OLD key, commit)
  states/eval/battle_sim_solver/points.jsonl       the solver rekey: THE CURRENT KEY (scores,
                                                  rank, best, wrong, wrong_detail, draws, depth,
                                                  policies, informative, status ok/dropped)

Which key E2 is scored on now: the battle solver's (docs/eval-v3.md Amendment 1 "E1 and
E2 are rekeyed", Amendment 3: E2 is reference only because always fight(1) is close to
the models under it). The 449 stored states were all rekeyed (0 dropped); the old
battle-key v2 table is kept for reference. The stored model replies are RESCORED
against the solver key, no new calls (eval_battle_sim_solver.report).

Arms: qwen and subq (the stored models), rule (rule_battle's own pick), always_fight1
(the fight(1) pick), random (the expected score of a uniform pick). Every score is the
mean over states of the per-state score (a model arm's mean over its samples), and the
interval is eval_battle_sim.bootstrap (10,000 resamples, seed 0), i.e. exactly the
report function's numbers.

Case ids: the point id with ":" replaced by "-" ("900012-3" is "900012:3", the third
decision of scenario 900012).

Replay: a point's battle prefix is not stored. The seed is replayed exactly as the E2
build played it (the key's own trajectory, eval_battle_sim.key_state at every decision)
and pinned to worldgen version 1, because E2 was built on version 1 worlds and its
prompts only reproduce at version 1 (scratch/research/explorer-data-audit.md 1.2). The
rebuilt prompt is compared byte for byte with the stored one. One replay serves every
stored point of its seed and is cached under states/explorer/cache.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .. import cache
from ..paths import ROOT, STATES, rel
from . import battle_engine as E
from . import battle_stats as S
from .base import Adapter, NotFound

import eval_battle_sim as EBS  # noqa: E402
import eval_battle_sim_solver as EBSOL  # noqa: E402
import gen_sft_battle as GEN  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402

EVAL = STATES / "eval"
POINTS = EVAL / "battle_sim_points.jsonl"
SOLVER = EVAL / "battle_sim_solver" / "points.jsonl"
SOLVER_REPORT = EVAL / "battle_sim_solver" / "report.txt"
OLD_REPORT = EVAL / "battle_sim_report.txt"

# E2 was built on worldgen version 1 worlds: at the HEAD default (version 2) most
# stored prompts do not reproduce (audit 1.2). The replay pins version 1.
WORLDGEN = 1

ARM_ORDER = ("qwen", "subq", "rule", "always_fight1", "random")
ARMS = {
    "qwen": {"label": "Qwen 3.5 9B (prompted)", "role": "model",
             "gloss": "The 9B model answering the battle prompt, thinking off; two samples per state."},
    "subq": {"label": "SubQ (teacher)", "role": "teacher",
             "gloss": "The teacher LLM answering the same prompt; two samples per state."},
    "rule": {"label": "Rule (rule_battle's pick)", "role": "reference",
             "gloss": "The scripted rule's own action at every state, the pick the harness's executor "
                      "would make."},
    "always_fight1": {"label": "Always fight(1)", "role": "reference",
                      "gloss": "The trivial policy: use the first move (the first offered fight action "
                               "when move 1 is not offered)."},
    "random": {"label": "Random pick (expected)", "role": "baseline",
               "gloss": "The expected score of a uniform pick among the offered actions."},
}
# the spike report's arm names -> the contract's arm ids
SPIKE_IDS = {"qwen": "qwen", "subq": "subq", "rule_battle": "rule",
             "fight(1)": "always_fight1", "random (expected)": "random"}
CONTRACT_IDS = {v: k for k, v in SPIKE_IDS.items()}


def _signature(files: list[Path]) -> str:
    parts = []
    for path in files:
        try:
            st = path.stat()
        except OSError:
            parts.append(f"{path.name}:missing")
            continue
        parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def _pick(point: dict, arm: str) -> str | None:
    """A reference arm's action (eval_battle_sim_solver._pick)."""
    if arm == "rule":
        return point.get("rule_pick")
    fights = [a for a in point["actions"] if a.startswith("fight:")]
    if "fight:1" in point["actions"]:
        return "fight:1"
    return fights[0] if fights else None


def _score(action: str | None, point: dict, wrong: list[str]) -> bool:
    """eval_battle_sim_solver.rescore: offered and not judged wrong."""
    return action is not None and action in point["actions"] and action not in set(wrong)


class E2Adapter(Adapter):
    sid = "e2"
    title = "Battle decisions (E2)"
    group = "eval"
    kind = "battle_point"
    question = "At a battle decision, does the model pick an action the solver rates as good?"
    public = True

    def __init__(self) -> None:
        self._data = None
        self._sig = None
        self._stats: dict = {}
        self._page = None
        self._summary = None
        self._replays: dict[int, dict] = {}

    # -- data ------------------------------------------------------------------------------------
    def _files(self) -> list[Path]:
        return [POINTS, SOLVER, *sorted(EVAL.glob("battle_sim_results_*.jsonl"))]

    def data(self) -> dict:
        sig = _signature(self._files())
        if self._data is not None and sig == self._sig:
            return self._data
        points = {r["id"]: r for r in S.read_jsonl(POINTS)}
        solver_rows = S.read_jsonl(SOLVER)
        solver = {r["id"]: r for r in solver_rows if r.get("status") == "ok"}
        dropped = Counter(r.get("status", "?").split(":")[0] for r in solver_rows
                          if r.get("status") != "ok")
        replies = EBSOL.stored_replies()
        raw = EBSOL.arm_table(list(solver.values()), points, replies)
        tables = {key: {SPIKE_IDS.get(arm, arm): by_id for arm, by_id in raw[key].items()}
                  for key in ("old", "new")}
        commits = {arm: sorted({r.get("commit", "?") for taken in by_id.values() for r in taken})
                   for arm, by_id in replies.items()}
        # E2-hard (eval-v3 secondary metric): the states where a named pick is one of the
        # solver key's wrong actions, defined from the stored results only (hard_rows).
        hard = {pick: {r["id"] for r in EBS.hard_rows(list(solver.values()), points, pick)}
                for pick in ("fight(1)", "rule_battle")}
        self._data = {"points": points, "solver": solver, "solver_rows": solver_rows, "hard": hard,
                      "replies": replies, "tables": tables, "dropped": dict(dropped),
                      "commits": commits, "sig": sig}
        self._sig = sig
        self._stats = {}
        return self._data

    def _table(self, key: str = "new") -> dict[str, dict[str, float]]:
        return self.data()["tables"][key]

    def _stat(self, arm: str, ids: set[str] | None = None, key: str = "new") -> dict | None:
        cache_key = (arm, key, None if ids is None else tuple(sorted(ids)))
        if cache_key in self._stats:
            return self._stats[cache_key]
        table = self._table(key)
        by_id, base = table.get(arm, {}), table.get("always_fight1", {})
        take = [i for i in by_id if i in base and (ids is None or i in ids)]
        if not take:
            return None
        result = EBS.bootstrap([by_id[i] for i in take],
                               [by_id[i] - base[i] for i in take])
        out = S.stat(result["mean"], result["n"], "rate", self._score_src(arm, key),
                     result["lo"], result["hi"])
        self._stats[cache_key] = out
        return out

    def _score_src(self, arm: str, key: str) -> dict:
        if arm in self.data()["replies"]:
            path = EVAL / f"battle_sim_results_{arm}.jsonl"
            rule = ("share of the stored replies that are offered and not wrong under the "
                    + ("solver key" if key == "new" else "old battle key v2") +
                    "; per state the mean over its 2 samples, then the mean over states "
                    "(eval_battle_sim.bootstrap, 10,000 resamples, seed 0)")
            return S.src(path, "449 states, 2 samples each", rule)
        path = SOLVER if key == "new" else POINTS
        return S.src(path, "449 stored states", "reference pick scored by the key: an action is "
                      "correct when it is offered and not one of the key's wrong actions")

    def _points(self) -> list[dict]:
        d = self.data()
        return [d["points"][i] for i in sorted(d["points"], key=lambda i: (d["points"][i]["seed"],
                                                                          d["points"][i]["index"]))]

    def points(self) -> list[dict]:
        """Every stored point, in (seed, index) order."""
        return self._points()

    # -- summary / page ----------------------------------------------------------------------------
    def summary(self) -> dict:
        d = self.data()
        if self._summary is None or self._summary.get("_sig") != d["sig"]:
            self._summary = dict(self._build_summary(), _sig=d["sig"])
        return {k: v for k, v in self._summary.items() if k != "_sig"}

    def _build_summary(self) -> dict:
        d = self.data()
        arms = []
        for arm in ARM_ORDER:
            score = self._stat(arm)
            entry = {"id": arm, **ARMS[arm], "n": score["n"] if score else 0}
            if score:
                entry["score"] = score
            arms.append(entry)
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": True, "n_cases": len(d["points"]),
                "arms": arms}

    def page(self) -> dict:
        sig = self.data()["sig"]
        if self._page is None or self._page.get("_sig") != sig:
            out = cache.cached(("e2-page-v2", sig), self._build_page)
            self._page = dict(out, _sig=sig)
        return {k: v for k, v in self._page.items() if k != "_sig"}

    def _build_page(self) -> dict:
        d = self.data()
        doc = ROOT / "docs" / "eval-v3.md"
        e2 = S.doc_quote(doc, "## E2.", max_lines=14)
        why = S.doc_quote(doc, "- **Why.** Under the solver key", max_lines=8)
        n_ok = len(d["solver"])
        n_inf = sum(1 for r in d["solver"].values() if r["wrong"])
        explain = {
            "what": ("449 battle decisions taken from the battle key's own play of 252 held-out "
                     "synthetic scenarios (seeds 900000-900299). At each decision the arms answer the "
                     "exact harness prompt (a battle menu); every offered action was valued by the "
                     "battle solver over 200 paired RNG draws. An arm is correct on a state when its "
                     "action is offered and not one of the solver's wrong actions. The models' stored "
                     "replies are rescored under the solver key; the old battle-key table is kept "
                     "for reference. "
                     f"The solver rekey kept {n_ok} of {len(d['solver_rows'])} stored states "
                     f"({len(d['solver_rows']) - n_ok} dropped), {n_inf} of them informative."),
            "scoring_rule": e2 + "\n\nAmendment 1: E2 is rekeyed by the solver on the same 449 "
                            "states (same prompts); stored replies are rescored, no new calls. "
                            "Amendment 3: E2 is reference only under the solver key.",
            "rule_source": S.src(doc, "sections E2, Amendment 1 (E1/E2 rekey), Amendment 3",
                                 rule="a reply is wrong when it is unparsed, not offered, or a wrong "
                                      "action of the key; the score is the mean over states"),
            "cannot_show": [
                "Whether a correct action is the best one: 'not wrong' is a tolerance, not an optimum.",
                why,
                "The solver key is clairvoyant (it keeps the best leaf policy per draw), so its win "
                "rates are optimistic and its wrong set is not a human's judgement.",
                "Only 2 samples per state per model, and only the kept informative decisions of a "
                "scenario (at most 2): the states are not a uniform sample of play.",
                "The prompt sits in a stub world: its Location, map grid and CHECKLIST are filler "
                "for a standalone battle and do not bear on the decision.",
                "Replies were collected at different commits than the states; a re-run of an arm "
                "would not give the same replies.",
            ],
        }
        return {"summary": self.summary(), "explain": explain,
                "comparisons": self._comparisons(), "breakdowns": self._breakdowns(),
                "cases": self._case_rows()}

    def _comparisons(self) -> list[dict]:
        hard = self.data()["hard"]["fight(1)"]
        out = self._compare_on(None, "correct")
        # E2-hard: always fight(1) scores 0 here by construction, so compare the LLM arms
        # with each other and with the rule.
        out += self._compare_on(hard, "correct on E2-hard (fight(1) is wrong)",
                                pairs=(("qwen", "subq"), ("qwen", "rule"), ("subq", "rule")))
        return out

    def _compare_on(self, subset: set[str] | None, metric: str, pairs=None) -> list[dict]:
        table = self._table("new")
        out = []
        for a, b in pairs or (("qwen", "subq"), ("qwen", "always_fight1"), ("subq", "always_fight1"),
                              ("rule", "always_fight1"), ("qwen", "rule")):
            ta, tb = table.get(a, {}), table.get(b, {})
            ids = sorted(i for i in set(ta) & set(tb) if subset is None or i in subset)
            if not ids:
                continue
            both = sum(ta[i] == 1.0 and tb[i] == 1.0 for i in ids)
            only_a = sum(ta[i] == 1.0 and tb[i] != 1.0 for i in ids)
            only_b = sum(tb[i] == 1.0 and ta[i] != 1.0 for i in ids)
            neither = len(ids) - both - only_a - only_b
            result = EBS.bootstrap([ta[i] for i in ids], [ta[i] - tb[i] for i in ids])
            diff = S.stat(result["diff"], result["n"], "rate",
                          S.src(SOLVER, f"{len(ids)} shared states",
                                "paired difference of per-state scores, eval_battle_sim.bootstrap "
                                "(10,000 resamples, seed 0)"),
                          result["diff_lo"], result["diff_hi"])
            la, lb = ARMS[a]["label"], ARMS[b]["label"]
            words = (f"Of {len(ids)} shared states, both right on {both}, only {la} on {only_a}, "
                     f"only {lb} on {only_b}, neither on {neither} (a state counts as right when "
                     f"every sample is right; the difference uses the mean score). ")
            if subset is not None:
                words = "E2-hard (states where always fight(1) is wrong). " + words
            out.append({"a": a, "b": b, "metric": metric, "n": len(ids), "both": both,
                        "only_a": only_a, "only_b": only_b, "neither": neither, "diff": diff,
                        "verdict": words + S.verdict_words(la, lb, diff, what="correct")})
        return out

    def _breakdowns(self) -> list[dict]:
        d = self.data()
        ids = set(d["points"])

        def group(pred) -> set[str]:
            return {i for i in ids if pred(d["solver"].get(i) or d["points"][i])}

        def rows(groups: list[tuple[str, str, set[str]]]) -> list[dict]:
            out = []
            for key, label, take in groups:
                per = {}
                for arm in ARM_ORDER:
                    st = self._stat(arm, take)
                    if st:
                        per[arm] = st
                out.append({"key": key, "label": label, "per_arm": per})
            return out

        situations = Counter(d["points"][i]["situation"] for i in ids)
        hard_f, hard_r = d["hard"]["fight(1)"], d["hard"]["rule_battle"]
        out = [{"by": "E2-hard subset", "rows": rows([
            ("hard-fight1", f"E2-hard: always fight(1) is wrong ({len(hard_f)} states)", hard_f),
            ("hard-rule", f"rule_battle's pick is wrong ({len(hard_r)} states)", hard_r),
            ("all", f"all {len(ids)} stored states", ids)])},
            {"by": "situation", "rows": rows([
            (s, {"battle_menu": "battle menu (choose an action)"}.get(s, s),
             group(lambda r, s=s: r["situation"] == s)) for s in sorted(situations)])},
            {"by": "trainer", "rows": rows([
                ("wild", "Wild battles", group(lambda r: not r["trainer"])),
                ("trainer", "Trainer battles", group(lambda r: r["trainer"]))])},
            {"by": "solver-informative", "rows": rows([
                ("informative", f"Informative: the solver marks an action wrong ({sum(1 for i in ids if (d['solver'].get(i) or {}).get('wrong'))})",
                 group(lambda r: (d["solver"].get(r["id"]) or {}).get("wrong"))),
                ("not informative", "Not informative (no wrong action)",
                 group(lambda r: not (d["solver"].get(r["id"]) or {}).get("wrong")))])}]
        # the old battle-key table, for reference and for the numbers test
        old_per = {}
        for arm in ARM_ORDER:
            st = self._stat(arm, key="old")
            if st:
                old_per[arm] = st
        out.append({"by": "old battle key v2 (reference)",
                    "rows": [{"key": "all", "label": f"all {len(ids)} stored states",
                              "per_arm": old_per}]})
        return out

    # -- case rows ---------------------------------------------------------------------------------
    def _samples(self, point: dict, arm: str) -> list[dict]:
        """One row per sample (or the single reference pick)."""
        d = self.data()
        wrong = (d["solver"].get(point["id"]) or {}).get("wrong") or []
        if arm in d["replies"]:
            out = []
            for row in d["replies"][arm].get(point["id"]) or []:
                action = EBS.reply_action(row["reply"], point)
                out.append({"sample": row.get("sample"), "reply": row.get("reply") or "",
                            "action": action, "correct": _score(action, point, wrong),
                            "error": row.get("error") or ""})
            return out
        pick = _pick(point, arm)
        if arm == "random":
            score = sum(_score(a, point, wrong) for a in point["actions"]) / len(point["actions"])
            return [{"sample": 0, "reply": "", "action": None, "correct": score == 1.0,
                     "score": score, "error": ""}]
        return [{"sample": 0, "reply": pick or "", "action": pick,
                 "correct": _score(pick, point, wrong), "error": ""}]

    def arm_case(self, point: dict, arm: str) -> dict | None:
        samples = self._samples(point, arm)
        if not samples:
            return None
        if arm == "random":
            score = samples[0]["score"]
            return {"outcome": "expected" if score else "expected (none right)", "ok": None,
                    "score": round(score, 4), "steps": 1, "bad_steps": 0 if score else 1,
                    "flags": ["expected value over the offered actions, not a pick"]}
        n_ok = sum(1 for s in samples if s["correct"])
        n_valid = sum(1 for s in samples if s["action"] is not None)
        if n_ok == len(samples):
            outcome = "correct"
        elif n_valid == 0:
            outcome = "invalid"
        elif n_ok == 0:
            outcome = "wrong"
        else:
            outcome = f"mixed ({n_ok}/{len(samples)} correct)"
        flags = []
        if len(samples) > 1 and 0 < n_ok < len(samples):
            flags.append("samples disagree")
        if n_valid < len(samples):
            flags.append(f"{len(samples) - n_valid} sample(s) unparsed or not offered")
        first_bad = next((k for k, s in enumerate(samples) if not s["correct"]), None)
        out = {"outcome": outcome, "ok": n_ok == len(samples), "steps": len(samples),
               "bad_steps": len(samples) - n_ok, "flags": flags}
        if first_bad is not None:
            out["first_bad_step"] = first_bad
        error = next((s["error"] for s in samples if s["error"]), "")
        if error:
            out["error"] = error
        return out

    def _case_rows(self) -> list[dict]:
        d = self.data()
        out = []
        for point in self._points():
            per = {}
            for arm in ARM_ORDER:
                summary = self.arm_case(point, arm)
                if summary:
                    per[arm] = summary
            out.append({"case_id": point["id"].replace(":", "-"), "title": self._title(point),
                        "tags": self._tags(point), "situation": point["situation"], "per_arm": per})
        return out

    def _title(self, point: dict) -> str:
        scenario = GEN.make_scenario(point["seed"])
        active = point["active_index"]
        mine = scenario["player"][active] if active < len(scenario["player"]) else scenario["player"][0]
        my = f"Lv{mine['level']} {S.spec_name(mine)}"
        hit = re.search(r"^Enemy: (.+)$", point["prompt"], re.M)
        foe = hit.group(1).strip() if hit else "foe (not in the prompt)"
        parsed = re.match(r"(.+?) Lv(\d+)(?: HP .*)?$", foe)
        theirs = f"Lv{parsed.group(2)} {parsed.group(1)}" if parsed else foe
        return f"Your {my} vs foe {theirs} (battle menu)"

    def _tags(self, point: dict) -> list[str]:
        row = self.data()["solver"].get(point["id"]) or {}
        return ["trainer" if point["trainer"] else "wild",
                f"your party {point['party_size']}", f"foe team {point['enemy_party_size']}",
                f"decision {point['index']}",
                "informative" if row.get("wrong") else "not informative"] + \
            (["E2-hard: fight(1) wrong"] if point["id"] in self.data()["hard"]["fight(1)"] else []) + \
            (["rule pick wrong"] if point["id"] in self.data()["hard"]["rule_battle"] else [])

    # -- one case ----------------------------------------------------------------------------------
    def _point(self, case_id: str) -> dict:
        seed, sep, index = case_id.partition("-")
        try:
            pid = f"{int(seed)}:{int(index)}"
        except ValueError:
            raise NotFound(f"bad case id {case_id} (expected <seed>-<index>, e.g. 900012-3)")
        point = self.data()["points"].get(pid)
        if point is None:
            raise NotFound(f"no point {pid} in {self.sid}")
        return point

    def case(self, case_id: str) -> dict:
        point = self._point(case_id)
        scenario = GEN.make_scenario(point["seed"])
        trainer = f"{GEN.TRAINER_CLASS_NAME} {scenario['trainer_name']}" if scenario["trainer"] else None
        setup = {"kind": "battle", "seed": scenario["seed"], "trainer": trainer,
                 "player": [E.spec_json(s) for s in scenario["player"]],
                 "enemy": [E.spec_json(s) for s in scenario["enemy"]],
                 "bag": E.bag_json({int(k): v for k, v in scenario["bag"].items()})}
        return {"sid": self.sid, "case_id": point["id"].replace(":", "-"),
                "title": self._title(point), "setup": setup, "arms": list(ARM_ORDER)}

    # -- replay ------------------------------------------------------------------------------------
    def _replay(self, seed: int) -> dict:
        if seed not in self._replays:
            self._replays[seed] = cache.cached(
                ("e2-replay-v1", str(seed)), lambda: replay_seed(seed, self._seed_points(seed)))
        return self._replays[seed]

    def replay(self, seed: int) -> dict:
        """The cached replay of one scenario (prompt, state and action check per stored point)."""
        return self._replay(seed)

    def _seed_points(self, seed: int) -> dict[int, dict]:
        return {p["index"]: p for p in self.data()["points"].values() if p["seed"] == seed}

    # -- timeline ------------------------------------------------------------------------------------
    def timeline(self, case_id: str, arm: str) -> dict:
        point = self._point(case_id)
        if arm not in ARM_ORDER:
            raise NotFound(f"unknown arm {arm}")
        return cache.cached(("e2-timeline-v1", point["id"].replace(":", "-"), arm),
                            lambda: self._build_timeline(point, arm))

    def _build_timeline(self, point: dict, arm: str) -> dict:
        d = self.data()
        scenario = GEN.make_scenario(point["seed"])
        replay = self._replay(point["seed"])
        entry = (replay.get("points") or {}).get(str(point["index"]))
        solver = d["solver"].get(point["id"]) or {}
        checks = [{"name": "rebuilt prompt is byte-identical to the stored prompt",
                   "recorded": f"{len(point['prompt'])} chars",
                   "replayed": (f"{entry['prompt_len']} chars" if entry else
                                f"not reached: {replay.get('error') or 'the replay stopped before this decision'}"),
                   "ok": bool(entry and entry["prompt_ok"])}]
        if entry:
            state = entry["state"]
            screen = entry.get("screen")
        else:
            state = self._opening_state(scenario)
            screen = None
        names = S.action_names(state["player"]["party"], state["player"]["active"])
        base = {"actions": solver.get("actions", []), "scores": solver.get("scores", {}),
                "draws": solver.get("draws", 0), "depth": solver.get("depth", 0),
                "policies": solver.get("policies"), "best": solver.get("best"),
                "wrong": solver.get("wrong") or []}
        rule_extra = (f"Key: the battle solver's stored E2 key ({base['draws']} paired draws, depth "
                      f"{base['depth']}, policies {', '.join(base['policies'] or [])}); clairvoyant. "
                      "The old battle-key v2 scores are kept on the source page for reference.")
        samples = self._samples(point, arm)
        steps = []
        for k, sample in enumerate(samples):
            chosen = sample["action"]
            judgement = (S.solver_judgement(base, chosen, names, rule_extra=rule_extra,
                                            method_name="portfolio (stored solver key)")
                         if base["scores"] and arm != "random" else None)
            hidden = self._hidden(arm, state, base)
            events = [{"type": "solver", "text": f"solver best: {base['best']}"}
                      if base.get("best") else []]
            if chosen in (solver.get("wrong_detail") or {}):
                detail = solver["wrong_detail"][chosen]
                events.append({"type": "wrong", "text": _wrong_text(chosen, detail)})
            if sample.get("score") is not None:
                text = (f"expected over {len(point['actions'])} offered actions: "
                        f"{sample['score']:.3f}")
            else:
                verdict = ("best" if chosen == base.get("best") else
                           "wrong" if chosen in set(base.get("wrong") or []) else
                           "ok" if chosen else "invalid")
                text = f"{chosen or 'no offered action'}: {verdict}"
            reply = {"raw": sample.get("reply") or None, "reasoning": None,
                     "reasoning_missing": ("not recorded: this run had thinking off" if arm in d["replies"]
                                           else "not a model: an expected value has no pick"
                                           if arm == "random" else
                                           "not a model: a reference pick has no reasoning"),
                     "parsed": chosen, "valid": (None if arm == "random" else chosen is not None)}
            if sample.get("error"):
                reply["error"] = sample["error"]
            step = {
                "i": k, "t_label": (f"decision {point['index'] + 1}"
                                    + (f", sample {k + 1}" if len(samples) > 1 else "")),
                "role": "battle", "decision": True,
                "seen": {"prompt": point["prompt"], **({"screen_text": screen} if screen else {})},
                "reply": reply,
                "result": {"text": text, "events": events},
                "state": state, "hidden": hidden,
                "source": self._step_src(point, arm, sample)}
            if judgement:
                step["judgement"] = judgement
            steps.append(step)
        commits = d["commits"].get(arm) or [point.get("commit")]
        return {"sid": self.sid, "case_id": point["id"].replace(":", "-"), "arm": arm,
                "verified": {"ok": all(c["ok"] for c in checks), "checks": checks},
                "commit": ", ".join(c for c in commits if c), "recorded": self.arm_case(point, arm),
                "steps": steps, "notes": self._notes(point, arm, replay, entry)}

    def _opening_state(self, scenario: dict) -> dict:
        """The scenario's opening BattleState (only when the replay never reached the point)."""
        def side(name, specs, active=0):
            return {"name": name, "active": active, "party": [E.spec_json(s) for s in specs]}
        trainer = scenario["trainer"]
        return {"kind": "battle", "turn": 0,
                "player": side("you", scenario["player"]),
                "enemy": side(f"{GEN.TRAINER_CLASS_NAME} {scenario['trainer_name']}" if trainer else "wild",
                              scenario["enemy"]),
                "bag": E.bag_json({int(k): v for k, v in scenario["bag"].items()}), "log": []}

    def _hidden(self, arm: str, state: dict, base: dict) -> list[dict]:
        solver = E.hidden_for_solver(None, base.get("draws") or 0, base.get("depth") or 0)
        if arm in self.data()["replies"]:
            foe = state["enemy"]["party"][state["enemy"]["active"]]
            pct = 100 * foe["hp"] // max(1, foe["max_hp"])
            return [{"label": "Prompt: foe HP as a whole percent",
                     "value": f"The prompt gives 'HP {pct}%' (exact: {foe['hp']}/{foe['max_hp']}). "
                              "The screen shows a 48-pixel HP bar, so a player reads about the same."},
                    dict(E.HIDDEN_PROMPT_CONTEXT),
                    {"label": "Simulator knows, the model was not given",
                     "value": "the foe's moves and PP, its other party mons, the foe's exact HP and "
                              "the RNG stream."}] + solver
        return E.hidden_for_policy("random" if arm == "random" else "rule", None) + solver

    def _step_src(self, point: dict, arm: str, sample: dict) -> dict:
        if arm in self.data()["replies"]:
            return S.src(EVAL / f"battle_sim_results_{arm}.jsonl",
                         f"id={point['id']}, sample={sample.get('sample')}")
        if arm == "random":
            return S.src(POINTS, f"id={point['id']}, expected over actions")
        return S.src(POINTS, f"id={point['id']}, {arm}")

    def _notes(self, point: dict, arm: str, replay: dict, entry: dict | None) -> list[str]:
        solver = self.data()["solver"].get(point["id"]) or {}
        notes = [
            f"The state is rebuilt by replaying scenario {point['seed']} from its seed exactly as the E2 "
            "build played it (the key's own trajectory: eval_battle_sim.key_state at every earlier "
            "decision), pinned to worldgen version 1 because E2 was built on version 1 worlds and its "
            "prompts only reproduce at version 1 (explorer-data-audit 1.2). The prefix is not stored.",
            "The rebuilt prompt is compared byte for byte with the stored one; the check above is that "
            f"comparison ({'identical' if entry and entry['prompt_ok'] else 'not verified'}).",
            f"Replayed in {replay.get('seconds', '?')} s; one replay serves every stored point of the "
            "seed and is cached under states/explorer/cache.",
            f"Judgement: the solver's stored key ({solver.get('draws')} paired draws, depth "
            f"{solver.get('depth')}, policies {', '.join(solver.get('policies') or [])}), clairvoyant: it "
            "keeps the best leaf policy per draw, so its values are optimistic.",
            "Two samples per state per model arm are resamples of the same prompt, not different "
            "states; the reference arms make one pick each.",
        ]
        if arm == "random":
            notes.append("The random arm is an expected value over the offered actions, not a pick.")
        if not solver:
            row = next((r for r in self.data()["solver_rows"] if r.get("id") == point["id"]), {})
            notes.append(f"This point was dropped by the solver rekey ({row.get('status', 'not rekeyed')}): "
                         "no solver judgement is shown; the old key's scores are on the source page.")
        return notes


def _wrong_text(action: str, detail: dict) -> str:
    parts = []
    for rule, value in (detail or {}).items():
        if rule == "wins":
            parts.append(f"win rate {value.get('gap', 0):+.1%} below the best, sign test p={value.get('p', 1):.3g}")
        elif rule == "hp":
            parts.append(f"fought-HP {value.get('hp', 0):.3f} vs the best's {value.get('best_hp', 0):.3f} "
                         f"on draws both won, sign test p={value.get('p', 1):.3g}")
        else:
            parts.append(str(value))
    return f"{action} is wrong: " + "; ".join(parts or ["the key marks it wrong"])


def replay_seed(seed: int, wanted: dict[int, dict]) -> dict:
    """Replay one E2 scenario to its stored points and rebuild each prompt and state.

    The loop is eval_battle_sim_solver.replay_seed's (the build's own trajectory), with
    worldgen version 1 (E2's build version) and no solver call at the wanted decisions:
    the stored key is read from the files, not recomputed.
    """
    import time
    started = time.monotonic()
    scenario = GEN.make_scenario(seed)
    max_index = max(wanted)
    out: dict[int, dict] = {}
    error = ""
    with E.LOCK:
        world = generate_world(seed, worldgen_version=WORLDGEN)
        register(world)
        sim_runner = None
        try:
            sim_runner, game = EBS.open_runner(scenario, world, max_turns=EBS.MAX_TURNS)
            with GEN.ChoiceLog(game.battle) as choices, E.ActLog(game.battle) as acts:
                turn = sim_runner.next_turn()
                previous_lines = list(game.battle.opening_lines)
                index = 0
                stuck = 0
                while turn["kind"] == "executor" and stuck <= 4:
                    situation = game.state()["situation"]
                    consumed = len(choices.choices)
                    n_calls = len(acts.calls)
                    label = None
                    if EBS.normal_decision(game, situation):
                        prefix = list(choices.choices)
                        if index in wanted:
                            point = wanted[index]
                            out[index] = {
                                "prompt_ok": turn["prompt"] == point["prompt"],
                                "prompt_len": len(turn["prompt"]),
                                "stored_len": len(point["prompt"]),
                                "actions": [GEN.action_id(c) for c in game.battle.choices()],
                                "state": E.battle_state(game.battle, scenario, len(choices.choices),
                                                        previous_lines),
                                "screen": E.screen_text(game.battle, game.state(), scenario,
                                                        E._page_text(game), "menu"),
                            }
                        if index >= max_index:
                            break
                        key = EBS.key_state(scenario, prefix, EBS.DRAWS)
                        if "scores" in key and key["best"] != "fight:struggle":
                            label = GEN.checked_label(key["best"], situation)
                        index += 1
                    feed = (label if label is not None and
                            label.split("(")[0] in ("fight", "run", "switch")
                            else GEN.scripted_reply(game, situation))
                    if len(choices.choices) != consumed:
                        raise RuntimeError("the label ran a turn before it was fed")
                    sim_runner.apply_executor_reply(feed)
                    stuck = stuck + 1 if len(choices.choices) == consumed else 0
                    new_lines = [line for _, lines in acts.calls[n_calls:] for line in lines]
                    if new_lines:
                        previous_lines = new_lines
                    if game.battle is None:
                        break
                    turn = sim_runner.next_turn()
        except Exception as exc:  # noqa: BLE001 - one seed's failure is recorded
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if sim_runner is not None:
                sim_runner.close()
            unregister(world)
    missing = sorted(set(wanted) - set(out))
    if missing and not error:
        error = f"stopped before decision(s) {missing}"
    return {"seed": seed, "points": {str(k): v for k, v in out.items()}, "error": error,
            "seconds": round(time.monotonic() - started, 1)}
