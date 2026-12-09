"""E5 whole battles (``e5``) and the hard set (``e5h``).

Sources: states/eval/battle_whole (seeds/*.json: the calibration arms random /
rule / heal / solver, one aggregate each; results_<model>.jsonl: the models'
decisions and one battle row), states/eval/battle_whole_hard (seed files only).

Every number on the page is computed with the report's own helpers
(``eval_battle_whole.load`` rules, ``model_rows``, ``split_stats``,
``battle_solver_eval.bootstrap``: 10,000 resamples, seed 0), over the same rows:
the first ``kind=battle`` row per seed for model arms. The test
``explorer/tests/test_battle_numbers.py`` compares them with ``report()``.

Case ids are the seed ("910001"). Arms of a case: random, rule, heal, solver and
each model that has a battle row for the seed. Timelines are replays verified
against the recorded aggregate (see battle_engine); the solver arm is replayed
from the precomputed trace (explorer.precompute_battle), served as "not
precomputed yet" until it exists.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import threading
from collections import Counter, defaultdict
from pathlib import Path

from .. import cache, paths
from ..paths import PRECOMPUTED, rel
from . import battle_engine as E
from . import battle_stats as S
from .base import Adapter, NotFound

import battle_solver as BS  # noqa: E402
import battle_solver_eval as BSE  # noqa: E402
import eval_battle_whole as EBW  # noqa: E402
import gen_sft_battle as GEN  # noqa: E402

CALIBRATION = ("random", "rule", "heal", "solver")
POLICY = {"random": "random", "rule": "greedy", "heal": "heal", "solver": "solver"}
CV = "e5-v4"  # key part of every cache entry; bump when this module's output changes

ARM_LABELS = {
    "qwen": ("Qwen 3.5 9B (prompted)", "model",
             "Qwen 3.5 9B, prompted, thinking off: the model under study, asked at every battle menu."),
    "subq": ("SubQ (teacher LLM)", "teacher",
             "The teacher LLM (SubQ). Only a handful of E5 battles were run (a smoke test), so its numbers say "
             "almost nothing."),
    "solver": ("Solver (ceiling)", "reference",
               "Search ceiling: simulates ahead and picks the best action per paired RNG draw. Clairvoyant "
               "portfolio, so optimistic: it peeks at each draw's future."),
    "heal": ("Heal rule", "baseline", "The scripted rule plus a potion when the active mon is at 1/3 HP or less."),
    "rule": ("Rule (scripted)", "baseline", "The harness's scripted move choice (oracle.rule_battle)."),
    "random": ("Random", "baseline", "Picks uniformly among the offered actions."),
}
SHOW_ORDER = ("qwen", "subq", "solver", "heal", "rule", "random")

REFUSALS = (
    ("party screen's fade", "refused: party-screen fade after a switch"),
    ("battle BAG", "refused: battle BAG"),
    ("BAG", "refused: battle BAG"),
    ("snapshot", "refused: snapshot taken in battle"),
    ("whiteout", "whiteout (the battle was lost)"),
)


def classify_error(error: str, outcome: str) -> str:
    if error:
        for needle, label in REFUSALS:
            if needle in error:
                return label
        return "other error: " + error[:70]
    return {"won": "won", "lost": "lost", "ran": "ran away", "unfinished": "unfinished, no error"}.get(
        outcome, outcome)


class E5Adapter(Adapter):
    group = "eval"
    kind = "battle"
    public = True

    def __init__(self, sid: str, title: str, question: str, out_dir: Path, seed_range: tuple[int, int],
                 hard: bool = False) -> None:
        self.sid, self.title, self.question = sid, title, question
        self.out = out_dir
        self.cache_dir = out_dir / "seeds"
        self.seed_range = seed_range
        self.hard = hard
        self._lock = threading.RLock()
        self._data = None
        self._data_sig = None
        self._page_building = False
        self.qwen_path = S.JsonlTable(PRECOMPUTED / "battle_e5_qwen_path.jsonl",
                                      lambda r: (r["seed"], r["index"]))
        self.solver_arm = S.JsonlTable(PRECOMPUTED / "battle_e5_solver_arm.jsonl", lambda r: r["seed"])
        self.replayable = (not hard) or "sampler" in inspect.signature(GEN.make_scenario).parameters

    # -- data ---------------------------------------------------------------------------------
    def _sig(self) -> str:
        parts = []
        for path in sorted(self.cache_dir.glob("*.json")):
            st = path.stat()
            parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
        for path in sorted(self.out.glob("results_*.jsonl")):
            st = path.stat()
            parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]

    def data(self) -> dict:
        """Rows exactly as ``eval_battle_whole`` reads them (same filters, same order)."""
        with self._lock:
            sig = self._sig()
            if self._data is not None and sig == self._data_sig:
                return self._data
            low, high = self.seed_range
            seeds = list(range(low, high + 1))
            rows = []
            for seed in seeds:
                path = self.cache_dir / f"{seed}.json"
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                if row.get("error") or "arms" not in row:
                    continue
                rows.append(row)
            skipped = 0
            code = None
            if rows:
                codes = Counter(row.get("code") for row in rows)
                code, kept = codes.most_common(1)[0]
                skipped = len(rows) - kept
                rows = [row for row in rows if row.get("code") == code]
            first: dict[str, dict[int, dict]] = {}
            battles: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
            decisions: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
            files: dict[str, Path] = {}
            seedset = set(seeds)
            for path in sorted(self.out.glob("results_*.jsonl")):
                arm = path.stem.removeprefix("results_")
                files[arm] = path
                for row in EBW._read_rows(path):
                    if row["seed"] not in seedset:
                        continue
                    if row["kind"] == "battle":
                        first.setdefault(arm, {}).setdefault(row["seed"], row)
                        battles[arm][row["seed"]].append(row)
                    elif row.get("sample", 0) == 0:
                        decisions[arm][row["seed"]].append(row)
            self._data = {"rows": rows, "by_seed": {r["seed"]: r for r in rows}, "code": code,
                          "skipped": skipped, "models": first, "battles": battles, "decisions": decisions,
                          "files": files, "seeds": seeds}
            self._data_sig = sig
            return self._data

    def arms_present(self) -> list[str]:
        d = self.data()
        arms = list(CALIBRATION) + [a for a in d["models"] if a not in CALIBRATION]
        return [a for a in SHOW_ORDER if a in arms] + [a for a in arms if a not in SHOW_ORDER]

    def _scenario(self, seed: int) -> dict | None:
        row = self.data()["by_seed"].get(seed)
        if row is None:
            return None
        if self.hard:
            if not self.replayable:
                return None
            scenario = GEN.make_scenario(seed, "hard")
            if scenario["player"] != row["player"] or scenario["enemy"] != row["enemy"]:
                return None
            return scenario
        return GEN.make_scenario(seed)

    # -- win maps / numbers ------------------------------------------------------------------------
    def win_map(self, arm: str) -> dict[int, float]:
        d = self.data()
        if arm in CALIBRATION:
            return {r["seed"]: float(r["arms"][arm]["won"]) for r in d["rows"]}
        rule_seeds = {r["seed"] for r in d["rows"]}
        return {s: float(d["models"][arm][s]["won"]) for s in sorted(d["models"][arm]) if s in rule_seeds}

    def arm_rows(self, arm: str) -> list[tuple[int, dict]]:
        """(seed, aggregate) per seed as ``report.arm_pairs`` builds it."""
        d = self.data()
        if arm in CALIBRATION:
            return [(r["seed"], r["arms"][arm]) for r in d["rows"]]
        rule_seeds = {r["seed"] for r in d["rows"]}
        return [(s, d["models"][arm][s]) for s in sorted(d["models"][arm]) if s in rule_seeds]

    def source_ref(self, arm: str, extra: str = "") -> dict:
        d = self.data()
        if arm in CALIBRATION:
            return S.src(self.cache_dir / "*.json",
                         f"arms.{arm} of {len(d['rows'])} seed files, code {d['code']}{extra}",
                         "win = outcome won or caught", note="calibration arms are played by "
                         "battle_solver.play_policy; one aggregate per seed")
        commits = sorted({b["commit"] for rows in d["battles"][arm].values() for b in rows})
        return S.src(d["files"][arm], f"first kind=battle row per seed ({len(d['models'][arm])} seeds){extra}",
                     "win = outcome won or caught; whiteouts and simulator refusals count as losses "
                     "(docs/eval-v3.md Amendment 5)", commit=", ".join(commits))

    # -- summary / page ------------------------------------------------------------------------------
    def _arm_summary(self, arm: str, with_score: bool) -> dict:
        label, role, gloss = ARM_LABELS.get(arm, (arm, "model", f"LLM arm {arm}"))
        wins = self.win_map(arm)
        out = {"id": arm, "label": label, "role": role, "gloss": gloss, "n": len(wins)}
        if with_score and wins:
            ids = sorted(wins)
            out["score"] = S.rate_stat([wins[i] for i in ids], self.source_ref(arm))
        return out

    def summary(self) -> dict:
        d = self.data()
        page = self._page_if_ready()
        arms = [a["id"] for a in page["summary"]["arms"]] if page else self.arms_present()
        if page:
            return page["summary"]
        self._warm_async()
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": True, "n_cases": len(d["rows"]),
                "arms": [self._arm_summary(a, False) for a in arms]}

    def _page_key(self) -> tuple:
        return ("battle", self.sid, "page", CV, self._sig())

    def _page_path(self) -> Path:
        return cache._path(self._page_key())

    def _page_if_ready(self) -> dict | None:
        path = self._page_path()
        if path.exists():
            with open(path) as fh:
                return json.load(fh)
        return None

    def _warm_async(self) -> None:
        with self._lock:
            if self._page_building:
                return
            self._page_building = True

        def work() -> None:
            try:
                self.page()
            except Exception:  # noqa: BLE001 - the foreground request reports it
                import traceback
                traceback.print_exc()
            finally:
                self._page_building = False

        threading.Thread(target=work, daemon=True).start()

    def page(self) -> dict:
        return cache.cached(self._page_key(), self._build_page)

    def _build_page(self) -> dict:
        d = self.data()
        arms = self.arms_present()
        summary = {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                   "question": self.question, "public": True, "n_cases": len(d["rows"]),
                   "arms": [self._arm_summary(a, True) for a in arms]}
        return {"summary": summary, "explain": self._explain(d, arms),
                "comparisons": self._comparisons(arms), "breakdowns": self._breakdowns(arms),
                "cases": self._case_rows(arms)}

    def _explain(self, d: dict, arms: list[str]) -> dict:
        doc = paths.ROOT / "docs" / "eval-v3.md"
        quote = S.doc_quote(doc, "- **E5. Whole battles.**")
        rule5 = S.doc_quote(doc, "- Reported alongside:")
        low, high = self.seed_range
        if self.hard:
            what = ("Whole battles from the strategy-rich ('hard') sampler: the arm plays every menu decision of "
                    "one battle to its end. Only the calibration arms (random, rule, heal, solver) exist so "
                    f"far; the run is partial ({len(d['rows'])} scenarios of {high - low + 1} requested, seeds "
                    f"{low}-{high}). No language model has played this set.")
        else:
            what = ("Whole held-out battles (seeds 910000-910499, from the SFT sampler but held out of "
                    "training): an arm plays every menu decision of one battle to its end, as in a live run. "
                    "Send-out, shift, yes/no and text turns are answered by the scripted rule, so only the "
                    f"fight / switch / item / run choices are the arm's. {len(d['rows'])} scenarios; the "
                    "model arm played "
                    + ", ".join(f"{a} {len(d['models'][a])}" for a in d["models"]) + ".")
        cannot = [
            "E5 scores the outcome only (won / lost / ran / refused). It does not judge each move.",
            "Solver arm and solver valuations are clairvoyant (best leaf policy per RNG draw): an optimistic "
            "ceiling, not what a player could achieve.",
            "Simulator refusals (party-screen fade, battle BAG) and whiteouts end the battle early and are "
            "counted as losses, so part of the model's gap is arms avoiding situations the simulator cannot "
            "play, not skill.",
            "Battles are synthetic (the simulator, not the emulator); the strategy split is defined by the "
            "solver's own (clairvoyant, 200-draw) valuations.",
            "The prompt a model gets includes an irrelevant overworld stub (a room map and checklist).",
        ]
        if d["skipped"]:
            cannot.append(f"{d['skipped']} cached seed files of another code id were skipped, as the report does.")
        dups = sum(1 for arm in d["battles"] for rows in d["battles"][arm].values() if len(rows) > 1)
        if dups and not self.hard:
            cannot.append(f"{dups} model seeds have two battle rows (re-runs at another commit); like the "
                          "report, the FIRST row is scored and the duplicate is shown on each case.")
        if self.hard and not self.replayable:
            cannot.append("Timelines are not replayable in this checkout: the hard sampler "
                          "(make_scenario(seed, 'hard')) lives on an unmerged branch, and the seed files keep no "
                          "bag, battle seed or trainer name. Only the stored aggregates are shown.")
        explain = {"what": what, "scoring_rule": quote + " | " + rule5,
                   "rule_source": S.src(doc, "Amendment 1 (E5) and Amendment 5", quote),
                   "cannot_show": cannot}
        return explain

    # -- comparisons ------------------------------------------------------------------------------------
    def _pair(self, a: str, b: str, wa: dict, wb: dict, metric: str, source_note: str) -> dict:
        ids = sorted(set(wa) & set(wb))
        va, vb = [wa[i] for i in ids], [wb[i] for i in ids]
        both = sum(1 for x, y in zip(va, vb) if x and y)
        only_a = sum(1 for x, y in zip(va, vb) if x and not y)
        only_b = sum(1 for x, y in zip(va, vb) if y and not x)
        neither = len(ids) - both - only_a - only_b
        d = self.data()
        source = S.src(self.cache_dir / "*.json" if (a in CALIBRATION and b in CALIBRATION) else
                       d["files"].get(a if a not in CALIBRATION else b, self.cache_dir),
                       f"paired over {len(ids)} seeds present for both arms; {source_note}",
                       "paired percentile bootstrap, 10,000 resamples, seed 0, 95% (battle_solver_eval.bootstrap)")
        diff = S.diff_stat(va, vb, source)
        la, lb = ARM_LABELS.get(a, (a,))[0], ARM_LABELS.get(b, (b,))[0]
        return {"a": a, "b": b, "metric": metric, "n": len(ids), "both": both, "only_a": only_a,
                "only_b": only_b, "neither": neither, "diff": diff,
                "verdict": f"{both} battles won by both, {only_a} only by {la}, {only_b} only by {lb}, "
                           f"{neither} by neither. " + S.verdict_words(la, lb, diff)}

    def _comparisons(self, arms: list[str]) -> list[dict]:
        wins = {a: self.win_map(a) for a in arms}
        out = []
        pairs = [(a, "rule") for a in arms if a != "rule"]
        for a, b in (("qwen", "heal"), ("qwen", "solver"), ("qwen", "random"), ("solver", "heal")):
            if a in arms and b in arms and (a, b) not in pairs:
                pairs.append((a, b))
        for a, b in pairs:
            out.append(self._pair(a, b, wins[a], wins[b], "won (all battles)", "report row 'vs rule'"
                                  if b == "rule" else "same method as the report's 'vs rule' column"))
        # strategy split: the report's split_stats, plus the paired counts
        d = self.data()
        split = {r["seed"] for r in d["rows"] if r.get("solver_vs_rule")}
        if split:
            for a, b in [(a, "rule") for a in arms if a != "rule"] + [(a, "solver") for a in arms
                                                                       if a != "solver"]:
                sa = {s: v for s, v in wins[a].items() if s in split}
                sb = {s: v for s, v in wins[b].items() if s in split}
                if sa and sb:
                    out.append(self._pair(a, b, sa, sb, "won (strategy-split battles)",
                                          f"{len(split)} split scenarios"))
        return out

    # -- breakdowns -------------------------------------------------------------------------------------------
    def _stat_over(self, arm: str, seeds: set[int], note: str) -> dict | None:
        wins = self.win_map(arm)
        ids = sorted(s for s in wins if s in seeds)
        if not ids:
            return None
        return S.rate_stat([wins[i] for i in ids], self.source_ref(arm, f"; {note}"))

    def _breakdowns(self, arms: list[str]) -> list[dict]:
        d = self.data()
        rows = d["rows"]
        out = []

        def by_groups(by: str, groups: list[tuple[str, str, set[int]]]) -> None:
            res = []
            for key, label, seeds in groups:
                per_arm = {}
                for arm in arms:
                    st = self._stat_over(arm, seeds, f"{by}: {label}")
                    if st:
                        per_arm[arm] = st
                res.append({"key": key, "label": f"{label} (n={len(seeds)})", "per_arm": per_arm})
            out.append({"by": by, "rows": res})

        trainer = {r["seed"] for r in rows if r["trainer"]}
        wild = {r["seed"] for r in rows if not r["trainer"]}
        by_groups("battle type", [("trainer", "Trainer battles", trainer), ("wild", "Wild battles", wild)])
        sizes = sorted({len(r["player"]) for r in rows})
        by_groups("your party size", [(f"p{n}", f"You have {n} mon(s)",
                                       {r["seed"] for r in rows if len(r["player"]) == n}) for n in sizes])
        foes = sorted({len(r["enemy"]) for r in rows})
        by_groups("foe party size", [(f"e{n}", f"Foe has {n} mon(s)",
                                      {r["seed"] for r in rows if len(r["enemy"]) == n}) for n in foes])
        split = {r["seed"] for r in rows if r.get("solver_vs_rule")}
        rest = {r["seed"] for r in rows} - split
        by_groups("strategy split", [
            ("split", "Strategy-split battles: the solver beats the rule by >= 30 points at some decision "
                      "(200 draws, Amendment 1)", split),
            ("other", "All other battles", rest)])
        # the report's other metrics
        metrics = []
        for key, label, unit in (("fought_hp", "Fought-HP left (mons that fought: final HP / start HP, "
                                               "capped at 1)", "fraction"),
                                 ("turns", "Turns (acts) per battle, mean", "count"),
                                 ("items", "Items used per win (total items / total wins)", "count")):
            per_arm = {}
            for arm in arms:
                pairs = self.arm_rows(arm)
                if not pairs:
                    continue
                values = [v for _, v in pairs]
                if key == "items":
                    r = BSE.ratio_bootstrap([a["items"] for a in values], [int(a["won"]) for a in values])
                    per_arm[arm] = S.stat(r["ratio"], len(values), unit, self.source_ref(arm, "; items per win"),
                                          r["lo"], r["hi"])
                else:
                    series = [float(a[key]) for a in values]
                    r = BSE.bootstrap(series, [0.0] * len(series))
                    per_arm[arm] = S.stat(r["mean"], r["n"], unit, self.source_ref(arm, f"; {key}"),
                                          r["lo"], r["hi"])
            metrics.append({"key": key, "label": label, "per_arm": per_arm})
        out.append({"by": "other report metrics (all battles)", "rows": metrics})
        # why the model's battles ended
        for arm in arms:
            if arm in CALIBRATION or arm not in d["models"]:
                continue
            counts = Counter(classify_error(r.get("error", ""), r["outcome"]) for r in d["models"][arm].values())
            total = len(d["models"][arm])
            rows_out = [{"key": cause, "label": cause,
                         "per_arm": {arm: S.stat(float(n), total, "count", S.src(
                             d["files"][arm], "first kind=battle row per seed, grouped by error text"))}}
                        for cause, n in sorted(counts.items(), key=lambda kv: -kv[1])]
            out.append({"by": f"how {arm}'s battles ended (cause)", "rows": rows_out})
        return out

    # -- case rows -------------------------------------------------------------------------------------------
    def _case_rows(self, arms: list[str]) -> list[dict]:
        d = self.data()
        out = []
        for row in d["rows"]:
            seed = row["seed"]
            scenario = self._scenario(seed)
            per_arm: dict = {}
            flags_row: list[str] = []
            for arm in arms:
                if arm in CALIBRATION:
                    agg = row["arms"][arm]
                    cs = {"outcome": agg["outcome"], "ok": bool(agg["won"]), "score": round(agg["fought_hp"], 4),
                          "steps": agg["turns"], "bad_steps": 0, "flags": []}
                    if agg.get("error"):
                        cs["error"] = agg["error"]
                    if scenario is not None and arm != "solver":
                        res = E.replay_policy(scenario, POLICY[arm])["result"]
                        if not self._agg_equal(res, agg):
                            cs["flags"].append("replay mismatch")
                    elif arm != "solver":
                        cs["flags"].append("not replayable here")
                    per_arm[arm] = cs
                else:
                    battle = d["models"][arm].get(seed)
                    if battle is None:
                        continue
                    stored = d["decisions"][arm].get(seed, [])
                    cs = {"outcome": battle["outcome"], "ok": bool(battle["won"]),
                          "score": round(battle["fought_hp"], 4), "steps": battle["turns"],
                          "bad_steps": battle["invalid"], "flags": []}
                    if battle.get("error"):
                        cs["error"] = battle["error"]
                        cs["flags"].append(classify_error(battle["error"], battle["outcome"]))
                    dup = d["battles"][arm][seed]
                    if len(dup) > 1:
                        cs["flags"].append(f"duplicate battle row ({len(dup)} commits: "
                                           + ", ".join(b["commit"] for b in dup) + ")")
                    if scenario is not None:
                        rep = E.replay_model_e5(scenario, stored, "")
                        if not self._model_equal(rep["result"], battle) or rep["ran_out"]:
                            cs["flags"].append("replay mismatch")
                        bad = next((s["i"] for s in rep["steps"] if s["decision"] and s["reply"]["valid"] is False),
                                   None)
                        if bad is not None:
                            cs["first_bad_step"] = bad
                    per_arm[arm] = cs
            if row.get("solver_vs_rule"):
                flags_row.append("strategy split")
            title = S.case_title(row["player"], row["enemy"], row["trainer"])
            tags = S.case_tags(row["player"], row["enemy"], row["trainer"]) + flags_row
            if any("duplicate" in f for cs in per_arm.values() for f in cs["flags"]):
                tags.append("duplicate battle row")
            out.append({"case_id": str(seed), "title": title, "tags": tags, "situation": "battle",
                        "per_arm": per_arm})
        return out

    @staticmethod
    def _agg_equal(a: dict, b: dict) -> bool:
        keys = ("outcome", "won", "items", "turns", "decisions", "unsupported", "error")
        return all(a[k] == b[k] for k in keys) and abs(a["fought_hp"] - b["fought_hp"]) < 1e-9

    @staticmethod
    def _model_equal(a: dict, b: dict) -> bool:
        keys = ("outcome", "won", "items", "turns", "invalid", "decisions", "error")
        return all(a[k] == b[k] for k in keys) and abs(a["fought_hp"] - b["fought_hp"]) < 1e-6

    # -- one case ------------------------------------------------------------------------------------------------
    def case(self, case_id: str) -> dict:
        seed = self._seed(case_id)
        d = self.data()
        row = d["by_seed"][seed]
        scenario = self._scenario(seed)
        arms = [a for a in self.arms_present() if a in CALIBRATION or seed in d["models"].get(a, {})]
        if scenario is not None:
            trainer = (f"{GEN.TRAINER_CLASS_NAME} {scenario['trainer_name']}" if scenario["trainer"] else None)
            setup = {"kind": "battle", "seed": seed, "trainer": trainer,
                     "player": [E.spec_json(s) for s in scenario["player"]],
                     "enemy": [E.spec_json(s) for s in scenario["enemy"]],
                     "bag": E.bag_json({int(k): v for k, v in scenario["bag"].items()})}
        else:
            setup = {"kind": "battle", "seed": seed, "trainer": "trainer" if row["trainer"] else None,
                     "player": [E.spec_json(s) for s in row["player"]],
                     "enemy": [E.spec_json(s) for s in row["enemy"]], "bag": [],
                     "bag_missing": "not recorded: the seed file keeps no bag, battle seed or trainer name, "
                                    "and the hard sampler that made them is not in this checkout"}
        return {"sid": self.sid, "case_id": str(seed),
                "title": S.case_title(row["player"], row["enemy"], row["trainer"]), "setup": setup,
                "arms": arms}

    def _seed(self, case_id: str) -> int:
        try:
            seed = int(case_id)
        except ValueError:
            raise NotFound(f"bad case id {case_id}")
        if seed not in self.data()["by_seed"]:
            raise NotFound(f"no case {case_id} in {self.sid}")
        return seed

    # -- timelines ---------------------------------------------------------------------------------------------------
    def timeline(self, case_id: str, arm: str) -> dict:
        seed = self._seed(case_id)
        d = self.data()
        if arm not in CALIBRATION and seed not in d["models"].get(arm, {}):
            raise NotFound(f"arm {arm} has no battle for {case_id}")
        if arm not in CALIBRATION and arm not in d["models"]:
            raise NotFound(f"unknown arm {arm}")
        if self._scenario(seed) is None:
            return self._unavailable(seed, arm)
        if arm == "solver":
            return self._solver_timeline(seed)
        base = cache.cached(("battle", self.sid, case_id, arm, CV), lambda: self._build_timeline(seed, arm))
        timeline = copy.deepcopy(base)
        if arm not in CALIBRATION:
            self._join_qwen_judgements(timeline, seed, arm)
        return self._strip(timeline)

    @staticmethod
    def _strip(timeline: dict) -> dict:
        timeline.pop("_decisions", None)
        for step in timeline["steps"]:
            step.pop("_actions", None)
        return timeline

    def _unavailable(self, seed: int, arm: str) -> dict:
        row = self.data()["by_seed"][seed]
        agg = row["arms"].get(arm) if arm in CALIBRATION else None
        recorded = {"outcome": agg["outcome"] if agg else "n/a", "ok": bool(agg["won"]) if agg else None,
                    "steps": agg["turns"] if agg else 0, "bad_steps": 0, "flags": ["not replayable here"]}
        return {"sid": self.sid, "case_id": str(seed), "arm": arm,
                "verified": {"ok": False, "checks": [{"name": "replay", "recorded": "aggregate only",
                                                      "replayed": "not replayable in this checkout", "ok": False}]},
                "commit": None, "recorded": recorded, "steps": [],
                "notes": ["Not replayable here: the hard sampler (make_scenario(seed, 'hard')) is on an unmerged "
                          "branch, and the seed file keeps no bag, battle seed or trainer name. Only the stored "
                          "aggregate (outcome, turns, fought-HP) is shown."]}

    def _check(self, name: str, recorded, replayed, tol: float | None = None) -> dict:
        if tol is not None:
            ok = abs(float(recorded) - float(replayed)) <= tol
        else:
            ok = recorded == replayed
        return {"name": name, "recorded": str(recorded), "replayed": str(replayed), "ok": bool(ok)}

    def _build_timeline(self, seed: int, arm: str) -> dict:
        d = self.data()
        scenario = self._scenario(seed)
        if arm in CALIBRATION:
            agg = d["by_seed"][seed]["arms"][arm]
            rep = E.replay_policy(scenario, POLICY[arm], source_file=rel(self.cache_dir / f"{seed}.json"))
            checks = [self._check(k, agg[k], rep["result"][k]) for k in
                      ("outcome", "won", "turns", "items", "decisions", "unsupported", "error")]
            checks.append(self._check("fought_hp", agg["fought_hp"], rep["result"]["fought_hp"], 1e-9))
            recorded = {"outcome": agg["outcome"], "ok": bool(agg["won"]), "score": round(agg["fought_hp"], 4),
                        "steps": agg["turns"], "bad_steps": 0, "flags": []}
            notes = [f"Calibration arm '{arm}': recorded as one aggregate per seed (code id {d['code']}). "
                     "This timeline replays the arm with battle_solver.play_policy's own loop and checks it "
                     "reproduces that aggregate.",
                     "Calibration arms play the simulator's Battle object directly (no harness, no prompt, no "
                     "text box): screen_text is composed from the battle state, and each step is one "
                     "Battle.act.",
                     "A closing step shows the position after the last action."]
            commit = None
        else:
            battle = d["models"][arm][seed]
            stored = d["decisions"][arm].get(seed, [])
            rep = E.replay_model_e5(scenario, stored, rel(d["files"][arm]))
            checks = [self._check(k, battle[k], rep["result"][k]) for k in
                      ("outcome", "won", "turns", "items", "invalid", "decisions", "error")]
            checks.append(self._check("fought_hp", battle["fought_hp"], rep["result"]["fought_hp"], 1e-6))
            matches, total = rep["prompt_matches"]
            checks.append({"name": "prompt hashes match recorded prompt_sha (informational: prompts are "
                                   "rebuilt at HEAD)", "recorded": f"{total} recorded",
                           "replayed": f"{matches} match", "ok": matches == total})
            checks.append({"name": "recorded decisions all consumed", "recorded": f"{len(stored)} rows",
                           "replayed": f"{rep['result']['decisions']} used", "ok": not rep["ran_out"] and
                           len(stored) >= rep["result"]["decisions"]})
            dup = d["battles"][arm][seed]
            notes = [f"Recorded by {arm} at commit {battle['commit']} (battle row 1 of {len(dup)}); replayed at "
                     "HEAD with the stored actions (no model call): the simulator is deterministic.",
                     "Prompts are rebuilt at HEAD and compared by hash with the recorded prompt_sha. "
                     "screen_text is composed from the simulator's text box and HUD (it has no pixel renderer).",
                     "Reasoning is not recorded: this run had thinking off.",
                     "Scripted turns (send-out, shift, yes/no, text advance) are answered by the harness's rule; "
                     "the model is only asked at battle menus (decision steps). A closing step shows the final "
                     "position."]
            for extra in dup[1:]:
                same = self._model_equal(rep["result"], extra)
                notes.append(f"Duplicate battle row at commit {extra['commit']}: outcome {extra['outcome']}, "
                             f"{extra['turns']} turns; "
                             + ("identical to the scored (first) row" if same else "DIFFERS from the first row")
                             + ". The report scores the first row.")
            recorded = {"outcome": battle["outcome"], "ok": bool(battle["won"]),
                        "score": round(battle["fought_hp"], 4), "steps": battle["turns"],
                        "bad_steps": battle["invalid"], "flags": []}
            if battle.get("error"):
                recorded["error"] = battle["error"]
            if len(dup) > 1:
                recorded["flags"].append(f"duplicate battle row ({len(dup)} commits: "
                                         + ", ".join(b["commit"] for b in dup) + ")")
            commit = battle["commit"]
        # a prompt-hash difference means the prompt text drifted since the run (the battle itself replays
        # exactly): it is shown, per step, as a caveat and does not fail the replay
        ok = all(c["ok"] for c in checks if not c["name"].startswith("prompt hashes"))
        if arm not in CALIBRATION and not all(c["ok"] for c in checks if c["name"].startswith("prompt hashes")):
            notes.append("The recorded prompt text can no longer be rebuilt byte for byte (prompt code changed "
                         f"since commit {battle['commit']}): decisions, outcomes and states replay exactly, "
                         "but the prompts shown are HEAD's rebuild, marked per step.")
        timeline = {"sid": self.sid, "case_id": str(seed), "arm": arm,
                    "verified": {"ok": ok, "checks": checks}, "commit": commit, "recorded": recorded,
                    "steps": rep["steps"], "notes": notes, "_decisions": rep["decisions"]}
        return timeline

    # -- judgements joined at request time ----------------------------------------------------------------------------
    def _join_qwen_judgements(self, timeline: dict, seed: int, arm: str) -> None:
        if arm != "qwen":
            return
        table = self.qwen_path.get()
        decisions = {rec["step"]: rec for rec in timeline.get("_decisions", [])}
        joined = 0
        for step in timeline["steps"]:
            rec = decisions.get(step["i"])
            if rec is None:
                continue
            line = table.get((seed, rec["index"]))
            if line is None:
                continue
            from ..precompute_battle import prefix_sha
            if line.get("actions") != rec["actions"] or line.get("prefix_sha") != prefix_sha(rec["prefix"]):
                step["hidden"].append({"label": "Solver valuation", "value": "precomputed value does not match this "
                                       "replay's state (prefix/actions differ): not shown"})
                continue
            if "best" not in line:
                step["hidden"].append({"label": "Solver valuation",
                                       "value": f"unsupported: {line.get('unsupported')}"})
                continue
            names = S.action_names(step["state"]["player"]["party"], step["state"]["player"]["active"])
            chosen = rec["action"]
            extra = ""
            if step["reply"]["valid"] is False:
                extra = ("The reply was invalid (unparsed or not offered), which eval-v3 scores as wrong; the "
                         "harness played the scripted rule's move instead.")
            step["judgement"] = S.solver_judgement(line, chosen, names, extra)
            step["judgement"]["method"]["name"] = "portfolio (precomputed along this run's own path)"
            joined += 1
        if joined:
            timeline["notes"].append(
                f"Solver judgements joined for {joined} of {len(decisions)} decisions from "
                f"{rel(PRECOMPUTED / 'battle_e5_qwen_path.jsonl')} (config: draws 100, depth 2, 4-policy "
                "portfolio: the same as E5's solver arm; clairvoyant).")
        else:
            timeline["notes"].append("Solver values along this run's path are not precomputed yet for this seed "
                                     f"({rel(PRECOMPUTED / 'battle_e5_qwen_path.jsonl')} is filled by "
                                     "explorer.precompute_battle).")

    def _solver_timeline(self, seed: int) -> dict:
        d = self.data()
        agg = d["by_seed"][seed]["arms"]["solver"]
        line = self.solver_arm.get().get(seed)
        recorded = {"outcome": agg["outcome"], "ok": bool(agg["won"]), "score": round(agg["fought_hp"], 4),
                    "steps": agg["turns"], "bad_steps": 0, "flags": []}
        if line is None:
            return {"sid": self.sid, "case_id": str(seed), "arm": "solver",
                    "verified": {"ok": False, "checks": [
                        {"name": "solver trace", "recorded": "stored aggregate only",
                         "replayed": "not precomputed yet", "ok": False}]},
                    "commit": None, "recorded": recorded, "steps": [],
                    "notes": ["Not precomputed yet: the solver arm takes minutes per battle (mean 2 min, up to "
                              "47 min). explorer.precompute_battle fills "
                              f"{rel(PRECOMPUTED / 'battle_e5_solver_arm.jsonl')}; this page then shows every "
                              "decision with the solver's valuations. The stored aggregate is shown above."]}
        key = ("battle", self.sid, str(seed), "solver", CV, f"{line['secs']}")
        base = cache.cached(key, lambda: self._build_solver_timeline(seed, line))
        return self._strip(copy.deepcopy(base))

    def _build_solver_timeline(self, seed: int, line: dict) -> dict:
        d = self.data()
        agg = d["by_seed"][seed]["arms"]["solver"]
        scenario = self._scenario(seed)
        rep = E.replay_policy(scenario, "solver", solver_trace=line["trace"], draws=line["draws"],
                              depth=line["depth"], source_file=rel(self.cache_dir / f"{seed}.json"))
        checks = [self._check(k, agg[k], rep["result"][k]) for k in
                  ("outcome", "won", "turns", "items", "decisions", "unsupported", "error")]
        checks.append(self._check("fought_hp", agg["fought_hp"], rep["result"]["fought_hp"], 1e-9))
        checks.append(self._check("precomputed trace equals stored aggregate", json.dumps(agg, sort_keys=True),
                                  json.dumps(line["result"], sort_keys=True)))
        for rec in rep["decisions"]:
            entry = rec.get("solver")
            step = rep["steps"][rec["step"]]
            if entry and "best" in entry:
                names = S.action_names(step["state"]["player"]["party"], step["state"]["player"]["active"])
                step["judgement"] = S.solver_judgement(entry, entry["best"], names)
        return {"sid": self.sid, "case_id": str(seed), "arm": "solver",
                "verified": {"ok": all(c["ok"] for c in checks), "checks": checks}, "commit": line.get("commit"),
                "recorded": {"outcome": agg["outcome"], "ok": bool(agg["won"]),
                             "score": round(agg["fought_hp"], 4), "steps": agg["turns"], "bad_steps": 0,
                             "flags": []},
                "steps": rep["steps"],
                "notes": [f"Solver arm replayed from {rel(PRECOMPUTED / 'battle_e5_solver_arm.jsonl')} "
                          f"(draws {line['draws']}, depth {line['depth']}, computed in {line['secs']} s at commit "
                          f"{line.get('commit')}); the replayed aggregate is checked against the stored seed file.",
                          "Every solver value is clairvoyant (best leaf policy per RNG draw): an optimistic "
                          "ceiling."]}
