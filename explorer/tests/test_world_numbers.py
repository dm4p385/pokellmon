"""The explorer's world-source numbers must equal the repo's own reports.

E3: eval_episodes.arm_row / paired (same bootstrap, 10,000 resamples, seed 0).
E7: eval_executor.line (bootstrap over prompts). The documented E3 numbers in
docs/eval-v3.md Amendment 4 are asserted as well.

    .venv/bin/python -m unittest explorer.tests.test_world_numbers
"""
from __future__ import annotations

import re
import unittest
from collections import defaultdict
from pathlib import Path

from explorer import paths
from explorer.adapters import world as world_mod

import eval_episodes as ee  # noqa: E402
import eval_executor as ex  # noqa: E402

STATES = paths.STATES
DOC = (paths.ROOT / "docs" / "eval-v3.md").read_text()


def fmt3(stat: dict, signed: bool = False) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(stat['value'])} [{f.format(stat['lo'])}, {f.format(stat['hi'])}]"


class Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapters = {a.sid: a for a in world_mod.adapters()}

    # -- E3 -----------------------------------------------------------------
    def test_e3_arm_rows_equal_report(self):
        adapter = self.adapters["e3_v4"]
        folder = STATES / "eval" / "episodes_v4"
        summary = adapter.summary()
        checked = 0
        for arm in summary["arms"]:
            worlds = ee.load_arm(arm["id"], folder)
            row = ee.arm_row(arm["id"], worlds)
            m = re.search(r"(\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\]", row)
            self.assertIsNotNone(m, row)
            mine = fmt3(arm["score"])
            self.assertEqual(mine, f"{m.group(1)} [{m.group(2)}, {m.group(3)}]",
                             f"{arm['id']}: explorer {mine} vs report {row!r}")
            self.assertEqual(arm["score"]["n"], len(worlds))
            checked += 1
        self.assertGreaterEqual(checked, 4)

    def test_e3_paired_equal_report(self):
        adapter = self.adapters["e3_v4"]
        folder = STATES / "eval" / "episodes_v4"
        loaded = {a["id"]: ee.load_arm(a["id"], folder)
                  for a in adapter.summary()["arms"]}
        page = adapter.page()
        by = {(c["a"], c["b"], c["metric"]): c for c in page["comparisons"]}
        checked = 0
        for name in loaded:
            for base in ("random", "explorer"):
                if name == base or base not in loaded:
                    continue
                for excl in (False, True):
                    line = ee.paired(loaded, name, base, exclude_refused=excl)
                    m = re.search(r"([+-]\d\.\d{3}) \[([+-]\d\.\d{3}), ([+-]\d\.\d{3})\] n=(\d+)", line)
                    comp = by[(name, base, "progress (neither refused)" if excl else "progress")]
                    self.assertEqual(fmt3(comp["diff"], signed=True),
                                     f"{m.group(1)} [{m.group(2)}, {m.group(3)}]", line)
                    self.assertEqual(comp["n"], int(m.group(4)), line)
                    # the 2x2 counts add up
                    self.assertEqual(comp["both"] + comp["only_a"] + comp["only_b"]
                                     + comp["neither"], comp["n"])
                    checked += 1
        self.assertGreaterEqual(checked, 12)

    def test_e3_documented_numbers(self):
        """docs/eval-v3.md Amendment 4: oracle 0.658 [0.599, 0.716], explorer
        0.356 [0.322, 0.391], random 0.194 [0.162, 0.227]."""
        arms = {a["id"]: a for a in self.adapters["e3_v4"].summary()["arms"]}
        for name in ("oracle", "explorer", "random"):
            m = re.search(rf"{name} (\d\.\d{{3}}) \[(\d\.\d{{3}}), (\d\.\d{{3}})\]", DOC)
            self.assertIsNotNone(m, name)
            self.assertEqual(fmt3(arms[name]["score"]),
                             f"{m.group(1)} [{m.group(2)}, {m.group(3)}]")

    # -- E7 -------------------------------------------------------------------
    def test_e7_equal_report(self):
        adapter = self.adapters["e7_v3b"]
        root = STATES / "eval" / "executor_v3b"
        ex.PROMPTS = root / "prompts"
        ex.RESULTS = root / "results"
        prompts = {r["id"]: r for r in ex.load_prompts()}
        self.assertEqual(len(prompts), 400)
        summary = adapter.summary()
        page = adapter.page()
        screen = next(b for b in page["breakdowns"] if b["by"] == "screen situation")
        for arm in summary["arms"]:
            rows = [r for r in map(__import__("json").loads,
                                   (ex.RESULTS / f"results_{arm['id']}.jsonl").read_text().splitlines())
                    if r["id"] in prompts]

            def grouped(rs):
                by = defaultdict(list)
                for r in rs:
                    by[r["id"]].append(1.0 if r.get("correct") else 0.0)
                return by

            line = ex.line(grouped(rows))
            m = re.match(r"(\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\] n (\d+)", line)
            self.assertEqual(fmt3(arm["score"]), f"{m.group(1)} [{m.group(2)}, {m.group(3)}]", arm["id"])
            self.assertEqual(arm["score"]["n"], int(m.group(4)))
            for row in screen["rows"]:
                sub = ex.line(grouped([r for r in rows
                                       if prompts[r["id"]]["situation"] == row["key"]]))
                m = re.match(r"(\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\] n (\d+)", sub)
                stat = row["per_arm"][arm["id"]]
                self.assertEqual(fmt3(stat), f"{m.group(1)} [{m.group(2)}, {m.group(3)}]",
                                 f"{arm['id']} {row['key']}")
                self.assertEqual(stat["n"], int(m.group(4)))

    def test_e7_paired_counts_and_ci_use_the_report_bootstrap(self):
        adapter = self.adapters["e7_v3b"]
        adapter._load()
        page = adapter.page()
        for c in page["comparisons"]:
            ids = set(adapter.arm_rows[c["a"]]) & set(adapter.arm_rows[c["b"]])
            diffs = {i: [float(adapter.arm_rows[c["a"]][i]["correct"])
                         - float(adapter.arm_rows[c["b"]][i]["correct"])] for i in ids}
            value, lo, hi = ex.bootstrap(diffs)
            self.assertEqual((c["diff"]["value"], c["diff"]["lo"], c["diff"]["hi"]), (value, lo, hi))
            self.assertAlmostEqual(c["diff"]["value"],
                                   (c["only_a"] - c["only_b"]) / c["n"], places=12)

    # -- executor SFT ---------------------------------------------------------------
    def test_sft_executor_counts(self):
        adapter = self.adapters["sft_executor_v3"]
        adapter._load()
        rows = list(adapter.points.values())
        scripted = sum(bool(r.get("scripted_kept")) for r in rows) / len(rows)
        subq = sum(bool(r.get("kept")) for r in rows) / len(rows)
        arms = {a["id"]: a for a in adapter.summary()["arms"]}
        self.assertAlmostEqual(arms["scripted"]["score"]["value"], scripted, places=12)
        self.assertAlmostEqual(arms["subq"]["score"]["value"], subq, places=12)

    def test_sft_planner_progress(self):
        adapter = self.adapters["sft_planner_subq_v3"]
        arms = {a["id"]: a for a in adapter.summary()["arms"]}
        fractions = [adapter.progress_of(s, e["world"])
                     for s, e in sorted(adapter._load()["subq"].items())]
        value, lo, hi = ee.bootstrap_ci(fractions)
        self.assertEqual((arms["subq"]["score"]["value"], arms["subq"]["score"]["lo"],
                          arms["subq"]["score"]["hi"]), (value, lo, hi))


if __name__ == "__main__":
    unittest.main()
