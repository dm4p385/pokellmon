"""The FireRed pages' numbers must equal the eval reports' own numbers.

Run: .venv/bin/python -m unittest explorer.tests.test_firered_numbers -v

E6 is checked against ``eval_fr_episodes.report`` (printed live), E1 against
``states/eval/battle_v3_report.txt`` (the stored report text), and E4 against
``eval_planner_v3.report`` (printed live). Every formatted cell is rebuilt from
the explorer's Stat and must appear verbatim in the report; the paired
differences are compared bit for bit with the report's bootstrap.
"""
from __future__ import annotations

import contextlib
import io
import unittest

from explorer import paths  # noqa: F401  (sets sys.path for spike/)
from explorer.adapters.firered import adapters

import eval_battle_v3 as EB  # noqa: E402
import eval_fr_episodes as EF  # noqa: E402
import eval_planner_v3 as EP  # noqa: E402


def capture(fn, *args) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def cell(values, digits: int = 2) -> str:
    lo, hi = EF.bootstrap_ci(values)
    return (f"{sum(values) / len(values):.{digits}f} "
            f"[{lo:.{digits}f}-{hi:.{digits}f}] n={len(values)}")


class E6Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = next(a for a in adapters() if a.sid == "e6_v1")
        cls.page = cls.adapter.page()
        cls.arms = {a["id"]: a for a in cls.page["summary"]["arms"]}
        cls.text = capture(EF.report, ["qwen", "random", "subq"])

    def test_arm_score_cells(self):
        for arm in self.arms:
            episodes = EF.load_episodes(arm)
            expected = cell([EF.new_count(e) for e in episodes if e["scored"]])
            s = self.arms[arm]["score"]
            got = f"{s['value']:.2f} [{s['lo']:.2f}-{s['hi']:.2f}] n={s['n']}"
            self.assertEqual(expected, got, f"{arm}: explorer Stat differs from the report")
            self.assertIn(f"  new checkpoints  {expected}", self.text)

    def test_paired_comparisons(self):
        for comp in self.page["comparisons"]:
            if comp["metric"] != "new checkpoints":
                continue
            one = {e["episode"]: e for e in EF.load_episodes(comp["a"])}
            two = {e["episode"]: e for e in EF.load_episodes(comp["b"])}
            keys = sorted(set(one) & set(two))
            diffs = [EF.new_count(one[k]) - EF.new_count(two[k]) for k in keys]
            d = comp["diff"]
            self.assertEqual(EF.bootstrap_ci(diffs), (d["lo"], d["hi"]))
            self.assertEqual(sum(diffs) / len(diffs), d["value"])
            self.assertEqual(len(keys), d["n"])
            self.assertIn(f"paired {comp['a']} - {comp['b']}: new checkpoints {cell(diffs)}",
                          self.text)

    def test_breakdowns_by_start_and_variant(self):
        for bd in self.page["breakdowns"]:
            self.assertIn(bd["by"], ("start", "variant"))
            for row in bd["rows"]:
                for arm, s in row["per_arm"].items():
                    episodes = [e for e in EF.load_episodes(arm)
                                if e["scored"] and e.get(bd["by"]) == row["key"]]
                    expected = cell([EF.new_count(e) for e in episodes])
                    got = f"{s['value']:.2f} [{s['lo']:.2f}-{s['hi']:.2f}] n={s['n']}"
                    self.assertEqual(expected, got, f"{bd['by']} {row['key']} {arm}")
                    width = 9 if bd["by"] == "start" else 7
                    self.assertIn(f"  {row['key']:{width}} {expected}", self.text)


class E1Numbers(unittest.TestCase):
    REPORT_NAMES = {"random": "random pick (expected)", "fight1": "always fight(1)",
                    "never_run": "never-run (uniform)", "rule": "rule_battle pick",
                    "key_best": "key best", "qwen": "qwen", "subq": "subq",
                    "deepseek": "deepseek"}

    @classmethod
    def setUpClass(cls):
        cls.adapter = next(a for a in adapters() if a.sid == "e1")
        cls.page = cls.adapter.page()
        cls.arms = {a["id"]: a for a in cls.page["summary"]["arms"]}
        cls.lines = (paths.STATES / "eval" / "battle_v3_report.txt").read_text().splitlines()

    def test_report_table_lines(self):
        for arm, report_name in self.REPORT_NAMES.items():
            s = self.arms[arm]["score"]
            line = f"{report_name:26} {s['n']:3} {s['value']:6.3f} [{s['lo']:5.3f}, {s['hi']:5.3f}]"
            if arm == "fight1":
                line += f" {'-':>17} {'-':>14}"
            else:
                d = next(c for c in self.page["comparisons"] if c["a"] == arm)["diff"]
                diff = f"{d['value']:+.3f}"
                interval = f"[{d['lo']:+.3f}, {d['hi']:+.3f}]"
                line += f" {diff:>17} {interval:>14}"
            self.assertIn(line, self.lines, f"{arm}: line differs from the stored report")

    def test_summary_has_every_report_row(self):
        self.assertEqual(set(self.REPORT_NAMES), set(self.arms))


class E4Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = next(a for a in adapters() if a.sid == "e4")
        cls.page = cls.adapter.page()
        cls.arms = {a["id"]: a for a in cls.page["summary"]["arms"]}
        cls.rows = {r["key"]: r["per_arm"] for bd in cls.page["breakdowns"] for r in bd["rows"]}
        cls.text = capture(EP.report)

    def test_split_cells_equal_the_report(self):
        for split in EP.SPLITS:
            for arm_id, s in self.rows[split].items():
                arm, variant = arm_id.rsplit("-", 1)
                got = f"{s['value']:.0%} [{s['lo']:.0%}-{s['hi']:.0%}] n={s['n']}"
                line = next(l for l in self.text.splitlines()
                            if l.startswith(f"{arm}/{variant} "))
                cells = [self.rows[name].get(arm_id) for name in EP.SPLITS]
                text = [("-" if c is None else
                         f"{c['value']:.0%} [{c['lo']:.0%}-{c['hi']:.0%}] n={c['n']}")
                        for c in cells]
                self.assertTrue(line.startswith(f"{arm + '/' + variant:24} {text[0]:24} {text[1]:24}"),
                                f"{arm_id}: line differs from the report")

    def test_overall_score_is_the_bootstrap_over_all_scored_points(self):
        points = EP.load_points()
        scored, _ = EP.scored_points(points, EP.load_keys())
        tables = EP.arm_rows(points, scored)
        for key, per_point in tables.items():
            if "/" not in key:
                continue
            values = [EP.rate([fine for fine, _ in samples])
                      for point_id, samples in per_point.items() if point_id in scored]
            lo, hi = EP.bootstrap_ci(values)
            s = self.arms[key.replace("/", "-", 1)]["score"]
            self.assertEqual((sum(values) / len(values), lo, hi, len(values)),
                             (s["value"], s["lo"], s["hi"], s["n"]), key)


if __name__ == "__main__":
    unittest.main()
