"""E2's numbers must equal the spike report's, exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_e2_numbers -v

Two independent checks:
  1. the current (solver) key: recompute eval_battle_sim_solver.arm_table and
     eval_battle_sim.bootstrap here and compare with every E2 arm's Stat;
  2. the stored reports: states/eval/battle_sim_solver/report.txt (solver key) and
     states/eval/battle_sim_report.txt (the old battle key v2, kept for reference)
     are parsed and their printed percentages compared with the adapter's tables.
"""
from __future__ import annotations

import re
import unittest

from explorer.adapters.battle_e2 import E2Adapter, OLD_REPORT, SOLVER_REPORT

import eval_battle_sim as EBS  # noqa: E402
import eval_battle_sim_solver as EBSOL  # noqa: E402

# contract arm id -> the spike report's arm name
ARMS = (("qwen", "qwen"), ("subq", "subq"), ("rule", "rule_battle"),
        ("always_fight1", "fight(1)"), ("random", "random (expected)"))
TOL = 0.0006  # the reports print one decimal of a percent


def table_lines(text: str, prefix: str) -> list[str]:
    """The table body after a section line that starts with ``prefix``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
    out = []
    for line in lines[start + 1:]:
        if not line.strip():
            if out:
                break
            continue
        if line.startswith("arm"):
            continue
        out.append(line)
    return out


def parse_one_pct(line: str) -> tuple[str, int, float]:
    m = re.match(r"^(\S.*?)\s+(\d+)\s+([\d.]+)%", line)
    if not m:
        raise AssertionError(f"cannot parse report line: {line!r}")
    return m.group(1).strip(), int(m.group(2)), float(m.group(3)) / 100


def parse_two_pct(line: str) -> tuple[str, int, float, float]:
    m = re.match(r"^(\S.*?)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%", line)
    if not m:
        raise AssertionError(f"cannot parse report line: {line!r}")
    return m.group(1).strip(), int(m.group(2)), float(m.group(3)) / 100, float(m.group(4)) / 100


class E2Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = E2Adapter()
        cls.d = cls.a.data()

    def test_scores_equal_the_report_function(self):
        raw = EBSOL.arm_table(list(self.d["solver"].values()), self.d["points"],
                              self.d["replies"])["new"]
        base = raw["fight(1)"]
        for arm, spike in ARMS:
            with self.subTest(arm=arm):
                by_id = raw[spike]
                ids = [i for i in by_id if i in base]
                result = EBS.bootstrap([by_id[i] for i in ids],
                                       [by_id[i] - base[i] for i in ids])
                st = self.a._stat(arm)
                self.assertEqual(result["n"], st["n"])
                self.assertEqual(result["mean"], st["value"])
                self.assertEqual(result["lo"], st["lo"])
                self.assertEqual(result["hi"], st["hi"])

    def test_solver_report_txt(self):
        text = SOLVER_REPORT.read_text()
        printed = {name: (n, new) for name, n, _old, new in
                   map(parse_two_pct, table_lines(text, "ALL stored states"))}
        informative = {name: (n, new) for name, n, _old, new in
                       map(parse_two_pct, table_lines(text, "INFORMATIVE under the solver"))}
        ids = {i for i, row in self.d["solver"].items() if row["wrong"]}
        for arm, spike in ARMS:
            if spike not in printed:
                continue
            with self.subTest(arm=arm):
                st = self.a._stat(arm)
                n, value = printed[spike]
                self.assertEqual(n, st["n"])
                self.assertAlmostEqual(value, st["value"], delta=TOL)
                if spike in informative:
                    sub = self.a._stat(arm, ids)
                    self.assertEqual(informative[spike][0], sub["n"])
                    self.assertAlmostEqual(informative[spike][1], sub["value"], delta=TOL)

    def test_old_report_txt(self):
        """battle_sim_report.txt is the old battle key's table: the reference numbers."""
        text = OLD_REPORT.read_text()
        printed = {name: (n, value) for name, n, value in
                   map(parse_one_pct, table_lines(text, "ALL (n="))}
        for arm, spike in ARMS:
            if spike not in printed:
                continue
            with self.subTest(arm=arm):
                st = self.a._stat(arm, key="old")
                n, value = printed[spike]
                self.assertEqual(n, st["n"])
                self.assertAlmostEqual(value, st["value"], delta=TOL)


if __name__ == "__main__":
    unittest.main()
