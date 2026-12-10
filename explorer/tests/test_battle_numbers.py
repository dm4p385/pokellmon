"""The explorer's E5 numbers must equal ``eval_battle_whole.report`` exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_battle_numbers -v

Two checks:
1. the page's Stats equal the report's printed table (every digit that
   ``report()`` prints: same formats, captured from its stdout);
2. the page's Stats equal an independent recomputation from the raw rows with
   the report's own helpers (``load``, ``model_rows``, ``battle_solver_eval.bootstrap``),
   to the last float bit.
"""
from __future__ import annotations

import contextlib
import io
import unittest

from explorer import paths  # noqa: F401
from explorer.adapters.battle import adapters

import battle_solver_eval as BSE  # noqa: E402
import eval_battle_whole as EBW  # noqa: E402


def report_text(seeds) -> list[str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        EBW.report(seeds)
    return buf.getvalue().splitlines()


class E5Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adapter = next(a for a in adapters() if a.sid == "e5")
        cls.page = cls.adapter.page()
        cls.lines = report_text(EBW.parse_range(None))
        cls.arms = {a["id"]: a for a in cls.page["summary"]["arms"]}
        cls.comp = {(c["a"], c["b"], c["metric"]): c for c in cls.page["comparisons"]}

    def test_win_table_lines(self) -> None:
        """arm, wins, win rate [CI], and the paired difference vs the rule: same text as report()."""
        for arm, summary in self.arms.items():
            s = summary["score"]
            d = self.comp[(arm, "rule", "won (all battles)")]["diff"] if arm != "rule" else None
            wins = round(s["value"] * s["n"])
            text = f"{arm:10} {wins:5.0f} {s['value']:9.1%} [{s['lo']:7.1%}, {s['hi']:7.1%}] "
            if d is None:
                text += f"{0.0:+8.1%} [{0.0:+7.1%}, {0.0:+7.1%}]"
            else:
                text += f"{d['value']:+8.1%} [{d['lo']:+7.1%}, {d['hi']:+7.1%}]"
            self.assertIn(text, self.lines, f"win table line for {arm} differs from report()")

    def test_secondary_metric_lines(self) -> None:
        rows = {r["key"]: r["per_arm"] for r in next(
            b for b in self.page["breakdowns"] if b["by"].startswith("other report metrics"))["rows"]}
        for arm in self.arms:
            hp, items, turns = rows["fought_hp"][arm], rows["items"][arm], rows["turns"][arm]
            text = (f"{arm:10} {hp['value']:10.2f} [{hp['lo']:7.2f}, {hp['hi']:7.2f}] "
                    f"{items['value']:10.1f} [{items['lo']:4.1f},{items['hi']:5.1f}] "
                    f"{turns['value']:7.1f} [{turns['lo']:7.1f}, {turns['hi']:7.1f}]")
            self.assertIn(text, self.lines, f"fought-HP / items / turns line for {arm} differs from report()")

    def test_strategy_split_lines(self) -> None:
        split = next(b for b in self.page["breakdowns"] if b["by"] == "strategy split")["rows"][0]["per_arm"]
        n_split = sum(1 for r in self.adapter.data()["rows"] if r.get("solver_vs_rule"))
        self.assertTrue(any(f"STRATEGY SPLIT: {n_split} of 500 scenarios" in line for line in self.lines))
        for arm, s in split.items():
            cells = []
            for ref in ("rule", "solver"):
                comp = self.comp.get((arm, ref, "won (strategy-split battles)"))
                if arm == ref:  # the report prints an arm against itself: exactly zero
                    cells.append(f"{0.0:+9.1%} [{0.0:+6.1%}, {0.0:+6.1%}]")
                elif comp is None:
                    cells.append(f"{'-':>9} {'':>18}")
                else:
                    d = comp["diff"]
                    cells.append(f"{d['value']:+9.1%} [{d['lo']:+6.1%}, {d['hi']:+6.1%}]")
            text = (f"  {arm:10} {s['n']:4} {round(s['value'] * s['n']):5.0f} {s['value']:9.1%} "
                    f"[{s['lo']:6.1%}, {s['hi']:6.1%}] {cells[0]} {cells[1]}")
            # the report omits the self-comparison cells the same way (None -> '-')
            self.assertIn(text, self.lines, f"strategy-split line for {arm} differs from report()")

    def test_independent_recomputation_bitwise(self) -> None:
        rows = EBW.load(EBW.parse_range(None))
        models = EBW.model_rows(set(EBW.parse_range(None)))
        rule = {r["seed"]: float(r["arms"]["rule"]["won"]) for r in rows}
        for arm in ("qwen", "solver", "heal", "random"):
            if arm in ("qwen",):
                pairs = [(s, float(models[arm][s]["won"])) for s in sorted(models[arm]) if s in rule]
            else:
                pairs = [(r["seed"], float(r["arms"][arm]["won"])) for r in rows]
            won = [v for _, v in pairs]
            base = [rule[s] for s, _ in pairs]
            ref = BSE.bootstrap(won, [a - b for a, b in zip(won, base)])
            s = self.arms[arm]["score"]
            self.assertEqual((s["value"], s["lo"], s["hi"], s["n"]), (ref["mean"], ref["lo"], ref["hi"], ref["n"]))
            d = self.comp[(arm, "rule", "won (all battles)")]
            self.assertEqual((d["diff"]["value"], d["diff"]["lo"], d["diff"]["hi"]),
                             (ref["diff"], ref["diff_lo"], ref["diff_hi"]))

    def test_paired_counts_are_consistent(self) -> None:
        for c in self.page["comparisons"]:
            self.assertEqual(c["both"] + c["only_a"] + c["only_b"] + c["neither"], c["n"])


if __name__ == "__main__":
    unittest.main()
