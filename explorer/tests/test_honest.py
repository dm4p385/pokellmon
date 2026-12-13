"""The honest drop rule (explorer/honest.py) without any simulation.

Run: .venv/bin/python -m unittest explorer.tests.test_honest -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from explorer import honest


def record(folder: str, seed: int, index: int, stored: str,
           best: str = "fight:2", wins: dict | None = None,
           wrong: list | None = None, draws: int = 200) -> dict:
    wins = wins or {best: 180, stored: 100}
    return {"sid": f"sft_{folder}", "seed": seed, "index": index,
            "stored": stored, "draws": draws,
            "honest": {action: {"policy": "greedy", "wins": won}
                       for action, won in wins.items()},
            "honest_best": best, "honest_wrong": wrong if wrong is not None
            else [stored]}


class DropRule(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="honestcheck_"))
        self.values = self.root / "battle_honest.jsonl"
        rows = [
            # A real 40-point loss in a new folder: dropped.
            record("battle_solver_v5", 1, 0, "fight:1"),
            # Flagged but only a 2-point loss: kept.
            record("battle_solver_v5", 2, 0, "fight:1", wins={"fight:2": 180,
                                                             "fight:1": 176}),
            # Not flagged: kept.
            record("battle_solver_v5", 3, 0, "fight:1", wrong=[]),
            # A run label: never dropped (the check scores wins, not survival).
            record("battle_solver_v5", 4, 0, "run",
                   wins={"fight:1": 120, "run": 0}),
            # An old folder's row, not touched by an update of the new ones.
            record("battle_solver", 5, 0, "fight:1"),
        ]
        self.values.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        self.drops = self.root / "battle_label_drops.json"
        self.drops.write_text(json.dumps(
            {"why": "test", "rows": [["battle_solver", 5, 0]]}, indent=2) + "\n")

    def test_new_folders_dropped(self) -> None:
        self.assertEqual(honest.drop_rows(("battle_solver_v4",
                                           "battle_solver_v5"),
                                          path=self.values),
                         [["battle_solver_v5", 1, 0]])

    def test_update_keeps_existing_rows(self) -> None:
        added = honest.update_drops(self.drops, ("battle_solver_v4",
                                                 "battle_solver_v5"), values=self.values)
        self.assertEqual(added, [["battle_solver_v5", 1, 0]])
        data = json.loads(self.drops.read_text())
        self.assertEqual(data["rows"], [["battle_solver", 5, 0],
                                        ["battle_solver_v5", 1, 0]])
        # A second update adds nothing.
        self.assertEqual(honest.update_drops(self.drops, ("battle_solver_v5",),
                                             values=self.values),
                         [])


if __name__ == "__main__":
    unittest.main()
