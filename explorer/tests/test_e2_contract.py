"""E2's JSON must match explorer/web/src/types.ts exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_e2_contract -v

It reuses the TypeScript contract checker of test_battle_contract.
"""
from __future__ import annotations

import unittest

from explorer.adapters import load
from explorer.server import ADAPTERS, route
from explorer.tests.test_battle_contract import validate


class E2Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ADAPTERS.update(load())

    def assert_valid(self, value, type_name: str):
        errors = validate(value, type_name)
        self.assertEqual([], errors[:8], f"{len(errors)} contract violations")

    def test_source_page(self):
        self.assert_valid(route("/api/source/e2.json"), "SourcePage")

    def test_case(self):
        page = route("/api/source/e2.json")
        case = page["cases"][0]["case_id"]
        self.assert_valid(route(f"/api/case/e2/{case}.json"), "CaseDetail")

    def test_two_timelines(self):
        case = route("/api/source/e2.json")["cases"][0]["case_id"]
        for arm in ("qwen", "rule"):
            with self.subTest(arm=arm):
                self.assert_valid(route(f"/api/timeline/e2/{case}/{arm}.json"), "Timeline")


if __name__ == "__main__":
    unittest.main()
