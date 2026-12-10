"""The SFT mix's JSON must match explorer/web/src/types.ts exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_mix_contract -v

It reuses the TypeScript contract checker of test_battle_contract.
"""
from __future__ import annotations

import unittest

from explorer.adapters import load
from explorer.server import ADAPTERS, route
from explorer.tests.test_battle_contract import validate


class MixContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ADAPTERS.update(load())

    def assert_valid(self, value, type_name: str):
        errors = validate(value, type_name)
        self.assertEqual([], errors[:8], f"{len(errors)} contract violations")

    def test_source_page(self):
        self.assert_valid(route("/api/source/sft_mix_v2.json"), "SourcePage")

    def test_case_and_example_timeline(self):
        page = route("/api/source/sft_mix_v2.json")
        case = page["cases"][0]["case_id"]
        self.assert_valid(route(f"/api/case/sft_mix_v2/{case}.json"), "CaseDetail")
        self.assert_valid(route(f"/api/timeline/sft_mix_v2/{case}/example.json"), "Timeline")

    def test_battle_origin_timeline(self):
        """A mix row whose origin is a battle: the state comes from the battle adapter."""
        page = route("/api/source/sft_mix_v2.json")
        case = next(row["case_id"] for row in page["cases"] if row["tags"][0] == "battle")
        self.assert_valid(route(f"/api/timeline/sft_mix_v2/{case}/example.json"), "Timeline")


if __name__ == "__main__":
    unittest.main()
