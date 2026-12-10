"""The FireRed sources' JSON must match explorer/web/src/types.ts exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_firered_contract -v

Every payload is validated with explorer/tests/tscheck.py: all required fields
present, no field the contract does not name, every value of the declared type.
The sources are PRIVATE: a separate test asserts public is False everywhere.
"""
from __future__ import annotations

import unittest

from explorer.adapters import load
from explorer.server import ADAPTERS, route
from explorer.tests import tscheck
from explorer.tests.tscheck import Checker

SIDS = ("e6", "e6_v1", "e1", "e4")


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ADAPTERS.update(load())

    def assert_valid(self, value, type_name: str, where: str = "") -> None:
        checker = Checker()
        ok = checker.check(value, type_name, where or type_name)
        self.assertTrue(ok, f"{where}: {len(checker.errors)} contract violations: {checker.errors[:8]}")

    def test_parser_knows_the_contract(self):
        self.assertIn("Timeline", tscheck.INTERFACES)

    def test_overview(self):
        overview = route("/api/overview.json")
        self.assert_valid(overview, "Overview")
        by_id = {s["id"]: s for s in overview["sources"]}
        for sid in SIDS:
            self.assertIn(sid, by_id)
            self.assertFalse(by_id[sid]["public"], f"{sid} must never be public")

    def test_source_pages(self):
        for sid in SIDS:
            with self.subTest(sid=sid):
                self.assert_valid(route(f"/api/source/{sid}.json"), "SourcePage", sid)

    def test_case_details(self):
        for sid in SIDS:
            page = route(f"/api/source/{sid}.json")
            case = page["cases"][0]["case_id"]
            with self.subTest(sid=sid, case=case):
                self.assert_valid(route(f"/api/case/{sid}/{case}.json"), "CaseDetail",
                                  f"{sid}/{case}")

    def test_timelines(self):
        picks = (("e6_v1", "oaks_lab_plain_off0", "qwen"),
                 ("e6_v1", "oaks_lab_masked_off0", "qwen"),
                 ("e1", "deepseek_flash_v031_newgame_seed1:163", "subq"),
                 ("e1", "deepseek_flash_v031_newgame_seed1:189", "qwen"),
                 ("e4", "deepseek_flash_v030_seed1:141", "qwen-masked"),
                 ("e4", "deepseek_flash_v030_seed1:141", "deepseek-plain"))
        for sid, case, arm in picks:
            with self.subTest(sid=sid, case=case, arm=arm):
                timeline = route(f"/api/timeline/{sid}/{case}/{arm}.json")
                self.assert_valid(timeline, "Timeline", f"{sid}/{case}/{arm}")
                self.assertTrue(timeline["verified"]["ok"])
                self.assertEqual(["served from the stored record (no replay)"],
                                 [c["name"] for c in timeline["verified"]["checks"]])

    def test_compare(self):
        self.assert_valid(route("/api/compare/e6/oaks_lab_plain_off0/qwen/random.json"),
                          "CompareResult")

    def test_firered_sources_are_private(self):
        for sid in SIDS:
            with self.subTest(sid=sid):
                adapter = ADAPTERS[sid]
                self.assertFalse(adapter.public)
                self.assertFalse(adapter.summary()["public"])


if __name__ == "__main__":
    unittest.main()
