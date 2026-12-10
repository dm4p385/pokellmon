"""The static export never writes a non-public source.

    .venv/bin/python -m unittest explorer.tests.test_export
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from explorer import export


class FakeAdapter:
    def __init__(self, sid: str, public: bool) -> None:
        self.sid, self.public = sid, public

    def case(self, case_id: str) -> dict:
        return {"sid": self.sid, "case_id": case_id, "title": "t", "setup": {"kind": "point", "seed": 1, "note": ""}, "arms": []}


class PublicOnly(unittest.TestCase):
    def test_a_private_source_is_refused_by_the_worker(self):
        export._ADAPTERS.clear()
        export._ADAPTERS["firered_private"] = FakeAdapter("firered_private", public=False)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(AssertionError):
            export._export_case(tmp, "firered_private", "c1")
        self.assertEqual(list(Path(tmp).rglob("*.json")), [])

    def test_a_public_source_is_written(self):
        export._ADAPTERS.clear()
        export._ADAPTERS["syn"] = FakeAdapter("syn", public=True)
        with tempfile.TemporaryDirectory() as tmp:
            res = export._export_case(tmp, "syn", "c1")
            self.assertEqual((res["files"], res["failures"]), (1, []))
            self.assertTrue((Path(tmp) / "api/case/syn/c1.json").is_file())

    def test_a_stray_private_folder_fails_the_final_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "api/source").mkdir(parents=True)
            (out / "api/source/firered_private.json").write_text("{}")
            (out / "api/overview.json").write_text(json.dumps({"sources": []}))
            with self.assertRaises(AssertionError):
                export._assert_only_public(out, {"syn"}, {"firered_private"})

    def test_unsafe_ids_are_refused(self):
        with self.assertRaises(ValueError):
            export._safe("../etc")


if __name__ == "__main__":
    unittest.main()
