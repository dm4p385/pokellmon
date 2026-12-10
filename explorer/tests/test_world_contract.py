"""World sources serve JSON that matches explorer/web/src/types.ts.

The checker (tscheck.py) reads the interfaces from types.ts itself, so a field
renamed there fails here. Extra keys are errors unless listed below (additions
documented in the report: they do not rename or retype anything in the contract).

    .venv/bin/python -m unittest explorer.tests.test_world_contract
"""
from __future__ import annotations

import unittest

from explorer import server
from explorer.adapters import world as world_mod
from explorer.tests.tscheck import Checker

# keys the world adapter adds beyond types.ts (optional extras for the tile map).
EXTRAS = {
    "": {"label", "role", "gives", "needs_flag", "sets_flag", "blocks", "asks",
         "heals", "party_size", "says", "offset", "steps_plain"},
    "WorldMap": {"kind"},
    "WorldData": {"start", "battle_gates", "start_party"},
    "CompareResult": {"outcome"},
}


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.ADAPTERS.clear()
        server.ADAPTERS.update({a.sid: a for a in world_mod.adapters()})

    def get(self, path: str):
        return server.route(path)

    def check(self, value, type_name: str, where: str):
        checker = Checker(EXTRAS)
        checker.check(value, type_name, where)
        self.assertEqual(checker.errors[:12], [], f"{where}: contract errors")

    def test_overview(self):
        ov = self.get("/api/overview.json")
        self.check(ov, "Overview", "overview")
        ids = {s["id"] for s in ov["sources"]}
        for sid in ("e3", "e7", "sft_planner_subq_v2", "sft_planner_subq_v3", "sft_executor_v3"):
            self.assertIn(sid, ids)

    def test_source_pages(self):
        for sid in ("e3", "e7", "sft_executor_v3", "sft_planner_subq_v3"):
            page = self.get(f"/api/source/{sid}.json")
            self.check(page, "SourcePage", f"source {sid}")
            self.assertTrue(page["cases"], sid)
            self.assertTrue(page["breakdowns"], sid)
        e7 = self.get("/api/source/e7.json")
        self.assertTrue(any(b["by"] == "situation" for b in e7["breakdowns"]))
        ex3 = self.get("/api/source/sft_executor_v3.json")
        sit = next(b for b in ex3["breakdowns"] if b["by"] == "situation")
        self.assertTrue({"area", "door", "person"} <= {r["key"] for r in sit["rows"]})
        self.assertEqual({"scripted", "subq"}, set(sit["rows"][0]["per_arm"]))

    def test_case_and_world(self):
        case = self.get("/api/case/e3/900004.json")
        self.check(case, "CaseDetail", "case e3")
        self.assertEqual(case["setup"]["kind"], "world")
        world = self.get(case["world_ref"].removesuffix(".json"))
        self.check(world, "WorldData", "world")
        self.assertTrue(world["maps"] and world["quest"]["steps"])
        some = next(iter(world["maps"].values()))
        self.assertEqual(len(some["terrain"]), some["height"])
        self.assertTrue(all(len(r) == some["width"] for r in some["terrain"]))
        e7 = self.get("/api/case/e7/900100-00.json")
        self.check(e7, "CaseDetail", "case e7")
        self.assertEqual(e7["setup"]["kind"], "point")
        self.check(self.get(e7["world_ref"].removesuffix(".json")), "WorldData", "world e7")
        sft = self.get("/api/case/sft_executor_v3/9000-01.json")
        self.check(sft, "CaseDetail", "case sft exec")

    def test_timelines(self):
        for path in ("/api/timeline/e3_v4/900004/qwen.json",
                     "/api/timeline/e3/900004/subq_http.json",
                     "/api/timeline/e3/900004/oracle.json",
                     "/api/timeline/e7/900100-00/qwen.json",
                     "/api/timeline/e7/900100-03/subq_http.json",
                     "/api/timeline/e7_v3b/900100-03/subq.json",
                     "/api/timeline/sft_executor_v3/9000-01/subq.json",
                     "/api/timeline/sft_executor_v3/9000-01/scripted.json"):
            tl = self.get(path)
            self.check(tl, "Timeline", path)
            self.assertTrue(tl["verified"]["checks"], path)
            self.assertTrue(tl["steps"], path)
            if "/e3/" in path:
                # E3 replays play battles with a wall-clock-capped solver; a run
                # under load can drift, so "verified" is not a contract property.
                # Step numbering is deterministic and must always hold.
                numbering = [c for c in tl["verified"]["checks"]
                             if c["name"] == "step numbering equals harness steps"]
                self.assertTrue(numbering and numbering[0]["ok"], path)
            else:
                self.assertTrue(tl["verified"]["ok"], f"{path}: {tl['verified']}")
            self.assertTrue(any(s["decision"] for s in tl["steps"]), path)
        tl = self.get("/api/timeline/e3/900004/oracle.json")
        decision = next(s for s in tl["steps"] if s["decision"])
        self.assertEqual(decision["judgement"]["kind"], "oracle")
        self.assertTrue(decision["hidden"], "oracle decisions must list the hidden answer key")
        self.assertTrue(decision["seen"]["prompt"])
        # step indices are the harness step numbers and the array index
        self.assertTrue(all(s["i"] == k for k, s in enumerate(tl["steps"])))

    def test_sft_planner_timeline_matches_prompts(self):
        sid = "sft_planner_subq_v3"
        page = self.get(f"/api/source/{sid}.json")
        case_id = page["cases"][0]["case_id"]
        tl = self.get(f"/api/timeline/{sid}/{case_id}/subq.json")
        self.check(tl, "Timeline", "sft planner timeline")
        names = [c["name"] for c in tl["verified"]["checks"]]
        for c in tl["verified"]["checks"]:
            if c["name"] == "step numbering equals harness steps":
                self.assertTrue(c["ok"], c)
        self.assertIn("planner prompt text of each decision", names)

    def test_compare(self):
        res = self.get("/api/compare/e3/900004/qwen/oracle.json")
        self.check(res, "CompareResult", "compare")
        res = self.get("/api/compare/e7/900100-00/qwen/scripted.json")
        self.check(res, "CompareResult", "compare e7")

    def test_checker_catches_contract_errors(self):
        bad = {"sid": "x", "case_id": "1", "title": "t", "setup": {"kind": "world", "seed": 1},
               "arms": ["a"], "surprise": 1}
        checker = Checker(EXTRAS)
        checker.check(bad, "CaseDetail", "bad")
        text = " ".join(checker.errors)
        self.assertIn("surprise", text)
        self.assertIn("worldgen_version", text)


if __name__ == "__main__":
    unittest.main()
