#!/usr/bin/env python3
"""Fake OpenAI server test for val_decisions.py (no GPU needed).

Canned answers, one per model:
  * ``oracle``       echoes the val row's target -> 100% on every source
  * ``garbage``      a reply with no tool call -> 0%, all invalid
  * ``fight-always`` always ``fight(1)`` -> battle accuracy must equal the
                     "always fight(1)" baseline in summary.json

Also checks resumability (a second run adds no replies).

    .venv/bin/python train/eval_box/test_val_decisions.py
"""
from __future__ import annotations

import http.server
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIX = ROOT / "states" / "sft" / "mix" / "v3"
MODELS = ["oracle", "garbage", "fight-always"]


def load_targets() -> dict[str, str]:
    rows = [json.loads(line) for line in
            (MIX / "val.jsonl").read_text().splitlines() if line.strip()]
    return {row["messages"][0]["content"]: row["messages"][-1]["content"]
            for row in rows}


class Handler(http.server.BaseHTTPRequestHandler):
    targets: dict[str, str] = {}

    def log_message(self, *args):  # silence
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # /v1/models
        self._send({"object": "list", "data": [
            {"id": name, "object": "model"} for name in MODELS]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        model = request.get("model")
        prompt = request["messages"][-1]["content"]
        if model == "oracle":
            reply = self.targets.get(prompt, "")
        elif model == "garbage":
            reply = "I am not sure what to do here."
        elif model == "fight-always":
            reply = "fight(1)"
        else:
            reply = ""
        self._send({
            "id": "fake", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply}}],
        })


class ValDecisionsFakeServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Handler.targets = load_targets()
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                     daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.key_file = tmp / "key"
        cls.key_file.write_text("test-key\n")
        cls.out = tmp / "out"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def run_tool(self, *extra):
        command = [
            sys.executable, str(ROOT / "train" / "eval_box" / "val_decisions.py"),
            "--mix", str(MIX), "--models", ",".join(MODELS),
            "--base-url", self.base_url, "--api-key-file", str(self.key_file),
            "--out", str(self.out), "--concurrency", "8", *extra,
        ]
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              timeout=300)

    def test_canned_summary_and_resume(self):
        result = self.run_tool("--show-battle")
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        summary = json.loads((self.out / "summary.json").read_text())
        models = summary["models"]

        for source in ("planner", "battle", "executor"):
            self.assertEqual(models["oracle"]["sources"][source]["accuracy"],
                             1.0, f"oracle {source}")
            self.assertEqual(models["garbage"]["sources"][source]["accuracy"],
                             0.0, f"garbage {source}")
            self.assertEqual(
                models["garbage"]["sources"][source]["invalid_rate"], 1.0,
                f"garbage invalid {source}")

        fight_battle = models["fight-always"]["sources"]["battle"]["accuracy"]
        baseline = summary["baselines"]["battle"]["always_fight_1"]["accuracy"]
        self.assertEqual(fight_battle, baseline)
        self.assertEqual(summary["baselines"]["battle"]["always_fight_1"]["n"],
                         summary["per_source"]["battle"])

        lines_before = (self.out / "replies.jsonl").read_text().splitlines()
        self.assertEqual(len(lines_before),
                         summary["n_val"] * len(MODELS))
        self.assertEqual(len(set(lines_before)), len(lines_before))

        again = self.run_tool()
        self.assertEqual(again.returncode, 0, again.stderr[-3000:])
        lines_after = (self.out / "replies.jsonl").read_text().splitlines()
        self.assertEqual(len(lines_after), len(lines_before))
        self.assertIn("0 to run", again.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
