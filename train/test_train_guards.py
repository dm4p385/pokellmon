"""Fast CPU guards for the SFT monitor, the probe selection and vast_run.sh.

No model is loaded: the monitor is driven with a fake model, a fake
TrainerState and a fake Control, and the shell helpers are exercised in a
bash subprocess.  ``make_monitor`` imports torch, so run this with the 3.14
interpreter (``.venv/bin/python`` points at 3.15, which has no torch):

    .venv/bin/python3.14 -m unittest discover -s train -p 'test_*.py' -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import sft_lora  # noqa: E402
import watch_run  # noqa: E402


class FakeModel:
    """Only what _Monitor touches: save_pretrained and the training flag."""

    training = True

    def __init__(self):
        self.saved: list[str] = []

    def save_pretrained(self, path):
        self.saved.append(str(path))
        Path(path).mkdir(parents=True, exist_ok=True)

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class Control:
    def __init__(self):
        self.should_training_stop = False


def trainer_state(step=0, max_steps=400, history=None, epoch=1.0):
    return SimpleNamespace(global_step=step, max_steps=max_steps,
                           log_history=history or [], epoch=epoch)


class MonitorGuards(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="sft-guards-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.args = sft_lora.build_parser().parse_args(
            ["--train", "unused.jsonl", "--out", str(self.dir), "--monitor"])
        self.args.early_gate_step = 10 ** 9  # keep the early gate out of it
        self.monitor = sft_lora.make_monitor(
            self.args, self.dir, FakeModel(), None, [], [],
            {"tokens_total": 100, "examples": 10},
            val_examples=[], collator=None)
        self.addCleanup(self.monitor.handle.close)
        # Deterministic clock: 60 s elapsed, whatever the wall clock says.
        self.monitor.clock = lambda: 1000.0
        self.monitor.started = 940.0

    def metrics_rows(self):
        path = self.dir / "metrics.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()
                if line.strip()]

    def run_evals(self, losses, patience=3, history=None, resume_step=0):
        self.args.val_patience = patience
        control = Control()
        self.monitor.on_train_begin(
            self.args, trainer_state(step=resume_step, history=history),
            control)
        for i, loss in enumerate(losses):
            step = resume_step + (i + 1) * 100
            current = trainer_state(step=step)
            self.monitor.on_log(self.args, current, control,
                                logs={"eval_loss": loss})
            self.monitor.on_evaluate(self.args, current, control,
                                     metrics={"eval_loss": loss})
        return control

    # -- (a) val patience --------------------------------------------------
    def test_patience_never_fires_on_falling_losses(self):
        control = self.run_evals([1.0, 0.9, 0.8, 0.7], patience=3)
        self.assertFalse(control.should_training_stop)
        self.assertFalse(self.monitor.aborted)

    def test_patience_needs_three_consecutive_rises(self):
        # Two rises, then a fall: the window resets.
        control = self.run_evals([1.0, 0.9, 1.1, 1.2, 1.0], patience=3)
        self.assertFalse(control.should_training_stop)
        self.assertFalse(self.monitor.aborted)

    def test_patience_fires_after_three_rises(self):
        control = self.run_evals([1.0, 1.1, 1.2, 1.3], patience=3)
        self.assertTrue(control.should_training_stop)
        self.assertIn("rose for 3 consecutive evals", self.monitor.reason)

    # -- (b) resume seeding, tokens/s, ETA ---------------------------------
    def test_resume_seeds_history_best_and_pace(self):
        self.args.val_patience = 3
        control = Control()
        history = [{"step": 100, "eval_loss": 0.5},
                   {"step": 200, "eval_loss": 0.4}]
        self.monitor.on_train_begin(
            self.args, trainer_state(step=200, history=history), control)
        self.assertEqual(self.monitor.evals, [(100, 0.5), (200, 0.4)])
        self.assertEqual(self.monitor.best_eval, 0.4)
        self.assertEqual(self.monitor.first_step, 200)

        # A worse eval must not overwrite the best adapter from before.
        current = trainer_state(step=300)
        self.monitor.on_log(self.args, current, control,
                            logs={"eval_loss": 0.45})
        self.monitor.on_evaluate(self.args, current, control,
                                 metrics={"eval_loss": 0.45})
        self.assertEqual(self.monitor.best_eval, 0.4)
        self.assertEqual(self.monitor.model.saved, [])

        # 10 steps since the resume at 6 s/step: 800 tokens / 60 s, and
        # (400 - 210) * 6 s left.  Counting from step 0 would give 21x that.
        current = trainer_state(step=210)
        self.monitor.on_log(self.args, current, control, logs={"loss": 1.0})
        row = next(r for r in self.metrics_rows() if r.get("step") == 210)
        self.assertAlmostEqual(row["tokens_per_s"], 13.3, places=1)
        self.assertEqual(row["eta_s"], 1140.0)


class ProbeSelection(unittest.TestCase):
    def test_sample_and_all_modes(self):
        sources = ["planner"] * 20 + ["executor"] * 30 + ["battle"] * 5
        sample = sft_lora.probe_selection(sources)
        counts: dict[str, int] = {}
        for source, _ in sample:
            counts[source] = counts.get(source, 0) + 1
        self.assertEqual(len(sample), 30)
        self.assertEqual(counts, {"planner": 10, "executor": 15,
                                  "battle": 5})
        # Spread, not the first N: no duplicate val row.
        self.assertEqual(len({index for _, index in sample}), 30)

        everything = sft_lora.probe_selection(sources, None)
        self.assertEqual([index for _, index in everything],
                         list(range(len(sources))))


def function_source(name: str) -> str:
    lines = (ROOT / "train" / "vast_run.sh").read_text().splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.startswith(f"{name}()"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "}")
    return "\n".join(lines[start:end + 1])


class VastRunHelpers(unittest.TestCase):
    def test_sync_helpers_survive_a_missing_local_dir(self):
        script = "\n".join([
            "set -euo pipefail",
            "RUN=missing-run",
            'work=$(mktemp -d)',
            'cd "$work"',
            function_source("last_synced_step"),
            function_source("latest_local_checkpoint"),
            'echo "synced=$(last_synced_step)"',
            'echo "latest=$(latest_local_checkpoint)"',
        ])
        result = subprocess.run(["bash", "-c", script],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("synced=none", result.stdout)
        self.assertIn("latest=", result.stdout)

    def test_remote_launcher_expands_the_run_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "train.jsonl"
            data.write_text("{}\n")
            result = subprocess.run(
                [str(ROOT / "train" / "vast_run.sh"), "--host", "example",
                 "--port", "22", "--run", "unitrun",
                 "--train-data", str(data), "--dry-run"],
                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("logs/unitrun.log", result.stdout)
        self.assertIn("logs/unitrun.exit", result.stdout)
        self.assertNotIn("logs/$RUN.exit", result.stdout)


class WatchRunRender(unittest.TestCase):
    def test_renders_per_source_losses_and_probe_overall(self):
        watch_run.COLOR = False
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "status.json").write_text(json.dumps(
                {"state": "running", "step": 100, "total_steps": 600,
                 "elapsed_s": 120, "eta_s": 60, "best_adapter": None}))
            metrics = [
                {"step": 100, "loss": 1.0, "grad_norm": 1.0, "lr": 1e-4,
                 "tokens_per_s": 1000, "elapsed_s": 10, "eta_s": 100,
                 "gpu_mem_gb": 20.0},
                {"step": 100, "eval_loss": 0.5, "elapsed_s": 30},
                {"step": 100, "eval_planner_loss": 0.6,
                 "eval_planner_tokens": 100, "eval_planner_n": 2},
                {"step": 100, "eval_executor_loss": 0.3,
                 "eval_executor_tokens": 100, "eval_executor_n": 2},
                {"step": 100, "eval_battle_loss": 0.9,
                 "eval_battle_tokens": 100, "eval_battle_n": 2},
            ]
            (base / "metrics.jsonl").write_text(
                "\n".join(json.dumps(row) for row in metrics) + "\n")
            (base / "probe.jsonl").write_text(json.dumps(
                {"step": 100, "epoch": 1.0, "planner_match": 0.5,
                 "planner_n": 2, "executor_match": 1.0, "executor_n": 2,
                 "battle_match": 0.0, "battle_n": 2}) + "\n")
            text = watch_run.snapshot(str(base))
        self.assertIn("latest 0.6000", text)   # per-source planner line
        self.assertIn("latest 0.3000", text)   # executor
        self.assertIn("latest 0.9000", text)   # battle
        self.assertIn("overall", text)
        self.assertIn("3/6", text)             # probe overall: 1 + 2 + 0


class ValSlices(unittest.TestCase):
    def test_reads_the_slice_field_in_file_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "val.jsonl").write_text("{}\n{}\n{}\n")
            (base / "meta.jsonl").write_text("\n".join(json.dumps(row) for row in [
                {"split": "train", "source": "battle", "slice": "strategic"},
                {"split": "val", "source": "battle", "slice": "strategic"},
                {"split": "val", "source": "planner", "slice": "low_hp"},
                {"split": "val", "source": "executor"},
            ]) + "\n")
            labels = sft_lora.val_slices(str(base / "val.jsonl"), [{}, {}, {}],
                                         "")
            self.assertEqual(labels, ["strategic", "low_hp", None])

    def test_no_meta_means_no_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.jsonl"
            path.write_text("{}\n{}\n")
            self.assertEqual(sft_lora.val_slices(str(path), [{}, {}], ""),
                             [None, None])


if __name__ == "__main__":
    unittest.main()
