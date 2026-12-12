"""CPU guards for the per-row / per-source weighted SFT loss.

No model: the loss maths is exercised on hand-made logits and labels, which
is where the weighting and the gradient-accumulation normalisation live.
Run with the interpreter that has torch:

    .venv/bin/python3.14 -m unittest train.test_loss_weighting -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sft_lora  # noqa: E402

IGNORE = sft_lora.IGNORE_INDEX


def tensors():
    import torch
    torch.manual_seed(0)
    vocab = 7
    # Long row: 12 tokens, 2 prompt tokens masked.  Short row: 4 tokens,
    # 1 masked.  Different lengths and different CE, as in the real mix.
    long_labels = [IGNORE, IGNORE, 1, 2, 3, 4, 5, 6, 0, 2, 4, 1]
    short_labels = [IGNORE, 3, 5, 0]
    long_logits = torch.randn(len(long_labels), vocab)
    short_logits = torch.randn(len(short_labels), vocab)
    return {
        "long": {"logits": long_logits.unsqueeze(0),
                 "labels": torch.tensor([long_labels]),
                 "row_weight": torch.tensor([1.0])},
        "short": {"logits": short_logits.unsqueeze(0),
                  "labels": torch.tensor([short_labels]),
                  "row_weight": torch.tensor([1.0])},
    }


def concat(first, second):
    import torch
    width = max(first["labels"].shape[1], second["labels"].shape[1])

    def pad_labels(name):
        rows = []
        for part in (first, second):
            value = part[name]
            rows.append(torch.nn.functional.pad(
                value, (0, width - value.shape[1]), value=IGNORE))
        return torch.cat(rows, dim=0)

    logits = torch.cat([
        torch.nn.functional.pad(part["logits"],
                                (0, 0, 0, width - part["logits"].shape[1]))
        for part in (first, second)], dim=0)
    return {"logits": logits, "labels": pad_labels("labels"),
            "row_weight": torch.cat([first["row_weight"],
                                     second["row_weight"]])}


def row_stats(batch):
    return sft_lora.per_row_token_stats(batch["logits"], batch["labels"])


class WeightedLoss(unittest.TestCase):
    def setUp(self):
        self.batches = tensors()
        self.long = self.batches["long"]
        self.short = self.batches["short"]
        self.long_sums, self.long_counts = row_stats(self.long)
        self.short_sums, self.short_counts = row_stats(self.short)
        self.long_mean = float(self.long_sums / self.long_counts)
        self.short_mean = float(self.short_sums / self.short_counts)
        self.assertNotAlmostEqual(
            float(self.long_counts), float(self.short_counts))

    def test_per_row_long_and_short_contribute_equally(self):
        combined = concat(self.long, self.short)
        sums, counts = row_stats(combined)
        weights = combined["row_weight"]
        loss = sft_lora.reduce_weighted_loss(
            sums, counts, weights, weights.sum(), per_row=True)
        self.assertAlmostEqual(float(loss),
                               (self.long_mean + self.short_mean) / 2, places=6)
        # Each row is half the signal even though one has 3x the tokens.
        self.assertGreater(float(counts[0]), 2 * float(counts[1]))

    def test_weights_two_to_one(self):
        import torch
        combined = concat(self.long, self.short)
        sums, counts = row_stats(combined)
        weights = torch.tensor([2.0, 1.0])
        loss = sft_lora.reduce_weighted_loss(
            sums, counts, weights, weights.sum(), per_row=True)
        self.assertAlmostEqual(
            float(loss), (2 * self.long_mean + self.short_mean) / 3, places=6)

    def test_defaults_equal_the_old_token_mean(self):
        import torch
        combined = concat(self.long, self.short)
        sums, counts = row_stats(combined)
        weights = combined["row_weight"]
        loss = sft_lora.reduce_weighted_loss(
            sums, counts, weights, None, per_row=False)
        logits, labels = combined["logits"], combined["labels"]
        old = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            labels[:, 1:].reshape(-1), ignore_index=IGNORE, reduction="mean")
        self.assertAlmostEqual(float(loss), float(old), places=6)

    def test_grad_accum_matches_one_batch(self):
        for per_row in (True, False):
            with self.subTest(per_row=per_row):
                micro = [self.long, self.short]
                total = sft_lora.accum_weight_total(micro, per_row)
                accumulated = 0.0
                for batch in micro:
                    sums, counts = row_stats(batch)
                    accumulated += float(sft_lora.reduce_weighted_loss(
                        sums, counts, batch["row_weight"], total,
                        per_row=per_row))
                combined = concat(self.long, self.short)
                sums, counts = row_stats(combined)
                single = float(sft_lora.reduce_weighted_loss(
                    sums, counts, combined["row_weight"], total,
                    per_row=per_row))
                self.assertAlmostEqual(accumulated, single, places=6)
                # And the denominator really is the whole accumulation:
                # normalising each micro-batch on its own would differ.
                naive = sum(
                    float(sft_lora.reduce_weighted_loss(
                        *row_stats(batch), batch["row_weight"], None,
                        per_row=per_row))
                    for batch in micro)
                if not per_row:
                    self.assertNotAlmostEqual(naive, single, places=3)


class SignalShares(unittest.TestCase):
    def test_token_mean_vs_per_row(self):
        examples = [
            {"source": "battle", "labels": [IGNORE, 1, 2]},      # 2 tokens
            {"source": "planner", "labels": [IGNORE, 1, 2, 3, 4]},  # 4
        ]
        token = sft_lora.signal_shares(examples, {}, per_row=False)
        self.assertAlmostEqual(token["battle"], 2 / 6)
        self.assertAlmostEqual(token["planner"], 4 / 6)
        per_row = sft_lora.signal_shares(examples, {}, per_row=True)
        self.assertAlmostEqual(per_row["battle"], 0.5)
        self.assertAlmostEqual(per_row["planner"], 0.5)
        weighted = sft_lora.signal_shares(examples, {"battle": 3},
                                         per_row=True)
        self.assertAlmostEqual(weighted["battle"], 0.75)


if __name__ == "__main__":
    unittest.main()
