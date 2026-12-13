"""LoRA supervised fine-tune of Qwen3.5-9B on the pokellmon chat data.

The data is chat JSONL from the exporters in ``spike/`` (``gen_sft_planner.py
export``, ``gen_sft_battle.py export-solver``, ``gen_sft_executor.py export``):
one JSON object per line, ``{"messages": [{"role": "user", ...},
{"role": "assistant", ...}]}``.  Every example the exporters write ends with
exactly one assistant reply; a system message may come first (the planner's
``train_system_split.jsonl``).

The prompt is rendered with the tokenizer's own chat template, with
``enable_thinking=False`` by default - the same template and kwargs the vLLM
server applies at eval time (``spike/eval_decisions.py:qwen`` sends
``chat_template_kwargs={"enable_thinking": thinking}`` and the ``qwen`` arm is
thinking-off).  Loss is computed on the assistant reply only: every prompt
token is set to -100, so the model learns to answer, not to reproduce the
prompt.

Unsloth is the preferred backend on a CUDA box (its docs list Qwen3.5-9B bf16
LoRA at 22 GB VRAM).  On macOS, or anywhere Unsloth cannot load, the script
falls back to transformers + PEFT (+ TRL's SFTTrainer when its API fits).

    # local dry run on a tiny model (see train/smoke_test.py)
    python train/sft_lora.py --train states/sft/planner/train.jsonl \
        --model Qwen/Qwen3.5-0.8B --max-seq-len 512 --max-steps 5 \
        --out scratch/sft-smoke/run --backend trl

    # the real run on the Vast box (train/vast_run.sh does this remotely)
    python train/sft_lora.py --train data/train.jsonl --val data/val.jsonl \
        --out runs/planner-v1 --epochs 3

Everything the run used is saved next to the adapter: ``run_config.json``
(hyper-parameters, data hashes, token stats, library versions, GPU) and
``metrics.jsonl`` (the trainer's loss history).  With ``--monitor`` (for a
paid GPU run) ``metrics.jsonl`` is written live, ``status.json`` tracks the
run, ``train.log`` mirrors stdout, ``probe.jsonl`` holds the epoch-end
behaviour probe, ``best_adapter/`` is the lowest-val checkpoint and the
trainer exits 3 with an ``ABORT:`` line when a cost guard fires.
``--save-every-min M`` adds time-based checkpoints on top of
``--save-steps``; they are full HF checkpoints, so ``--resume`` continues
from the latest one.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The model is a unified vision-language checkpoint, so the text LLM may only
# be reachable through the image-text auto class.  Tried in this order.
CAUSAL_CLASSES = ("AutoModelForCausalLM", "AutoModelForImageTextToText")

# Qwen's template names the roles with these tokens; only used for the
# human-readable masking report.
IGNORE_INDEX = -100


# -- CLI --------------------------------------------------------------------

def source_weights(text: str) -> dict[str, float]:
    """``"battle=2,executor=0.5"`` -> ``{"battle": 2.0, "executor": 0.5}``."""
    weights: dict[str, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                f"expected source=weight, got {part!r}")
        name, value = part.split("=", 1)
        try:
            weights[name.strip()] = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"not a number: {value!r}") from None
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LoRA SFT on pokellmon chat JSONL (assistant-only loss).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--train", required=True, help="chat JSONL to train on")
    data.add_argument("--val", help="chat JSONL to validate on; without it, "
                                    "--val-fraction of --train is held out")
    data.add_argument("--val-fraction", type=float, default=0.05,
                      help="held-out share when --val is not given")
    model = parser.add_argument_group("model")
    model.add_argument("--model", default="Qwen/Qwen3.5-9B",
                       help="HF model id or local path")
    model.add_argument("--max-seq-len", default="4096",
                       help="token cap; 'auto' = the longest example, rounded "
                            "up to a multiple of 256 (examples over the cap "
                            "are skipped and counted)")
    model.add_argument("--enable-thinking", action="store_true",
                       help="render the template with thinking on (the eval "
                            "qwen arm is off, so keep this off to match it)")
    model.add_argument("--trust-remote-code", action="store_true")
    lora = parser.add_argument_group("LoRA")
    lora.add_argument("--lora-r", type=int, default=16)
    lora.add_argument("--lora-alpha", type=int, default=32)
    lora.add_argument("--lora-dropout", type=float, default=0.0)
    lora.add_argument("--target-modules", default="auto",
                      help="comma list, or 'auto' (Unsloth picks its own; PEFT "
                           "uses all-linear)")
    lora.add_argument("--rslora", action="store_true",
                      help="rank-stabilised LoRA (alpha scaled by 1/sqrt(r))")
    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--lr", type=float, default=1e-4)
    optim.add_argument("--epochs", type=float, default=3.0)
    optim.add_argument("--batch-size", type=int, default=1)
    optim.add_argument("--grad-accum", type=int, default=8)
    optim.add_argument("--warmup-ratio", type=float, default=0.03)
    optim.add_argument("--weight-decay", type=float, default=0.0)
    optim.add_argument("--max-grad-norm", type=float, default=1.0)
    optim.add_argument("--max-steps", type=int, default=-1,
                       help="stop after N optimizer steps (smoke tests)")
    optim.add_argument("--lr-scheduler", default="cosine")
    optim.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"),
                       default="auto")
    optim.add_argument("--no-grad-checkpointing", action="store_true",
                       help="off only for tiny smoke runs")
    optim.add_argument("--loss-per-row", action="store_true",
                       help="each row contributes its own mean reply loss "
                            "instead of one token per token (long replies no "
                            "longer dominate); off = the old token mean")
    optim.add_argument("--source-weights", type=source_weights, default={},
                       help="comma list like battle=2,executor=1,planner=1: "
                            "multiply each row's loss by its source's weight "
                            "(meta.jsonl's source). Works with and without "
                            "--loss-per-row; unlisted sources weigh 1")
    optim.add_argument("--seed", type=int, default=42)
    run = parser.add_argument_group("run")
    run.add_argument("--out", required=True,
                     help="folder for the adapter and the run record")
    run.add_argument("--backend", choices=("auto", "unsloth", "trl"),
                     default="auto")
    run.add_argument("--logging-steps", type=int, default=5)
    run.add_argument("--eval-steps", type=int, default=50)
    run.add_argument("--save-steps", type=int, default=100)
    run.add_argument("--save-every-min", type=float, default=0.0,
                     help="also checkpoint every M minutes (0 = off); the "
                          "checkpoint holds the optimizer, scheduler, RNG and "
                          "trainer state, so --resume continues exactly")
    run.add_argument("--resume", action="store_true",
                     help="resume from the last checkpoint in --out")
    run.add_argument("--no-save", action="store_true",
                     help="do not write the adapter (smoke tests)")
    watch = parser.add_argument_group("monitoring (for paid GPU runs)")
    watch.add_argument("--monitor", action="store_true",
                       help="write metrics.jsonl/status.json/train.log, run the "
                            "early gate and the automatic stops")
    watch.add_argument("--eval-every", type=int, default=100,
                      help="validate on --val every N optimizer steps")
    watch.add_argument("--metrics-every", type=int, default=5,
                      help="write a metrics.jsonl row every N steps")
    watch.add_argument("--max-hours", type=float, default=0.0,
                      help="abort when the projected total run time exceeds "
                           "this many hours; 0 disables the time check")
    watch.add_argument("--early-gate-step", type=int, default=20,
                      help="step at which to check the loss trend and time")
    watch.add_argument("--val-patience", type=int, default=3,
                      help="stop after this many consecutive rising evals")
    watch.add_argument("--probe", action="store_true",
                      help="behaviour probe on 30 val rows at each epoch end "
                           "(implies --monitor)")
    watch.add_argument("--probe-all", action="store_true",
                       help="probe every val row instead of the 30-row sample "
                            "(implies --probe)")
    watch.add_argument("--probe-at-start", action="store_true",
                       help="also probe once before training, at step 0, for "
                            "a base-model comparison (implies --probe)")
    watch.add_argument("--probe-batch-size", type=int, default=8,
                       help="rows per generate() call in the probe")
    watch.add_argument("--probe-tokens", type=int, default=64,
                      help="max new tokens for executor/battle probes")
    watch.add_argument("--probe-planner-tokens", type=int, default=400,
                      help="max new tokens for planner probes")
    watch.add_argument("--val-meta", default="",
                      help="meta.jsonl for the val rows (source labels); "
                           "default: meta.jsonl next to --val if it exists")
    return parser


# -- data -------------------------------------------------------------------

def read_chat(path: str | Path) -> list[list[dict]]:
    """Chat message lists from a JSONL file, validated for this trainer.

    Only the final assistant turn is supported: the exporters always write a
    single reply at the end, and multi-turn masking is easy to get subtly
    wrong, so it is refused rather than guessed.
    """
    rows, seen = [], 0
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        seen += 1
        messages = json.loads(line)["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError(f"{path}:{number}: the last message must be "
                             "assistant")
        if any(m["role"] == "assistant" for m in messages[:-1]):
            raise ValueError(f"{path}:{number}: only the final assistant turn "
                             "is supported")
        rows.append(messages)
    if not rows:
        raise ValueError(f"{path}: no examples")
    print(f"{path}: {len(rows)} examples", flush=True)
    return rows


def chat_texts(tokenizer, messages: list[dict],
               enable_thinking: bool) -> tuple[str, str]:
    """(prompt text as the server renders it, full text through the reply).

    The prompt half is rendered with add_generation_prompt=True, exactly what
    vLLM feeds the model before it generates; the full half adds the
    assistant reply and its end-of-turn token.
    """
    kwargs = {"tokenize": False, "enable_thinking": enable_thinking}
    prompt = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **kwargs)
    if isinstance(prompt, list):
        prompt = "".join(prompt)
    if isinstance(full, list):
        full = "".join(full)
    return prompt, full


def encode_example(tokenizer, messages: list[dict], max_len: int,
                   enable_thinking: bool) -> dict | None:
    """Token ids, assistant-only labels, or None when over max_len.

    The prompt tokens are found by rendering the prefix separately and
    checking it is a prefix of the full text, token for token.  If the
    tokenizer merges across the boundary (rare) the common prefix is masked
    instead and a warning is printed once.
    """
    prompt, full = chat_texts(tokenizer, messages, enable_thinking)
    if not full.startswith(prompt):
        raise ValueError("chat template is not prefix-stable: the prompt "
                         "render is not a prefix of the full render")
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        return None
    prompt_len = len(prompt_ids)
    if ids[:prompt_len] != prompt_ids:
        prompt_len = 0
        while (prompt_len < min(len(ids), len(prompt_ids))
               and ids[prompt_len] == prompt_ids[prompt_len]):
            prompt_len += 1
        print(f"warning: prompt/full token mismatch at the boundary; masking "
              f"the {prompt_len}-token common prefix", flush=True)
    labels = list(ids)
    labels[:prompt_len] = [IGNORE_INDEX] * prompt_len
    return {"input_ids": ids, "labels": labels,
            "attention_mask": [1] * len(ids)}


def prepare(tokenizer, rows: list[list[dict]], max_len: int,
            enable_thinking: bool,
            sources: list[str] | None = None,
            slices: list[str | None] | None = None
            ) -> tuple[list[dict], int, dict]:
    """Encode rows; return (examples, skipped over-length, token stats).

    ``sources`` (one label per row) is copied onto each kept example as
    ``source`` so the per-source eval and the probe can group by it; skipped
    rows are simply absent. ``slices`` (one optional label per row) is copied
    as ``slice`` (e.g. strategic battle rows, low-HP planner rows) so the
    per-slice val loss can be reported separately.
    """
    examples, skipped = [], 0
    prompt_lens, reply_lens = [], []
    for index, messages in enumerate(rows):
        example = encode_example(tokenizer, messages, max_len, enable_thinking)
        if example is None:
            skipped += 1
            continue
        # The mask is a prefix: count it rather than searching for a -100,
        # which would always find index 0.
        prompt_len = 0
        while (prompt_len < len(example["labels"])
               and example["labels"][prompt_len] == IGNORE_INDEX):
            prompt_len += 1
        # A prompt that is entirely masked would give no loss; impossible for
        # this data (the reply is non-empty), but do not silently train on it.
        if all(label == IGNORE_INDEX for label in example["labels"]):
            skipped += 1
            continue
        prompt_lens.append(prompt_len)
        reply_lens.append(len(example["input_ids"]) - prompt_len)
        if sources is not None:
            example["source"] = sources[index]
        if slices is not None and slices[index]:
            example["slice"] = slices[index]
        examples.append(example)
    stats = {"examples": len(examples), "skipped_over_length": skipped,
             "tokens_total": sum(len(e["input_ids"]) for e in examples),
             "tokens_p50": _pct([len(e["input_ids"]) for e in examples], 50),
             "tokens_p95": _pct([len(e["input_ids"]) for e in examples], 95),
             "tokens_max": max((len(e["input_ids"]) for e in examples),
                               default=0),
             "prompt_tokens_p50": _pct(prompt_lens, 50),
             "prompt_tokens_max": max(prompt_lens, default=0),
             "reply_tokens_p50": _pct(reply_lens, 50),
             "reply_tokens_max": max(reply_lens, default=0)}
    return examples, skipped, stats


def _pct(values: list[int], percent: int) -> int:
    if not values:
        return 0
    values = sorted(values)
    index = min(len(values) - 1, round(percent / 100 * (len(values) - 1)))
    return values[index]


def resolve_max_len(value: str, rows: list[list[dict]], tokenizer,
                    enable_thinking: bool) -> int:
    """'auto': the longest rendered example, rounded up to a multiple of 256.

    Capped at 8192 to match the serving context; examples over it are skipped
    (and reported) rather than silently truncated.
    """
    if value != "auto":
        return int(value)
    longest = 0
    for messages in rows:
        prompt, full = chat_texts(tokenizer, messages, enable_thinking)
        longest = max(longest, len(tokenizer(full, add_special_tokens=False)
                                     ["input_ids"]))
    rounded = -(-longest // 256) * 256
    return min(8192, max(256, rounded))


def split_holdout(rows: list[list[dict]], fraction: float
                  ) -> tuple[list[list[dict]], list[list[dict]]]:
    """Deterministic hash holdout - convenient, but decisions from one world
    are correlated; for a honest eval hold out whole source worlds instead
    (export them as a separate --val file)."""
    if not 0 < fraction < 1:
        return rows, []
    train, val = [], []
    for messages in rows:
        digest = hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode()).digest()
        (val if digest[0] / 256 < fraction else train).append(messages)
    return train, val


# -- model backends ---------------------------------------------------------

def resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available() and importlib.util.find_spec("unsloth"):
        return "unsloth"
    return "trl"


def resolve_dtype(name: str):
    """A torch dtype; bf16 only where it is actually supported."""
    import torch
    if name == "fp32":
        return torch.float32
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # CPU: fp32 is the stable choice; MPS has no bf16 guarantee either.
    return torch.float32


def load_hf_model(args, dtype):
    """transformers + PEFT: the fallback used on macOS and anywhere Unsloth
    cannot load.  Tries the text causal class, then the image-text class."""
    import transformers
    from peft import LoraConfig, get_peft_model

    kwargs = {"trust_remote_code": args.trust_remote_code}
    model, errors = None, []
    for name in CAUSAL_CLASSES:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(args.model, dtype=dtype, **kwargs)
            break
        except Exception as exc:  # noqa: BLE001 - try the next class
            errors.append(f"{name}: {str(exc).splitlines()[0][:200]}")
    if model is None:
        raise RuntimeError("could not load the model with any of "
                           f"{CAUSAL_CLASSES}:\n  " + "\n  ".join(errors))
    if args.no_grad_checkpointing:
        model.gradient_checkpointing_disable()
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    targets = ("all-linear" if args.target_modules == "auto"
               else [name.strip() for name in args.target_modules.split(",")
                     if name.strip()])
    config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                        lora_dropout=args.lora_dropout,
                        target_modules=targets, bias="none",
                        task_type="CAUSAL_LM", use_rslora=args.rslora)
    model = get_peft_model(model, config)
    return model


def load_unsloth_model(args, dtype):
    """Unsloth's fast path (CUDA only).  Its own tokenizer is ignored: the
    data has already been tokenized with the plain HF tokenizer."""
    if args.loss_per_row or args.source_weights:
        # The weighted loss reads the logits; Unsloth only returns them in
        # training when asked (unverified on GPU: the smoke step checks it).
        os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
    from unsloth import FastLanguageModel
    model, _ = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq_len,
        dtype=dtype, load_in_4bit=False,
        trust_remote_code=args.trust_remote_code)
    targets = ("all-linear" if args.target_modules == "auto"
               else [name.strip() for name in args.target_modules.split(",")
                     if name.strip()])
    model = FastLanguageModel.get_peft_model(
        model, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, target_modules=targets, bias="none",
        use_gradient_checkpointing=("unsloth"
                                    if not args.no_grad_checkpointing else False),
        random_state=args.seed, max_seq_length=args.max_seq_len,
        use_rslora=args.rslora)
    return model


def load_model(args):
    dtype = resolve_dtype(args.dtype)
    backend = resolve_backend(args.backend)
    print(f"backend {backend}, dtype {dtype}", flush=True)
    model = (load_unsloth_model(args, dtype) if backend == "unsloth"
             else load_hf_model(args, dtype))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params {trainable:,} of {total:,} "
          f"({trainable / max(1, total):.2%})", flush=True)
    return model, backend


# -- batching ---------------------------------------------------------------

def make_collator(pad_id: int, weighted: bool = False):
    """Pad a batch to its longest example; padding never contributes to loss.

    ``weighted`` adds ``row_weight`` (one float per row, from the example's
    ``weight``) so the trainer can weight rows by source.  It is only added
    when needed: the model forward never sees it, the trainer pops it.
    """
    import torch

    def collate(features: list[dict]) -> dict:
        longest = max(len(f["input_ids"]) for f in features)
        input_ids = torch.full((len(features), longest), pad_id,
                               dtype=torch.long)
        attention = torch.zeros((len(features), longest), dtype=torch.long)
        labels = torch.full((len(features), longest), IGNORE_INDEX,
                            dtype=torch.long)
        for row, feature in enumerate(features):
            length = len(feature["input_ids"])
            input_ids[row, :length] = torch.tensor(feature["input_ids"])
            attention[row, :length] = 1
            labels[row, :length] = torch.tensor(feature["labels"])
        batch = {"input_ids": input_ids, "attention_mask": attention,
                 "labels": labels}
        if weighted:
            batch["row_weight"] = torch.tensor(
                [float(f.get("weight", 1.0)) for f in features],
                dtype=torch.float)
        return batch

    return collate


# -- weighted loss ----------------------------------------------------------
#
# These helpers are pure so the tests can check the maths without a model:
#   sums, counts = per_row_token_stats(logits, labels)
#   loss = reduce_weighted_loss(sums, counts, row_weights, total_weight,
#                               per_row)
# ``total_weight`` is the denominator over the *whole* accumulated batch, not
# one micro-batch, so gradient accumulation adds up exactly (see
# WeightedLossMixin.get_batch_samples).

def per_row_token_stats(logits, labels):
    """(summed CE per row, supervised token count per row), causal shift.

    Same shift and ignore index as transformers' ForCausalLMLoss, but reduced
    per row instead of over the whole batch.  Rows are done one at a time in
    float32 to keep the same numeric behaviour without holding a second
    float32 copy of the full logits.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    sums, counts = [], []
    for row in range(shift_labels.shape[0]):
        targets = shift_labels[row]
        valid = targets != IGNORE_INDEX
        # Only the reply positions go to float32: a full 8k x 248k-vocab row
        # in float32 is ~8 GB, the reply is a few hundred positions at most.
        token_loss = F.cross_entropy(shift_logits[row][valid].float(),
                                     targets[valid], reduction="none")
        sums.append(token_loss.sum())
        counts.append(valid.sum())
    return torch.stack(sums), torch.stack(counts).to(torch.long)


def reduce_weighted_loss(sums, counts, row_weights, total_weight, per_row):
    """One scalar loss from per-row CE sums/counts and a batch-wide divisor.

    per_row: sum(w_r * mean_r) / sum(w)     - each row counts by its weight.
    else:    sum(w_r * sum_r) / sum(w_r * n_r) - weighted token mean, which
    is exactly the old token mean when every weight is 1.
    """
    import torch

    if total_weight is None:
        if per_row:
            total_weight = row_weights.sum()
        else:
            total_weight = (row_weights * counts).sum()
    elif not torch.is_tensor(total_weight):
        total_weight = torch.tensor(float(total_weight),
                                    dtype=row_weights.dtype,
                                    device=row_weights.device)
    if per_row:
        means = sums / counts.clamp(min=1)
        return (means * row_weights).sum() / total_weight.clamp(min=1e-12)
    return (sums * row_weights).sum() / total_weight.clamp(min=1e-12)


def accum_weight_total(batches: list[dict], per_row: bool) -> float:
    """The denominator over all micro-batches of one optimizer step."""
    import torch

    # float32, not float64: MPS has no float64 (the smoke run is on MPS).
    total = 0.0
    for batch in batches:
        weights = batch["row_weight"].to(torch.float32)
        if per_row:
            total += float(weights.sum())
        else:
            counts = (batch["labels"][..., 1:] != IGNORE_INDEX).sum(dim=1)
            total += float((weights * counts.to(torch.float32)).sum())
    return max(total, 1e-12)


def to_dataset(examples: list[dict]):
    from datasets import Dataset
    return Dataset.from_list(examples)


def per_source_losses(model, examples: list[dict], batch_size: int,
                      collator) -> dict[str, dict]:
    """Token-weighted eval loss per ``source``, in one extra forward pass.

    Each example's loss is the mean over its supervised tokens, so weighting
    it by that count gives the source's true per-token loss.  No gradients and
    no backward pass; the model's training flag is restored.
    """
    import torch
    results: dict[str, dict] = {}
    if not examples:
        return results
    was_training = model.training
    model.eval()
    try:
        for source in dict.fromkeys(e.get("source", "?") for e in examples):
            indexes = [i for i, e in enumerate(examples)
                       if e.get("source", "?") == source]
            # Similar lengths per batch: less padding, same token-weighted loss.
            indexes.sort(key=lambda i: len(examples[i]["input_ids"]))
            total_loss, total_tokens, count = 0.0, 0, 0
            with torch.no_grad():
                for start in range(0, len(indexes), max(1, batch_size)):
                    batch = [examples[i] for i in
                             indexes[start:start + max(1, batch_size)]]
                    inputs = collator(batch)
                    inputs.pop("row_weight", None)  # eval stays a token mean
                    inputs = {key: value.to(model.device)
                              for key, value in inputs.items()}
                    tokens = int((inputs["labels"] != IGNORE_INDEX).sum())
                    loss = float(model(**inputs).loss)
                    total_loss += loss * tokens
                    total_tokens += tokens
                    count += len(batch)
            results[source] = {
                "loss": total_loss / total_tokens if total_tokens else None,
                "tokens": total_tokens, "n": count}
    finally:
        if was_training:
            model.train()
    return results


# -- monitoring: stdout tee, status, early gate, stops, probe ----------------
#
# The probe parsers below are copies of spike/eval_decisions.py
# (strip_thinking, first_label, executor_call).  They are copied, not
# imported, because the trainer is rsynced to the GPU box on its own and
# spike/ is not there; keep the two in step if the eval parsing changes.

class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def tee_stdout(path: Path):
    """Everything printed inside the block also goes to ``path``."""
    original = sys.stdout
    with path.open("a") as handle:
        sys.stdout = _Tee(original, handle)
        try:
            yield
        finally:
            sys.stdout = original


def strip_thinking(text: str) -> str:
    return text.rsplit("</think>", 1)[-1].strip()


def first_label(reply: str) -> str | None:
    matches = re.findall(r"set_target\(\s*\"([^\"]+)\"", reply)
    return matches[-1].strip().split("@")[0] if matches else None


def executor_call(reply: str) -> str | None:
    match = re.search(r"([a-z_]+)\(\s*\"?([^\")]*)\"?", reply)
    return f"{match.group(1)}({match.group(2).strip().lower()})" if match else None


def probe_answer(source: str, reply: str) -> str | None:
    reply = strip_thinking(reply)
    return first_label(reply) if source == "planner" else executor_call(reply)


def probe_correct(source: str, reply: str, target: str) -> bool:
    got = probe_answer(source, reply)
    return got is not None and got == probe_answer(source, target)


PROBE_SAMPLE = (("planner", 10), ("executor", 15), ("battle", 5))


def probe_selection(sources: list[str],
                    counts: tuple[tuple[str, int], ...] | None = PROBE_SAMPLE
                    ) -> list[tuple[str, int]]:
    """(source, val index) pairs for the probe.

    ``counts=None`` selects every row (``--probe-all``); otherwise up to
    ``count`` rows per source, spread evenly over that source's indexes.
    """
    if counts is None:
        return [(source, index) for index, source in enumerate(sources)]
    picked = []
    for source, count in counts:
        indexes = [i for i, label in enumerate(sources) if label == source]
        if not indexes:
            continue
        if len(indexes) > count and count > 1:
            indexes = [indexes[round(i * (len(indexes) - 1) / (count - 1))]
                       for i in range(count)]
        else:
            indexes = indexes[:count]
        picked += [(source, index) for index in indexes]
    return picked


def rising_patience(losses: list[float], patience: int) -> list[float] | None:
    """The last patience+1 losses when the last `patience` evals all rose.

    None otherwise: a fall anywhere in the window resets it.
    """
    patience = max(1, patience)
    if len(losses) < patience + 1:
        return None
    window = losses[-(patience + 1):]
    if all(window[i + 1] > window[i] for i in range(patience)):
        return window
    return None


def classify_source(messages: list[dict]) -> str:
    """planner / executor / battle from the prompt, when meta.jsonl is absent."""
    prompt = messages[0]["content"]
    if "You plan for an agent" in prompt:
        return "planner"
    if "Situation: battle" in prompt or "Enemy:" in prompt:
        return "battle"
    return "executor"


def split_sources(path: str, rows: list[list[dict]], meta_path: str,
                  split: str) -> list[str]:
    """Source label per row of one split: meta.jsonl, else the prompt.

    The mix builder writes meta.jsonl next to train.jsonl/val.jsonl with one
    line per row in file order and a ``split`` field, so filtering on it and
    keeping the order lines the labels up with the rows.
    """
    if not meta_path:
        candidate = Path(path).parent / "meta.jsonl"
        meta_path = str(candidate) if candidate.exists() else ""
    if meta_path:
        meta = [json.loads(line) for line in
                Path(meta_path).read_text().splitlines() if line.strip()]
        labels = [row["source"] for row in meta if row.get("split") == split]
        if len(labels) == len(rows):
            return labels
        print(f"warning: {meta_path} has {len(labels)} {split} sources for "
              f"{len(rows)} {split} rows; classifying from the prompt instead",
              flush=True)
    return [classify_source(messages) for messages in rows]


def val_sources(path: str, rows: list[list[dict]], meta_path: str) -> list[str]:
    """Source label per val row: meta.jsonl when available, else the prompt."""
    return split_sources(path, rows, meta_path, "val")


def val_slices(path: str, rows: list[list[dict]],
               meta_path: str) -> list[str | None]:
    """Optional slice label per val row from meta.jsonl (strategic, low_hp).

    None for rows outside a slice and for a mix with no slice field (every
    mix before v5), so the slice eval simply has nothing to report.
    """
    if not meta_path:
        candidate = Path(path).parent / "meta.jsonl"
        meta_path = str(candidate) if candidate.exists() else ""
    if not meta_path:
        return [None] * len(rows)
    meta = [json.loads(line) for line in
            Path(meta_path).read_text().splitlines() if line.strip()]
    labels = [row.get("slice") for row in meta if row.get("split") == "val"]
    if len(labels) != len(rows):
        print(f"warning: {meta_path} has {len(labels)} val slice labels for "
              f"{len(rows)} val rows; skipping the per-slice eval", flush=True)
        return [None] * len(rows)
    return labels


def signal_shares(examples: list[dict],
                  weights: dict[str, float],
                  per_row: bool) -> dict[str, float]:
    """Each source's share of the loss signal under the chosen settings.

    Token-mean mode: a row's signal is its weight times its supervised token
    count.  Per-row mode: a row's signal is just its weight.  Printed at
    startup so weights can be picked before a paid run.
    """
    totals: dict[str, float] = {}
    for example in examples:
        source = example.get("source", "?")
        weight = weights.get(source, 1.0)
        # Same target count as the loss denominator: shifted labels.
        tokens = sum(1 for label in example["labels"][1:]
                     if label != IGNORE_INDEX)
        totals[source] = totals.get(source, 0.0) + (
            weight if per_row else weight * tokens)
    total = sum(totals.values())
    return {source: value / total if total else 0.0
            for source, value in sorted(totals.items())}


def make_monitor(args, out: Path, model, tokenizer, val_messages,
                 val_sources_, train_stats, val_examples=None,
                 collator=None):
    """A TrainerCallback: metrics.jsonl, status.json, early gate, stops, probe."""
    from transformers import TrainerCallback
    import torch

    class _Monitor(TrainerCallback):
        def __init__(self):
            self.started = time.time()
            self.clock = time.time  # injectable, so the pace maths is testable
            self.losses: list[tuple[int, float]] = []
            self.evals: list[tuple[int, float]] = []
            self.best_eval = math.inf
            self.best_path: str | None = None
            self.aborted = False
            self.reason = ""
            self.gate_done = False
            self.first_step = 0  # global_step at train begin (> 0 on --resume)
            self.handle = (out / "metrics.jsonl").open("a")
            self.mean_tokens = (train_stats["tokens_total"]
                                / max(1, train_stats["examples"]))
            self.val_examples = val_examples or []
            self.collator = collator

        # -- small helpers ------------------------------------------------
        def elapsed(self) -> float:
            return self.clock() - self.started

        def eta(self, state) -> float | None:
            if not state.global_step or not state.max_steps:
                return None
            done = state.global_step - self.first_step
            if done <= 0:
                return None
            per_step = self.elapsed() / done
            return round(max(0.0, (state.max_steps - state.global_step)
                             * per_step), 1)

        def gpu_mem(self) -> float:
            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / 1e9, 2)
            return 0.0

        def status(self, state, name: str, reason: str = "") -> None:
            payload = {"state": name, "reason": reason,
                       "step": state.global_step,
                       "total_steps": state.max_steps,
                       "eta_s": self.eta(state),
                       "elapsed_s": round(self.elapsed(), 1),
                       "best_adapter": self.best_path}
            (out / "status.json").write_text(json.dumps(payload) + "\n")

        def metric(self, row: dict) -> None:
            self.handle.write(json.dumps(row) + "\n")
            self.handle.flush()

        def abort(self, control, state, reason: str) -> None:
            if self.aborted:
                return
            self.aborted, self.reason = True, reason
            control.should_training_stop = True
            self.status(state, "aborted", reason)
            print(f"ABORT: {reason}", flush=True)

        # -- trainer events -----------------------------------------------
        def on_train_begin(self, args, state, control, **kwargs):
            # On --resume the trainer state already holds the earlier evals:
            # keep the best-adapter bar and the rising-val window intact.
            self.evals = [(row.get("step"), float(row["eval_loss"]))
                          for row in state.log_history if "eval_loss" in row]
            if self.evals:
                self.best_eval = min(loss for _, loss in self.evals)
            self.gate_done = state.global_step >= self.args.early_gate_step
            self.first_step = state.global_step
            self.status(state, "running")
            # Step 0 is the base model (LoRA is zero-initialised), so this is
            # the before number.  A resumed run starts above 0 and skips it.
            if self.args.probe and self.args.probe_at_start \
                    and state.global_step == 0:
                self.probe(state)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if "loss" in logs:
                loss = float(logs["loss"])
                step = state.global_step
                self.losses.append((step, loss))
                grad_norm = logs.get("grad_norm")
                if not math.isfinite(loss):
                    self.abort(control, state,
                               f"non-finite loss {loss} at step {step}")
                    return
                if grad_norm is not None and not math.isfinite(float(grad_norm)):
                    self.abort(control, state,
                               f"non-finite grad_norm {grad_norm} at step {step}")
                    return
                every = max(1, self.args.metrics_every)
                if step % every == 0 or step == 1:
                    elapsed = self.elapsed()
                    tokens = ((step - self.first_step) * self.args.grad_accum
                              * self.args.batch_size * self.mean_tokens)
                    self.metric({
                        "step": step,
                        "epoch": round(float(logs.get("epoch", 0.0)), 3),
                        "loss": loss,
                        "lr": logs.get("learning_rate"),
                        "grad_norm": grad_norm,
                        "tokens_per_s": (round(tokens / elapsed, 1)
                                         if elapsed else None),
                        "elapsed_s": round(elapsed, 1),
                        "eta_s": self.eta(state),
                        "gpu_mem_gb": self.gpu_mem()})
                self.maybe_gate(control, state)
            if "eval_loss" in logs:
                value = float(logs["eval_loss"])
                self.evals.append((state.global_step, value))
                self.metric({"step": state.global_step, "eval_loss": value,
                             "elapsed_s": round(self.elapsed(), 1)})

        def maybe_gate(self, control, state):
            """The cheap smoke test: loss trend and projected cost at step 20."""
            if self.gate_done or state.global_step < self.args.early_gate_step:
                return
            self.gate_done = True
            first = [loss for step, loss in self.losses if step <= 10]
            second = [loss for step, loss in self.losses if 10 < step <= 20]
            if len(first) >= 2 and len(second) >= 2:
                before, after = statistics.mean(first), statistics.mean(second)
                if not after < before:
                    self.abort(control, state,
                               f"early gate: mean loss steps 11-20 "
                               f"({after:.4f}) is not below steps 1-10 "
                               f"({before:.4f})")
                    return
                print(f"early gate: loss {before:.4f} (1-10) -> {after:.4f} "
                      f"(11-20)", flush=True)
            else:
                print(f"early gate: only {len(first)}/{len(second)} logged "
                      "losses in the two windows; skipping the trend check",
                      flush=True)
            if self.args.max_hours > 0 and state.max_steps:
                projected = (self.elapsed() / max(1, state.global_step)
                             * state.max_steps / 3600)
                if projected > self.args.max_hours:
                    self.abort(control, state,
                               f"early gate: projected {projected:.2f} h "
                               f"exceeds --max-hours {self.args.max_hours}")

        def on_step_end(self, args, state, control, **kwargs):
            self.status(state, "running")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics or "eval_loss" not in metrics:
                return
            value = float(metrics["eval_loss"])
            if value < self.best_eval:
                self.best_eval = value
                path = out / "best_adapter"
                self.model.save_pretrained(str(path))
                self.best_path = str(path)
                print(f"best adapter (val loss {value:.4f}) -> {path}",
                      flush=True)
            self.source_eval(state, metrics)
            window = rising_patience([loss for _, loss in self.evals],
                                     self.args.val_patience)
            if window is not None:
                self.abort(control, state,
                           f"val loss rose for {max(1, self.args.val_patience)} "
                           "consecutive evals: "
                           + ", ".join(f"{loss:.4f}" for loss in window))

        def source_eval(self, state, metrics) -> None:
            """Per-source val loss from one extra forward pass (no backward).

            Each slice recorded on the val rows (``slice``: strategic battle
            rows, low-HP planner rows) also gets a loss, logged as
            ``eval_<source>_<slice>_loss``. ``eval_loss`` itself is untouched:
            this writes a separate metrics.jsonl row, so patience and the best
            adapter still key on the Trainer's own number.
            """
            if not self.val_examples or self.collator is None:
                return
            began = self.clock()
            batch_size = max(1, self.args.batch_size)
            results = per_source_losses(self.model, self.val_examples,
                                        batch_size, self.collator)
            slices: dict[str, dict] = {}
            for name in sorted({example.get("slice")
                                for example in self.val_examples
                                if example.get("slice")}):
                subset = [example for example in self.val_examples
                          if example.get("slice") == name]
                for source, info in per_source_losses(
                        self.model, subset, batch_size,
                        self.collator).items():
                    slices[f"{source}_{name}"] = info
            seconds = self.clock() - began
            row = {"step": state.global_step,
                   "source_eval_s": round(seconds, 1)}
            if "eval_runtime" in metrics:
                runtime = float(metrics["eval_runtime"])
                row["eval_runtime_s"] = round(runtime, 1)
                row["source_eval_overhead"] = round(
                    seconds / runtime, 3) if runtime > 0 else None
            for group, info in {**results, **slices}.items():
                row[f"eval_{group}_loss"] = (
                    round(info["loss"], 6) if info["loss"] is not None else None)
                row[f"eval_{group}_tokens"] = info["tokens"]
                row[f"eval_{group}_n"] = info["n"]
            self.metric(row)
            parts = [f"{group} {info['loss']:.4f} ({info['n']} rows)"
                     if info["loss"] is not None else f"{group} -"
                     for group, info in results.items()]
            print("per-source val: " + ", ".join(parts)
                  + f"  [{seconds:.1f} s]", flush=True)
            if slices:
                print("per-slice val: " + ", ".join(
                    f"{group} {info['loss']:.4f} ({info['n']} rows)"
                    if info["loss"] is not None else f"{group} -"
                    for group, info in slices.items()), flush=True)

        def on_epoch_end(self, args, state, control, **kwargs):
            epoch = int(round(state.epoch or 0))
            path = out / f"epoch-{epoch}"
            self.model.save_pretrained(str(path))
            print(f"epoch {epoch} adapter -> {path}", flush=True)
            if self.args.probe:
                self.probe(state)

        def on_train_end(self, args, state, control, **kwargs):
            self.status(state, "aborted" if self.aborted else "done",
                        self.reason)
            self.handle.close()

        # -- behaviour probe ----------------------------------------------
        def probe(self, state):
            was_training = self.model.training
            old_side = tokenizer.padding_side
            self.model.eval()
            tokenizer.padding_side = "left"
            picked = probe_selection(
                val_sources_, None if self.args.probe_all else PROBE_SAMPLE)
            batch_size = max(1, self.args.probe_batch_size)
            results: dict[str, list[bool]] = {}
            replies = (out / "probe_replies.jsonl").open("a")
            try:
                for source in ("planner", "executor", "battle"):
                    batch = [(index, val_messages[index])
                             for label, index in picked if label == source]
                    if not batch:
                        continue
                    limit = (self.args.probe_planner_tokens
                             if source == "planner"
                             else self.args.probe_tokens)
                    hits: list[bool] = []
                    for start in range(0, len(batch), batch_size):
                        chunk = batch[start:start + batch_size]
                        prompts = [tokenizer.apply_chat_template(
                            messages[:-1], add_generation_prompt=True,
                            tokenize=False, enable_thinking=False)
                            for _, messages in chunk]
                        encoded = tokenizer(prompts, return_tensors="pt",
                                            padding=True,
                                            add_special_tokens=False)
                        encoded = {key: value.to(self.model.device)
                                   for key, value in encoded.items()}
                        with torch.no_grad():
                            output = self.model.generate(
                                **encoded, max_new_tokens=limit,
                                do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
                        new_ids = output[:, encoded["input_ids"].shape[1]:]
                        for (index, messages), ids in zip(chunk, new_ids):
                            raw = tokenizer.decode(ids,
                                                   skip_special_tokens=True)
                            target = messages[-1]["content"]
                            answer = probe_answer(source, raw)
                            correct = probe_correct(source, raw, target)
                            hits.append(correct)
                            replies.write(json.dumps({
                                "step": state.global_step,
                                "epoch": round(float(state.epoch or 0), 2),
                                "source": source,
                                "index": index,
                                "target": target,
                                "reply": raw,
                                "answer": answer,
                                "correct": correct}) + "\n")
                        replies.flush()
                    results[source] = hits
            finally:
                replies.close()
                tokenizer.padding_side = old_side
                if was_training:
                    self.model.train()
            row = {"step": state.global_step,
                   "epoch": round(float(state.epoch or 0), 2)}
            for source, hits in results.items():
                row[f"{source}_match"] = round(sum(hits) / len(hits), 3)
                row[f"{source}_n"] = len(hits)
            everything = [hit for hits in results.values() for hit in hits]
            if everything:
                row["overall_match"] = round(
                    sum(everything) / len(everything), 3)
                row["overall_n"] = len(everything)
            with (out / "probe.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print("probe: " + ", ".join(
                f"{source} {sum(hits)}/{len(hits)}"
                for source, hits in results.items()), flush=True)

    monitor = _Monitor()
    monitor.args = args
    monitor.model = model
    return monitor


def make_time_saver(minutes: float, clock=time.time):
    """A TrainerCallback that asks for a checkpoint every ``minutes``.

    The checkpoint is the standard HF one (adapter, optimizer, scheduler,
    RNG and trainer state), so ``--resume`` picks it up exactly.  ``clock``
    is injectable so the trigger can be tested without waiting.
    """
    from transformers import TrainerCallback

    class _TimeSaver(TrainerCallback):
        def __init__(self):
            self.interval = max(0.0, minutes) * 60.0
            self.last = clock()

        def on_step_end(self, args, state, control, **kwargs):
            now = clock()
            if self.interval > 0 and now - self.last >= self.interval:
                control.should_save = True
                self.last = now

        def on_save(self, args, state, control, **kwargs):
            self.last = clock()

    return _TimeSaver()


# -- trainer ----------------------------------------------------------------

def _accepted(cls, values: dict) -> dict:
    """Drop keys the installed library version does not have."""
    fields = set(getattr(cls, "__dataclass_fields__", {}))
    return {key: value for key, value in values.items() if key in fields}


def training_values(args, out: Path, has_val: bool, dtype) -> dict:
    import torch
    bf16 = dtype == torch.bfloat16
    fp16 = dtype == torch.float16
    return {
        "output_dir": str(out),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "lr_scheduler_type": args.lr_scheduler,
        "logging_steps": args.logging_steps,
        "eval_strategy": "steps" if has_val else "no",
        "evaluation_strategy": "steps" if has_val else "no",  # older TRL
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "bf16": bf16,
        "fp16": fp16,
        "gradient_checkpointing": not args.no_grad_checkpointing,
        "seed": args.seed,
        "data_seed": args.seed,
        "report_to": [],
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "logging_first_step": True,
        "disable_tqdm": False,
        # TRL truncates to this; keep it at the token cap the data was
        # prepared for, or long prompts would be silently cut.
        "max_length": args.max_seq_len,
    }


class WeightedLossMixin:
    """Per-row / per-source weighted loss on top of transformers' Trainer.

    How gradient accumulation works in this stack (transformers 5.27, trl
    1.20, read in the installed sources): ``Trainer.get_batch_samples``
    fetches ``gradient_accumulation_steps`` micro-batches up front and
    computes ``num_items_in_batch`` = reply tokens over *all* of them
    (``labels[..., 1:] != -100``).  It is passed to ``training_step`` ->
    ``compute_loss``, and because the model accepts loss kwargs (or a
    ``compute_loss_func`` is set) ``training_step`` does *not* divide the
    loss by the accumulation steps: the model's ``ForCausalLMLoss`` already
    divided the summed CE by ``num_items_in_batch``.  So the default path
    normalises exactly once, over the whole accumulated batch.

    A weighted loss needs a different denominator (sum of weights in per-row
    mode, sum of weight x tokens otherwise), which ``num_items_in_batch``
    does not carry.  ``get_batch_samples`` below computes it from the same
    micro-batches, so the denominator spans the effective batch exactly like
    the default path.  Each micro-batch loss is already divided by it, so
    ``loss_is_scaled_for_ga`` is set True and ``training_step`` must not
    divide again (that would double-normalise).  This is exact on one
    process; with DDP each rank would see only its own share.

    Unsloth (CUDA only, not installed on the dev machine) patches the model's loss
    function (fused CE); it does not replace ``Trainer.compute_loss``, so
    this override still runs.  The weighted path computes CE from
    ``outputs.logits`` itself (same shift and ignore index as
    ``ForCausalLMLoss``), bypassing the fused kernel; the default path
    delegates to ``super().compute_loss`` and keeps Unsloth's fast loss.
    """

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch_samples, num_items_in_batch = super().get_batch_samples(
            epoch_iterator, num_batches, device)
        if getattr(self, "_weighted_loss", False) and batch_samples:
            self._accum_weight_total = accum_weight_total(
                batch_samples, self._loss_per_row)
        return batch_samples, num_items_in_batch

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        row_weight = inputs.pop("row_weight", None)
        if not getattr(self, "_weighted_loss", False) or row_weight is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch)
        # The model gets no labels: with labels Unsloth computes its own fused
        # loss and may return no logits; without them it returns the logits.
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = getattr(outputs, "logits", None)
        if logits is None or logits.shape[1] < labels.shape[1]:
            raise RuntimeError(
                "the weighted loss needs full logits; this backend returned "
                f"{None if logits is None else tuple(logits.shape)} for "
                f"{tuple(labels.shape)} labels (use --backend trl)")
        sums, counts = per_row_token_stats(logits, labels)
        if model.training:
            loss = reduce_weighted_loss(
                sums, counts, row_weight,
                getattr(self, "_accum_weight_total", None), self._loss_per_row)
        else:
            # Eval stays the plain token mean, so per-source and eval losses
            # remain comparable with runs that used no weighting.
            loss = sums.sum() / counts.sum().clamp(min=1)
        return (loss, outputs) if return_outputs else loss


def make_trainer(args, model, tokenizer, train_ds, val_ds, collator, out: Path,
                 dtype):
    """TRL SFTTrainer when the installed version accepts a pre-tokenized
    dataset with a custom collator; plain transformers Trainer otherwise."""
    values = training_values(args, out, val_ds is not None, dtype)
    trainer = None
    try:
        import inspect
        from trl import SFTConfig, SFTTrainer

        class WeightedSFTTrainer(WeightedLossMixin, SFTTrainer):
            pass

        config = SFTConfig(**_accepted(SFTConfig, values))
        signature = inspect.signature(SFTTrainer.__init__).parameters
        kwargs = {"model": model, "args": config,
                  "train_dataset": train_ds, "eval_dataset": val_ds,
                  "data_collator": collator}
        if "processing_class" in signature:
            kwargs["processing_class"] = tokenizer
        elif "tokenizer" in signature:
            kwargs["tokenizer"] = tokenizer
        if "dataset_text_field" in signature:
            kwargs["dataset_text_field"] = None
        print("trainer: TRL SFTTrainer", flush=True)
        trainer = WeightedSFTTrainer(**kwargs)
    except Exception as exc:  # noqa: BLE001 - fall back, but say why
        print(f"TRL SFTTrainer unavailable ({str(exc).splitlines()[0][:200]}); "
              "using transformers Trainer", flush=True)
    if trainer is None:
        from transformers import Trainer, TrainingArguments

        class WeightedTrainer(WeightedLossMixin, Trainer):
            pass

        config = TrainingArguments(**_accepted(TrainingArguments, values))
        print("trainer: transformers Trainer", flush=True)
        trainer = WeightedTrainer(model=model, args=config,
                                  train_dataset=train_ds, eval_dataset=val_ds,
                                  data_collator=collator)
    trainer._loss_per_row = args.loss_per_row
    trainer._weighted_loss = (args.loss_per_row
                              or any(weight != 1.0
                                     for weight in args.source_weights.values()))
    if trainer._weighted_loss:
        # The loss is already normalised over the accumulated batch.
        trainer.loss_is_scaled_for_ga = True
    return trainer


# -- run record -------------------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions() -> dict:
    versions = {"python": sys.version.split()[0],
                "platform": platform.platform()}
    for name in ("torch", "transformers", "peft", "trl", "datasets",
                 "accelerate", "unsloth", "unsloth_zoo", "safetensors",
                 "huggingface_hub"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:  # noqa: BLE001 - optional
            versions[name] = None
    try:
        import torch
        if torch.cuda.is_available():
            versions["gpu"] = torch.cuda.get_device_name(0)
            versions["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    return versions


def git_commit() -> str | None:
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_record(out: Path, args, backend: str, stats: dict,
                 data_record: dict, trainer, started: float,
                 monitored: bool = False) -> None:
    history = getattr(getattr(trainer, "state", None), "log_history", [])
    eval_losses = [(row.get("step"), row["eval_loss"]) for row in history
                   if "eval_loss" in row]
    train_losses = [row["loss"] for row in history if "loss" in row]
    record = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 1),
        "git_commit": git_commit(),
        "backend": backend,
        "args": vars(args),
        "data": data_record,
        "tokens": stats,
        "libraries": library_versions(),
        "final": {
            "train_loss_last": train_losses[-1] if train_losses else None,
            "train_loss_mean_last_10": (
                round(statistics.mean(train_losses[-10:]), 5)
                if train_losses else None),
            "eval_loss_last": eval_losses[-1][1] if eval_losses else None,
            "eval_losses": eval_losses,
        },
    }
    (out / "run_config.json").write_text(json.dumps(record, indent=2) + "\n")
    # With --monitor, metrics.jsonl is written live by the callback; keep the
    # Trainer's own history separately instead of overwriting it.
    history_name = "history.jsonl" if monitored else "metrics.jsonl"
    with (out / history_name).open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {out / 'run_config.json'} and {out / history_name}",
          flush=True)
    if eval_losses:
        print("eval loss:", ", ".join(f"step {step} {loss:.4f}"
                                     for step, loss in eval_losses),
              flush=True)


# -- main -------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.probe_all or args.probe_at_start:
        args.probe = True
    if args.probe:
        args.monitor = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.monitor:
        # Everything printed also lands in train.log, next to the adapter.
        with tee_stdout(out / "train.log"):
            return _run(args, out)
    return _run(args, out)


def _run(args, out: Path) -> int:
    started = time.time()

    if args.backend == "unsloth" and not _cuda_available():
        print("unsloth needs CUDA; falling back to the TRL/PEFT path",
              flush=True)
        args.backend = "trl"

    # Tokenizer first, with the plain HF class: the same one the server uses.
    from transformers import AutoTokenizer, set_seed
    set_seed(args.seed)  # LoRA init draws from torch's RNG before Trainer exists
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_chat(args.train)
    max_len = resolve_max_len(args.max_seq_len, rows, tokenizer,
                              args.enable_thinking)
    args.max_seq_len = max_len
    if args.val:
        train_rows, val_rows = rows, read_chat(args.val)
        # meta.jsonl next to --train, in file order, filtered to its split.
        train_sources_ = split_sources(args.train, train_rows, "", "train")
    else:
        train_rows, val_rows = split_holdout(rows, args.val_fraction)
        # The holdout splits rows, so meta.jsonl order no longer lines up.
        train_sources_ = [classify_source(messages) for messages in train_rows]
    sources = (val_sources(args.val or args.train, val_rows, args.val_meta)
               if args.monitor and val_rows else [])
    slices = (val_slices(args.val or args.train, val_rows, args.val_meta)
              if args.monitor and val_rows else [])
    train_examples, train_skipped, train_stats = prepare(
        tokenizer, train_rows, max_len, args.enable_thinking,
        sources=train_sources_)
    val_examples, val_skipped, val_stats = prepare(
        tokenizer, val_rows, max_len, args.enable_thinking,
        sources=sources or None, slices=slices or None)
    weights = args.source_weights
    for example in train_examples:
        example["weight"] = weights.get(example.get("source", "?"), 1.0)
    weighted = args.loss_per_row or any(weight != 1.0
                                       for weight in weights.values())
    shares = signal_shares(train_examples, weights, args.loss_per_row)
    print("loss: " + ("per-row mean" if args.loss_per_row else "token mean")
          + (" (weights " + ", ".join(f"{source}={weight:g}"
                                     for source, weight in
                                     sorted(weights.items())) + ")"
             if weights else "")
          + "; signal share " + " / ".join(
              f"{source} {share:.1%}" for source, share in shares.items()),
          flush=True)
    print(f"max_seq_len {max_len}: train {len(train_examples)} examples "
          f"({train_skipped} over length), median {train_stats['tokens_p50']} "
          f"tokens, p95 {train_stats['tokens_p95']}, max "
          f"{train_stats['tokens_max']}; val {len(val_examples)} "
          f"({val_skipped} over length)", flush=True)
    if not train_examples:
        raise SystemExit("no training examples fit --max-seq-len")
    data_record = {
        "train": {"path": str(Path(args.train).resolve()),
                  "sha256": sha256(Path(args.train)),
                  "examples_used": len(train_examples),
                  "skipped_over_length": train_skipped},
        "val": None if not args.val else {"path": str(Path(args.val).resolve()),
                                         "sha256": sha256(Path(args.val)),
                                         "examples_used": len(val_examples),
                                         "skipped_over_length": val_skipped},
        "holdout_fraction": None if args.val else args.val_fraction,
        "stats": {"train": train_stats, "val": val_stats},
    }

    monitor = None
    if args.monitor:
        # --eval-every is the documented knob; keep --eval-steps as the
        # trainer-level override for runs without --monitor.
        args.eval_steps = args.eval_every
    model, backend = load_model(args)
    collator = make_collator(tokenizer.pad_token_id, weighted=weighted)
    trainer = make_trainer(
        args, model, tokenizer, to_dataset(train_examples),
        to_dataset(val_examples) if val_examples else None, collator, out,
        resolve_dtype(args.dtype))
    if args.monitor:
        monitor = make_monitor(args, out, model, tokenizer, val_rows, sources,
                               train_stats, val_examples=val_examples,
                               collator=collator)
        trainer.add_callback(monitor)
    if args.save_every_min > 0:
        trainer.add_callback(make_time_saver(args.save_every_min))
        print(f"time-based checkpoints every {args.save_every_min:g} min",
              flush=True)
    trainer.train(resume_from_checkpoint=args.resume or None)
    if not args.no_save:
        model.save_pretrained(str(out))
        print(f"adapter saved to {out}", flush=True)
    write_record(out, args, backend, {"train": train_stats, "val": val_stats},
                 data_record, trainer, started, monitored=monitor is not None)
    if monitor is not None and monitor.aborted:
        print(f"ABORT: {monitor.reason}", flush=True)
        return 3
    return 0


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    raise SystemExit(main())
