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
``metrics.jsonl`` (the trainer's loss history).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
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
    optim.add_argument("--seed", type=int, default=42)
    run = parser.add_argument_group("run")
    run.add_argument("--out", required=True,
                     help="folder for the adapter and the run record")
    run.add_argument("--backend", choices=("auto", "unsloth", "trl"),
                     default="auto")
    run.add_argument("--logging-steps", type=int, default=5)
    run.add_argument("--eval-steps", type=int, default=50)
    run.add_argument("--save-steps", type=int, default=100)
    run.add_argument("--resume", action="store_true",
                     help="resume from the last checkpoint in --out")
    run.add_argument("--no-save", action="store_true",
                     help="do not write the adapter (smoke tests)")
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
            enable_thinking: bool) -> tuple[list[dict], int, dict]:
    """Encode rows; return (examples, skipped over-length, token stats)."""
    examples, skipped = [], 0
    prompt_lens, reply_lens = [], []
    for messages in rows:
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

def make_collator(pad_id: int):
    """Pad a batch to its longest example; padding never contributes to loss."""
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
        return {"input_ids": input_ids, "attention_mask": attention,
                "labels": labels}

    return collate


def to_dataset(examples: list[dict]):
    from datasets import Dataset
    return Dataset.from_list(examples)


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


def make_trainer(args, model, tokenizer, train_ds, val_ds, collator, out: Path,
                 dtype):
    """TRL SFTTrainer when the installed version accepts a pre-tokenized
    dataset with a custom collator; plain transformers Trainer otherwise."""
    values = training_values(args, out, val_ds is not None, dtype)
    try:
        import inspect
        from trl import SFTConfig, SFTTrainer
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
        return SFTTrainer(**kwargs)
    except Exception as exc:  # noqa: BLE001 - fall back, but say why
        print(f"TRL SFTTrainer unavailable ({str(exc).splitlines()[0][:200]}); "
              "using transformers Trainer", flush=True)
    from transformers import Trainer, TrainingArguments
    config = TrainingArguments(**_accepted(TrainingArguments, values))
    print("trainer: transformers Trainer", flush=True)
    return Trainer(model=model, args=config, train_dataset=train_ds,
                   eval_dataset=val_ds, data_collator=collator)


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
                 data_record: dict, trainer, started: float) -> None:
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
    with (out / "metrics.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {out / 'run_config.json'} and {out / 'metrics.jsonl'}",
          flush=True)
    if eval_losses:
        print("eval loss:", ", ".join(f"step {step} {loss:.4f}"
                                     for step, loss in eval_losses),
              flush=True)


# -- main -------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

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
    else:
        train_rows, val_rows = split_holdout(rows, args.val_fraction)
    train_examples, train_skipped, train_stats = prepare(
        tokenizer, train_rows, max_len, args.enable_thinking)
    val_examples, val_skipped, val_stats = prepare(
        tokenizer, val_rows, max_len, args.enable_thinking)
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

    model, backend = load_model(args)
    collator = make_collator(tokenizer.pad_token_id)
    trainer = make_trainer(
        args, model, tokenizer, to_dataset(train_examples),
        to_dataset(val_examples) if val_examples else None, collator, out,
        resolve_dtype(args.dtype))
    trainer.train(resume_from_checkpoint=args.resume or None)
    if not args.no_save:
        model.save_pretrained(str(out))
        print(f"adapter saved to {out}", flush=True)
    write_record(out, args, backend, {"train": train_stats, "val": val_stats},
                 data_record, trainer, started)
    return 0


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    raise SystemExit(main())
