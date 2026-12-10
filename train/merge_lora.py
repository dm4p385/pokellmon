"""Merge a LoRA adapter into the base weights, for a server that cannot load
LoRA (the fallback if vLLM's LoRA path fails on the T4).

    python train/merge_lora.py --adapter runs/v1 --out merged/v1 [--dtype float16]

Loads the base model named in the adapter's adapter_config.json (or --model),
applies the adapter, merges it (``merge_and_unload``) and saves the full model
plus the tokenizer in safetensors. The result is served exactly like the base
model (``--model <out>``), so the eval setup stays the same apart from the
weights. Needs about 2x the model size in CPU RAM, or a GPU with the model's
size free.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers
from peft import PeftModel

CAUSAL_CLASSES = ("AutoModelForCausalLM", "AutoModelForImageTextToText")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", help="base model (default: the adapter's own)")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    args = ap.parse_args()
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    base = args.model or config["base_model_name_or_path"]
    dtype = getattr(torch, args.dtype)
    model, last_error = None, None
    for name in CAUSAL_CLASSES:  # the 9B is a unified vision-language checkpoint
        try:
            model = getattr(transformers, name).from_pretrained(
                base, torch_dtype=dtype, device_map="auto")
            break
        except (ValueError, KeyError) as exc:
            last_error = exc
    if model is None:
        raise SystemExit(f"could not load {base}: {last_error}")
    merged = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    for name in ("AutoTokenizer", "AutoProcessor"):
        try:
            getattr(transformers, name).from_pretrained(base).save_pretrained(args.out)
        except Exception:  # noqa: BLE001 - the processor is optional for text serving
            if name == "AutoTokenizer":
                raise
    print(f"merged {args.adapter} into {base} -> {args.out} ({args.dtype})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
