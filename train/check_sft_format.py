"""PASS/FAIL checks for the SFT data path, template and LoRA targets (CPU).

Run in the project venv (no GPU, no 9B weights: only the Qwen3.5-9B
tokenizer/config are read from the HF cache, and a tiny random Qwen3.5 text
model of the same architecture is built in-process):

    .venv/bin/python3.14 train/check_sft_format.py
    SFT_MIX_DIR=states/sft/mix/v5 .venv/bin/python3.14 train/check_sft_format.py

Checks
1. Label masking: loss is on the assistant answer (plus end-of-turn) only.
2. Template match with serving: the prompt the trainer sees is byte-identical
   to apply_chat_template(..., add_generation_prompt=True,
   enable_thinking=False), the vLLM serving prefix.
3. Lengths: per-source distribution, rows over 4096, and whether a truncation
   could ever cut an answer (the trainer skips, it never truncates).
4. One CPU step: 2 LoRA optimisation steps on the tiny model; the loss is
   finite and the saved adapter has language-model layers only.
5. Checkpoint + resume: 4 steps with a save, then --resume to step 6; the
   checkpoint is complete and the loss history continues (no step-0 restart).
6. Time-based save: --save-every-min triggers after M minutes, once.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "scratch" / "hf"))
sys.path.insert(0, str(Path(__file__).parent))

import sft_lora  # noqa: E402

# The mix to check: SFT_MIX_DIR (relative to the repo root), default mix v3.
DATA = ROOT / (os.environ.get("SFT_MIX_DIR") or "states/sft/mix/v3")
MODEL = "Qwen/Qwen3.5-9B"
MAX_LEN = 4096
SOURCES = ("planner", "executor", "battle", "decode")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj"]
PER_SOURCE = 20

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""),
          flush=True)
    if not ok:
        failures.append(name)
    return ok


def load_rows() -> tuple[list[dict], list[str]]:
    def lines(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text().splitlines()
                if line.strip()]
    meta = lines(DATA / "meta.jsonl")
    rows = lines(DATA / "train.jsonl") + lines(DATA / "val.jsonl")
    if len(meta) != len(rows):
        raise SystemExit(f"meta.jsonl has {len(meta)} rows for {len(rows)} data "
                         "rows; expected them aligned 1:1")
    return rows, [row["source"] for row in meta]


def spread(indexes: list[int], count: int) -> list[int]:
    """Deterministic, evenly spread selection from a list of indexes."""
    if len(indexes) <= count:
        return indexes
    return [indexes[round(i * (len(indexes) - 1) / (count - 1))]
            for i in range(count)]


def supervised_span(labels: list[int]) -> int:
    prompt_len = 0
    while prompt_len < len(labels) and labels[prompt_len] == sft_lora.IGNORE_INDEX:
        prompt_len += 1
    return prompt_len


# -- 1. masking -------------------------------------------------------------

def check_masking(tokenizer, rows, sources) -> None:
    print("\n== 1. label masking ==")
    all_ok = True
    for source in SOURCES:
        indexes = spread([i for i, label in enumerate(sources)
                          if label == source], PER_SOURCE)
        prompt_lens, supervised_lens = [], []
        for index in indexes:
            messages = rows[index]["messages"]
            example = sft_lora.encode_example(tokenizer, messages, 10**9,
                                              enable_thinking=False)
            labels = example["labels"]
            prompt_len = supervised_span(labels)
            all_ok &= all(label == sft_lora.IGNORE_INDEX
                          for label in labels[:prompt_len])
            all_ok &= all(label != sft_lora.IGNORE_INDEX
                          for label in labels[prompt_len:])
            answer = messages[-1]["content"].strip()
            decoded = tokenizer.decode(
                [token for token, label in zip(example["input_ids"], labels)
                 if label != sft_lora.IGNORE_INDEX],
                skip_special_tokens=True).strip()
            all_ok &= decoded == answer
            prompt_lens.append(prompt_len)
            supervised_lens.append(len(labels) - prompt_len)
        check(f"masking {source} ({len(indexes)} rows)", all_ok,
              f"prompt tokens p50/p95 {sft_lora._pct(prompt_lens, 50)}/"
              f"{sft_lora._pct(prompt_lens, 95)}, supervised p50/p95 "
              f"{sft_lora._pct(supervised_lens, 50)}/"
              f"{sft_lora._pct(supervised_lens, 95)}")

    # One decoded example, token by token at the boundary.
    index = next(i for i, label in enumerate(sources) if label == "planner")
    messages = rows[index]["messages"]
    example = sft_lora.encode_example(tokenizer, messages, 10**9,
                                      enable_thinking=False)
    ids, labels = example["input_ids"], example["labels"]
    prompt_len = supervised_span(labels)
    print(f"\nmasking example: planner row {index}, {len(ids)} tokens, "
          f"{prompt_len} masked, {len(ids) - prompt_len} supervised")
    print("  boundary (last 6 masked tokens):")
    for token in ids[max(0, prompt_len - 6):prompt_len]:
        print(f"    MASK  {token:>6}  {tokenizer.decode([token])!r}")
    print("  supervised tokens (all of them):")
    for position, (token, label) in enumerate(zip(ids, labels)):
        if label != sft_lora.IGNORE_INDEX:
            print(f"    LOSS  {position:>5}  {token:>6}  "
                  f"{tokenizer.decode([token])!r}")
    print(f"  supervised region decodes to: "
          f"{tokenizer.decode([t for t, l in zip(ids, labels) if l != -100], skip_special_tokens=True)!r}")
    print(f"  assistant answer was:         {messages[-1]['content']!r}")


# -- 2. template match with serving ------------------------------------------

def check_template(tokenizer, rows, sources) -> None:
    print("\n== 2. template match with serving ==")
    mismatches, no_think_block = 0, 0
    checked = 0
    for source in SOURCES:
        indexes = spread([i for i, label in enumerate(sources)
                          if label == source], PER_SOURCE)
        for index in indexes:
            messages = rows[index]["messages"]
            prompt, full = sft_lora.chat_texts(tokenizer, messages,
                                              enable_thinking=False)
            serving = tokenizer.apply_chat_template(
                messages[:-1], add_generation_prompt=True, tokenize=False,
                enable_thinking=False)
            checked += 1
            mismatches += prompt != serving
            no_think_block += "</think>" not in prompt
            # The full render must start with the serving prefix, or the
            # prompt-token count used for masking would be wrong.
            mismatches += not full.startswith(prompt)
    check(f"prompt is byte-identical to the serving template "
          f"({checked} rows, enable_thinking=False)", mismatches == 0,
          f"{mismatches} mismatches")
    check("prompt carries the empty <think> block the server renders",
          no_think_block == 0, f"{no_think_block} rows without it")


# -- 3. lengths -------------------------------------------------------------

def check_lengths(tokenizer, rows, sources) -> None:
    print("\n== 3. token lengths ==")
    over_rows = []
    for source in SOURCES:
        lengths, prompts, replies = [], [], []
        for index, label in enumerate(sources):
            if label != source:
                continue
            messages = rows[index]["messages"]
            prompt, full = sft_lora.chat_texts(tokenizer, messages,
                                              enable_thinking=False)
            total = len(tokenizer(full, add_special_tokens=False)["input_ids"])
            prompt_len = len(tokenizer(prompt,
                                       add_special_tokens=False)["input_ids"])
            lengths.append(total)
            prompts.append(prompt_len)
            replies.append(total - prompt_len)
            if total > MAX_LEN:
                over_rows.append((source, index, total, prompt_len))
        if not lengths:
            continue
        print(f"  {source:9} n={len(lengths):4}  p50={sft_lora._pct(lengths, 50):5} "
              f"p95={sft_lora._pct(lengths, 95):5} max={max(lengths):5}  "
              f"prompt p95={sft_lora._pct(prompts, 95):5}  "
              f"reply p95={sft_lora._pct(replies, 95):4}  "
              f">{MAX_LEN}: {sum(1 for value in lengths if value > MAX_LEN)}")
    skipped_ok = True
    cuts = []
    for source, index, total, prompt_len in over_rows:
        example = sft_lora.encode_example(tokenizer, rows[index]["messages"],
                                          MAX_LEN, enable_thinking=False)
        skipped_ok &= example is None  # skipped, never truncated
        if prompt_len >= MAX_LEN:
            cuts.append(f"{source} row {index}: the whole answer "
                        "(prompt alone exceeds the cap)")
        else:
            cuts.append(f"{source} row {index}: the last {total - MAX_LEN} "
                        f"answer tokens (answer starts at {prompt_len})")
    check(f"rows over {MAX_LEN} are skipped, never truncated", skipped_ok,
          f"{len(over_rows)} rows over the cap"
          + ("; truncation would cut: " + "; ".join(cuts) if cuts else ""))


# -- 4. one CPU step --------------------------------------------------------

def tiny_model(tokenizer, directory: Path):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=4096)
    model = Qwen3_5ForCausalLM(config)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return model


def check_cpu_step(tokenizer, rows, sources) -> None:
    print("\n== 4. two CPU optimisation steps on a tiny Qwen3.5 text model ==")
    work = Path(tempfile.mkdtemp(prefix="sft-format-check-"))
    try:
        tiny_model(tokenizer, work / "tiny")
        # Battle rows are the shortest, so two CPU steps stay quick.
        indexes = [i for i, label in enumerate(sources) if label == "battle"][:4]
        subset = work / "subset.jsonl"
        with subset.open("w") as handle:
            for index in indexes:
                handle.write(json.dumps(rows[index]) + "\n")
        out = work / "run"
        code = sft_lora.main([
            "--train", str(subset), "--model", str(work / "tiny"),
            "--max-seq-len", "2048", "--max-steps", "2",
            "--batch-size", "1", "--grad-accum", "1", "--lr", "1e-3",
            "--lora-r", "4", "--lora-alpha", "8",
            "--target-modules", ",".join(TARGETS),
            "--dtype", "fp32", "--no-grad-checkpointing",
            "--logging-steps", "1", "--save-steps", "2",
            "--out", str(out), "--backend", "trl"])
        history = [json.loads(line) for line in
                   (out / "metrics.jsonl").read_text().splitlines()
                   if line.strip()]
        losses = [row["loss"] for row in history if "loss" in row]
        check("2 steps ran and the loss is finite", code == 0 and len(losses) >= 2
              and all(math.isfinite(loss) for loss in losses),
              f"exit {code}, losses {[round(loss, 4) for loss in losses]}")

        from safetensors.torch import load_file
        keys = list(load_file(str(out / "adapter_model.safetensors")).keys())
        bad = [key for key in keys
               if "visual" in key or "mtp" in key or "linear_attn" in key]
        modules = {key.split(".lora_")[0].split(".")[-1] for key in keys
                   if re.search(r"layers\.\d+\.", key)}
        unexpected = sorted(modules - set(TARGETS))
        check("adapter keys are language-model layers only", not bad,
              f"{len(keys)} keys" + (f"; bad: {bad[:3]}" if bad else ""))
        check("adapter modules are exactly the target list",
              not unexpected and {"q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"}
              <= modules,
              f"modules {sorted(modules)}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_resume(tokenizer, rows, sources) -> None:
    print("\n== 5. checkpoint + --resume ==")
    work = Path(tempfile.mkdtemp(prefix="sft-resume-check-"))
    try:
        tiny_model(tokenizer, work / "tiny")
        indexes = [i for i, label in enumerate(sources) if label == "battle"][:4]
        subset = work / "subset.jsonl"
        with subset.open("w") as handle:
            for index in indexes:
                handle.write(json.dumps(rows[index]) + "\n")
        out = work / "run"
        base = [
            "--train", str(subset), "--model", str(work / "tiny"),
            "--max-seq-len", "2048",
            "--batch-size", "1", "--grad-accum", "1", "--lr", "1e-3",
            "--lora-r", "4", "--lora-alpha", "8",
            "--target-modules", ",".join(TARGETS),
            "--dtype", "fp32", "--no-grad-checkpointing",
            "--logging-steps", "1", "--save-steps", "2",
            "--out", str(out), "--backend", "trl",
        ]
        code = sft_lora.main(base + ["--max-steps", "4"])
        checkpoint = out / "checkpoint-4"
        files = set(os.listdir(checkpoint)) if checkpoint.exists() else set()
        state = (json.loads((checkpoint / "trainer_state.json").read_text())
                 if checkpoint.exists() else {})
        check("checkpoint-4 is a full HF checkpoint (state, optimizer, "
              "scheduler, RNG)",
              {"trainer_state.json", "optimizer.pt", "scheduler.pt",
               "rng_state.pth"} <= files, f"files {sorted(files)}")
        code2 = sft_lora.main(base + ["--max-steps", "6", "--resume"])
        state2 = json.loads(
            (out / "checkpoint-6" / "trainer_state.json").read_text())
        history = [json.loads(line) for line in
                   (out / "metrics.jsonl").read_text().splitlines()
                   if line.strip()]
        steps = [row["step"] for row in history if "loss" in row]
        check("--resume continues from the saved step (not step 0)",
              code == 0 and code2 == 0 and state.get("global_step") == 4
              and state2.get("global_step") == 6
              and steps.count(1) == 1 and 5 in steps and 6 in steps,
              f"exits {code}/{code2}, global_step "
              f"{state.get('global_step')}->{state2.get('global_step')}, "
              f"loss steps {steps}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check_time_save() -> None:
    print("\n== 6. time-based checkpoint trigger ==")
    now = [0.0]
    saver = sft_lora.make_time_saver(1.0, clock=lambda: now[0])

    class Control:
        should_save = False

    control = Control()
    saver.on_step_end(None, None, control)
    early = control.should_save
    now[0] = 61.0
    saver.on_step_end(None, None, control)
    late = control.should_save
    check("--save-every-min triggers after M minutes", not early and late,
          f"at 0 s {early}, at 61 s {late}")
    control.should_save = False
    saver.on_save(None, None, control)
    now[0] = 63.0
    saver.on_step_end(None, None, control)
    check("the timer restarts after a save", not control.should_save,
          "no second save 2 s after on_save")


def main() -> int:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    rows, sources = load_rows()
    print(f"{len(rows)} rows from {DATA.relative_to(ROOT)}; tokenizer {MODEL}")
    check_masking(tokenizer, rows, sources)
    check_template(tokenizer, rows, sources)
    check_lengths(tokenizer, rows, sources)
    check_cpu_step(tokenizer, rows, sources)
    check_resume(tokenizer, rows, sources)
    check_time_save()
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
