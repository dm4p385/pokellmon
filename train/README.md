# Training: the first SFT run

Supervised fine-tuning (SFT) teaches the model to imitate the examples: each
chat prompt from the harness is the input, the recorded reply is the answer,
and the model is trained to produce that answer. LoRA freezes the base model
and trains small low-rank matrices next to the big weight matrices instead,
so only a few tens of millions of parameters change and the adapter is a few
hundred MB, not 18 GB.

This run tunes **Qwen3.5-9B** on the planner, executor and battle-solver chat
data the `spike/` exporters write. It is a first run: the point is a working,
reproducible pipeline and a clean adapter, not a finished agent.

## Files

| File | What it does |
|---|---|
| `train/sft_lora.py` | The trainer (Unsloth on CUDA, transformers+PEFT/TRL elsewhere) |
| `train/smoke_test.py` | Local CPU check: masking proof, 5 steps, adapter reload |
| `train/vast_run.sh` | Push to a Vast box, train in screen/tmux, pull results |
| `train/requirements.txt` | Pinned library versions |

## The data

The trainers read chat JSONL, one object per line:

```json
{"messages": [{"role": "user", "content": "<the whole harness prompt>"},
              {"role": "assistant", "content": "<the model's reply>"}]}
```

Produced by (all git-ignored under `states/sft/`):

```bash
python spike/gen_sft_planner.py export     # states/sft/planner/train.jsonl
python spike/gen_sft_battle.py export-solver   # .../battle_solver/train_strategic.jsonl
python spike/gen_sft_executor.py export    # states/sft/executor/train.jsonl
```

The planner set also has `train_system_split.jsonl` (system message as its
own message instead of being inside the user text). Both forms work here.
Every exporter writes exactly one assistant reply at the end; the trainer
refuses anything else rather than guessing how to mask multi-turn data.

Measured with the real Qwen3.5-9B tokenizer on the current planner set
(361 examples): full example 1,088-3,068 tokens, median 2,374; prompt median
2,259, reply median 106. That is why the default cap is 4,096.

## Train/serve format contract

At eval time the server applies Qwen's chat template with
`chat_template_kwargs={"enable_thinking": false}` and the harness sends one
user message (`spike/eval_decisions.py:qwen`, `src/pokellmon/llm.py`). The
trainer renders the same template with the same kwarg
(`--enable-thinking` is off by default) and masks everything before the
assistant reply, so the loss is on the reply only. Do not turn thinking on for
training unless the eval arm does too.

## Quick start: local smoke test (no GPU)

Uses the 9B tokenizer (files only) and the smallest Qwen3.5 checkpoint,
0.8B, on CPU/MPS; downloads stay in `scratch/hf`:

```bash
HF_HOME=$PWD/scratch/hf .venv/bin/python3.14 train/smoke_test.py
```

It prints the masking proof (token counts, and the unmasked region decoded),
runs 5 optimizer steps, then reloads the saved adapter and checks its weights
match the file and its loss is finite.

> This checkout's `.venv` is a symlink to the main one, whose `python` points
> at 3.15 while its packages live under 3.14. Use `.venv/bin/python3.14`
> (or fix the symlink) - `.venv/bin/python` will not see torch.

## The real run on Vast

`vast_run.sh` never rents or destroys anything. Create the instance yourself
(the console shows the live price), then:

```bash
train/vast_run.sh --host <IP> --port <SSH PORT> --key ~/.ssh/id_ed25519 \
    --run planner-v1 \
    --train-data states/sft/planner/train.jsonl \
    --val-data states/sft/planner/val.jsonl \
    -- --epochs 3 --lora-r 16 --batch-size 1 --grad-accum 8
```

It rsyncs `train/` and the data, installs into a venv on the box (once),
starts `screen -dmS sft-planner-v1`, follows the log, and pulls the adapter
and log back to `states/sft/runs/planner-v1/`. Use `--no-install` on a box
that is already set up, `--no-unsloth` to force the TRL/PEFT backend, and
`--timeout-min N` to stop following without stopping training.

If the box has no `screen` or `tmux`, the script falls back to `nohup`.

Caveat: a random `--val-fraction` holdout leaks, because decisions from the
same world are correlated. Export whole held-out worlds as a separate file
and pass it as `--val-data` for an honest number.

## Settings, in plain words

| Flag | Default | What it means |
|---|---|---|
| `--lora-r` | 16 | Rank: how many numbers each adapter matrix has per row. Higher = more capacity, more memory. 16 is a normal SFT default |
| `--lora-alpha` | 32 | Scales the adapter's effect (alpha/r). Pairs with the rank; 2x rank is conventional |
| `--lora-dropout` | 0.0 | Randomly drops adapter inputs during training to reduce overfitting. 0 is standard for a short SFT |
| `--target-modules` | auto | Which layers get adapters. `auto` = Unsloth's choice on CUDA, every linear layer in PEFT. Attention + MLP projections is the usual set |
| `--lr` | 1e-4 | Learning rate. LoRA tolerates 1e-4 to 2e-4; lower if the loss spikes |
| `--epochs` | 3 | How many passes over the data. More than ~3 usually overfits a few thousand examples |
| `--batch-size` | 1 | Examples per forward pass. 1 fits the 9B at 4k on 48 GB |
| `--grad-accum` | 8 | Steps accumulated before one optimizer update; effective batch = 1 x 8 |
| `--max-seq-len` | 4096 | Longest example in tokens; longer ones are skipped and counted. `auto` uses the longest example rounded up to 256 |
| `--warmup-ratio` | 0.03 | Share of steps where the learning rate ramps up from 0 |
| `--dtype` | auto | bf16 on supported CUDA, fp16 otherwise, fp32 on CPU |
| `--no-grad-checkpointing` | off | Recompute activations in the backward pass to save memory at ~20% speed. On by default |
| `--seed` | 42 | Fixes the LoRA init, data order and dropout draws |

After the run, `run_config.json` next to the adapter records every setting,
the data file hashes, token statistics, library versions and the GPU;
`metrics.jsonl` has the train/eval loss history.

## What it needs: VRAM and time

**VRAM** (9B, bf16 LoRA, rank 16, 4k context, batch 1):

- base weights: 9B x 2 bytes = **18 GB**
- LoRA weights + gradients + Adam states (r=16, ~40-80M trainable): **~1 GB**
- activations with gradient checkpointing at 4k: **~1-2 GB**
- CUDA context, kernels, fragmentation: **~1-2 GB**

Total **~21-23 GB**, matching Unsloth's published 22 GB for Qwen3.5-9B bf16
LoRA. A 24 GB card is therefore borderline (any longer prompt or a second
batch OOMs); 40-48 GB is the comfortable target.

**Time** (estimate, not yet measured for this project): 2-5k examples at
~2.5k tokens, 3 epochs = 15-37M tokens; at roughly 2-4k tokens/s for 9B LoRA
on a 48 GB card that is **~2-6 hours**. Checkpoints every `--save-steps`
make it resumable.

## Which Vast GPU

| GPU | VRAM | Verdict |
|---|---|---|
| RTX 4090 | 24 GB | Cheapest; only just fits 22 GB - batch 1, 4k, risk of OOM. Use only at a shorter `--max-seq-len` |
| RTX A6000 | 48 GB | **Recommended value**: comfortable at 4k, more examples in flight |
| L40S | 48 GB | **Recommended if cheap**: Ada tensor cores, faster than A6000 for bf16 |
| A100 80 GB | 80 GB | Most headroom (batch 2+), only worth it if the price is close |

Prices change hourly and Vast's live grid is rendered in the browser, so the
fetched [pricing page](https://vast.ai/pricing) had no per-GPU rates to quote.
Typical community rates are roughly $0.30-0.50/hr for a 4090, $0.40-0.70/hr
for an A6000, $0.60-0.90/hr for an L40S and $1.10-1.60/hr for an A100 80GB -
**unverified**, check the Vast console. At 4 hours on a 48 GB card that is
about $2-4.

## Serving the adapter

`spike/modal/serve_qwen_modal.py` now reads `POKELLMON_LORA` (an HF repo id or
a path the container can read), `POKELLMON_LORA_NAME` (default
`pokellmon-sft`) and `POKELLMON_LORA_RANK` (default 16, must be >= the
adapter's rank). With it set, vLLM is started with `--enable-lora
--lora-modules pokellmon-sft=<path>`; the base model is still served under its
own name, so nothing changes for existing arms.

```bash
POKELLMON_LORA=<hf-repo-or-path> modal deploy spike/modal/serve_qwen_modal.py
```

vLLM 0.34.0 supports LoRA on Qwen3.5: its release notes list Qwen3.5 LoRA
fixes (embedding modules, partial LoRA on GatedDeltaNet), and the
[LoRA docs](https://docs.vllm.ai/en/latest/features/lora/) describe
`--enable-lora` / `--lora-modules`. The adapter must be a PEFT-format
checkpoint, which `train/sft_lora.py` writes.

The eval client picks it by model name: arm `qwen_sft` sends
`model=pokellmon-sft` (override with `EVAL_LORA_MODEL`) to the same server and
template, thinking off:

```bash
python spike/eval_decisions.py run qwen_sft logged 2 8
python spike/eval_decisions.py report
```

## Sources

- Unsloth Qwen3.5 fine-tuning guide: <https://unsloth.ai/docs/models/qwen3.5/fine-tune>
  (read 2026-12-09: Qwen3.5 supported; transformers v5 required; QLoRA not
  recommended; 9B bf16 LoRA 22 GB VRAM)
- vLLM LoRA docs: <https://docs.vllm.ai/en/latest/features/lora/>
- vLLM 0.34.0 release notes: <https://github.com/vllm-project/vllm/releases>
- Vast.ai pricing: <https://vast.ai/pricing>
