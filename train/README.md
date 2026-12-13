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
| `train/check_sft_format.py` | Local CPU PASS/FAIL checks: masking, serving template match, lengths, LoRA targets |
| `train/test_train_guards.py` | Fast CPU unit tests: val patience, resume seeding/pace, probe selection, vast_run.sh helpers |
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

The stricter format check (masking per source, byte-identical serving
template, length table, adapter keys) is one command:

```bash
.venv/bin/python3.14 train/check_sft_format.py
```

> This checkout's `.venv` is a symlink to the main one, whose `python` points
> at 3.15 while its packages live under 3.14. Use `.venv/bin/python3.14`
> (or fix the symlink) - `.venv/bin/python` will not see torch.

The monitor/probe unit tests are fast and need no model (3.14 for torch):

```bash
.venv/bin/python3.14 -m unittest discover -s train -p 'test_*.py' -v
```

## The real run on Vast

`vast_run.sh` does not rent anything by default (`--auto-fallback` is the
exception). Create the instance yourself (the console shows the live price),
then:

The real run (mix v3, all monitoring on):

```bash
train/vast_run.sh --host <IP> --port <SSH PORT> --key ~/.ssh/id_ed25519 \
    --run sft-v1 \
    --train-data states/sft/mix/v3/train.jsonl \
    --val-data states/sft/mix/v3/val.jsonl \
    -- --epochs 3 --lora-r 16 --lora-alpha 32 --lr 1e-4 \
       --batch-size 1 --grad-accum 8 --max-seq-len 4096 \
       --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
       --monitor --eval-every 100 --max-hours 4.5 --probe
```

It rsyncs `train/` and the data, installs into a venv on the box (once),
starts the run in a `screen` session, follows the log, and pulls the adapter
and log back to `states/sft/runs/sft-v1/`. Use `--no-install` on a box
that is already set up, `--no-unsloth` to force the TRL/PEFT backend, and
`--timeout-min N` to stop following without stopping training.

If the box has no `screen` or `tmux`, the script falls back to `nohup`.

Caveat: a random `--val-fraction` holdout leaks, because decisions from the
same world are correlated. Export whole held-out worlds as a separate file
and pass it as `--val-data` for an honest number.

### Spot (interruptible) instances

Spot is much cheaper, but when outbid it is paused: the processes are killed,
the disk is kept, and it resumes when capacity returns. `--spot` makes a run
safe on one. List interruptible offers by their floor and bid at or above it:

```bash
S=~/.claude/skills/vast-ai/scripts/vast.py
python3 $S offers --vram 48000 --bid --max-price 0.35
python3 $S create --offer <OFFER_ID> --bid-price 0.30 --disk 60 \
    --label pokellmon-spot          # add --dry-run to print the PUT body only

train/vast_run.sh --host <IP> --port <PORT> --key ~/.ssh/id_ed25519 \
    --instance-id <ID> --gpu "<GPU>" --usd-per-h 0.30 --spot \
    --run sft-v1 \
    --train-data states/sft/mix/v3/train.jsonl \
    --val-data states/sft/mix/v3/val.jsonl \
    -- --monitor --save-every-min 10 --eval-every 100 --probe
```

Every 60 s sync pass pulls the newest complete `checkpoint-*` (one that has
`trainer_state.json`) into `states/sft/runs/<run>/checkpoints/` and keeps the
last two locally. If the instance's `actual_status` is not `running`, the
script logs `RECLAIMED at <time>` with the last synced checkpoint step and
appends `paused` to the cost ledger, then waits up to
`--reclaim-wait-min` (default 15). If it comes back, the script re-ssh's and
relaunches training with `--resume` (the disk kept the checkpoints), appending
`resumed`. If it does not, it pulls the logs, destroys the instance and
prints the on-demand continuation: the `offers`/`create` command for the
cheapest matching 48 GB box, the checkpoint upload, and the `--resume` rerun.
`--auto-fallback` rents that on-demand offer automatically (logging
`created`/`running`; the upload and rerun stay manual).
`--fallback-offer-query '<JSON>'` narrows the offer search.

`--save-every-min M` adds time-based checkpoints on top of `--save-steps`.
They are full HF checkpoints (adapter, optimizer, scheduler, RNG and trainer
state), so `--resume` continues at the saved step, not step 0.

## Monitoring a paid run

With `--monitor` the trainer writes, next to the adapter:

| File | Contents |
|---|---|
| `train.log` | a copy of everything printed |
| `metrics.jsonl` | every 5 steps: step, epoch, loss, lr, grad_norm, tokens_per_s, elapsed_s, eta_s, gpu_mem_gb; plus each eval loss, and a separate row per eval with `eval_<source>_loss`/`_tokens`/`_n` and `source_eval_s` |
| `status.json` | `{state: running\|done\|aborted, reason, step, total_steps, eta_s, best_adapter}`, rewritten every step |
| `probe.jsonl` | per-source (and overall) match rate of the greedy behaviour probe at each epoch end |
| `probe_replies.jsonl` | every probe reply: step, epoch, source, val index, target, raw reply, parsed answer, correct |
| `epoch-N/`, `best_adapter/` | adapter-only checkpoints; `best_adapter` is the lowest val loss |
| `checkpoint-N/` | full HF checkpoints (`--save-steps` / `--save-every-min`), resumable with `--resume` |
| `history.jsonl` | the Trainer's full log history |

The run exits with code **3** and an `ABORT:` line when:

- **non-finite loss / grad_norm** - the numbers blew up (bad lr, bad batch);
- **early gate: loss 11-20 not below 1-10** - after step 20 the model is not
  learning, so the run would only burn money;
- **early gate: projected time exceeds `--max-hours`** - the measured speed
  projects past the budget (3 h here);
- **val loss rose for 3 consecutive evals** - overfitting; the best adapter
  is kept.

`--probe` (implied `--monitor`) generates greedily for 30 fixed val rows
(10 planner, 15 executor, 5 battle) with the serving template and scores them
with the same parsing as `spike/eval_decisions.py`. Every reply is written to
`probe_replies.jsonl`. `--probe-all` probes every val row instead of the 30-row
sample, `--probe-batch-size N` sets how many rows share one `generate()` call
(default 8), and `--probe-at-start` also probes at step 0, before training, for
a base-model comparison (a resumed run starts above step 0 and skips it).

Each eval also logs a per-source val loss (`eval_planner_loss`,
`eval_executor_loss`, `eval_battle_loss`) from one extra forward pass over the
val rows, with no backward pass. A val row whose meta carries a `slice`
(`strategic` battle rows, `low_hp` planner rows; `spike/build_sft_mix.py`
writes it) is also logged as `eval_<source>_<slice>_loss`, so a mix can be
judged on the decisions it is meant to teach. It is a separate metrics row:
`eval_loss` itself is unchanged, so the best-adapter and patience logic still
use it. `source_eval_s` (and `source_eval_overhead` against the Trainer's
`eval_runtime`) record what the extra passes cost.

At startup the trainer prints each source's share of the loss signal under the
chosen settings (`loss: per-row mean (weights battle=2); signal share battle
31.0% / ...`), computed from the train set, so weights can be picked before a
paid run. The weighted loss is normalised over the whole accumulated batch, so
`--grad-accum` does not change the effective weighting; per-source val losses
stay plain token means so runs remain comparable.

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
| `--loss-per-row` | off | Each row contributes its own mean reply loss instead of one token per token, so a 5-token battle reply counts as much as a paragraph-long plan. Off = the old token mean |
| `--source-weights` | all 1 | `battle=2,executor=1,planner=1`: multiply each row's loss by its source's weight (read from `meta.jsonl`). Works with and without `--loss-per-row` |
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
