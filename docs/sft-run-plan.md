# SFT run v1: plan for 2026-12-12

This is the order of work for the first fine-tune of Qwen3.5-9B and its
evaluation. Everything up to renting the GPU is prepared.

**The two steps that need your OK:**
- the Vast price (step 2);
- uploading the adapter as a private Kaggle dataset (step 4).

## 0. Inputs (ready tonight)

| Input | Where | State |
|---|---|---|
| Planner data | `states/sft/planner_subq_v4` | 150 worlds, seeds 5000-5149, final harness (`target_fixes`), SubQ over HTTP; 8,078/8,078 prompts re-render byte-exact |
| Executor data | `states/sft/executor_subq_v4` | 5,485 kept rows from 1,400 worlds, 0 gated |
| Battle data | `states/sft/battle_solver` | 144 strategic rows after the 12 losing-label drops |
| Trainer | `train/sft_lora.py`, `train/vast_run.sh` | smoke-tested on 0.8B (CPU); never run on CUDA yet |
| Kaggle serving | `spike/kaggle/serve_qwen.py` | serves an attached LoRA adapter as `pokellmon-sft` next to the base model |
| Eval arm | `qwen_sft` in `spike/eval_decisions.py` | E3, E6 and E7 accept it; the explorer shows it |
| Eval runner | `scratch/serving/run_final_arm_kaggle.sh` | `ARM=qwen_sft SLUG=<kernel>`; E7, E3 and E6 together, resumable |

## 1. Build mix v3 (done)

`scratch/after_regen.sh` built it at 09:19 with these commands. A rebuild
takes about 20 s.

```bash
cd .superpowers/wt/dead-end-stop
S=$PWD/states/sft
.venv/bin/python spike/build_sft_mix.py --out $S/mix/v3 \
  --planner-dir $S/planner_subq_v4 --battle-dir $S/battle_solver \
  --executor-dir $S/executor_subq_v4 --executor-cap 2400
.venv/bin/python spike/sft_mix_check.py --mix $S/mix/v3
```

**Decision: cap the executor at 2,400 rows.** Easy to change: the
`--executor-cap` flag, and a rebuild takes 20 s.

| | Uncapped (dry run on 80 of 150 worlds) | Capped at 2,400 (built 09:19, 150 worlds) |
|---|---|---|
| Planner | 415 rows, 6.9% | 1,047 rows, 29.2% |
| Battle | 144 rows, 2.4% | 144 rows, 4.0% |
| Executor | 5,485 rows, 90.8% | 2,400 rows, 66.8% |

**Built:** `states/sft/mix/v3` has 3,591 rows, split 3,371 train and 220
validation, from 1,602 seeds.

**Checks:**
- `sft_mix_check`: ALL PASS.
- Replay check: 8,078 of 8,078 planner prompts re-render identical.
- No row over 8,192 tokens.

**Tokens:** 6.42M per epoch. Medians:
- planner: 2,687 tokens per example (reply 94);
- executor: 1,519 (reply 7);
- battle: 1,054.

Why cap:
- Executor replies are 6-8 tokens and mostly deterministic: SubQ matched the
  scripted call 89% of the time.
- So 91% executor rows would spend most of the training on the easy role.
- The cap is an even spread over the rows, so every world and every label
  kind keeps its share: go_to 49%, talk_to 25%, choose 25%.

The dry run passed every check: `sft_mix_check` ALL PASS, and the gate check
found 0 gated rows.

## 2. Train on Vast (needs your OK on the price)

**Balance:** $5.00 credit. The account is credit only, with no auto top-up.

**Offers checked 05:30 (on demand):**

| GPU | Price | Host |
|---|---|---|
| RTX A6000 48 GB | $0.33/h | Israel, unverified, reliability 0.96 |
| RTX A6000 48 GB | $0.43/h | Utah, deverified, 0.98 |
| RTX A6000 48 GB | $0.46/h | South Korea, verified, 0.92 |

Skip the Quadro RTX 8000 offers: Turing has no bf16.

**Pick:** the best verified A6000 or L40S at or under $0.50/h, with
`cuda_max_good` of 12.8 or higher and at least 300 Mbps down.

**Estimate:**
- Tokens: 6.42M per epoch, 3 epochs, so about 19M.
- Time: about 2 h of training, plus about 30 min of setup and smoke test.
- Cost: **about $1-1.5**.

Order the steps so the parts that have never run fail cheaply. Unsloth on CUDA,
this target list and vLLM LoRA on Qwen3.5 have all never run.

1. **Smoke run** (5 steps; it installs once):
   ```bash
   train/vast_run.sh --host H --port P --key ~/.ssh/vast --run smoke \
     --train-data states/sft/mix/v3/train.jsonl --val-data states/sft/mix/v3/val.jsonl \
     -- --max-steps 5 --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
   ```
   Check the adapter's safetensors keys:
   - only `language_model.layers.*`;
   - no `visual.*`;
   - no `mtp.*`.

   **Why the explicit list:** `auto` means PEFT's all-linear, which on this
   unified vision-language checkpoint would also put LoRA on the vision
   tower.

   **What the list covers:** full attention on 8 layers and the MLP on all 32.

   **What it leaves out:** the linear-attention projections, whose vLLM LoRA
   support is only partial.
2. **Load the smoke adapter in vLLM 0.34 on the box:**
   `--enable-lora --lora-modules pokellmon-sft=<dir> --max-lora-rank 16`.
   Send one chat request.
3. **Real run** with `--no-install`:
   `-- --epochs 3 --lora-r 16 --lora-alpha 32 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-seq-len 4096 --target-modules <same list>`.
   The validation set is whole held-out worlds (`build_sft_mix` splits by
   seed hash), so its loss is honest.
4. **While it trains,** upload the smoke adapter to Kaggle (step 4) and boot a
   kernel with it attached. That tests LoRA on the T4 hours before the real
   adapter is ready.
5. Pull the adapter (`states/sft/runs/v1/`), then **destroy the instance.**

**Fallbacks:**
- **Unsloth install fails:** use `--no-unsloth`, the TRL/PEFT backend.
- **Out of memory:** `--max-seq-len 3584`. The planner p95 is about 2.9k tokens.
- **The T4 can't serve LoRA:** merge the adapter into the weights on the box
  (`peft merge_and_unload`, saved in fp16) and serve the merged model the same
  way as the base model.

## 3. Evaluate: same server setup as the base 9B

The base 9B was evaluated on **Kaggle, T4×2, TP=2, fp16**. The fine-tuned arm
must use the same setup, because GPU and TP change fp16 outputs.

| Eval | Base qwen (final harness) | Fine-tuned arm |
|---|---|---|
| E7 | 0.833 [0.795, 0.868] | to run |
| E3 | running (resumes on kernel live22 at 07:09; ETA about 13:00) | to run |
| E6 | running | to run |

**Steps:**
1. Upload the adapter folder as a private dataset:
   ```bash
   kaggle datasets create -p <dir>
   ```
   with `dataset-metadata.json`:
   - `id`: `<kaggle-user>/pokellmon-sft-v1`
   - `licenses`: `other`
2. Add it to `dataset_sources` in the next `live<N>` kernel and push. The
   kernel finds `adapter_config.json` and serves the adapter as
   `pokellmon-sft`.
3. Run:
   ```bash
   SLUG=<kaggle-user>/pokellmon-qwen-live<N> ARM=qwen_sft scratch/serving/run_final_arm_kaggle.sh
   ```

**GPU quota risk:** the base 9B evals take about 9 GPU-hours, and the
fine-tuned arm needs about the same again. The API does not show the weekly
quota. If the next push comes back `CANCEL_ACKNOWLEDGED`, the quota is used up.

The fallback is to evaluate both base and fine-tuned on the Vast box, so the
setup stays the same for both. On one A6000 that is about 2× 6 h, roughly
$5-6, which is more than the $5 credit. That would be your decision.

## 4. Afterwards

- **Write-ups:** restart `scratch/writeups_loop.sh` with `qwen_sft` in its
  arm list, so the fine-tuned runs get write-ups too.
- **Headline table:** E7, E3 and E6 for random / qwen / qwen_sft / SubQ /
  scripted, with paired differences. Record it in `STATUS.md` and
  `docs/writeup-notes.md`.
