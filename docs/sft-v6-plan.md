# SFT v6 run plan (v6a / v6b) and two-box setup

Prepared 2026-12-21 on `explorer`. Prepared while decode-bank and new
quest-chain generation are still scaling; **re-run
`spike/build_sft_mix_v6.py` when they finish** (it is re-runnable and
overwrites `states/sft/mix/v6a` / `states/sft/mix/v6b`).

## 1. Mix build and check

```bash
.venv/bin/python3.14 spike/build_sft_mix_v6.py
.venv/bin/python spike/sft_mix_check_v6.py --mix states/sft/mix/v6a
.venv/bin/python spike/sft_mix_check_v6.py --mix states/sft/mix/v6b
```

- Default builder: v6b gets decode-bank rows, v6a does not
  (`--v6a-include-decode-bank` is the other option: same decode-bank rows in
  both arms, planner decode lines stripped only in v6a).
- Decode-bank cap: equal shares per kind (min count over the 34 allowed
  kinds; `--decode-bank-per-kind` optional lower cap). Pilots are never read.
- Held-out guard: `states/eval/decode_v1/heldout_hashes.txt` (230 hashes)
  and `states/eval/decode_v2/heldout_hashes.txt` (1,079 hashes, now present).
  The builder refuses to build without the v2 file unless
  `--allow-missing-v2-hashes` is passed.
- Caps: planner <= 45% of the acting mix (planner+battle+executor;
  `--planner-share-scope all` includes decode rows), quest planner rows <=
  35% of planner rows. Party-heal decode share and none-line share are in
  each arm's `report.txt`/`report.json`.
- Val split: v5 rows keep their v5 splits; new planner rows use the v5
  `is_val("planner", seed)` hash; decode-bank scenarios use a stable hash of
  scenario id. No `(source, seed)` / scenario in both splits. Val minimum of
  40 decode-bank rows (`--val-min-decode-bank`) is guaranteed.

### Current provisional build (2026-12-21 ~05:55, quest rows being regenerated)

The quest-chain agent archived the 46 off-switch rows into
`planner_decode_new_v6/archive_offswitch/` and is regenerating them with the
switches ON; at this rebuild `rows.jsonl` was absent (0 new planner rows), so
the builder used what exists. Re-run the default build (no
`--allow-mixed-switches`) once the new rows land.

| source | v6a rows (train/val) | v6b rows (train/val) |
|---|---|---|
| planner (decorated) | 2,087 (1,962/125) | 2,087 |
| planner (new quest-chain) | 0 (pending regeneration) | 0 |
| battle (v5 unchanged) | 1,619 (1,551/68) | 1,619 |
| executor (v5 unchanged) | 1,200 (1,142/58) | 1,200 |
| decode-bank equal shares | 0 | 272 (232/40) = 8 x 34 kinds |
| **total** | **4,906 (4,655/251)** | **5,178 (4,887/291)** |

Caps/checks: planner share 42.5% of acting, quest rows 27.7% of planner,
party-heal decode 655/2,087 = 31.4%, none-line 1,314/2,087 = 63.0%.
Token counts: v6a 8.75M/epoch, 582 steps; v6b 9.04M/epoch, 611 steps.
Decode-bank input 712 -> 8 per kind (minimum kind count 8). On the prior
46-new-row snapshot the equal-share take was 7 per kind (238 rows).

### Data issues to fix / decide before the final build

1. **New planner rows have prompt switches OFF.** The old 46 rows from
   `planner_decode_new_v6` (now under `archive_offswitch/`) were generated
   with `facts_not_verdicts/show_status/show_move_types/field_items` all
   false (world summaries record `switches: {...false}`), while the v5
   planner/battle/executor rows have all four ON. The builder refuses mixed
   switches by default; the quest-chain agent is regenerating the rows with
   all four switches ON. With the old rows archived the default build and
   check already pass without `--allow-mixed-switches`; keep it that way
   once the regenerated rows land.
2. **Decode lines in the new planner prompts' history (fixed in v6a).** 39 of
   the prior 46 prompts carried `decode: goal=...` inside `YOUR LAST PLANS`
   (the generator stored the decode line as the previous aim).
   `build_sft_mix_v6.py` now strips those decode lines from v6a prompt
   history as well as planner replies: on the prior 46-row snapshot **39
   planner prompts (39 unique) were touched** (the `You aimed to:
   "decode: ..."` clause is removed; any other decode mention becomes plan
   prose). `sft_mix_check_v6.py` now asserts **0 `decode:` substrings in all
   v6a prompts, replies and meta** (the full `decode` meta string is dropped
   for v6a too). v6b keeps them. Current rebuild has 0 new rows so 0 touched;
   re-run after regeneration.
3. **v6a decode-bank choice:** default no decode-bank rows (isolates planner
   format only); `--v6a-include-decode-bank` keeps identical rows/split in
   both arms but includes decode-bank rows whose prompts/replies contain
   decode lines (so the strict `no_decode_text` v6a check will fail by
   design). Recommended for a final ablation: only if you accept decode-only
   rows in v6a; otherwise keep default.
4. **Planner share scope:** default 45% of acting mix (planner+battle+
   executor), matching v5's 42.6% acting share. Raw all-row planner share is
   lower in v6b because decode-bank rows add ~40% of rows at target scale.

## 2. Run configs (v6a and v6b)

Both arms use the v3 defaults (`states/sft/runs/sft-v3/run_config.json`),
with **one proposed change**: `--max-hours 5.0` instead of 3.0 (v3's early
gate computes projected total time from step 20; v6b's ~2,024 steps at
5.6 s/step project to ~3.15 h + eval/probe, so the v3 3.0 h cap would abort
at step 20). Epochs stay 2 and source weights stay `battle=1.5` per-row.
`train/v6_run.sh` encodes exactly this:

| setting | v6a / v6b | source |
|---|---|---|
| model | `Qwen/Qwen3.5-9B` | v3 |
| LoRA | `r=16 alpha=32`, targets `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | v3 |
| optimisation | `epochs=2`, `lr=1e-4`, batch 1, grad accum 8, cosine, warmup 0.03, seed 42 | v3 |
| length | `max_seq_len=4096` | v3 |
| loss | `--loss-per-row --source-weights battle=1.5` (decode defaults to 1.0; `train/v6_run.sh --source-weights decode=0.5` merges and forwards `battle=1.5,decode=0.5`) | v3 (unchanged proposal) |
| monitoring | `--monitor --eval-every 200 --probe --save-every-min 5 --early-gate-step 20 --val-patience 3 --max-hours 5.0` | v3 except max-hours |
| data | `states/sft/mix/v6{a,b}/{train,val,meta}.jsonl` | new |

Commands (smoke first with 5 steps to confirm the weighted Unsloth logits path):

```bash
# smoke on the first box
train/v6_run.sh --arm b --smoke --host <IP> --port <PORT> --key ~/.ssh/vast \
    --instance-id <ID> --gpu "RTX 6000 Ada" --usd-per-h <PRICE>

# real run (two boxes in parallel, one per arm; --no-install after the smoke box is set up)
train/v6_run.sh --arm a --host <IP_A> --port <P_A> --key ~/.ssh/vast \
    --instance-id <ID_A> --gpu "RTX 6000 Ada" --usd-per-h <PRICE> --no-install
train/v6_run.sh --arm b --host <IP_B> --port <P_B> --key ~/.ssh/vast \
    --instance-id <ID_B> --gpu "RTX 6000 Ada" --usd-per-h <PRICE> --no-install
```

Check smoke adapter keys: `language_model.layers.*` only, no `visual.*`, no
`mtp.*` (same as v3). `vast_run.sh` now installs `flash-linear-attention`
(`fla`) when installing and warns loudly if `import fla` fails.

### Eval slices and per-epoch Gate 1

- In both mixes `meta.jsonl` carries `slice`: `low_hp` on planner low-HP rows
  (val 42), `strategic` on battle rows (val 12), and `decode_bank` on all
  decode-bank rows (val >= 40). `train/sft_lora.py` logs per-source and
  per-slice val losses (`eval_decode_decode_bank_loss`,
  `eval_planner_low_hp_loss`, `eval_battle_strategic_loss`).
- The trainer saves `epoch-1/`, `epoch-2/` adapters and keeps
  `best_adapter/` (lowest val loss). Do not prune epoch adapters; `follow_sft.sh`
  pulls them.
- After each epoch, run Gate 1 on that epoch adapter on the eval box:
  `train/eval_box/gate1_v6.sh` runs (all scripts take model/adapter name and
  base URL):
  1. `spike/eval_decode_parse.py` — decode-line parse rate on planner val
     prompts (Gate 1 requires >= 95%);
  2. `spike/eval_decode.py` — decode eval v1 (must not drop below v3e2
     89.0% by more than its CI);
  3. `spike/gate1_decode_v2.py --files heldout` — held-out-kind decode eval
     v2 after each epoch (never Emerald);
  4. `spike/decode_prefill_probe.py --conditions base,prefill,self
     --self-format v2` — stuck-state probe; Gate 1 requires the self-decode
     condition to reach v3e2's 45% pooled-primary prefill rate.

Example on the eval box:

```bash
train/eval_box/boot.sh --host <EVAL_IP> --port <EVAL_PORT> --key <KEY> \
    --lora v6a-e1=states/sft/runs/sft-v6a/epoch-1 \
    --lora v6a-e2=states/sft/runs/sft-v6a/epoch-2 \
    --lora v6b-e1=states/sft/runs/sft-v6b/epoch-1 \
    --lora v6b-e2=states/sft/runs/sft-v6b/epoch-2
train/eval_box/tunnel.sh --host <EVAL_IP> --port <EVAL_PORT> --key <KEY>
train/eval_box/gate1_v6.sh \
    --arms "v6a-e1 v6a-e2 v6b-e1 v6b-e2" \
    --out-root states/eval/gate1_v6
```

Best epoch kept: keep both `epoch-N` adapters (and `best_adapter`); report
Gate 1 per epoch and carry the best-passing epoch into Gate 2.

### Token / time / cost estimate (RTX 6000 Ada, 5.6 s/step, $0.446/h)

v3 measured 1,166 steps in 6,522.9 s = 5.59 s/step on RTX 6000 Ada with
the `fla` kernel; that includes eval/probe overhead.

| build | arm | train rows | tokens/epoch (train) | steps/epoch | 2 epochs training | + setup ~0.3 h | est. cost @ $0.446/h |
|---|---|---|---|---|---|---|---|
| current (0 new, 272 decode) | v6a | 4,655 | 8.75 M | 582 | 1.81 h | ~2.1 h | ~$0.94 |
| current | v6b | 4,887 | 9.04 M | 611 | 1.90 h | ~2.2 h | ~$0.98 |
| target (~600 new, ~3,400 decode) | v6a | ~4,864 | ~9.3 M | ~608 | ~1.9 h | ~2.2 h | ~$0.98 |
| target | v6b | ~8,091 | ~12.7 M | ~1,012 | ~3.15 h | ~3.5 h | ~$1.55 |

Target assumptions: planner capped at 2,306 acting rows (1510 non-quest +
~813 quest; ~2,623 tokens avg), battle 1,619 (1,551 train x 1,115), executor
1,200 (1,142 train x 1,560), decode-bank ~3,400 (equal shares ~102 x 34,
~1,053 tokens each), v6b all-row tokens ~13.5 M. Two boxes in parallel:
wall time ~3.5-4 h (v6b is the longer leg), combined GPU cost ~$2.5-2.7 at
$0.446/h (v6a with `--v6a-include-decode-bank` becomes ~same as v6b, combined
~$3.0-3.2). If the box runs at 6.0 s/step add ~7%; cheap spot prices lower
this. Verify the price live before renting.

### Target-scale loss-signal projection for decode weight (v6b report)

`report.txt` / `report.json` now include a projection at ~600 new planner and
~3,400 decode-bank rows (planner 2,306 / battle 1,619 / executor 1,200 /
decode 3,400; current per-source token averages). Shares by source:

| measure | decode weight | planner | battle | executor | decode |
|---|---:|---:|---:|---:|---:|
| reply tokens x weight (trainer token-mean signal) | 1.0 | 68.8% | 3.8% | 2.1% | 25.3% |
| reply tokens x weight | 0.5 | 78.7% | 4.3% | 2.4% | 14.5% |
| total tokens x weight (prompt+reply) | 1.0 | 43.3% | 18.9% | 12.8% | 25.0% |
| total tokens x weight | 0.5 | 49.5% | 21.6% | 14.6% | 14.3% |
| per-row weight (current `--loss-per-row`) | 1.0 | 24.7% | 26.0% | 12.9% | 36.4% |
| per-row weight | 0.5 | 30.2% | 31.8% | 15.7% | 22.3% |

## 3. Pre-setup checklist: two boxes in parallel

Rent two 48 GB boxes (RTX 6000 Ada or A6000/L40S; bf16; `cuda_max_good >=
12.8`, reliability >= 0.98, disk >= 60 GB, image with torch/transformers
v5/PEFT/Unsloth or let `vast_run.sh` install; the eval box can be a third
box with `vllm/vllm-openai:v0.34.0` or the same box after training).

### 3.1 Upload list (current provisional sizes; final build sizes will differ)

| file | current size | notes |
|---|---|---|
| `train/` code (`train/*.py`, `train/*.sh`, `train/eval_box/`, `train/requirements.txt`) | ~0.7 MB | uploaded by `vast_run.sh` |
| `states/sft/mix/v6a/train.jsonl` | 26 MB | v6a arm only |
| `states/sft/mix/v6a/val.jsonl` | 1.5 MB | |
| `states/sft/mix/v6a/meta.jsonl` | 2.7 MB | **needed** for source weights + val slices |
| `states/sft/mix/v6b/train.jsonl` | 27 MB | v6b arm only |
| `states/sft/mix/v6b/val.jsonl` | 1.7 MB | |
| `states/sft/mix/v6b/meta.jsonl` | 2.8 MB | **needed** for source weights + val slices |
| `Qwen/Qwen3.5-9B` HF snapshot | ~18 GB bf16 (downloaded on box, not rsynced) | `hf_download.sh` starts in background next to upload |
| adapters (return trip only) | ~111 MB each | `epoch-1`, `epoch-2`, `best_adapter` |

Never upload `rom/`, FireRed save states, or other `states/sft/` folders.
Only `train.jsonl`, `val.jsonl`, `meta.jsonl` from each mix.

### 3.2 Parallel rsync (if bypassing `vast_run.sh`)

```bash
KEY=~/.ssh/vast
# code and data to both boxes at once (replace HOST/PORT)
rsync -az -e "ssh -p $PORT_A -i $KEY" train/ root@$HOST_A:pokellmon-train/train/ &
rsync -az -e "ssh -p $PORT_B -i $KEY" train/ root@$HOST_B:pokellmon-train/train/ &
wait
rsync -az -e "ssh -p $PORT_A -i $KEY" \
  states/sft/mix/v6a/{train,val,meta}.jsonl root@$HOST_A:pokellmon-train/data/ &
rsync -az -e "ssh -p $PORT_B -i $KEY" \
  states/sft/mix/v6b/{train,val,meta}.jsonl root@$HOST_B:pokellmon-train/data/ &
wait
```

`train/v6_run.sh` (via `vast_run.sh`) already does this rsync and starts the
HF download in parallel; for two arms run both wrappers in the background:

```bash
(train/v6_run.sh --arm a --host $HOST_A --port $PORT_A --key $KEY \
    --instance-id $ID_A --gpu "RTX 6000 Ada" --usd-per-h 0.446 \
    > scratch/v6a_run.log 2>&1) &
(train/v6_run.sh --arm b --host $HOST_B --port $PORT_B --key $KEY \
    --instance-id $ID_B --gpu "RTX 6000 Ada" --usd-per-h 0.446 \
    > scratch/v6b_run.log 2>&1) &
```

### 3.3 Model download (each box, parallel to upload)

```bash
ssh -p $PORT -i $KEY root@$HOST '
  cd ~/pokellmon-train && mkdir -p logs
  nohup python3 -c "
import os
try:
    import hf_transfer; os.environ[\"HF_HUB_ENABLE_HF_TRANSFER\"]=\"1\"
except ImportError: pass
from huggingface_hub import snapshot_download
snapshot_download(\"Qwen/Qwen3.5-9B\", max_workers=8)
" > logs/hf_download.log 2>&1 &'
```

`vast_run.sh` writes and launches this automatically; check
`logs/hf_download.log` and `du -sh ~/.cache/huggingface` before the smoke
run.

### 3.4 `fla` install and smoke test (each box)

```bash
ssh -p $PORT -i $KEY root@$HOST \
  'cd ~/pokellmon-train && (test -x .venv/bin/python && PY=.venv/bin/python || PY=python3) && \
   $PY -c "import fla" 2>/dev/null || $PY -m pip install flash-linear-attention && \
   $PY -c "import fla, torch, transformers, peft, unsloth; print(\"fla ok\", torch.__version__)"'
```

`vast_run.sh` now runs the same `import fla` check/install in its install
step (skip with `--no-fla`); do not start a paid run without `import fla`
succeeding (v3 lost an hour at ~5.6 s/step vs much slower without it).
Then smoke both arms:

```bash
train/v6_run.sh --arm a --smoke --host $HOST_A --port $PORT_A --key $KEY \
  --instance-id $ID_A --gpu "RTX 6000 Ada" --usd-per-h 0.446
# check safetensors keys: only language_model.layers.*
```

### 3.5 Follow / snapshot / watchdog (generalised, take `--run`)

```bash
# follower: pulls status/metrics/log every 60 s; on exit pulls adapters and destroys+ledgers
scratch/follow_sft.sh --run sft-v6a --instance-id $ID_A \
  --host $HOST_A --port $PORT_A --key $KEY --gpu "RTX 6000 Ada" --usd-per-h 0.446 &
scratch/follow_sft.sh --run sft-v6b --instance-id $ID_B \
  --host $HOST_B --port $PORT_B --key $KEY --gpu "RTX 6000 Ada" --usd-per-h 0.446 &

# snapshots: copy every checkpoint adapter before the trainer prunes it
scratch/snap_sft.sh --run sft-v6a --host $HOST_A --port $PORT_A --key $KEY &
scratch/snap_sft.sh --run sft-v6b --host $HOST_B --port $PORT_B --key $KEY &

# watchdog: destroy the box if the follower/driver dies without teardown
scratch/sft_watchdog.sh --run sft-v6a --instance-id $ID_A \
  --gpu "RTX 6000 Ada" --usd-per-h 0.446 &
scratch/sft_watchdog.sh --run sft-v6b --instance-id $ID_B \
  --gpu "RTX 6000 Ada" --usd-per-h 0.446 &
```

Each follower writes `scratch/sft_v6{a,b}.pid` and
`scratch/sft_v6{a,b}_instance.txt`; the watchdog reads those by default.
The v3 originals (`follow_v3.sh`, `snap_v3.sh`, `sft_v3_watchdog.sh`) are
untouched.

### 3.6 Eval box and teardown checklist

- [ ] `spike/build_sft_mix_v6.py` run with the final data and no
      `--allow-mixed-switches` (once new rows are regenerated with switches
      ON), both `sft_mix_check_v6.py` ALL PASS, both token counts recorded.
- [ ] `train/check_sft_format.py` passed on v6b (and v5-style checks on v6a).
- [ ] Both boxes: `import fla` ok; model snapshot downloaded; smoke adapter
      keys `language_model.layers.*` only and weighted logits path works.
- [ ] Followers, snapshots and watchdogs running for `sft-v6a` and `sft-v6b`.
- [ ] `/v1/models` on eval box lists base + all epoch adapters; run
      `gate1_v6.sh --arms "v6a-e1 v6a-e2 v6b-e1 v6b-e2"` and keep per-epoch
      Gate 1 outputs; select best epoch per arm.
- [ ] Pull `states/sft/runs/sft-v6{a,b}/` (`epoch-1`, `epoch-2`,
      `best_adapter`, logs), verify `adapter_model.safetensors` non-empty,
      then confirm both instances destroyed (followers/watchdog do it; check
      `python3 ~/.claude/skills/vast-ai/scripts/vast.py list`).
- [ ] Ledger updated in `states/sft/runs/cost_ledger.jsonl`; destroy eval box
      when done unless used for live FireRed run.

## 4. dev machine dry-run (mock server, no GPU)

All Gate 1 scripts were exercised end to end against
`spike/mock_llm_server.py` (stdlib OpenAI-compatible mock; returns truth on
eval prompts and a valid plan on probe completions):

```bash
.venv/bin/python3.14 spike/mock_llm_server.py 8791 &
.venv/bin/python3.14 spike/eval_decode_parse.py --mix states/sft/mix/v6b \
    --model v6b-e1 --base-url http://127.0.0.1:8791/v1 \
    --out scratch/dryrun_v6/decode_parse.jsonl
.venv/bin/python3.14 spike/eval_decode.py --model v6b-e1 \
    --base-url http://127.0.0.1:8791/v1 \
    --out-dir scratch/dryrun_v6/decode_v1
.venv/bin/python3.14 spike/eval_decode.py --report \
    --out-dir scratch/dryrun_v6/decode_v1
.venv/bin/python3.14 spike/decode_prefill_probe.py --models v6b-e1 \
    --conditions base,prefill,self --self-format v2 \
    --base-url http://127.0.0.1:8791/v1 -n 5 \
    --out scratch/dryrun_v6/probe.jsonl
.venv/bin/python3.14 spike/gate1_decode_v2.py --model v6b-e1 \
    --base-url http://127.0.0.1:8791/v1 --files heldout \
    --out-dir scratch/dryrun_v6/decode_v2_v6b
```

Expected mock results: parse 133/133 (100%), decode v1 290/290 (100%),
held-out decode v2 100/100 (100%), probe self 20/20 primary (100%) vs base
0/20. Also run `spike/eval_decode_check.py` and
`spike/decode_prefill_probe_check.py` (both ALL PASS).

## 5. Open decisions

1. Fix new planner rows' switch settings (regenerate with all four ON) and
   the decode-lines-in-history issue before final launch; otherwise decide
   whether to accept mixed prompts / leak.
2. v6a with or without decode-bank rows (`--v6a-include-decode-bank`); default
   is without.
3. Keep epochs 2 and `battle=1.5` weights (v3 defaults) or change after seeing
   epoch-1 Gate 1; if decode-bank dominates v6b loss signal (~36% at target),
   consider `--source-weights battle=1.5,decode=0.5` or planner upweight.
4. Max-hours raise 3.0 -> 5.0 is required for v6b's larger mix; if renting
   spot, consider `--spot --auto-fallback` with the same cap.
