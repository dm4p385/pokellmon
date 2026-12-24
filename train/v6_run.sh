#!/usr/bin/env bash
# Run config for SFT v6a / v6b (follows v3's run_config.json defaults).
#
#   train/v6_run.sh --arm b --host H --port P --key ~/.ssh/vast \
#       --instance-id ID --gpu "RTX 6000 Ada" --usd-per-h 0.446 [--dry-run]
#   train/v6_run.sh --arm b --smoke ...   # 5-step weighted smoke run
#
# Differences from v3 defaults (listed in docs/sft-v6-plan.md):
#   * --max-hours 5.0 (v3 used 3.0): v6b's larger mix projects to ~3.2 h of
#     training plus ~0.5 h of eval/probe; the step-20 early gate would abort
#     a 3.0 h cap before the first epoch ends.
#   * Everything else matches sft-v3/run_config.json: epochs 2, lr 1e-4,
#     LoRA r16 alpha32, batch 1, grad_accum 8, max_seq_len 4096, cosine
#     warmup 0.03, seed 42, loss-per-row, source weights battle=1.5,
#     eval_every 200, save_every_min 5, probe, early gate step 20,
#     val_patience 3, and the explicit language-model target modules.
#
# --source-weights "decode=0.5" merges over the default battle=1.5 (decode
# defaults to 1.0 when omitted), e.g. --source-weights decode=0.5 sends
# --source-weights battle=1.5,decode=0.5 to train/sft_lora.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

ARM=""
SMOKE=0
USER_WEIGHTS=""
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --arm) ARM="${2:-}"; shift 2 ;;
        --arm=*) ARM="${1#*=}"; shift ;;
        --smoke) SMOKE=1; shift ;;
        --source-weights) USER_WEIGHTS="${2:-}"; shift 2 ;;
        --source-weights=*) USER_WEIGHTS="${1#*=}"; shift ;;
        -h|--help)
            sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
case "$ARM" in
    a|b) ;;
    *) echo "v6_run: --arm a|b is required" >&2; exit 2 ;;
esac

SOURCE_WEIGHTS=$(python3 - "$USER_WEIGHTS" <<'PY'
import sys
pairs = {"battle": "1.5"}
for part in sys.argv[1].split(","):
    part = part.strip()
    if not part:
        continue
    if "=" not in part:
        raise SystemExit(f"v6_run: bad --source-weights entry {part!r}")
    key, value = part.split("=", 1)
    key, value = key.strip(), value.strip()
    try:
        float(value)
    except ValueError:
        raise SystemExit(f"v6_run: bad weight {value!r} for {key!r}")
    pairs[key] = value
print(",".join(f"{key}={value}" for key, value in pairs.items()))
PY
)

MIX="$ROOT/states/sft/mix/v6${ARM}_final"
for f in train.jsonl val.jsonl meta.jsonl; do
    [ -f "$MIX/$f" ] || { echo "v6_run: missing $MIX/$f" >&2; exit 2; }
done

TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
MODEL="Qwen/Qwen3.5-9B"
RUN="sft-v6${ARM}"

COMMON=(
    --run "$RUN"
    --train-data "$MIX/train.jsonl"
    --val-data "$MIX/val.jsonl"
    --data "$MIX/meta.jsonl"
    --model "$MODEL"
)

if [ "$SMOKE" = 1 ]; then
    TRAIN=(
        --max-steps 5
        --lora-r 16 --lora-alpha 32 --lr 1e-4
        --batch-size 1 --grad-accum 8 --max-seq-len 4096
        --target-modules "$TARGETS"
        --loss-per-row --source-weights "$SOURCE_WEIGHTS"
    )
else
    TRAIN=(
        --epochs 2
        --lora-r 16 --lora-alpha 32 --lr 1e-4
        --batch-size 1 --grad-accum 8 --max-seq-len 4096
        --warmup-ratio 0.03 --lr-scheduler cosine --seed 42
        --target-modules "$TARGETS"
        --loss-per-row --source-weights "$SOURCE_WEIGHTS"
        --monitor --eval-every 200 --max-hours "${V6_MAX_HOURS:-5.0}"
        --probe --save-every-min 5
        --early-gate-step "${V6_EARLY_GATE_STEP:-20}" --val-patience 3
    )
fi

exec "$ROOT/train/vast_run.sh" "${COMMON[@]}" "${ARGS[@]}" -- "${TRAIN[@]}"
