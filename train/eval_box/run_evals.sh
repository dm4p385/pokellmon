#!/usr/bin/env bash
# E7 + E3 + E6 for BOTH arms (qwen and qwen_sft) against one vLLM server.
#
#   train/eval_box/boot.sh ...          # start the server on the box
#   train/eval_box/tunnel.sh ...        # forward localhost:8000
#   train/eval_box/run_evals.sh --instance-id 12345 --gpu "RTX 3090" \
#       --usd-per-h 0.121
#
# The six jobs run concurrently.  Outputs go to NEW dirs so nothing mixes
# with the Kaggle runs:
#   states/eval/executor_v5_vast      (E7; prompts/snap copied from executor_v5)
#   states/eval/episodes_v6_vast      (E3)
#   states/eval/fr_episodes_v2_vast   (E6)
# Logs: scratch/serving/vast_eval/*.log.  With --instance-id the box is
# destroyed on exit (--keep-instance for the later live game run).
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

URL="http://127.0.0.1:8000/v1"
KEY_FILE="scratch/serving/kaggle_boot/pilot_api_key"
CA_FILE="scratch/serving/ca-bundle.crt"
ARMS="qwen qwen_sft"
INSTANCE_ID="${VAST_INSTANCE_ID:-}" GPU="" USD_PER_H="0"
VAST_HELPER="$HOME/.claude/skills/vast-ai/scripts/vast.py"
KEEP_INSTANCE=0
DRY_RUN=0
VAL_DECISIONS=0
VAL_MODELS="Qwen/Qwen3.5-9B,pokellmon-sft"
VAL_MIX="states/sft/mix/v3"
VAL_TAG="vast"
PY=""
LOG_DIR="scratch/serving/vast_eval"
E7_OUT="$ROOT/states/eval/executor_v5_vast"
E3_OUT="$ROOT/states/eval/episodes_v6_vast"
E6_OUT="$ROOT/states/eval/fr_episodes_v2_vast"
E7_SRC="$ROOT/states/eval/executor_v5"

usage() {
    cat <<'EOF'
usage: run_evals.sh [options]

  --url URL                vLLM base URL (default http://127.0.0.1:8000/v1)
  --arms "A B"             arms to run (default "qwen qwen_sft"); qwen_sft_NAME
                           runs the adapter served as NAME (boot.sh --lora)
  --key-file FILE          vLLM API key file
  --python PATH            python interpreter
  --instance-id ID         Vast instance id; enables teardown + cost ledger
  --gpu NAME               GPU name for the ledger
  --usd-per-h N            billed dollars per hour for the ledger
  --vast-helper PATH       vast.py helper used for destroy
  --keep-instance          do not destroy on exit (live game run next)
  --val-decisions          first run the val decision eval for all served models
  --val-models "A,B"       models for --val-decisions (default base + pokellmon-sft)
  --val-mix DIR            mix dir for --val-decisions (default states/sft/mix/v3)
  --val-tag TAG            output dir states/eval/val_decisions_TAG (default vast)
  --dry-run                print the commands, run nothing
EOF
}

die() { echo "run_evals: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --url) URL="$2"; shift 2 ;;
        --arms) ARMS="$2"; shift 2 ;;
        --key-file) KEY_FILE="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        --instance-id) INSTANCE_ID="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --usd-per-h) USD_PER_H="$2"; shift 2 ;;
        --vast-helper) VAST_HELPER="$2"; shift 2 ;;
        --keep-instance) KEEP_INSTANCE=1; shift ;;
        --val-decisions) VAL_DECISIONS=1; shift ;;
        --val-models) VAL_MODELS="$2"; shift 2 ;;
        --val-mix) VAL_MIX="$2"; shift 2 ;;
        --val-tag) VAL_TAG="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

[ -f "$KEY_FILE" ] || die "no API key file: $KEY_FILE"
if [ "$KEY_FILE" != "scratch/serving/kaggle_boot/pilot_api_key" ]; then
    echo "note: the eval arms read the key from scratch/serving/kaggle_boot/pilot_api_key" >&2
fi
if [ -z "$PY" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
ARMS=($ARMS)
# qwen_sft_NAME arms ask the server for the adapter served as NAME
# (boot.sh --lora NAME=DIR); eval_decisions.py registers them from this.
EVAL_LORA_ARMS=""
for arm in "${ARMS[@]}"; do
    case "$arm" in qwen_sft_*) EVAL_LORA_ARMS="$EVAL_LORA_ARMS ${arm#qwen_sft_}" ;; esac
done
export EVAL_LORA_ARMS

export POKELLMON_TARGET_FIXES=1
export EVAL_QWEN_URL="$URL"
export SSL_CERT_FILE="$ROOT/$CA_FILE"
export REQUESTS_CA_BUNDLE="$ROOT/$CA_FILE"

ledger() {
    [ -n "$INSTANCE_ID" ] || return 0
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] cost_ledger add --instance $INSTANCE_ID --gpu '$GPU' --usd-per-h $USD_PER_H --event $1"
        return 0
    fi
    python3 train/cost_ledger.py add --instance "$INSTANCE_ID" --gpu "$GPU" \
        --usd-per-h "$USD_PER_H" --event "$1" >/dev/null
}

DESTROYED=0
PIDS=()
cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    local pid
    if [ "${#PIDS[@]}" -gt 0 ]; then
        for pid in "${PIDS[@]}"; do
            kill "$pid" 2>/dev/null || true
        done
    fi
    if [ "$DRY_RUN" = 0 ] && [ "$KEEP_INSTANCE" = 0 ] &&
       [ -n "$INSTANCE_ID" ] && [ "$DESTROYED" = 0 ]; then
        echo "destroying instance $INSTANCE_ID"
        if python3 "$VAST_HELPER" destroy "$INSTANCE_ID"; then
            DESTROYED=1
            ledger destroyed
        else
            echo "DESTROY FAILED for $INSTANCE_ID; destroy it by hand!" >&2
        fi
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# -- E7 prompt files ---------------------------------------------------------
if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] ensure $E7_OUT has 100 prompt files and snap/ from $E7_SRC"
else
    mkdir -p "$E7_OUT" "$E3_OUT" "$E6_OUT" "$LOG_DIR"
    if [ "$(ls "$E7_OUT/prompts" 2>/dev/null | wc -l | tr -d ' ')" != 100 ] ||
       [ ! -d "$E7_OUT/snap" ]; then
        echo "copying E7 prompts and snapshots into $E7_OUT"
        mkdir -p "$E7_OUT/prompts" "$E7_OUT/snap"
        rsync -a "$E7_SRC/prompts/" "$E7_OUT/prompts/"
        rsync -a "$E7_SRC/snap/" "$E7_OUT/snap/"
    fi
    BUILT=$(ls "$E7_OUT/prompts" | wc -l | tr -d ' ')
    [ "$BUILT" = 100 ] || die "E7 v5_vast has $BUILT prompt files (want 100)"
fi

# -- server check ------------------------------------------------------------
if [ "$DRY_RUN" = 0 ]; then
    "$PY" - "$URL" "$KEY_FILE" <<'PY' || die "server not reachable at $URL (is the tunnel up?)"
import json, sys, urllib.request
url, key_file = sys.argv[1], sys.argv[2]
key = open(key_file).read().strip()
req = urllib.request.Request(url + "/models",
                             headers={"Authorization": f"Bearer {key}"})
try:
    with urllib.request.urlopen(req, timeout=30) as reply:
        data = json.loads(reply.read())
except Exception as exc:
    print(f"models check failed: {exc}", file=sys.stderr)
    raise SystemExit(1)
ids = [m.get("id") for m in data.get("data", [])]
print("models ->", ids)
PY
fi

ledger running

# -- optional val-decision step (cheap, before the expensive evals) ----------
if [ "$VAL_DECISIONS" = 1 ]; then
    VAL_OUT="$ROOT/states/eval/val_decisions_$VAL_TAG"
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] '
        printf '%q ' "$PY" train/eval_box/val_decisions.py --mix "$VAL_MIX" \
            --models "$VAL_MODELS" --base-url "$URL" \
            --api-key-file "$KEY_FILE" --out "$VAL_OUT" --show-battle
        printf '\n'
    else
        echo "$(date +%H:%M:%S) val decisions -> $VAL_OUT"
        if ! "$PY" train/eval_box/val_decisions.py --mix "$VAL_MIX" \
                --models "$VAL_MODELS" --base-url "$URL" \
                --api-key-file "$KEY_FILE" --out "$VAL_OUT" --show-battle \
                > "$LOG_DIR/val_decisions.log" 2>&1; then
            echo "val_decisions failed (see $LOG_DIR/val_decisions.log); continuing" >&2
        fi
    fi
fi

# -- the six jobs ------------------------------------------------------------
launch() {
    local name="$1" log="$2"
    shift 2
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] '
        printf '%q ' "$@"
        printf '>> %s 2>&1 &\n' "$log"
        return 0
    fi
    echo "$(date +%H:%M:%S) start $name"
    "$@" >> "$log" 2>&1 &
    PIDS+=("$!")
    NAMES+=("$name")
}
NAMES=()

for arm in "${ARMS[@]}"; do
    EXTRA=()
    [ "$arm" = qwen_sft ] && EXTRA=(EVAL_LORA_MODEL=pokellmon-sft)

    launch "${arm}_e7" "$LOG_DIR/${arm}_e7.log" \
        env EXECUTOR_OUT="$E7_OUT" ${EXTRA[@]+"${EXTRA[@]}"} \
        "$PY" -u spike/eval_executor.py run "$arm" 1 6
    launch "${arm}_e3" "$LOG_DIR/${arm}_e3.log" \
        env EPISODES_OUT="$E3_OUT" ${EXTRA[@]+"${EXTRA[@]}"} \
        "$PY" -u spike/eval_episodes.py play "$arm" 900000-900099 8
    launch "${arm}_e6" "$LOG_DIR/${arm}_e6.log" \
        env FR_EPISODES_OUT="$E6_OUT" ${EXTRA[@]+"${EXTRA[@]}"} \
        "$PY" -u spike/eval_fr_episodes.py play "$arm" 3
done

if [ "$DRY_RUN" = 1 ]; then
    exit 0
fi

FAIL=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "${NAMES[$i]} failed (see $LOG_DIR/${NAMES[$i]}.log)" >&2
        FAIL=1
    fi
done
echo "$(date +%H:%M:%S) evals finished (fail=$FAIL)"
exit "$FAIL"
