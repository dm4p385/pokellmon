#!/usr/bin/env bash
# E7 + E3 + E6 + E5 (+ the low-HP probe) for EVERY arm against one vLLM
# server.
#
#   train/eval_box/boot.sh ...          # start the server on the box
#   train/eval_box/tunnel.sh ...        # forward localhost:8000
#   train/eval_box/run_evals.sh --instance-id 12345 --gpu "RTX 3090" \
#       --usd-per-h 0.121 --switches all \
#       --arms "qwen qwen_sft_v2e2 qwen_sft_v3"
#
# Outputs go to NEW dirs (a "_sw_<tag>" suffix when any prompt switch is on)
# so nothing mixes with the old no-switch or Kaggle runs:
#   states/eval/executor_v5_vast[_sw_TAG]      (E7)
#   states/eval/episodes_v6_vast[_sw_TAG]      (E3)
#   states/eval/fr_episodes_v2_vast[_sw_TAG]   (E6)
#   states/eval/battle_whole[_sw_TAG]          (E5 results)
#   states/eval/low_hp[_sw_TAG]                (low-HP probe)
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
LOW_HP=0
SWITCHES="target_fixes"
PY=""
LOG_DIR="scratch/serving/vast_eval"
E5_SEEDS="910000-910499"
E7_SRC="$ROOT/states/eval/executor_v5"

usage() {
    cat <<'EOF'
usage: run_evals.sh [options]

  --url URL                vLLM base URL (default http://127.0.0.1:8000/v1)
  --arms "A B"             arms to run (default "qwen qwen_sft"); qwen_sft_NAME
                           runs the adapter served as NAME (boot.sh --lora)
  --switches "S ..."       prompt switches to export: all, none, or names from
                           target_fixes facts_not_verdicts show_status
                           show_move_types field_items (default target_fixes)
  --low-hp                 also run the low-HP planner probe for every arm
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
        --switches) SWITCHES="$2"; shift 2 ;;
        --low-hp) LOW_HP=1; shift ;;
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

switch_env() {
    case "$1" in
        target_fixes) echo POKELLMON_TARGET_FIXES ;;
        facts_not_verdicts) echo POKELLMON_FACTS_NOT_VERDICTS ;;
        show_status) echo POKELLMON_SHOW_STATUS ;;
        show_move_types) echo POKELLMON_SHOW_MOVE_TYPES ;;
        field_items) echo POKELLMON_FIELD_ITEMS ;;
        *) return 1 ;;
    esac
}

switch_code() {
    case "$1" in
        target_fixes) echo tf ;;
        facts_not_verdicts) echo fnv ;;
        show_status) echo ss ;;
        show_move_types) echo smt ;;
        field_items) echo fi ;;
    esac
}

case "$SWITCHES" in
    all) SWITCHES="target_fixes facts_not_verdicts show_status show_move_types field_items" ;;
    none) SWITCHES="" ;;
esac
SWITCHES="${SWITCHES//,/ }"
for env_name in POKELLMON_TARGET_FIXES POKELLMON_FACTS_NOT_VERDICTS \
        POKELLMON_SHOW_STATUS POKELLMON_SHOW_MOVE_TYPES POKELLMON_FIELD_ITEMS; do
    unset "$env_name"
done
SWITCH_TAG=""
for name in $SWITCHES; do
    env_name=$(switch_env "$name") || die "unknown switch $name"
    export "$env_name=1"
    code=$(switch_code "$name")
    SWITCH_TAG="${SWITCH_TAG:+${SWITCH_TAG}_}$code"
done
[ -n "$SWITCH_TAG" ] || SWITCH_TAG=off
SUFFIX=""
[ "$SWITCH_TAG" != off ] && SUFFIX="_sw_$SWITCH_TAG"

E7_OUT="$ROOT/states/eval/executor_v5_vast$SUFFIX"
E3_OUT="$ROOT/states/eval/episodes_v6_vast$SUFFIX"
E6_OUT="$ROOT/states/eval/fr_episodes_v2_vast$SUFFIX"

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
if [ "$SWITCH_TAG" = off ]; then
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
else
    # The switches change the prompts, so old prompt files cannot be reused.
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] '
        printf '%q ' env EXECUTOR_OUT="$E7_OUT" "$PY" -u spike/eval_executor.py \
            build 900100-900199 6
        printf '\n'
    else
        mkdir -p "$E7_OUT" "$E3_OUT" "$E6_OUT" "$LOG_DIR"
        echo "building E7 prompts with switches $SWITCH_TAG into $E7_OUT"
        if ! EXECUTOR_OUT="$E7_OUT" "$PY" -u spike/eval_executor.py build \
                900100-900199 6 > "$LOG_DIR/e7_build.log" 2>&1; then
            die "E7 build failed (see $LOG_DIR/e7_build.log)"
        fi
    fi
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
    VAL_OUT="$ROOT/states/eval/val_decisions_$VAL_TAG$SUFFIX"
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

# -- E5 scenarios (scripted arms, CPU; the cache is resumable) ---------------
SPLIT=""
if [ "$DRY_RUN" = 1 ]; then
    SPLIT=$("$PY" spike/eval_battle_whole.py split-seeds "$E5_SEEDS" \
        2>/dev/null || true)
    printf '[dry] '
    printf '%q ' "$PY" spike/eval_battle_whole.py play "$E5_SEEDS" 3
    echo
    printf '[dry] SPLIT=$(%q ' "$PY"
    printf 'spike/eval_battle_whole.py split-seeds %s)' "$E5_SEEDS"
    [ -n "$SPLIT" ] && printf '   # from the cache now: %s' "$SPLIT"
    echo
    printf '[dry] '
    printf '%q ' "$PY" spike/eval_battle_whole.py heal-run "$E5_SEEDS"
    echo
else
    mkdir -p "$LOG_DIR"
    echo "$(date +%H:%M:%S) E5 scenarios (scripted arms)"
    if ! "$PY" -u spike/eval_battle_whole.py play "$E5_SEEDS" 3 \
            > "$LOG_DIR/e5_play.log" 2>&1; then
        echo "E5 play failed (see $LOG_DIR/e5_play.log)" >&2
    fi
    if ! "$PY" -u spike/eval_battle_whole.py heal-run "$E5_SEEDS" \
            > "$LOG_DIR/e5_heal_run.log" 2>&1; then
        echo "E5 heal-run failed (see $LOG_DIR/e5_heal_run.log)" >&2
    fi
    SPLIT=$("$PY" spike/eval_battle_whole.py split-seeds "$E5_SEEDS")
    echo "E5 strategy-split seeds: ${SPLIT:-none}"
fi

launch_e5() {
    local arm="$1" log="$2"
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] ( '
        if [ -n "$SPLIT" ]; then
            printf '%q ' "$PY" -u spike/eval_battle_whole.py run "$arm" "$SPLIT" 1
            printf '; '
        fi
        printf '%q ' "$PY" -u spike/eval_battle_whole.py run "$arm" "$E5_SEEDS" 1
        printf ') >> %s 2>&1 &\n' "$log"
        return 0
    fi
    echo "$(date +%H:%M:%S) start ${arm}_e5"
    (
        if [ -n "$SPLIT" ]; then
            "$PY" -u spike/eval_battle_whole.py run "$arm" "$SPLIT" 1
        fi
        "$PY" -u spike/eval_battle_whole.py run "$arm" "$E5_SEEDS" 1
    ) >> "$log" 2>&1 &
    PIDS+=("$!")
    NAMES+=("${arm}_e5")
}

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
    launch_e5 "$arm" "$LOG_DIR/${arm}_e5.log"
done

# -- optional low-HP planner probe ------------------------------------------
if [ "$LOW_HP" = 1 ]; then
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] '
        printf '%q ' "$PY" spike/eval_low_hp.py build
        echo
        for arm in "${ARMS[@]}"; do
            printf '[dry] '
            printf '%q ' "$PY" -u spike/eval_low_hp.py run "$arm"
            printf '>> %s 2>&1 &\n' "$LOG_DIR/${arm}_low_hp.log"
        done
    else
        echo "$(date +%H:%M:%S) low-HP probe prompts"
        if ! "$PY" -u spike/eval_low_hp.py build \
                > "$LOG_DIR/low_hp_build.log" 2>&1; then
            echo "low-HP build failed (see $LOG_DIR/low_hp_build.log)" >&2
        fi
        for arm in "${ARMS[@]}"; do
            launch "${arm}_low_hp" "$LOG_DIR/${arm}_low_hp.log" \
                "$PY" -u spike/eval_low_hp.py run "$arm"
        done
    fi
fi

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
