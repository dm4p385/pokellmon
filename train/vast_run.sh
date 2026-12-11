#!/usr/bin/env bash
# Push train/ and the data to a Vast.ai instance, run the SFT in screen/tmux,
# follow it, stream the run's output back every 60 s, then pull the adapter and
# logs and DESTROY the instance.
#
# It never rents an instance: pass the SSH details of a box you already have
# (the user confirms the price).  With --instance-id it tears the box down on
# every exit path (done, error, ssh loss > 10 min, Ctrl-C), so nothing is left
# billing.  --keep-instance is the explicit escape hatch when you want to reuse
# the box.  The SSH key path is only forwarded to ssh/rsync and never printed.
#
# Intended image (no pip install needed): unsloth/unsloth:core, which carries
# torch + transformers v5 + peft + trl + unsloth.  The script auto-detects a
# python that can import the training stack and only builds a venv when it
# cannot.  Anything after -- is passed straight to train/sft_lora.py, e.g.:
#
#   train/vast_run.sh --host 1.2.3.4 --port 22422 --key ~/.ssh/vast \
#       --instance-id 12345 --gpu "RTX A6000" --usd-per-h 0.403 \
#       --run planner-v1 \
#       --train-data states/sft/planner/train.jsonl \
#       --val-data states/sft/planner/val.jsonl \
#       -- --epochs 3 --lora-r 16 --batch-size 1 --grad-accum 8
#
# Results land in states/sft/runs/<run>/ (git-ignored) and every event is
# appended to states/sft/runs/cost_ledger.jsonl.
set -euo pipefail

HOST="" PORT="" REMOTE_USER="root" KEY="" RUN=""
REMOTE_DIR="pokellmon-train"   # relative to the login user's home
TRAIN_DATA="" VAL_DATA=""
EXTRA_DATA=()
INSTALL=1 INSTALL_UNSLOTH=1
TIMEOUT_MIN=0
TRAIN_ARGS=()
MODEL="Qwen/Qwen3.5-9B"
PYTHON=""
INSTANCE_ID="${VAST_INSTANCE_ID:-}" GPU="" USD_PER_H="0"
VAST_HELPER="$HOME/.claude/skills/vast-ai/scripts/vast.py"
KEEP_INSTANCE=0
DRY_RUN=0

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

options:
  --host HOST --port PORT   Vast SSH endpoint (required)
  --user NAME              SSH user (default root)
  --key PATH               SSH private key
  --run NAME               run name, used remotely and under states/sft/runs (required)
  --train-data FILE        chat JSONL to train on (required)
  --val-data FILE          chat JSONL to validate on
  --data FILE              extra file to upload (repeatable)
  --model NAME             HF model to pre-download (default Qwen/Qwen3.5-9B)
  --remote-dir DIR         working dir on the box (default pokellmon-train)
  --python PATH            python on the box (default: auto-detect)
  --no-install             skip the venv/pip setup on the box
  --no-unsloth             do not install unsloth (use the TRL/PEFT backend)
  --timeout-min N          abort, pull logs and destroy after N minutes
                           (0 = wait)
  --instance-id ID         Vast instance id; enables teardown + the cost ledger
  --gpu NAME               GPU name for the ledger (e.g. "RTX A6000")
  --usd-per-h N            billed dollars per hour for the ledger
  --vast-helper PATH       vast.py helper used for destroy
  --keep-instance          do NOT destroy on exit (default destroys when
                           --instance-id is given)
  --dry-run                print the commands, run nothing remote
  -- TRAIN ARGS...         extra flags for train/sft_lora.py
EOF
}

die() { echo "vast_run: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --user) REMOTE_USER="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --run) RUN="$2"; shift 2 ;;
        --train-data) TRAIN_DATA="$2"; shift 2 ;;
        --val-data) VAL_DATA="$2"; shift 2 ;;
        --data) EXTRA_DATA+=("$2"); shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --no-install) INSTALL=0; shift ;;
        --no-unsloth) INSTALL_UNSLOTH=0; shift ;;
        --timeout-min) TIMEOUT_MIN="$2"; shift 2 ;;
        --instance-id) INSTANCE_ID="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --usd-per-h) USD_PER_H="$2"; shift 2 ;;
        --vast-helper) VAST_HELPER="$2"; shift 2 ;;
        --keep-instance) KEEP_INSTANCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --) shift; TRAIN_ARGS=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

[ -n "$HOST" ] || die "--host is required"
[ -n "$PORT" ] || die "--port is required"
[ -n "$RUN" ] || die "--run is required"
[ -n "$TRAIN_DATA" ] || die "--train-data is required"
[ -f "$TRAIN_DATA" ] || die "no such file: $TRAIN_DATA"
if [ -n "$VAL_DATA" ] && [ ! -f "$VAL_DATA" ]; then
    die "no such file: $VAL_DATA"
fi

TARGET="$REMOTE_USER@$HOST"
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new
     -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=20)
RSYNC_SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)
if [ -n "$KEY" ]; then
    SSH+=(-i "$KEY")
    RSYNC_SSH+=(-i "$KEY")
fi
RSYNC=(rsync -az --exclude __pycache__ --exclude '*.pyc'
       -e "${RSYNC_SSH[*]}")

# -- helpers -----------------------------------------------------------------
remote() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] ssh $TARGET $*"
        return 0
    fi
    "${SSH[@]}" "$TARGET" "$@"
}

copy() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] rsync $*"
        return 0
    fi
    "${RSYNC[@]}" "$@"
}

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
destroy_instance() {
    [ "$DESTROYED" = 1 ] && return 0
    [ "$KEEP_INSTANCE" = 1 ] && { echo "keeping instance (--keep-instance)"; return 0; }
    if [ -z "$INSTANCE_ID" ]; then
        echo "WARNING: no --instance-id; cannot destroy the instance" >&2
        return 0
    fi
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] python3 $VAST_HELPER destroy $INSTANCE_ID"
        DESTROYED=1
        return 0
    fi
    echo "destroying instance $INSTANCE_ID"
    local i
    for i in 1 2 3; do
        if python3 "$VAST_HELPER" destroy "$INSTANCE_ID"; then
            DESTROYED=1
            ledger destroyed
            return 0
        fi
        sleep 5
    done
    echo "DESTROY FAILED for $INSTANCE_ID; destroy it by hand!" >&2
}

SYNC_PID=""
sync_once() {
    mkdir -p "states/sft/runs/$RUN"
    copy "$TARGET:$REMOTE_DIR/runs/$RUN/" "states/sft/runs/$RUN/" \
        >/dev/null 2>&1 || true
    copy "$TARGET:$REMOTE_DIR/logs/$RUN.log" \
        "states/sft/runs/$RUN/train.log" >/dev/null 2>&1 || true
}

FINISHED=0
cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if [ -n "$SYNC_PID" ]; then
        kill "$SYNC_PID" 2>/dev/null || true
        wait "$SYNC_PID" 2>/dev/null || true
    fi
    if [ "$FINISHED" != 1 ] && [ "$DRY_RUN" = 0 ]; then
        echo "cleanup: pulling the last logs" >&2
        sync_once || true
    fi
    destroy_instance
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# A one-line local summary from status.json / metrics.jsonl / the log tail.
summarise() {
    printf '%s\n' "$1" | python3 -c '
import json, sys
status = metrics = tail = None
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        row = json.loads(line)
    except ValueError:
        tail = line
        continue
    if "state" in row:
        status = row
    elif "loss" in row:
        metrics = row
parts = []
if status:
    parts.append("state=" + str(status.get("state")) +
                 " step=" + str(status.get("step", "?")))
if metrics:
    parts.append("step=" + str(metrics.get("step", "?")) +
                 " loss=" + str(metrics.get("loss", "?"))[:7])
if tail:
    parts.append(tail[:90])
print(" | ".join(parts) if parts else "no progress yet")
'
}

ledger running

# -- 1. HF model download in parallel with the upload ------------------------
if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] upload hf_download.sh and start it in the background"
else
    remote "mkdir -p '$REMOTE_DIR/train' '$REMOTE_DIR/data' '$REMOTE_DIR/logs' '$REMOTE_DIR/runs'"
    HF_SCRIPT=$(mktemp)
    cat > "$HF_SCRIPT" <<'EOF'
#!/usr/bin/env bash
set -u
MODEL="$1"
python3 - "$MODEL" <<'PY'
import os, sys
try:
    import hf_transfer  # noqa: F401
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
except ImportError:
    pass
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], max_workers=8)
PY
EOF
    copy "$HF_SCRIPT" "$TARGET:$REMOTE_DIR/hf_download.sh"
    rm -f "$HF_SCRIPT"
    # Returns immediately; the download runs on the box next to the upload.
    remote "cd '$REMOTE_DIR' && nohup bash hf_download.sh '$MODEL' > logs/hf_download.log 2>&1 & echo started hf download"
fi

# -- 2. code and data --------------------------------------------------------
echo "pushing code and data to $TARGET:$REMOTE_DIR"
copy train/ "$TARGET:$REMOTE_DIR/train/"
copy "$TRAIN_DATA" "$TARGET:$REMOTE_DIR/data/$(basename "$TRAIN_DATA")"
if [ -n "$VAL_DATA" ]; then
    copy "$VAL_DATA" "$TARGET:$REMOTE_DIR/data/$(basename "$VAL_DATA")"
fi
for path in ${EXTRA_DATA[@]+"${EXTRA_DATA[@]}"}; do
    [ -f "$path" ] || die "no such file: $path"
    copy "$path" "$TARGET:$REMOTE_DIR/data/$(basename "$path")"
done

REMOTE_ARGS=(--train "data/$(basename "$TRAIN_DATA")" --out "runs/$RUN")
if [ -n "$VAL_DATA" ]; then
    REMOTE_ARGS+=(--val "data/$(basename "$VAL_DATA")")
fi
if [ "${#TRAIN_ARGS[@]}" -gt 0 ]; then
    REMOTE_ARGS+=("${TRAIN_ARGS[@]}")
fi
printf -v QUOTED_ARGS '%q ' "${REMOTE_ARGS[@]}"

# -- 3. the launcher ---------------------------------------------------------
{
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    echo "cd \"\$HOME/$REMOTE_DIR\""
    echo 'mkdir -p logs runs'
    if [ -n "$PYTHON" ]; then
        echo "PY='$PYTHON'"
    else
        # Prefer a python that already has the training stack (the image).
        echo 'PY=python3'
        echo 'if ! $PY -c "import torch, transformers, peft" >/dev/null 2>&1; then'
        echo '  PY=.venv/bin/python'
        echo 'fi'
    fi
    if [ "$INSTALL" = 1 ]; then
        echo 'if ! $PY -c "import torch, transformers, peft" >/dev/null 2>&1; then'
        echo '  python3 -m venv --system-site-packages .venv'
        echo '  .venv/bin/pip install --upgrade pip'
        echo '  .venv/bin/pip install -r train/requirements.txt'
        if [ "$INSTALL_UNSLOTH" = 1 ]; then
            # Unsloth pulls the torch/transformers it needs (CUDA only).
            echo '  .venv/bin/pip install unsloth unsloth_zoo || echo "unsloth install failed; the script falls back to TRL/PEFT"'
        fi
        echo '  PY=.venv/bin/python'
        echo 'fi'
    fi
    echo "echo 'training: train/sft_lora.py $QUOTED_ARGS'"
    echo 'set +e'
    echo "\$PY train/sft_lora.py $QUOTED_ARGS 2>&1 | tee logs/$RUN.log"
    echo 'code=${PIPESTATUS[0]}'
    echo 'echo "$code" > logs/$RUN.exit'
    echo 'exit "$code"'
} | remote "cat > '$REMOTE_DIR/run.sh'"

echo "starting screen sft-$RUN on $TARGET"
remote "
    chmod +x '$REMOTE_DIR/run.sh'
    if command -v screen >/dev/null; then
        screen -dmS 'sft-$RUN' bash '$REMOTE_DIR/run.sh'
    elif command -v tmux >/dev/null; then
        tmux new-session -d -s 'sft-$RUN' \"bash '$REMOTE_DIR/run.sh'\"
    else
        nohup bash '$REMOTE_DIR/run.sh' >/dev/null 2>&1 &
        echo 'no screen or tmux: running under nohup'
    fi"

# -- 4. follow + sync every 60 s ---------------------------------------------
if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] follow status.json and rsync states/sft/runs/$RUN every 60 s"
    FINISHED=1
    exit 0
fi
(
    while :; do
        sleep 60
        sync_once
    done
) &
SYNC_PID=$!

STARTED=$(date +%s)
FAIL_SINCE=""
CODE=""
STATE=""
echo "following $REMOTE_DIR/logs/$RUN.log (Ctrl-C pulls logs and destroys)"
while :; do
    if PROGRESS=$("${SSH[@]}" "$TARGET" "
            cat '$REMOTE_DIR/runs/$RUN/status.json' 2>/dev/null
            tail -n 1 '$REMOTE_DIR/runs/$RUN/metrics.jsonl' 2>/dev/null
            tail -n 1 '$REMOTE_DIR/logs/$RUN.log' 2>/dev/null
            if [ -f '$REMOTE_DIR/logs/$RUN.exit' ]; then
                echo \"__EXIT__\$(cat '$REMOTE_DIR/logs/$RUN.exit')\"
            fi" 2>/dev/null); then
        FAIL_SINCE=""
        echo "$(date +%H:%M:%S) $(summarise "$PROGRESS")"
        STATE=$(printf '%s\n' "$PROGRESS" | python3 -c '
import json, sys
for line in sys.stdin:
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if "state" in row:
        print(row["state"])
' | tail -n 1)
        if printf '%s\n' "$PROGRESS" | grep -q '^__EXIT__'; then
            CODE=$(printf '%s\n' "$PROGRESS" | sed -n 's/^__EXIT__//p' | tail -n 1)
            break
        fi
        case "$STATE" in
            done|aborted|error|failed) break ;;
        esac
    else
        [ -n "$FAIL_SINCE" ] || FAIL_SINCE=$(date +%s)
        echo "ssh to $TARGET failed; will destroy after 10 min without contact" >&2
        if [ $(( $(date +%s) - FAIL_SINCE )) -gt 600 ]; then
            echo "ssh lost for more than 10 min; aborting" >&2
            break
        fi
    fi
    if [ "$TIMEOUT_MIN" -gt 0 ] &&
       [ $(( $(date +%s) - STARTED )) -gt $(( TIMEOUT_MIN * 60 )) ]; then
        echo "timeout after ${TIMEOUT_MIN} min; pulling logs and destroying"
        break
    fi
    sleep 60
done

kill "$SYNC_PID" 2>/dev/null || true
wait "$SYNC_PID" 2>/dev/null || true
SYNC_PID=""
sync_once
FINISHED=1

mkdir -p "states/sft/runs/$RUN"
echo "training exited ${CODE:-unknown} (state ${STATE:-unknown}); logs and adapter in states/sft/runs/$RUN"
if [ "${CODE:-}" = 0 ] || [ "$STATE" = done ]; then
    exit 0
fi
exit 1
