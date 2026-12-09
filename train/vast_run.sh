#!/usr/bin/env bash
# Push train/ and the data to a Vast.ai instance, run the SFT in screen/tmux,
# follow it, then pull the adapter and logs back.
#
# It NEVER rents, starts, stops or destroys an instance: pass the SSH details
# of a box you already have (the user confirms the price).  The SSH key path is
# only forwarded to ssh/rsync and never printed.  Anything after -- is passed
# straight to train/sft_lora.py, e.g.:
#
#   train/vast_run.sh --host 1.2.3.4 --port 22422 --key ~/.ssh/vast \
#       --run planner-v1 \
#       --train-data states/sft/planner/train.jsonl \
#       --val-data states/sft/planner/val.jsonl \
#       -- --epochs 3 --lora-r 16 --batch-size 1 --grad-accum 8
#
# Results land in states/sft/runs/<run>/ (git-ignored).
set -euo pipefail

HOST="" PORT="" REMOTE_USER="root" KEY="" RUN=""
REMOTE_DIR="pokellmon-train"   # relative to the login user's home
TRAIN_DATA="" VAL_DATA=""
EXTRA_DATA=()
INSTALL=1 INSTALL_UNSLOTH=1
TIMEOUT_MIN=0
TRAIN_ARGS=()

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

options:
  --host HOST --port PORT   Vast SSH endpoint (required)
  --user NAME              SSH user (default root)
  --key PATH               SSH private key
  --run NAME               run name, used remotely and under states/sft/runs (required)
  --train-data FILE        chat JSONL to train on (required)
  --val-data FILE          chat JSONL to validate on
  --data FILE              extra file to upload (repeatable)
  --remote-dir DIR         working dir on the box (default pokellmon-train)
  --no-install             skip the venv/pip setup on the box
  --no-unsloth             do not install unsloth (use the TRL/PEFT backend)
  --timeout-min N          stop following after N minutes (0 = wait; the
                           training keeps running on the box either way)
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
        --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
        --no-install) INSTALL=0; shift ;;
        --no-unsloth) INSTALL_UNSLOTH=0; shift ;;
        --timeout-min) TIMEOUT_MIN="$2"; shift 2 ;;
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
     -o ServerAliveInterval=30 -o ConnectTimeout=20)
RSYNC_SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)
if [ -n "$KEY" ]; then
    SSH+=(-i "$KEY")
    RSYNC_SSH+=(-i "$KEY")
fi
RSYNC=(rsync -az --exclude __pycache__ --exclude '*.pyc'
       -e "${RSYNC_SSH[*]}")

echo "pushing code and data to $TARGET:$REMOTE_DIR"
"${SSH[@]}" "$TARGET" \
    "mkdir -p '$REMOTE_DIR/train' '$REMOTE_DIR/data' '$REMOTE_DIR/logs' '$REMOTE_DIR/runs'"
"${RSYNC[@]}" train/ "$TARGET:$REMOTE_DIR/train/"
"${RSYNC[@]}" "$TRAIN_DATA" "$TARGET:$REMOTE_DIR/data/$(basename "$TRAIN_DATA")"
if [ -n "$VAL_DATA" ]; then
    "${RSYNC[@]}" "$VAL_DATA" "$TARGET:$REMOTE_DIR/data/$(basename "$VAL_DATA")"
fi
for path in "${EXTRA_DATA[@]}"; do
    [ -f "$path" ] || die "no such file: $path"
    "${RSYNC[@]}" "$path" "$TARGET:$REMOTE_DIR/data/$(basename "$path")"
done

REMOTE_ARGS=(--train "data/$(basename "$TRAIN_DATA")" --out "runs/$RUN")
if [ -n "$VAL_DATA" ]; then
    REMOTE_ARGS+=(--val "data/$(basename "$VAL_DATA")")
fi
REMOTE_ARGS+=("${TRAIN_ARGS[@]}")
printf -v QUOTED_ARGS '%q ' "${REMOTE_ARGS[@]}"

# The launcher runs on the box: install once, then train in the foreground of
# a detached screen/tmux so an SSH drop cannot kill it.
{
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    echo "cd \"\$HOME/$REMOTE_DIR\""
    if [ "$INSTALL" = 1 ]; then
        echo 'if [ ! -f .venv/.ready ]; then'
        echo '  python3 -m venv --system-site-packages .venv'
        echo '  .venv/bin/pip install --upgrade pip'
        echo '  .venv/bin/pip install -r train/requirements.txt'
        if [ "$INSTALL_UNSLOTH" = 1 ]; then
            # Unsloth pulls the torch/transformers it needs (CUDA only).
            echo '  .venv/bin/pip install unsloth unsloth_zoo || echo "unsloth install failed; the script falls back to TRL/PEFT"'
        fi
        echo '  touch .venv/.ready'
        echo 'fi'
    fi
    echo 'mkdir -p logs runs'
    echo "echo 'training: train/sft_lora.py $QUOTED_ARGS'"
    echo 'set +e'
    echo ".venv/bin/python train/sft_lora.py $QUOTED_ARGS 2>&1 | tee logs/$RUN.log"
    echo 'code=${PIPESTATUS[0]}'
    echo 'echo "$code" > logs/$RUN.exit'
    echo 'exit "$code"'
} | "${SSH[@]}" "$TARGET" "cat > '$REMOTE_DIR/run.sh'"

echo "starting screen sft-$RUN on $TARGET"
"${SSH[@]}" "$TARGET" "
    chmod +x '$REMOTE_DIR/run.sh'
    if command -v screen >/dev/null; then
        screen -dmS 'sft-$RUN' bash '$REMOTE_DIR/run.sh'
    elif command -v tmux >/dev/null; then
        tmux new-session -d -s 'sft-$RUN' \"bash '$REMOTE_DIR/run.sh'\"
    else
        nohup bash '$REMOTE_DIR/run.sh' >/dev/null 2>&1 &
        echo 'no screen or tmux: running under nohup'
    fi"

STARTED=$(date +%s)
echo "following $REMOTE_DIR/logs/$RUN.log (Ctrl-C stops following, not training)"
while :; do
    if "${SSH[@]}" "$TARGET" "test -f '$REMOTE_DIR/logs/$RUN.exit'" 2>/dev/null; then
        break
    fi
    if [ "$TIMEOUT_MIN" -gt 0 ] &&
       [ $(( $(date +%s) - STARTED )) -gt $(( TIMEOUT_MIN * 60 )) ]; then
        echo "timeout after ${TIMEOUT_MIN} min; training is left running on the box"
        exit 3
    fi
    sleep 60
    "${SSH[@]}" "$TARGET" "tail -n 2 '$REMOTE_DIR/logs/$RUN.log'" 2>/dev/null || true
done

CODE=$("${SSH[@]}" "$TARGET" "cat '$REMOTE_DIR/logs/$RUN.exit' 2>/dev/null || echo unknown")
mkdir -p "states/sft/runs/$RUN"
"${RSYNC[@]}" "$TARGET:$REMOTE_DIR/runs/$RUN/" "states/sft/runs/$RUN/" \
    || echo "no adapter to pull (training wrote nothing)"
"${RSYNC[@]}" "$TARGET:$REMOTE_DIR/logs/$RUN.log" "states/sft/runs/$RUN/" || true
echo "training exited $CODE; adapter and log in states/sft/runs/$RUN"
[ "$CODE" = 0 ] || exit 1
