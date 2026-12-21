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
# With --spot (a Vast interruptible instance) the sync pass also pulls the
# newest complete checkpoint-* and watches actual_status.  When the instance is
# outbid (paused, disk kept) it waits up to --reclaim-wait-min for it to come
# back, then relaunches training with --resume; if it does not come back it
# pulls the logs, destroys the instance and prints the on-demand continuation
# steps (or rents one with --auto-fallback).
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
INSTALL=1 INSTALL_UNSLOTH=1 INSTALL_FLA=1
TIMEOUT_MIN=0
TRAIN_ARGS=()
MODEL="Qwen/Qwen3.5-9B"
PYTHON=""
INSTANCE_ID="${VAST_INSTANCE_ID:-}" GPU="" USD_PER_H="0"
VAST_HELPER="$HOME/.claude/skills/vast-ai/scripts/vast.py"
KEEP_INSTANCE=0
DRY_RUN=0
SPOT=0
RECLAIM_WAIT_MIN=15
FALLBACK_OFFER_QUERY=""
AUTO_FALLBACK=0
# On-demand fallback floor: 48 GB, <= $0.45/h, reliability >= 0.98,
# inet_down >= 500 Mbps, cuda >= 12.8, disk >= 60 GB.
DEFAULT_FALLBACK_QUERY='{"dph_total":{"lte":0.45},"reliability":{"gte":0.98},"inet_down":{"gte":500},"cuda_max_good":{"gte":12.8},"disk_space":{"gte":60}}'

usage() {
    awk 'NR >= 2 { if (/^set -euo/) exit; sub(/^# ?/, ""); print }' "$0"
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
  --no-fla                 do not install flash-linear-attention (fla) in the
                           install step (Qwen3.5 linear attention is very slow
                           without it: v3 lost an hour)
  --timeout-min N          abort, pull logs and destroy after N minutes
                           (0 = wait)
  --instance-id ID         Vast instance id; enables teardown + the cost ledger
  --gpu NAME               GPU name for the ledger (e.g. "RTX A6000")
  --usd-per-h N            billed dollars per hour for the ledger
  --vast-helper PATH       vast.py helper used for destroy/status
  --keep-instance          do NOT destroy on exit (default destroys when
                           --instance-id is given)
  --spot                   watch an interruptible instance: pull checkpoints,
                           wait out an outbid, resume, or give up and destroy
                           (needs --instance-id)
  --reclaim-wait-min N     minutes to wait for a reclaimed spot instance
                           before destroying it (default 15)
  --fallback-offer-query JSON
                           extra Vast filters merged over the fallback
                           defaults (48 GB, <= $0.45/h, reliability >= 0.98,
                           inet >= 500 Mbps, cuda >= 12.8, disk >= 60 GB)
  --auto-fallback          rent the cheapest qualifying on-demand offer when
                           the spot instance is not reclaimed (default off)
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
        --no-fla) INSTALL_FLA=0; shift ;;
        --timeout-min) TIMEOUT_MIN="$2"; shift 2 ;;
        --instance-id) INSTANCE_ID="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --usd-per-h) USD_PER_H="$2"; shift 2 ;;
        --vast-helper) VAST_HELPER="$2"; shift 2 ;;
        --keep-instance) KEEP_INSTANCE=1; shift ;;
        --spot) SPOT=1; shift ;;
        --reclaim-wait-min) RECLAIM_WAIT_MIN="$2"; shift 2 ;;
        --fallback-offer-query) FALLBACK_OFFER_QUERY="$2"; shift 2 ;;
        --auto-fallback) AUTO_FALLBACK=1; shift ;;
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
if [ "$SPOT" = 1 ] && [ -z "$INSTANCE_ID" ]; then
    die "--spot needs --instance-id (the instance to watch)"
fi
case "$RECLAIM_WAIT_MIN" in
    ''|*[!0-9]*) die "--reclaim-wait-min must be a whole number of minutes" ;;
esac
if [ -n "$FALLBACK_OFFER_QUERY" ]; then
    python3 -c 'import json, sys
q = json.loads(sys.argv[1])
assert isinstance(q, dict)' "$FALLBACK_OFFER_QUERY" 2>/dev/null \
        || die "--fallback-offer-query must be a JSON object"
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
    # The Vast SSH proxy drops connections now and then; a single dropped
    # rsync must not abort the run (and destroy the box), so retry it.
    local attempt
    for attempt in 1 2 3 4; do
        "${RSYNC[@]}" "$@" && return 0
        echo "rsync attempt $attempt failed; retrying in $((attempt * 15)) s" >&2
        sleep $((attempt * 15))
    done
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

# -- spot (interruptible) helpers -------------------------------------------

# actual_status of the instance, read-only.  "unknown" means the API did not
# answer: do not mistake that for a reclaim.
instance_state() {
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] python3 $VAST_HELPER show $INSTANCE_ID" >&2
        echo unknown
        return 0
    fi
    local raw state
    raw=$(python3 "$VAST_HELPER" show "$INSTANCE_ID" 2>/dev/null || true)
    state=$(printf '%s' "$raw" | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("actual_status") or "unknown")
except Exception:
    print("unknown")
' 2>/dev/null || true)
    printf '%s\n' "${state:-unknown}"
}

last_synced_step() {
    local dir="states/sft/runs/$RUN/checkpoints" step
    step=$(ls -1 "$dir" 2>/dev/null |
           sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' |
           sort -n | tail -n 1) || true
    if [ -n "$step" ]; then echo "step $step"; else echo "none"; fi
}

latest_local_checkpoint() {
    ls -1d "states/sft/runs/$RUN"/checkpoints/checkpoint-* 2>/dev/null |
        sed 's#.*/##' | sort -t- -k2 -n | tail -n 1 || true
}

# Keep only the two highest-step checkpoints (checkpoint-N sorts by N).
prune_checkpoints() {
    local dest="states/sft/runs/$RUN/checkpoints" step
    for step in $(ls -1 "$dest" 2>/dev/null |
                  sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' |
                  sort -n |
                  awk '{rows[NR]=$0} END {for (i=1; i<=NR-2; i++) print rows[i]}'); do
        echo "pruning $dest/checkpoint-$step (keeping the last 2)"
        rm -rf "$dest/checkpoint-$step"
    done
}

# Pull the newest checkpoint that is complete (has trainer_state.json).  Copy
# into a staging name first, so a half-copied folder never looks complete.
sync_newest_checkpoint() {
    local dest="states/sft/runs/$RUN/checkpoints" remote="$REMOTE_DIR/runs/$RUN"
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] rsync the newest complete checkpoint-* from $TARGET:$remote into $dest (keep 2)"
        return 0
    fi
    local newest step local_max staging
    newest=$("${SSH[@]}" "$TARGET" \
        "for d in \$(ls -1dt '$remote'/checkpoint-* 2>/dev/null); do
             [ -f \"\$d/trainer_state.json\" ] && basename \"\$d\" && break
         done" 2>/dev/null) || true
    [ -n "$newest" ] || return 0
    step=${newest#checkpoint-}
    local_max=$(latest_local_checkpoint)
    local_max=${local_max#checkpoint-}
    if [ -n "$local_max" ] && [ "$step" -lt "$local_max" ]; then
        return 0
    fi
    mkdir -p "$dest"
    staging="$dest/.$newest.partial"
    rm -rf "$staging"
    if copy "$TARGET:$remote/$newest/" "$staging/" >/dev/null 2>&1; then
        rm -rf "$dest/$newest"
        mv "$staging" "$dest/$newest"
        echo "synced $newest"
        prune_checkpoints
    else
        rm -rf "$staging"
        echo "checkpoint $newest sync failed; will retry" >&2
    fi
}

SYNC_PID=""
sync_once() {
    mkdir -p "states/sft/runs/$RUN"
    copy --exclude 'checkpoint-*' "$TARGET:$REMOTE_DIR/runs/$RUN/" \
        "states/sft/runs/$RUN/" >/dev/null 2>&1 || true
    copy "$TARGET:$REMOTE_DIR/logs/$RUN.log" \
        "states/sft/runs/$RUN/train.log" >/dev/null 2>&1 || true
    sync_newest_checkpoint
}

relaunch_resume() {
    echo "spot instance is back; waiting for ssh on $TARGET"
    local i
    for i in $(seq 1 30); do
        if "${SSH[@]}" -o ConnectTimeout=10 -o BatchMode=yes "$TARGET" true \
                >/dev/null 2>&1; then
            break
        fi
        if [ "$i" = 30 ]; then
            echo "ssh did not come back after 5 min" >&2
            return 1
        fi
        sleep 10
    done
    echo "relaunching training with --resume"
    remote "cd '$REMOTE_DIR' && rm -f 'logs/$RUN.exit' && \
        if command -v screen >/dev/null; then \
            screen -S 'sft-$RUN' -X quit 2>/dev/null || true; \
            screen -dmS 'sft-$RUN' bash run.sh --resume; \
        elif command -v tmux >/dev/null; then \
            tmux kill-session -t 'sft-$RUN' 2>/dev/null || true; \
            tmux new-session -d -s 'sft-$RUN' 'bash run.sh --resume'; \
        else \
            nohup bash run.sh --resume >/dev/null 2>&1 & \
        fi"
}

# An outbid spot instance is paused (processes killed, disk kept).  Wait for it
# to come back and resume, or give up, destroy it and print the fallback.
reclaim() {
    local why="$1" state deadline prefix=""
    [ "$DRY_RUN" = 1 ] && prefix="[dry] "
    echo "${prefix}RECLAIMED at $(date -u +%Y-%m-%dT%H:%M:%SZ): actual_status $why, last synced checkpoint $(last_synced_step)"
    ledger paused
    deadline=$(( $(date +%s) + RECLAIM_WAIT_MIN * 60 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if [ "$DRY_RUN" = 1 ]; then
            echo "[dry] wait up to $RECLAIM_WAIT_MIN min for the instance to run again"
            break
        fi
        sleep 60
        state=$(instance_state)
        echo "$(date +%H:%M:%S) spot status: $state"
        if [ "$state" = running ]; then
            ledger resumed
            if relaunch_resume; then
                FAIL_SINCE=""
                return 0
            fi
            break
        fi
    done
    echo "spot instance $INSTANCE_ID did not come back within $RECLAIM_WAIT_MIN min"
    sync_once || true
    destroy_instance
    fallback_instructions
    if [ "$AUTO_FALLBACK" = 1 ]; then
        auto_fallback || true
    fi
    CODE=1
    STATE=reclaimed
    return 1
}

fallback_query() {
    python3 - "$DEFAULT_FALLBACK_QUERY" "$FALLBACK_OFFER_QUERY" <<'PY'
import json, sys
query = json.loads(sys.argv[1])
if sys.argv[2].strip():
    query.update(json.loads(sys.argv[2]))
print(json.dumps(query, separators=(",", ":")))
PY
}

fallback_instructions() {
    local latest key_flag val_flag
    latest=$(latest_local_checkpoint)
    [ -n "$latest" ] || latest="checkpoint-<step>"
    key_flag=""
    [ -n "$KEY" ] && key_flag="--key <YOUR_SSH_KEY>"
    val_flag=""
    [ -n "$VAL_DATA" ] && val_flag="--val-data $VAL_DATA"
    cat <<EOF

To continue on an on-demand box:

  1. rent the cheapest matching on-demand 48 GB offer (<= \$0.45/h,
     reliability >= 0.98, inet_down >= 500 Mbps, cuda_max_good >= 12.8,
     disk >= 60 GB):
       python3 $VAST_HELPER offers --vram 48000 --max-price 0.45 --limit 20 \\
           --query '$(fallback_query)'
       python3 $VAST_HELPER create --offer <OFFER_ID> --disk 60 --label pokellmon-$RUN

  2. upload the newest local checkpoint into the box's output dir:
       rsync -az --rsync-path="mkdir -p $REMOTE_DIR/runs/$RUN && rsync" \\
           states/sft/runs/$RUN/checkpoints/$latest/ \\
           $REMOTE_USER@<NEW_IP>:<NEW_PORT>:$REMOTE_DIR/runs/$RUN/$latest/

  3. rerun this script with --resume and the same data/flags:
       train/vast_run.sh --host <NEW_IP> --port <NEW_PORT> $key_flag \\
           --instance-id <NEW_INSTANCE_ID> --run $RUN \\
           --train-data $TRAIN_DATA $val_flag \\
           -- --resume <the same training flags>

  Narrow the offer search with, e.g.,
  --fallback-offer-query '{"gpu_name": {"in": ["RTX A6000"]}}'.
EOF
}

# The optional plus: rent the fallback automatically (never above the caps in
# DEFAULT_FALLBACK_QUERY).  It only rents and logs the ledger; steps 2-3 above
# are still printed for the user.
auto_fallback() {
    local query row id price gpu reply new
    query=$(fallback_query)
    if [ "$DRY_RUN" = 1 ]; then
        echo "[dry] python3 $VAST_HELPER offers --vram 48000 --max-price 0.45 --limit 20 --query '$query'"
        echo "[dry] python3 $VAST_HELPER create --offer <cheapest> --disk 60 --label pokellmon-$RUN"
        return 0
    fi
    [ "$DESTROYED" = 1 ] || {
        echo "auto-fallback: the spot instance was not destroyed; not renting" >&2
        return 1
    }
    row=$(python3 "$VAST_HELPER" offers --vram 48000 --max-price 0.45 \
              --limit 20 --query "$query" 2>/dev/null | head -n 1) || true
    if [ -z "$row" ]; then
        echo "auto-fallback: no on-demand offer matches" >&2
        return 1
    fi
    id=$(printf '%s' "$row" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
    price=$(printf '%s' "$row" | python3 -c 'import json,sys; print(json.load(sys.stdin)["usd_per_h"])')
    gpu=$(printf '%s' "$row" | python3 -c 'import json,sys; print(json.load(sys.stdin)["gpu"])')
    echo "auto-fallback: renting offer $id ($gpu, \$$price/h)"
    reply=$(python3 "$VAST_HELPER" create --offer "$id" --disk 60 \
                --label "pokellmon-$RUN" --price "$price") || true
    new=$(printf '%s' "$reply" | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("instance_id") or "")
except Exception:
    print("")
' 2>/dev/null || true)
    if [ -z "$new" ]; then
        echo "auto-fallback: create failed: $reply" >&2
        return 1
    fi
    KEEP_INSTANCE=1  # the EXIT trap must not destroy the box we just rented
    INSTANCE_ID="$new"
    GPU="$gpu"
    USD_PER_H="$price"
    ledger created
    ledger running
    echo "auto-fallback: rented instance $new; connect with:"
    python3 "$VAST_HELPER" ssh "$new" || true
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
    if [ "$INSTALL_FLA" = 1 ]; then
        echo 'if ! $PY -c "import fla" >/dev/null 2>&1; then'
        if [ "$INSTALL" = 1 ]; then
            echo '  $PY -m pip install flash-linear-attention || echo "fla install failed; expect slow linear attention (v3 lost an hour)"'
        fi
        echo '  $PY -c "import fla" >/dev/null 2>&1 || echo "WARNING: flash-linear-attention (fla) not importable; v3 lost an hour without it"'
        echo 'fi'
    fi
    echo "echo 'training: train/sft_lora.py $QUOTED_ARGS'"
    echo 'set +e'
    # "$@" lets a relaunch after a spot reclaim append --resume; tee -a keeps
    # the log from the earlier attempt.
    echo "\$PY train/sft_lora.py $QUOTED_ARGS \"\$@\" 2>&1 | tee -a logs/$RUN.log"
    echo 'code=${PIPESTATUS[0]}'
    echo "echo \"\$code\" > logs/$RUN.exit"
    echo 'exit "$code"'
} | if [ "$DRY_RUN" = 1 ]; then
        # Show the launcher itself: the dry run otherwise hides what it would write.
        sed 's/^/[dry] run.sh: /'
    else
        remote "cat > '$REMOTE_DIR/run.sh'"
    fi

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
    if [ "$SPOT" = 1 ]; then
        echo "[dry] --spot: watch actual_status via $VAST_HELPER show $INSTANCE_ID; on an outbid wait ${RECLAIM_WAIT_MIN} min, then relaunch with --resume or destroy and print the on-demand fallback"
        # Exercise the reclaim path itself: no sleep, no API call, no destroy.
        reclaim stopped || true
    fi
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
    if [ "$SPOT" = 1 ]; then
        SPOT_STATE=$(instance_state)
        case "$SPOT_STATE" in
            running|unknown) ;;
            *)
                if ! reclaim "$SPOT_STATE"; then
                    break
                fi
                ;;
        esac
    fi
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
        LOSS_LIMIT=600
        # While spot-paused the ssh is expected to fail; give the reclaim
        # window plus 5 min before treating it as a lost box.
        [ "$SPOT" = 1 ] && LOSS_LIMIT=$(( RECLAIM_WAIT_MIN * 60 + 300 ))
        echo "ssh to $TARGET failed; will destroy after $(( LOSS_LIMIT / 60 )) min without contact" >&2
        if [ $(( $(date +%s) - FAIL_SINCE )) -gt "$LOSS_LIMIT" ]; then
            echo "ssh lost for more than $(( LOSS_LIMIT / 60 )) min; aborting" >&2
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
if [ "$STATE" = reclaimed ]; then
    echo "the spot instance was reclaimed and did not come back; follow the on-demand steps above"
    exit 1
fi
if [ "${CODE:-}" = 0 ] || [ "$STATE" = done ]; then
    exit 0
fi
exit 1
