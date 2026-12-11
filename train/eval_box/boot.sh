#!/usr/bin/env bash
# Boot the eval server on an already-rented Vast box (rent-agnostic).
#
# Uploads the LoRA adapter and the API key file, starts vLLM 0.34 in the
# vLLM image with the base model AND the adapter, waits until /v1/models lists
# both Qwen/Qwen3.5-9B and pokellmon-sft, then prints an nvidia-smi memory
# check.  It never rents or destroys anything: run_evals.sh owns teardown.
#
#   train/eval_box/boot.sh --host HOST --port PORT --key ~/.ssh/vast \
#       --adapter states/sft/runs/v1
#
# The box should be created from vllm/vllm-openai:v0.34.0 (SSH runtype; Vast
# replaces the image entrypoint, so vLLM is started by this script, not by the
# image).  The API key is read from a file and never printed.
set -euo pipefail

HOST="" PORT="" REMOTE_USER="root" KEY=""
ADAPTER="" MODEL="Qwen/Qwen3.5-9B"
LORA_NAME="pokellmon-sft"
API_KEY_FILE="scratch/serving/kaggle_boot/pilot_api_key"
REMOTE_DIR="pokellmon-eval"
DRY_RUN=0

usage() {
    cat <<'EOF'
usage: boot.sh --host HOST --port PORT [options]

  --host HOST --port PORT   Vast SSH endpoint (required)
  --user NAME              SSH user (default root)
  --key PATH               SSH private key
  --adapter DIR            LoRA adapter folder (required; has adapter_config.json)
  --model NAME             base model (default Qwen/Qwen3.5-9B)
  --lora-name NAME         served adapter name (default pokellmon-sft)
  --api-key-file FILE      vLLM API key (default scratch/serving/kaggle_boot/pilot_api_key)
  --remote-dir DIR         working dir on the box (default pokellmon-eval)
  --dry-run                print the commands, run nothing remote
EOF
}

die() { echo "boot: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --user) REMOTE_USER="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --adapter) ADAPTER="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --lora-name) LORA_NAME="$2"; shift 2 ;;
        --api-key-file) API_KEY_FILE="$2"; shift 2 ;;
        --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

[ -n "$HOST" ] || die "--host is required"
[ -n "$PORT" ] || die "--port is required"
[ -n "$ADAPTER" ] || die "--adapter is required"
[ -f "$ADAPTER/adapter_config.json" ] || die "no adapter_config.json in $ADAPTER"
[ -f "$API_KEY_FILE" ] || die "no API key file: $API_KEY_FILE"

TARGET="$REMOTE_USER@$HOST"
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new
     -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ConnectTimeout=20)
RSYNC_SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)
if [ -n "$KEY" ]; then
    SSH+=(-i "$KEY")
    RSYNC_SSH+=(-i "$KEY")
fi
RSYNC=(rsync -az -e "${RSYNC_SSH[*]}")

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

echo "uploading adapter and key to $TARGET:$REMOTE_DIR"
remote "mkdir -p '$REMOTE_DIR/logs' '$REMOTE_DIR/adapter'"
copy "$ADAPTER/" "$TARGET:$REMOTE_DIR/adapter/"
copy "$API_KEY_FILE" "$TARGET:$REMOTE_DIR/pilot_api_key"
remote "chmod 600 '$REMOTE_DIR/pilot_api_key'"

remote "cat > '$REMOTE_DIR/start_vllm.sh'" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$HOME/$REMOTE_DIR"
API_KEY=\$(cat pilot_api_key)
export HF_HOME="\$HOME/$REMOTE_DIR/hf"
export HUGGINGFACE_HUB_CACHE="\$HOME/$REMOTE_DIR/hf/hub"
exec python3 -m vllm.entrypoints.openai.api_server \\
    --model $MODEL --served-model-name $MODEL \\
    --host 127.0.0.1 --port 8000 \\
    --api-key "\$API_KEY" --dtype float16 \\
    --max-model-len 8192 --gpu-memory-utilization 0.90 \\
    --tensor-parallel-size 1 \\
    --enable-lora --max-loras 1 --max-lora-rank 16 \\
    --lora-modules $LORA_NAME=adapter \\
    --limit-mm-per-prompt '{"image": 0, "video": 0}'
EOF

remote "cat > '$REMOTE_DIR/check_models.sh'" <<'EOF'
#!/usr/bin/env bash
API_KEY=$(cat pilot_api_key)
curl -sf -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models
EOF

echo "starting vLLM (base + $LORA_NAME) on $TARGET"
remote "chmod +x '$REMOTE_DIR/start_vllm.sh' '$REMOTE_DIR/check_models.sh'
    cd '$REMOTE_DIR'
    if command -v screen >/dev/null; then
        screen -dmS vllm bash start_vllm.sh
    else
        nohup bash start_vllm.sh > logs/vllm.log 2>&1 &
    fi"

if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] poll /v1/models until $MODEL and $LORA_NAME are listed"
    exit 0
fi

echo "waiting for /v1/models to list $MODEL and $LORA_NAME (up to 30 min)"
DEADLINE=$(( $(date +%s) + 1800 ))
while :; do
    MODELS=$(remote "cd '$REMOTE_DIR' && bash check_models.sh" 2>/dev/null || true)
    if printf '%s' "$MODELS" | python3 -c '
import json, sys
want = {sys.argv[1], sys.argv[2]}
try:
    ids = {m["id"] for m in json.load(sys.stdin).get("data", [])}
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if want <= ids else 1)
' "$MODEL" "$LORA_NAME"; then
        echo "server ready: $MODEL and $LORA_NAME"
        break
    fi
    if [ "$(date +%s)" -gt "$DEADLINE" ]; then
        echo "timed out waiting for vLLM; see $REMOTE_DIR/logs/vllm.log" >&2
        remote "tail -n 40 '$REMOTE_DIR/logs/vllm.log'" 2>/dev/null || true
        exit 1
    fi
    sleep 20
done

echo "GPU memory:"
remote "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv"
echo
echo "now run:  train/eval_box/tunnel.sh --host $HOST --port $PORT --key <key>"
