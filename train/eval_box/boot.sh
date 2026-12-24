#!/usr/bin/env bash
# Boot the eval server on an already-rented Vast box (rent-agnostic).
#
# Uploads one or more LoRA adapters and the API key file, starts vLLM 0.34 in
# the vLLM image with the base model AND every adapter, waits until /v1/models
# lists all of them, then prints an nvidia-smi memory check.  It never rents or
# destroys anything: run_evals.sh owns teardown.
#
#   train/eval_box/boot.sh --host HOST --port PORT --key ~/.ssh/vast \
#       --adapter states/sft/runs/sft-v1/best_adapter \
#       --lora v1-final=states/sft/runs/sft-v1 \
#       --lora v1-epoch1=states/sft/runs/sft-v1/epoch-1
#
# --adapter DIR (with --lora-name NAME) still works as before and is served
# under NAME (default pokellmon-sft); each --lora NAME=DIR adds another one.
# Only adapter_config.json, adapter_model.safetensors and (if present)
# README.md are uploaded, into $REMOTE_DIR/adapters/NAME/.
#
# --hf-lora NAME (repeatable) instead has the box download the adapter folder
# NAME from the private HF repo $HF_REPO (the Vast SSH relay uploads at about
# 0.4 MB/s; the box downloads from HF at ~85 MB/s). Only the HF token file is
# copied, mode 600, never printed.
#
# The box should be created from vllm/vllm-openai:v0.34.0 (SSH runtype; Vast
# replaces the image entrypoint, so vLLM is started by this script, not by the
# image).  The API key is read from a file and never printed.
set -euo pipefail

HOST="" PORT="" REMOTE_USER="root" KEY=""
ADAPTER="" MODEL="Qwen/Qwen3.5-9B"
LORA_NAME="pokellmon-sft"
LORA_SPECS=()          # each entry "name=dir"
API_KEY_FILE="scratch/serving/kaggle_boot/pilot_api_key"
HF_REPO="<kaggle-user>/pokellmon-adapters"
HF_TOKEN_FILE="scratch/serving/hf_token"
HF_LORAS=()            # adapter folder names in $HF_REPO
REMOTE_DIR="pokellmon-eval"
DRY_RUN=0

usage() {
    cat <<'EOF'
usage: boot.sh --host HOST --port PORT [options]

  --host HOST --port PORT   Vast SSH endpoint (required)
  --user NAME              SSH user (default root)
  --key PATH               SSH private key
  --adapter DIR            LoRA adapter folder (has adapter_config.json)
  --lora-name NAME         served name for --adapter (default pokellmon-sft)
  --lora NAME=DIR          serve another adapter as NAME (repeatable)
  --hf-lora NAME           download adapter folder NAME from the HF repo on the
                           box and serve it as NAME (repeatable)
  --hf-repo REPO           HF repo for --hf-lora (default <kaggle-user>/pokellmon-adapters)
  --hf-token-file FILE     HF read token (default scratch/serving/hf_token)
  --model NAME             base model (default Qwen/Qwen3.5-9B)
  --api-key-file FILE      vLLM API key (default scratch/serving/kaggle_boot/pilot_api_key)
  --remote-dir DIR         working dir on the box (default pokellmon-eval)
  --dry-run                print the commands, run nothing remote

At least one adapter is required, from --adapter, --lora or --hf-lora.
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
        --lora) LORA_SPECS+=("$2"); shift 2 ;;
        --hf-lora) HF_LORAS+=("$2"); shift 2 ;;
        --hf-repo) HF_REPO="$2"; shift 2 ;;
        --hf-token-file) HF_TOKEN_FILE="$2"; shift 2 ;;
        --api-key-file) API_KEY_FILE="$2"; shift 2 ;;
        --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

[ -n "$HOST" ] || die "--host is required"
[ -n "$PORT" ] || die "--port is required"
[ -f "$API_KEY_FILE" ] || die "no API key file: $API_KEY_FILE"

# --adapter/--lora-name is just the first entry, kept for older callers.
if [ -n "$ADAPTER" ]; then
    LORA_SPECS=("$LORA_NAME=$ADAPTER" "${LORA_SPECS[@]+"${LORA_SPECS[@]}"}")
fi
[ "${#LORA_SPECS[@]}" -gt 0 ] || [ "${#HF_LORAS[@]}" -gt 0 ] \
    || die "no adapter: pass --adapter DIR, --lora NAME=DIR or --hf-lora NAME"
if [ "${#HF_LORAS[@]}" -gt 0 ]; then
    [ -f "$HF_TOKEN_FILE" ] || die "no HF token file: $HF_TOKEN_FILE"
fi

LORA_NAMES=()
LORA_DIRS=()
for spec in "${LORA_SPECS[@]+"${LORA_SPECS[@]}"}"; do
    name="${spec%%=*}"
    dir="${spec#*=}"
    [ "$name" != "$spec" ] || die "--lora needs NAME=DIR, got '$spec'"
    [ -n "$name" ] && [ -n "$dir" ] || die "--lora needs NAME=DIR, got '$spec'"
    [ -f "$dir/adapter_config.json" ] || die "no adapter_config.json in $dir"
    [ -f "$dir/adapter_model.safetensors" ] || die "no adapter_model.safetensors in $dir"
    case " ${LORA_NAMES[*]-} " in
        *" $name "*) die "duplicate adapter name '$name'" ;;
    esac
    LORA_NAMES+=("$name")
    LORA_DIRS+=("$dir")
done
for name in "${HF_LORAS[@]+"${HF_LORAS[@]}"}"; do
    case " ${LORA_NAMES[*]-} " in
        *" $name "*) die "duplicate adapter name '$name'" ;;
    esac
    LORA_NAMES+=("$name")
    LORA_DIRS+=("")    # empty: downloaded on the box
done
N_LORAS=${#LORA_NAMES[@]}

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

echo "uploading $N_LORAS adapter(s) and key to $TARGET:$REMOTE_DIR"
remote "mkdir -p '$REMOTE_DIR/logs' '$REMOTE_DIR/adapters'"
for i in "${!LORA_NAMES[@]}"; do
    name="${LORA_NAMES[$i]}"
    dir="${LORA_DIRS[$i]}"
    [ -n "$dir" ] || continue
    remote "mkdir -p '$REMOTE_DIR/adapters/$name'"
    copy "$dir/adapter_config.json" "$dir/adapter_model.safetensors" \
        "$TARGET:$REMOTE_DIR/adapters/$name/"
    if [ -f "$dir/README.md" ]; then
        copy "$dir/README.md" "$TARGET:$REMOTE_DIR/adapters/$name/"
    fi
done
copy "$API_KEY_FILE" "$TARGET:$REMOTE_DIR/pilot_api_key"
remote "chmod 600 '$REMOTE_DIR/pilot_api_key'"

if [ "${#HF_LORAS[@]}" -gt 0 ]; then
    copy "$HF_TOKEN_FILE" "$TARGET:$REMOTE_DIR/hf_token"
    remote "chmod 600 '$REMOTE_DIR/hf_token'"
    echo "box downloads ${HF_LORAS[*]} from $HF_REPO"
    remote "cd '$REMOTE_DIR' && HF_TOKEN=\$(cat hf_token) python3 -c '
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
names = sys.argv[2:]
snapshot_download(sys.argv[1], local_dir=\"adapters\",
                  allow_patterns=[f\"{n}/*\" for n in names])
print(\"downloaded\", \" \".join(names), f\"in {time.time() - t:.0f}s\")
' '$HF_REPO' ${HF_LORAS[*]} && for n in ${HF_LORAS[*]}; do test -f adapters/\$n/adapter_model.safetensors || { echo missing \$n; exit 1; }; done"
fi

# --lora-modules name=dir ... (vLLM 0.34 also accepts JSON, name=path is the
# documented key-value form; verified in the vLLM 0.34 LoRA docs).
LORA_MODULES=""
for name in "${LORA_NAMES[@]}"; do
    LORA_MODULES+="${LORA_MODULES:+ }$name=adapters/$name"
done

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
    --api-key "\$API_KEY" --dtype bfloat16 \\
    --max-model-len ${MAX_MODEL_LEN:-8192} --gpu-memory-utilization 0.90 \\
    --tensor-parallel-size 1 --max-num-seqs 64 \\
    --enable-lora --max-loras $N_LORAS --max-lora-rank 16 \\
    --lora-modules $LORA_MODULES \\
    --limit-mm-per-prompt '{"image": 0, "video": 0}'
EOF

if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] $REMOTE_DIR/start_vllm.sh would run:"
    echo "  python3 -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name $MODEL \\"
    echo "      --host 127.0.0.1 --port 8000 --api-key <from pilot_api_key> --dtype bfloat16 \\"
    echo "      --max-model-len ${MAX_MODEL_LEN:-8192} --gpu-memory-utilization 0.90 --tensor-parallel-size 1 --max-num-seqs 64 \\"
    echo "      --enable-lora --max-loras $N_LORAS --max-lora-rank 16 \\"
    echo "      --lora-modules $LORA_MODULES \\"
    echo "      --limit-mm-per-prompt '{\"image\": 0, \"video\": 0}'"
fi


remote "cat > '$REMOTE_DIR/check_models.sh'" <<'EOF'
#!/usr/bin/env bash
API_KEY=$(cat pilot_api_key)
curl -sf -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8000/v1/models
EOF

echo "starting vLLM (base + ${LORA_NAMES[*]}) on $TARGET"
remote "chmod +x '$REMOTE_DIR/start_vllm.sh' '$REMOTE_DIR/check_models.sh'
    cd '$REMOTE_DIR'
    if command -v screen >/dev/null; then
        screen -dmS vllm bash start_vllm.sh
    else
        nohup bash start_vllm.sh > logs/vllm.log 2>&1 &
    fi"

WANT=("$MODEL" "${LORA_NAMES[@]}")
if [ "$DRY_RUN" = 1 ]; then
    echo "[dry] poll /v1/models until ${WANT[*]} are listed"
    exit 0
fi

echo "waiting for /v1/models to list ${WANT[*]} (up to 30 min)"
DEADLINE=$(( $(date +%s) + 1800 ))
while :; do
    MODELS=$(remote "cd '$REMOTE_DIR' && bash check_models.sh" 2>/dev/null || true)
    if printf '%s' "$MODELS" | python3 -c '
import json, sys
want = set(sys.argv[1:])
try:
    ids = {m["id"] for m in json.load(sys.stdin).get("data", [])}
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if want <= ids else 1)
' "${WANT[@]}"; then
        echo "server ready: ${WANT[*]}"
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
