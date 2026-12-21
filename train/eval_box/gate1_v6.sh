#!/usr/bin/env bash
# Gate 1 evals for SFT v6 epoch adapters against one running vLLM server
# (base + adapters). Runs, per arm:
#   1. decode-line parse rate on the mix val planner replies (>= 95%)
#   2. decode eval v1 scoring (must stay within CI of v3e2's 89.0%)
#   3. decode eval v2 held-out kinds (after each epoch; best epoch kept)
#   4. stuck-state probe self-decode condition with the decode-v2 line format
#
#   train/eval_box/gate1_v6.sh --base-url http://127.0.0.1:8000/v1 \
#       --arms "v6a-e1 v6a-e2 v6b-e1 v6b-e2" \
#       --out-root states/eval/gate1_v6
#   train/eval_box/gate1_v6.sh ... --dry-run
#
# Each script accepts the adapter/model name and the base URL explicitly.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

BASE_URL="${POKELLMON_LLM_URL:-http://127.0.0.1:8000/v1}"
KEY_FILE="scratch/serving/kaggle_boot/pilot_api_key"
ARMS=""
MIX_A="states/sft/mix/v6a"
MIX_B="states/sft/mix/v6b"
OUT_ROOT="states/eval/gate1_v6"
PY=""
WORKERS=8
PROBE_N=20
PROBE_CONDS="base,prefill,self"
DECODE_V2_FILES="heldout"
DRY_RUN=0

usage() {
    cat <<'EOF'
usage: gate1_v6.sh [options]
  --base-url URL          vLLM base URL (default http://127.0.0.1:8000/v1)
  --key-file FILE         API key file (default scratch/serving/kaggle_boot/pilot_api_key)
  --arms "A B ..."        served adapter/model names (e.g. "v6b-epoch1 v6b-epoch2")
  --mix-a DIR             v6a mix (default states/sft/mix/v6a)
  --mix-b DIR             v6b mix (default states/sft/mix/v6b)
  --out-root DIR          output root (default states/eval/gate1_v6)
  --python PATH           python (default .venv/bin/python3.14)
  --workers N             parallel requests per eval (default 8)
  --probe-n N             samples per case x condition (default 20)
  --probe-conditions LIST default base,prefill,self
  --decode-v2-files LIST  decode_v2 splits (default heldout; never emerald)
  --dry-run               print commands, run nothing
EOF
}

die() { echo "gate1_v6: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --base-url) BASE_URL="$2"; shift 2 ;;
        --key-file) KEY_FILE="$2"; shift 2 ;;
        --arms) ARMS="$2"; shift 2 ;;
        --mix-a) MIX_A="$2"; shift 2 ;;
        --mix-b) MIX_B="$2"; shift 2 ;;
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --probe-n) PROBE_N="$2"; shift 2 ;;
        --probe-conditions) PROBE_CONDS="$2"; shift 2 ;;
        --decode-v2-files) DECODE_V2_FILES="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done
[ -n "$ARMS" ] || die "--arms is required"
[ -f "$KEY_FILE" ] || die "no API key file: $KEY_FILE"
if [ -z "$PY" ]; then
    if [ -x "$ROOT/.venv/bin/python3.14" ]; then PY="$ROOT/.venv/bin/python3.14"
    elif [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"
    else PY="python3"; fi
fi

run_cmd() {
    if [ "$DRY_RUN" = 1 ]; then
        printf '[dry] '
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

for arm in $ARMS; do
    case "$arm" in
        v6a*|*a-e*|*a_e*) MIX="$MIX_A" ;;
        *) MIX="$MIX_B" ;;
    esac
    echo "=== Gate 1 arm $arm (parse mix $MIX) ==="
    mkdir -p "$OUT_ROOT"
    run_cmd "$PY" spike/eval_decode_parse.py \
        --mix "$MIX" --model "$arm" --base-url "$BASE_URL" \
        --api-key-file "$KEY_FILE" --workers "$WORKERS" \
        --out "$OUT_ROOT/decode_parse_${arm}.jsonl"
    run_cmd "$PY" spike/eval_decode.py \
        --model "$arm" --base-url "$BASE_URL" --api-key-file "$KEY_FILE" \
        --workers "$WORKERS" --out-dir "$OUT_ROOT/decode_v1_${arm}"
    if [ "$DRY_RUN" = 0 ]; then
        "$PY" spike/eval_decode.py --report --out-dir "$OUT_ROOT/decode_v1_${arm}"
    else
        printf '[dry] %q %q --report --out-dir %q\n' "$PY" spike/eval_decode.py \
            "$OUT_ROOT/decode_v1_${arm}"
    fi
    run_cmd "$PY" spike/gate1_decode_v2.py \
        --model "$arm" --base-url "$BASE_URL" --api-key-file "$KEY_FILE" \
        --files $DECODE_V2_FILES --workers "$WORKERS" \
        --out-dir "$OUT_ROOT/decode_v2_${arm}"
    run_cmd "$PY" spike/decode_prefill_probe.py \
        --models "$arm" --conditions "$PROBE_CONDS" --self-format v2 \
        --base-url "$BASE_URL" --api-key-file "$KEY_FILE" \
        -n "$PROBE_N" --workers "$WORKERS" \
        --out "$OUT_ROOT/prefill_probe_${arm}.jsonl"
done
