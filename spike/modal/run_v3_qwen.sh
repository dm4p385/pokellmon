#!/bin/zsh
# The prompted 9B (the qwen arm, thinking off) on the eval-v3 sets, in one
# Modal session under a hard $3.00 budget: deploy, warm up, run in priority
# order (E2, E7, E5, E6, E3), stop the GPU at a wall-clock deadline, report.
# Every eval is resumable, so a deadline stop keeps what finished and a rerun
# continues it:
#   E2  states/eval/battle_sim_results_qwen.jsonl        (per state and sample)
#   E7  $EXECUTOR_OUT/results/results_qwen.jsonl         (per prompt and sample)
#   E5  states/eval/battle_whole/results_qwen.jsonl      (decisions replay)
#   E6  states/eval/fr_episodes/qwen/<episode>.json      (per finished episode)
#   E3  $EPISODES_OUT/qwen/<seed>.jsonl                  (per finished world)
#
# Budget: the L40S is $0.000542/s = $0.03252/min (docs/modal-budget.md), so
# $3.00 is 92.3 GPU-minutes. 15% is kept back as margin: 78.4 min of wall
# clock from this script's start counts the deploy, the cold start and the
# warm-up, and the app is stopped at that deadline whatever is still running.
#
# Never prints the API key: it is read from the file into a variable.

set -u

P=${POKELLMON_ROOT:-<repo>}
S=$P/scratch/serving
cd "$P" || exit 1
export SSL_CERT_FILE=$S/ca-bundle.crt
MODAL=$S/modal_venv/bin/modal
PY=$P/.venv/bin/python
KEY_FILE=$S/kaggle_boot/pilot_api_key
URL_FILE=$S/model_url_modal
DRY=${DRY:-0}

# -- budget ------------------------------------------------------------------
BUDGET_USD=${BUDGET_USD:-3.00}
RATE_PER_S=0.000542          # L40S, docs/modal-budget.md
MARGIN=0.15
BUDGET_S=$(awk -v b="$BUDGET_USD" -v r="$RATE_PER_S" -v m="$MARGIN" \
  'BEGIN { printf "%d", b / r * (1 - m) }')
START=$(date +%s)
DEADLINE=$((START + BUDGET_S))
RESERVE=30                  # seconds kept back to stop the app
echo "budget \$$BUDGET_USD = $((BUDGET_S / 60)) min wall after the $MARGIN margin"

STOPPED=0
stop_gpu() {
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  [ "$DRY" = 1 ] && return
  "$MODAL" app stop pokellmon-vllm -y >/dev/null 2>&1
  echo "$(date +%H:%M:%S) modal stopped"
}
trap stop_gpu EXIT
trap 'exit 130' INT TERM

# -- one eval, killed at the deadline -----------------------------------------
# The eval runs in its own process group, so a deadline kill also ends the
# workers it started (E3's processes, E6's threads die with the process).
run_until_deadline() {
  local name=$1
  shift
  local remaining=$((DEADLINE - $(date +%s) - RESERVE))
  if (( remaining < 60 )); then
    echo "$(date +%H:%M:%S) skip $name: ${remaining}s left of the budget window"
    return 2
  fi
  echo "$(date +%H:%M:%S) $name (${remaining}s left)"
  "$PY" - "$remaining" "$@" <<'PY'
import os
import signal
import subprocess
import sys

limit = float(sys.argv[1])
proc = subprocess.Popen(sys.argv[2:], start_new_session=True)


def forward(signum, _frame):
    os.killpg(proc.pid, signum)


signal.signal(signal.SIGINT, forward)
signal.signal(signal.SIGTERM, forward)
try:
    rc = proc.wait(timeout=limit)
except subprocess.TimeoutExpired:
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    sys.exit(124)
sys.exit(rc)
PY
  local rc=$?
  if (( rc == 124 )); then
    echo "$(date +%H:%M:%S) $name hit the deadline"
  else
    echo "$(date +%H:%M:%S) $name exit $rc"
  fi
  return $rc
}

# -- deploy and warm up ------------------------------------------------------
if [ "$DRY" = 0 ]; then
  echo "$(date +%H:%M:%S) deploy"
  "$MODAL" deploy spike/modal/serve_qwen_modal.py 2>&1 \
    | sed -E 's/a[ks]-[A-Za-z0-9]+/<redacted>/g' | tail -5
fi
URL=$(cat "$URL_FILE")
echo "$(date +%H:%M:%S) warm up"
code=000
for i in {1..40}; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 \
    --cacert "$S/ca-bundle.crt" \
    -H "Authorization: Bearer $(cat "$KEY_FILE")" "$URL/models")
  [ "$code" = 200 ] && break
  (( $(date +%s) + 60 > DEADLINE - RESERVE )) && break
  sleep 10
done
echo "$(date +%H:%M:%S) models -> $code"
[ "$code" = 200 ] || exit 1

# -- the evals, priority order ------------------------------------------------
E5_SEEDS=${E5_SEEDS:-910000-910399}
E3_SEEDS=${E3_SEEDS:-900000-900099}
E6_ONLY=${E6_ONLY:-}
E6_ARGS=(play qwen 4)
[ -n "$E6_ONLY" ] && E6_ARGS+=(--only "$E6_ONLY")

run_until_deadline E2 "$PY" -u spike/eval_battle_sim.py run qwen 2 8
run_until_deadline E7 env EXECUTOR_OUT=$P/states/eval/executor_v3b \
  "$PY" -u spike/eval_executor.py run qwen 1 6
run_until_deadline E5 "$PY" -u spike/eval_battle_whole.py run qwen $E5_SEEDS
run_until_deadline E6 "$PY" -u spike/eval_fr_episodes.py "${E6_ARGS[@]}"
run_until_deadline E3 env EPISODES_OUT=$P/states/eval/episodes_v3b \
  "$PY" -u spike/eval_episodes.py play qwen $E3_SEEDS 6

# -- stop the GPU before the reports (they need no GPU) -----------------------
SPENT_AT=$(date +%s)
stop_gpu
echo "estimated spend \$$(awk -v s=$((SPENT_AT - START)) -v r=$RATE_PER_S \
  'BEGIN { printf "%.3f", s * r }') of \$$BUDGET_USD \
($(( (SPENT_AT - START) / 60 )) min wall)"

echo "$(date +%H:%M:%S) reports"
"$PY" -u spike/eval_battle_sim.py report || true
"$PY" -u spike/eval_executor.py report || true
"$PY" -u spike/eval_battle_whole.py report $E5_SEEDS || true
"$PY" -u spike/eval_fr_episodes.py report qwen random subq || true
env EPISODES_OUT=$P/states/eval/episodes_v3b \
  "$PY" -u spike/eval_episodes.py report || true
