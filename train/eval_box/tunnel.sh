#!/usr/bin/env bash
# Keep an SSH tunnel from the dev machine to the eval box's vLLM port alive.
#
#   train/eval_box/tunnel.sh --host HOST --port PORT --key ~/.ssh/vast
#
# Then run the evals against http://127.0.0.1:8000/v1.  Reconnects after a
# dropped SSH session; Ctrl-C closes it.  No secret is printed.
set -euo pipefail

HOST="" PORT="" REMOTE_USER="root" KEY=""
LOCAL_PORT=8000 REMOTE_PORT=8000
DRY_RUN=0

usage() {
    cat <<'EOF'
usage: tunnel.sh --host HOST --port PORT [options]

  --host HOST --port PORT   Vast SSH endpoint (required)
  --user NAME              SSH user (default root)
  --key PATH               SSH private key
  --local-port N           local port (default 8000)
  --remote-port N          remote port (default 8000)
  --dry-run                print the ssh command, connect nothing
EOF
}

die() { echo "tunnel: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --user) REMOTE_USER="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --local-port) LOCAL_PORT="$2"; shift 2 ;;
        --remote-port) REMOTE_PORT="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

[ -n "$HOST" ] || die "--host is required"
[ -n "$PORT" ] || die "--port is required"

TARGET="$REMOTE_USER@$HOST"
CMD=(ssh -N -p "$PORT"
     -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT"
     -o StrictHostKeyChecking=accept-new
     -o ServerAliveInterval=30 -o ServerAliveCountMax=3
     -o ExitOnForwardFailure=yes -o TCPKeepAlive=yes
     -o ConnectTimeout=20)
if [ -n "$KEY" ]; then
    CMD+=(-i "$KEY")
fi
CMD+=("$TARGET")

if [ "$DRY_RUN" = 1 ]; then
    printf '[dry] '
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

echo "tunnel: localhost:$LOCAL_PORT -> $TARGET:$REMOTE_PORT (Ctrl-C to stop)"
trap 'exit 130' INT TERM
while :; do
    "${CMD[@]}" || true
    echo "tunnel dropped; reconnecting in 5 s"
    sleep 5
done
