#!/bin/bash
# Follow a pokellmon Kaggle serving kernel until its tunnel is ready.
# Usage: watch_kaggle.sh <owner/kernel-slug> <boot-dir> <ca-bundle.crt> [minutes]
# Writes <boot-dir>/log.txt each poll once running and, on TUNNEL_OK,
# <boot-dir>/model_url (mode 0600). Prints "READY <url>" and exits 0, or
# prints FATAL lines / "ended without ready" / "timeout" and exits 1.
set -u
K=$1 BOOT=$2 CA=$3 MINUTES=${4:-75}
export REQUESTS_CA_BUNDLE=$CA SSL_CERT_FILE=$CA
kg() { uvx --offline --with six kaggle "$@" 2>&1; }
last=""
for _ in $(seq 1 "$MINUTES"); do
  s=$(kg kernels status "$K" | grep -o 'KernelWorkerStatus\.[A-Z_]*')
  [ "$s" != "$last" ] && echo "$(date -u +%H:%M:%S) $s" && last=$s
  case "$s" in
    *RUNNING|*ERROR|*COMPLETE|*CANCEL*)
      kg kernels logs "$K" > "$BOOT/log.txt"
      if grep -q FATAL= "$BOOT/log.txt"; then
        grep FATAL= "$BOOT/log.txt" | head -5; exit 1
      fi
      url=$(grep -o 'MODEL_URL=[^" ]*' "$BOOT/log.txt" | tail -1 | cut -d= -f2-)
      if [ -n "$url" ] && grep -q TUNNEL_OK "$BOOT/log.txt"; then
        (umask 077; printf '%s' "$url" > "$BOOT/model_url")
        echo "READY $url"; exit 0
      fi
      case "$s" in
        *ERROR|*COMPLETE|*CANCEL*)
          echo "ended without ready"; tail -5 "$BOOT/log.txt"; exit 1;;
      esac;;
  esac
  sleep 60
done
echo "timeout"; exit 1
