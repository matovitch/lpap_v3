#!/usr/bin/env bash
# Interrupt the running notebook kernel cleanly (triggers KeyboardInterrupt so
# lpap.runtime.run saves and uploads its checkpoint). Never queues behind the cell.
# Usage: interrupt.sh [--wait [timeout_seconds]]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/lib.sh"
molab_require_env

wait_stop=0
timeout_s=120
if [[ "${1:-}" == "--wait" ]]; then
  wait_stop=1
  timeout_s="${2:-120}"
elif [[ $# -gt 0 ]]; then
  echo "usage: interrupt.sh [--wait [timeout_seconds]]" >&2
  exit 2
fi

sid="$(molab_session_id)"
curl -sf -m "${MOLAB_HTTP_TIMEOUT:-15}" -X POST "${MOLAB_URL%/}/api/kernel/interrupt" \
  -H "Authorization: Bearer ${MOLAB_TOKEN}" \
  -H "Marimo-Session-Id: ${sid}" \
  -H "Content-Type: application/json" \
  -d '{}' >/dev/null
echo "interrupted session $sid"

if (( wait_stop )); then
  deadline=$(( SECONDS + timeout_s ))
  while (( SECONDS < deadline )); do
    sleep 3
    status="$(molab_read_file "$LPAP_REMOTE_ROOT/status.json" 2>/dev/null || true)"
    state="$(jq -r '.state // empty' <<<"$status" 2>/dev/null || true)"
    if [[ -n "$state" && "$state" != "running" ]]; then
      echo "$(jq -r '"\(.run) state=\(.state) step=\(.step)/\(.target)"' <<<"$status")"
      exit 0
    fi
  done
  echo "timed out after ${timeout_s}s waiting for run to stop" >&2
  exit 1
fi
