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
http_code="$(curl -sS -o /dev/null -w '%{http_code}' -m "${MOLAB_HTTP_TIMEOUT:-15}" \
  -X POST "${MOLAB_URL%/}/api/kernel/interrupt" \
  -H "Authorization: Bearer ${MOLAB_TOKEN}" \
  -H "Marimo-Session-Id: ${sid}" \
  -H "Content-Type: application/json" \
  -d '{}')"
if [[ "$http_code" == "404" ]]; then
  # molab's gateway proxy does not expose /api/kernel/interrupt; a brief disconnect
  # on /api/kernel/execute invokes the exact same session.try_interrupt() handler.
  curl -sS -m 2 -X POST "${MOLAB_URL%/}/api/kernel/execute" \
    -H "Authorization: Bearer ${MOLAB_TOKEN}" \
    -H "Marimo-Session-Id: ${sid}" \
    -H "Content-Type: application/json" \
    -d '{"code":"pass"}' >/dev/null 2>&1 || true
  echo "interrupted session $sid (via execute disconnect fallback)"
elif [[ "$http_code" =~ ^2 ]]; then
  echo "interrupted session $sid"
else
  echo "interrupt failed with HTTP $http_code" >&2
  exit 1
fi

if (( wait_stop )); then
  deadline=$(( SECONDS + timeout_s ))
  while (( SECONDS < deadline )); do
    sleep 3
    status="$(molab_read_file "$LPAP_REMOTE_ROOT/status.json" 2>/dev/null || true)"
    state="$(jq -r '.state // empty' <<<"$status" 2>/dev/null || true)"
    kstat="$(curl -sf -m 10 -X GET "${MOLAB_URL%/}/api/kernel/status" \
      -H "Authorization: Bearer ${MOLAB_TOKEN}" \
      -H "Marimo-Session-Id: ${sid}" | jq -r '.state // empty' 2>/dev/null || true)"
    if [[ -n "$state" && "$state" != "running" && ( -z "$kstat" || "$kstat" == "idle" ) ]]; then
      echo "$(jq -r '"\(.run) state=\(.state) step=\(.step)/\(.target)"' <<<"$status") kernel=${kstat:-unknown}"
      exit 0
    fi
  done
  echo "timed out after ${timeout_s}s waiting for run to stop" >&2
  exit 1
fi
