#!/usr/bin/env bash
# Wait (locally) until molab run LAST_RUN stops running, or the heartbeat goes stale.
# Sends one tocsin notification from secrets.toml, then exits. Read-only on molab (file API).
# Usage: MOLAB_URL=... MOLAB_TOKEN=... watch.sh LAST_RUN [poll_seconds] [stale_seconds]
set -uo pipefail
last_run=${1:?last run name}
poll=${2:-300}
stale=${3:-1200}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

secrets="${LPAP_SECRETS_TOML:-$root/secrets.toml}"

notify() {
    (cd "$root" && pixi run -q python -m tocsin "$1" "$2" -c "$secrets") \
        || echo "tocsin failed" >&2
}

misses=0
while true; do
    # molab file API can take 30s+ under load; a short timeout turns slowness into false alarms
    status=$(MOLAB_HTTP_TIMEOUT=${MOLAB_HTTP_TIMEOUT:-60} "$here/status.sh" --json 2>/dev/null)
    if [ -z "$status" ]; then
        misses=$((misses + 1))
        echo "$(date +%H:%M) no status (miss $misses)"
        if [ "$misses" -ge 6 ]; then
            notify "lpap watch: molab unreachable" "status.sh failed $misses times; session may be gone."
            echo "unreachable"; exit 2
        fi
        sleep "$poll"; continue
    fi
    misses=0
    read -r run state step age < <(python3 -c '
import json, sys, time
d = json.loads(sys.argv[1])
age = time.time() - d.get("heartbeat", time.time()) if isinstance(d.get("heartbeat"), (int, float)) else 0
print(d.get("run"), d.get("state"), d.get("step"), int(age))' "$status")
    echo "$(date +%H:%M) $run $state step=$step heartbeat_age=${age}s"
    if [ "$run" = "$last_run" ] && [ "$state" != "running" ]; then
        notify "lpap: study done" "$run $state at step $step. Ready to inspect results."
        echo "done"; exit 0
    fi
    if [ "$state" = "running" ] && [ "$age" -gt "$stale" ]; then
        notify "lpap watch: stalled" "$run heartbeat ${age}s old at step $step."
        echo "stalled"; exit 3
    fi
    if [ "$state" = "failed" ]; then
        notify "lpap watch: failed" "$run failed at step $step."
        echo "failed"; exit 4
    fi
    sleep "$poll"
done
