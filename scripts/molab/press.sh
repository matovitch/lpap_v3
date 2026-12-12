#!/usr/bin/env bash
# Press a notebook UI element like a human click (fire-and-forget).
# The dependent cells run as a normal notebook run, not inside the scratch
# request, so long runs survive this client exiting.
# Usage: press.sh <element_global_name> [json_value] [cell_name]   (value defaults to true)
# cell_name: also run that cell in the same request. Needed when the notebook runtime is lazy (a press then
# only marks dependents stale and run_buttons reset).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="${1:?usage: press.sh <element> [json_value]}"
value="${2:-true}"
cell="${3:-}"
[[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { echo "invalid element name: $name" >&2; exit 1; }
payload="$(python3 - "$name" "$value" "$cell" <<'PY'
import base64, json, sys
name, raw_value, cell = sys.argv[1:4]
parsed = json.loads(raw_value)
print(base64.b64encode(json.dumps({"name": name, "value": parsed, "cell": cell}).encode()).decode())
PY
)" || { echo "value must be JSON" >&2; exit 1; }
"$here/exec.sh" -c "
import base64, json
import marimo._code_mode as cm
from marimo._code_mode._context import UIElementId, UpdateUIElementCommand

_p = json.loads(base64.b64decode('${payload}'))
async with cm.get_context() as ctx:
    element = ctx.globals.get(_p['name'])
    if element is None or not hasattr(element, '_id'):
        raise LookupError(f\"no UI element named {_p['name']!r}\")
    ctx.enqueue_command(UpdateUIElementCommand(object_ids=[UIElementId(element._id)], values=[_p['value']]))
    if _p['cell']:
        ctx.run_cell(next(c.id for c in ctx.cells if c.name == _p['cell']))
print('queued', _p['name'], '=', json.dumps(_p['value']))
"
