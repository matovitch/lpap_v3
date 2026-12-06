#!/usr/bin/env bash
# Send a marimo toast notification in the paired molab notebook.
# Usage: toast.sh <description>            (title defaults to "LPAP v2")
#        toast.sh <title> <description>
#        toast.sh <title> <description> <kind>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case $# in
  1) title="LPAP v2"; description="$1"; kind="" ;;
  2) title="$1"; description="$2"; kind="" ;;
  3) title="$1"; description="$2"; kind="$3" ;;
  *) echo "usage: toast.sh [title] <description> [kind]" >&2; exit 2 ;;
esac
payload="$(python3 - "$title" "$description" "$kind" <<'PY'
import base64, json, sys
title, description, kind = sys.argv[1:4]
data = {"title": title, "description": description, "kind": kind or None}
print(base64.b64encode(json.dumps(data).encode()).decode())
PY
)"
"$here/exec.sh" -c "
import base64, json, marimo as mo
_t = json.loads(base64.b64decode('${payload}'))
mo.status.toast(title=_t['title'], description=_t['description'], kind=_t['kind'])
print('toast sent:', _t['title'])
"
