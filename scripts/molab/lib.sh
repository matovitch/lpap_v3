# Shared helpers for the molab pairing scripts. Source, do not execute.
#
# Env: MOLAB_URL, MOLAB_TOKEN (or MOLAB_TOKEN_FILE / MARIMO_TOKEN)
#      MOLAB_ENV_FILE       optional env file (default: <repo>/.molab.env if present)
#      MARIMO_PAIR_SCRIPTS  optional legacy execute-code.sh scripts dir
#      MOLAB_SESSION        optional exact live session ID
#      MOLAB_FILE           optional remote notebook file key for session resolution
#      LPAP_REMOTE_ROOT     run root on the molab box (default /tmp/lpap)

_molab_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_molab_env_file="${MOLAB_ENV_FILE:-$_molab_repo_root/.molab.env}"
if [[ -r "$_molab_env_file" ]]; then
  _saved_url="${MOLAB_URL:-}"
  _saved_tok="${MOLAB_TOKEN:-}"
  _saved_tok_file="${MOLAB_TOKEN_FILE:-}"
  _saved_sess="${MOLAB_SESSION:-}"
  # shellcheck disable=SC1090
  source "$_molab_env_file"
  [[ -n "$_saved_url" ]] && MOLAB_URL="$_saved_url"
  [[ -n "$_saved_tok" ]] && MOLAB_TOKEN="$_saved_tok"
  [[ -n "$_saved_tok_file" ]] && MOLAB_TOKEN_FILE="$_saved_tok_file"
  [[ -n "$_saved_sess" ]] && MOLAB_SESSION="$_saved_sess"
  unset _saved_url _saved_tok _saved_tok_file _saved_sess
fi
unset _molab_repo_root _molab_env_file

MOLAB_TOKEN="${MOLAB_TOKEN:-${MARIMO_TOKEN:-}}"
if [[ -z "$MOLAB_TOKEN" && -n "${MOLAB_TOKEN_FILE:-}" && -r "$MOLAB_TOKEN_FILE" ]]; then
  MOLAB_TOKEN="$(tr -d '\r\n' < "$MOLAB_TOKEN_FILE")"
fi
LPAP_REMOTE_ROOT="${LPAP_REMOTE_ROOT:-/tmp/lpap}"

molab_require_env() {
  local tool
  for tool in curl jq; do
    command -v "$tool" >/dev/null 2>&1 || { echo "missing required tool: $tool" >&2; return 1; }
  done
  [[ -n "${MOLAB_URL:-}" ]] || { echo "set MOLAB_URL (or create .molab.env)" >&2; return 1; }
  [[ -n "$MOLAB_TOKEN" ]] || { echo "set MOLAB_TOKEN / MOLAB_TOKEN_FILE (or create .molab.env)" >&2; return 1; }
}

# Resolve the live notebook sessionId via the server REST API (never touches the kernel).
molab_session_id() {
  if [[ -n "${MOLAB_SESSION:-}" ]]; then
    printf '%s\n' "$MOLAB_SESSION"
    return 0
  fi
  local resp sid
  resp="$(curl -sf -m "${MOLAB_HTTP_TIMEOUT:-15}" -X POST "${MOLAB_URL%/}/api/home/running_notebooks" \
    -H "Authorization: Bearer ${MOLAB_TOKEN}" -H "Content-Type: application/json" -d '{}')"
  if [[ -n "${MOLAB_FILE:-}" ]]; then
    sid="$(jq -er --arg f "$MOLAB_FILE" '.files[] | select(.path == $f or .name == $f) | .sessionId' <<<"$resp" | head -n1)"
  else
    sid="$(jq -er '.files[0].sessionId // empty' <<<"$resp")"
  fi
  [[ -n "$sid" ]] || { echo "no running notebook session found on ${MOLAB_URL}" >&2; return 1; }
  printf '%s\n' "$sid"
}

# Read a text file on the molab box through the server file API: never touches the kernel.
molab_read_file() {
  curl -sf -m "${MOLAB_HTTP_TIMEOUT:-15}" -X POST "${MOLAB_URL%/}/api/files/file_details" \
    -H "Authorization: Bearer ${MOLAB_TOKEN}" -H "Content-Type: application/json" \
    -d "$(jq -n --arg p "$1" '{path: $p}')" | jq -er '.contents // empty'
}

# Download any file (text or base64 binary) via the file API without touching the kernel.
# Usage: molab_fetch_file <remote_path> <local_path_or_dash>
molab_fetch_file() {
  local remote="$1" dest="$2" tmp
  tmp="$(mktemp)"
  if ! curl -sf -m "${MOLAB_HTTP_TIMEOUT:-30}" -X POST "${MOLAB_URL%/}/api/files/file_details" \
    -H "Authorization: Bearer ${MOLAB_TOKEN}" -H "Content-Type: application/json" \
    -d "$(jq -n --arg p "$remote" '{path: $p}')" >"$tmp"; then
    rm -f "$tmp"
    echo "failed to fetch $remote" >&2
    return 1
  fi
  python3 - "$tmp" "$dest" "$remote" <<'PY'
import base64, json, sys
tmp, dest, remote = sys.argv[1:4]
with open(tmp, "r", encoding="utf-8") as fh:
    data = json.load(fh)
if data.get("isTooLarge"):
    sys.exit(f"remote file too large for file API: {remote}")
contents = data.get("contents")
if contents is None:
    sys.exit(f"remote file missing or empty: {remote}")
raw = base64.b64decode(contents) if data.get("isBase64") else contents.encode("utf-8")
if dest == "-":
    sys.stdout.buffer.write(raw)
else:
    with open(dest, "wb") as out:
        out.write(raw)
PY
  local rc=$?
  rm -f "$tmp"
  return $rc
}

# Refuse kernel execs while a run cell is training: the exec would queue behind
# it, and abandoning the exec interrupts the run. MOLAB_EXEC_FORCE=1 overrides.
molab_guard_busy() {
  [[ "${MOLAB_EXEC_FORCE:-0}" == "1" ]] && return 0
  local status age
  status="$(molab_read_file "$LPAP_REMOTE_ROOT/status.json" 2>/dev/null)" || return 0
  [[ "$(jq -r .state <<<"$status")" == "running" ]] || return 0
  age="$(jq -r 'now - .heartbeat | floor' <<<"$status")"
  (( age < ${MOLAB_BUSY_STALE_S:-1800} )) || return 0
  echo "run '$(jq -r .run <<<"$status")' is training (heartbeat ${age}s ago); use status.sh or fetch.sh." >&2
  return 1
}
