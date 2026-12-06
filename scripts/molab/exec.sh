#!/usr/bin/env bash
# Run Python in the paired molab kernel scratchpad.
# Usage: exec.sh -c 'print(1)' | exec.sh file.py | exec.sh <<'PY' ... PY
# Never call it while any cell runs (training, bank build): it interrupts that cell.
# Watch long cells with status.sh (file API) instead.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
source "$here/lib.sh"
molab_require_env
molab_guard_busy

# Prefer the project Pixi environment's native `marimo pair execute` CLI over
# the legacy execute-code.sh compatibility runner.
marimo_cmd=()
if [[ -x "$repo/.pixi/envs/default/bin/marimo" ]] &&
    compgen -G "$repo/.pixi/envs/default/lib/python*/site-packages/marimo/_cli/pair/__init__.py" >/dev/null; then
    marimo_cmd=("$repo/.pixi/envs/default/bin/marimo")
elif command -v pixi >/dev/null 2>&1 &&
    pixi run -q --manifest-path "$repo/pixi.toml" marimo pair execute --help >/dev/null 2>&1; then
    marimo_cmd=(pixi run -q --manifest-path "$repo/pixi.toml" marimo)
fi

if [[ ${#marimo_cmd[@]} -gt 0 ]]; then
    [[ -n "${MOLAB_SESSION:-}" && -n "${MOLAB_FILE:-}" ]] &&
        { echo "set only one of MOLAB_SESSION or MOLAB_FILE" >&2; exit 2; }

    input_mode=""
    code_arg=""
    if [[ "${1:-}" == "-c" ]]; then
        [[ $# -eq 2 ]] || { echo "usage: exec.sh -c 'code'" >&2; exit 2; }
        input_mode="inline"
        code_arg="$2"
    elif [[ $# -eq 1 && -f "$1" ]]; then
        input_mode="file"
        code_arg="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
    elif [[ $# -eq 0 && ! -t 0 ]]; then
        input_mode="stdin"
    else
        echo "usage: exec.sh -c 'code' | exec.sh file.py | exec.sh <<'PY' ... PY" >&2
        exit 2
    fi

    token_file="$(mktemp)"
    chmod 600 "$token_file"
    printf '%s' "$MOLAB_TOKEN" >"$token_file"
    trap 'rm -f "$token_file"' EXIT

    args=(--url "$MOLAB_URL" --token-file "$token_file" --stream)
    [[ -n "${MOLAB_SESSION:-}" ]] && args+=(--session "$MOLAB_SESSION")
    [[ -n "${MOLAB_FILE:-}" ]] && args+=(--file "$MOLAB_FILE")

    case "$input_mode" in
        inline)
            printf '%s' "$code_arg" | "${marimo_cmd[@]}" pair execute "${args[@]}" --code-file -
            ;;
        file)
            "${marimo_cmd[@]}" pair execute "${args[@]}" --code-file "$code_arg"
            ;;
        stdin)
            "${marimo_cmd[@]}" pair execute "${args[@]}" --code-file -
            ;;
    esac
    exit $?
fi

# Compatibility fallback for environments without the native Pair CLI.
for execute in \
    "${MARIMO_PAIR_SCRIPTS:-$HOME/.copilot/skills/marimo-pair/scripts}/execute-code.sh" \
    "$HOME/.cursor/skills/marimo-pair/scripts/execute-code.sh"; do
    if [[ -x "$execute" ]]; then
        args=(--url "$MOLAB_URL" --token "$MOLAB_TOKEN")
        [[ -n "${MOLAB_SESSION:-}" ]] && args+=(--session "$MOLAB_SESSION")
        exec "$execute" "${args[@]}" "$@"
    fi
done
echo "missing marimo Pair CLI and marimo-pair execute-code.sh compatibility runner" >&2
exit 1
