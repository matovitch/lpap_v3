#!/usr/bin/env bash
# Download any file (text or binary) from the molab box via the read-only file API.
# Safe to run while training: never touches the kernel.
# Usage: fetch.sh <remote_path> [local_path|-]
#   Relative remote paths resolve under $LPAP_REMOTE_ROOT (default /tmp/lpap).
#   Omit local_path to save as ./<basename>; pass '-' to write to stdout.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/lib.sh"
molab_require_env

remote="${1:?usage: fetch.sh <remote_path> [local_path|-]}"
[[ "$remote" == /* ]] || remote="${LPAP_REMOTE_ROOT%/}/${remote}"
dest="${2:-$(basename "$remote")}"
[[ "$dest" == "-" ]] || mkdir -p "$(dirname "$dest")"

molab_fetch_file "$remote" "$dest"
if [[ "$dest" != "-" ]]; then
  echo "fetched $remote -> $dest ($(wc -c < "$dest") bytes)"
fi
