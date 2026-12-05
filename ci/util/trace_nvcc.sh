#!/usr/bin/env bash

# Compiler launcher: makes nvcc write a compile-time trace to <object>.json.zst.
# Enabled by the `-trace` option of the ci/build_*.sh scripts.

set -euo pipefail

compile=false
output=
for ((i = 1; i <= $#; i++)); do
  case "${!i}" in
  -c) compile=true ;;
  -o)
    next=$((i + 1))
    output="${!next}"
    ;;
  *) ;;
  esac
done

# nvcc rejects the trace option with -E and with -o /dev/null.
if ! $compile || [[ "$output" == /dev/null ]]; then
  exec "$@"
fi

# Git Bash on Windows rewrites arguments that look like paths: MSVC options (/W4) must reach nvcc as they are.
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "$@" --fdevice-time-trace="trace-$$"
# nvcc and zstd get a short name: <object>.json can be longer than the 259 characters Windows programs can open.
zstd -q <"trace-$$.json" >"$output.json.zst"
rm "trace-$$.json"
