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

"$@" --fdevice-time-trace=-
zstd -q -f --rm "$output.json"
