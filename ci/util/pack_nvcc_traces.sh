#!/usr/bin/env bash

# Register a packed, 90-day artifact of full NVCC traces for upload.
set -euo pipefail

tools="$(cd "$(dirname "${BASH_SOURCE[0]}")/artifacts" && pwd)"
name=${1:?expected artifact name}
cd "${2:?expected trace directory}"
"$tools/stage.sh" "$name" '.*\.o\.json\.zst' > /dev/null
if [[ ! -s "${RUNNER_TEMP:?}/artifact_upload_stage/$name/artifact_index.txt" ]]; then
  echo "::error::No compressed NVCC traces found in $PWD"
  exit 1
fi
"$tools/upload_stage_packed.sh" "$name"
"$tools/upload/set_retention_days.sh" "$name" 90
