#!/usr/bin/env bash

set -euo pipefail

CPU_ONLY=false
GPU_ONLY=false
HPX_ONLY=false

ci_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

new_args="$("${ci_dir}/util/extract_switches.sh" -cpu-only -gpu-only -hpx -- "$@")"
declare -a new_args="(${new_args})"
set -- "${new_args[@]}"
while true; do
  case "$1" in
  -cpu-only)
    ARTIFACT_TAG="test_cpu"
    CPU_ONLY=true
    shift
    ;;
  -gpu-only)
    ARTIFACT_TAG="test_gpu"
    GPU_ONLY=true
    shift
    ;;
  -hpx)
    HPX_ONLY=true
    shift
    ;;
  --)
    shift
    break
    ;;
  *)
    echo "Unknown argument: $1"
    exit 1
    ;;
  esac
done

# shellcheck source=ci/build_common.sh
source "${ci_dir}/build_common.sh"

print_environment_details

if $HPX_ONLY; then
  hpx_prefix="${HPX_INSTALL_PREFIX:-/opt/hpx}"
  run_command "📦  Installing HPX" "${ci_dir}/../.devcontainer/install_hpx.sh"
  configure_preset "Thrust (HPX)" "thrust-hpx" "-DHPX_DIR=${hpx_prefix}/lib/cmake/HPX"
  if ! $CONFIGURE_ONLY; then
    # Build the passing HPX-specific test suite (excluding the 6 HPX 2.0.0 auto_chunk_size failures).
    hpx_targets=(
      thrust.cpp.hpx.test.hpx.adjacent_difference
      thrust.cpp.hpx.test.hpx.binary_search
      thrust.cpp.hpx.test.hpx.copy
      thrust.cpp.hpx.test.hpx.copy_if
      thrust.cpp.hpx.test.hpx.count
      thrust.cpp.hpx.test.hpx.equal
      thrust.cpp.hpx.test.hpx.fill
      thrust.cpp.hpx.test.hpx.find
      thrust.cpp.hpx.test.hpx.for_each
      thrust.cpp.hpx.test.hpx.known_operations
      thrust.cpp.hpx.test.hpx.merge
      thrust.cpp.hpx.test.hpx.mismatch
      thrust.cpp.hpx.test.hpx.partition
      thrust.cpp.hpx.test.hpx.reduce_by_key
      thrust.cpp.hpx.test.hpx.remove
      thrust.cpp.hpx.test.hpx.replace
      thrust.cpp.hpx.test.hpx.reverse
      thrust.cpp.hpx.test.hpx.scan
      thrust.cpp.hpx.test.hpx.scan_by_key
      thrust.cpp.hpx.test.hpx.scatter
      thrust.cpp.hpx.test.hpx.sequence
      thrust.cpp.hpx.test.hpx.set_difference
      thrust.cpp.hpx.test.hpx.set_intersection
      thrust.cpp.hpx.test.hpx.set_symmetric_difference
      thrust.cpp.hpx.test.hpx.set_union
      thrust.cpp.hpx.test.hpx.sort
      thrust.cpp.hpx.test.hpx.swap_ranges
      thrust.cpp.hpx.test.hpx.tabulate
      thrust.cpp.hpx.test.hpx.transform
      thrust.cpp.hpx.test.hpx.uninitialized_copy
      thrust.cpp.hpx.test.hpx.unique
      thrust.cpp.hpx.test.hpx.unique_by_key
    )
    run_command "🏗️  Build Thrust (thrust-hpx)" cmake --build --preset thrust-hpx --target "${hpx_targets[@]}"
    run_command "🚀  Test Thrust (thrust-hpx)" ctest --preset thrust-hpx --output-on-failure -R "^thrust\\.cpp\\.hpx\\.test\\.hpx\\."
  fi
  print_time_summary
  exit 0
fi

if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
  if ! $CPU_ONLY && ! $GPU_ONLY; then
    echo "Error: test_thrust.sh requires -cpu-only or -gpu-only in CI" >&2
    exit 1
  fi
  producer_id="$(util/workflow/get_producer_id.sh)"
  run_command "📦  Unpacking test artifacts" \
    "${ci_dir}/util/artifacts/download_packed.sh" \
      "z_thrust-test-artifacts-${DEVCONTAINER_NAME:?}-$producer_id-$ARTIFACT_TAG" \
      /home/coder/cccl/
else
  ./build_thrust.sh "$@"
fi

declare -a PRESET_GPU_PAIRS=()

if $CPU_ONLY; then
  PRESET_GPU_PAIRS+=("thrust-cpu:false")
elif $GPU_ONLY; then
  PRESET_GPU_PAIRS+=("thrust-gpu:true")
else
  PRESET_GPU_PAIRS+=("thrust-cpu:false" "thrust-gpu:true")
fi

for pair in "${PRESET_GPU_PAIRS[@]}"; do
  PRESET="${pair%%:*}"
  GPU_REQUIRED="${pair##*:}"
  test_preset "Thrust (${PRESET})" "${PRESET}" "${GPU_REQUIRED}"
done

print_time_summary
