#!/usr/bin/env bash

set -euo pipefail

ci_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage="Usage: $0 [-group all|cub|thrust|rest|libcudacxx|cudax|c|other] [common build options]"
tidy_group=all
common_args=()
while [[ $# -ne 0 ]]; do
  case "$1" in
    -group)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "$usage" >&2
        exit 1
      fi
      tidy_group="$2"
      shift 2
      ;;
    -h | --help | -help)
      echo "$usage"
      echo "Omit -group to analyze the whole repository. See ci/build_common.sh for common options."
      exit 0
      ;;
    *)
      common_args+=("$1")
      shift
      ;;
  esac
done
case "$tidy_group" in
  all | cub | thrust | rest | libcudacxx | cudax | c | other) ;;
  *) echo "Unknown clang-tidy group: $tidy_group" >&2; echo "$usage" >&2; exit 1 ;;
esac
set -- "${common_args[@]}"

# shellcheck source=ci/build_common.sh
source "${ci_dir}/build_common.sh"

print_environment_details

BUILD_NAME="clang-tidy (${tidy_group})"
PRESET="all-tidy"
CMAKE_OPTIONS=("-DCMAKE_CXX_STANDARD=${CXX_STANDARD}" "-DCMAKE_CUDA_STANDARD=${CXX_STANDARD}")
# Clang does not understand -G, passed by all-dev-debug which all-tidy derives from
CMAKE_OPTIONS+=("-DCMAKE_CUDA_FLAGS=")

# todo(dabayer): Re-enable OpenMP thrust builds for clang-tidy.
CMAKE_OPTIONS+=("-DTHRUST_MULTICONFIG_ENABLE_SYSTEM_OMP=OFF")

# Cannot use configure_and_build_preset because that does not allow us to pass additional
# arguments to the build command.
configure_preset "${BUILD_NAME}" "${PRESET}" "${CMAKE_OPTIONS[@]}"

# clang-tidy is a bit wonky. "Build" is a misnomer, it doesn't actually build anything it
# just runs clang-tidy. "Test" runs the tests over the plugins, which we should do before
# we attempt to run clang-tidy itself.
test_preset "${BUILD_NAME}" "${PRESET}" false # GPU_REQUIRED=false

# Keep going after errors, we want CI to unearth all clang-tidy errors in one go
tidy_target=cccl.tidy
if [[ "$tidy_group" != all ]]; then
  tidy_target="cccl.tidy.${tidy_group}"
fi
BUILD_OPTIONS=(--target "$tidy_target" -- -k 0)
build_preset "${BUILD_NAME}" "${PRESET}" "${BUILD_OPTIONS[@]}"

print_time_summary
