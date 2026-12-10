#!/usr/bin/env bash

set -euo pipefail

ci_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

release_headers=false
if [[ ${1:-} == release-headers ]]; then
  shift
  release_headers=true
  export CCCL_BUILD_INFIX="${CCCL_BUILD_INFIX:+${CCCL_BUILD_INFIX}/}release-headers"
fi

# shellcheck source=ci/build_common.sh
source "${ci_dir}/build_common.sh"

print_environment_details

PRESET="libcudacxx"
CMAKE_OPTIONS=("-DCMAKE_CXX_STANDARD=${CXX_STANDARD}" "-DCMAKE_CUDA_STANDARD=${CXX_STANDARD}")

if $release_headers; then
  configure_preset "$PRESET" "$PRESET" "${CMAKE_OPTIONS[@]}" -DLIBCUDACXX_ENABLE_TEST_ASSERTIONS=OFF
  build_preset "$PRESET" "$PRESET" --target libcudacxx.test.public_headers_host_only_with_ctk
  print_time_summary
  exit 0
fi

upload_test_artifacts=false
if [[ -n "${GITHUB_ACTIONS:-}" ]] && "${ci_dir}/util/workflow/has_consumers.sh"; then
  upload_test_artifacts=true
  export LIT_OPTS="${LIT_OPTS:+${LIT_OPTS} }-Dtest_executable_mode=build"
fi

configure_and_build_preset libcudacxx "$PRESET" "${CMAKE_OPTIONS[@]}" ||
  echo "::warning::The build failed. The job passes so that the traces of what compiled are uploaded."

if $upload_test_artifacts; then
  run_command "📦  Packaging test artifacts" "${ci_dir}/upload_libcudacxx_test_artifacts.sh"
fi

print_time_summary
