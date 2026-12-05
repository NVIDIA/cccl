#!/usr/bin/env bash

set -euo pipefail

ci_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# shellcheck source=ci/build_common.sh
source "${ci_dir}/build_common.sh"

print_environment_details

PRESET="libcudacxx"
CMAKE_OPTIONS=("-DCMAKE_CXX_STANDARD=${CXX_STANDARD}" "-DCMAKE_CUDA_STANDARD=${CXX_STANDARD}")

upload_test_artifacts=false
if [[ -n "${GITHUB_ACTIONS:-}" ]] && "${ci_dir}/util/workflow/has_consumers.sh"; then
  upload_test_artifacts=true
  export LIT_OPTS="${LIT_OPTS:+${LIT_OPTS} }-Dtest_executable_mode=build"
fi

# TEMPORARY (nvcc parallelism experiment): record the time of every lit test, also when the build fails.
lit_results="${BUILD_DIR}/${PRESET}/lit_results.json"
export LIT_OPTS="${LIT_OPTS:+${LIT_OPTS} }-o ${lit_results}"

print_lit_times() {
  if [[ -f "${lit_results}" ]]; then
    echo "::group::LITTEST (seconds, result, test)"
    python3 -c 'import json, sys
for t in sorted(json.load(open(sys.argv[1]))["tests"], key=lambda t: -t["elapsed"]):
    print("LITTEST %.1f %s %s" % (t["elapsed"], t["code"], t["name"]))' "${lit_results}" || :
    echo "::endgroup::"
  fi
}
trap print_lit_times EXIT

configure_and_build_preset libcudacxx "$PRESET" "${CMAKE_OPTIONS[@]}"

if $upload_test_artifacts; then
  run_command "📦  Packaging test artifacts" "${ci_dir}/upload_libcudacxx_test_artifacts.sh"
fi

print_time_summary
