#!/usr/bin/env bash

# shellcheck source=ci/build_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/build_common.sh"

print_environment_details


PRESET="libcudacxx-nvrtc"
CMAKE_OPTIONS=("-DCMAKE_CXX_STANDARD=${CXX_STANDARD}" "-DCMAKE_CUDA_STANDARD=${CXX_STANDARD}")

# NVRTC compiles the tests while they run: the traces exist after the test step, not after the build.
TRACE_TESTS=$TRACE_COMPILES
TRACE_COMPILES=false
if $TRACE_TESTS; then
    export LIT_OPTS="${LIT_OPTS:+${LIT_OPTS} }-Dcompile_flags=--fdevice-time-trace=-"
fi

configure_and_build_preset "libcudacxx NVRTC" "$PRESET" "${CMAKE_OPTIONS[@]}"

sccache -z > /dev/null || :
status=0
test_preset "libcudacxx NVRTC" "${PRESET}" || status=$?
sccache --show-adv-stats || :

if $TRACE_TESTS; then
    find "${BUILD_DIR}/${PRESET}" -name '*.gpu.json' -exec zstd -q -f --rm {} +
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        upload_traces
    fi
fi

exit "$status"
