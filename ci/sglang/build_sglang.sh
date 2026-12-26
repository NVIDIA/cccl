#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds SGLang's kernels against the CCCL headers of this checkout, in SGLang's own image.
#
# Usage: build_sglang.sh aot|jit

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
readonly build_dir="${PWD}/build"
readonly cccl_prefix="${build_dir}/cccl-install"

# Install CCCL laid out as in the CUDA Toolkit, so <thrust/...> and <cccl/thrust/...> both find it.
cmake --preset install "-DCMAKE_INSTALL_PREFIX=${cccl_prefix}" -DCMAKE_INSTALL_INCLUDEDIR=include/cccl
cmake --build --preset install --target install
# nvcc searches -I directories before the CCCL headers that it adds from the CUDA Toolkit.
export NVCC_PREPEND_FLAGS="-I${cccl_prefix}/include/cccl -I${cccl_prefix}/include"
# Host compiles reach <nv/target> through the toolkit's cuda_fp16.h; CPATH precedes -isystem.
export CPATH="${cccl_prefix}/include/cccl:${cccl_prefix}/include"

# Reads a list of the files that the compiles read. Every CCCL header in it must come from the install.
check_cccl_headers() {
  grep -oE '[^ "]*/include/(cccl|nv)/[^ "]*' | sort -u > "${build_dir}/cccl_headers.txt" || true
  if ! test -s "${build_dir}/cccl_headers.txt" ||
    grep -vF "${cccl_prefix}/" "${build_dir}/cccl_headers.txt"; then
    echo "error: the build used no CCCL headers, or some from outside ${cccl_prefix}" >&2
    exit 1
  fi
}

# The image holds the SGLang checkout it was built from.
cd /sgl-workspace/sglang
echo "SGLang SHA: $(git rev-parse HEAD)"

case "${1:-}" in
  aot)
    # Build the kernel wheel the way SGLang does, but with one nvcc thread per compile:
    # SGLang's default of 32 needs more memory than the runner has.
    CMAKE_ARGS=-DSGL_KERNEL_COMPILE_THREADS=1 uv build --wheel --no-build-isolation \
      "-Cbuild-dir=${build_dir}/sglang" python/sglang/kernels/aot
    ninja -C "${build_dir}/sglang" -t deps | check_cccl_headers
    ;;
  jit)
    # JIT kernels are compiled on first use, so run the kernel tests that SGLang runs on an H100.
    # DeepGEMM, TileLang and Humming compile kernels of their own during the tests, so trace
    # every file that the run opens.
    apt-get update
    apt-get install -y strace
    # Humming compiles with NVRTC by default, and NVRTC does not read NVCC_PREPEND_FLAGS.
    export HUMMING_COMPILER=nvcc
    # Run both checks even when a test fails, then exit with the status of the tests.
    suite_status=0
    (cd test && SGLANG_IS_IN_CI=true strace -f -z --seccomp-bpf -e trace=open,openat \
      -o "${build_dir}/opened.txt" python3 run_suite.py --hw cuda --fork-worker-batch-size 20 \
      --suite base-b-kernel-unit-test-1-gpu-large --continue-on-error) || suite_status=$?
    check_cccl_headers < "${build_dir}/opened.txt"
    # SGLang skips some tests when their kernel fails to compile; that leaves no deps-* directory.
    for build in ~/.cache/sglang/jit/*/*/build-*; do
      if ! compgen -G "${build}/deps-*" > /dev/null; then
        echo "error: a JIT kernel did not build: ${build}" >&2
        exit 1
      fi
    done
    echo "The CCCL header check and the JIT kernel build check passed."
    exit "${suite_status}"
    ;;
  *)
    echo "Usage: $0 aot|jit" >&2
    exit 1
    ;;
esac
