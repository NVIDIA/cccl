#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds vLLM against the CCCL headers of this checkout.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
readonly cccl_prefix="${PWD}/build/cccl-install"

# DeepGEMM's host code needs libdw's headers; vLLM's Dockerfile installs them too.
dnf install -y elfutils-devel
git clone --depth 1 https://github.com/vllm-project/vllm.git build/vllm
echo "vLLM SHA: $(git -C build/vllm rev-parse HEAD)"
# These include the CMake that CCCL's presets need; the image's own is too old.
pip install -r build/vllm/requirements/build/cuda.txt

# CUTLASS includes <cccl/cuda/std/...>, so the install needs the CUDA Toolkit's include/cccl layout.
cmake --preset install "-DCMAKE_INSTALL_PREFIX=${cccl_prefix}" -DCMAKE_INSTALL_INCLUDEDIR=include/cccl
cmake --build --preset install --target install
# Searched before the CUDA Toolkit's CCCL, which nvcc, vLLM and DeepGEMM each add.
readonly cccl_includes="-I${cccl_prefix}/include/cccl -I${cccl_prefix}/include"

cd build/vllm
# Without a GPU, torch's fallback list is twice as long and lacks 7.5: a slower build that covers less.
cmake -B build -G Ninja \
  "-DVLLM_PYTHON_EXECUTABLE=$(command -v python)" \
  "-DTORCH_CUDA_ARCH_LIST=7.5;8.0;9.0;10.0;12.0" \
  "-DCMAKE_CUDA_FLAGS=${cccl_includes}" \
  "-DCMAKE_CXX_FLAGS=${cccl_includes}"
# DeepGEMM is compiled by its setup.py, which takes flags from CPPFLAGS; -MD records the headers it reads.
CPPFLAGS="${cccl_includes} -MD" cmake --build build

# Every CCCL header that a compile read must come from the install.
{ ninja -C build -t deps; cat build/_deps/deepgemm-src/build/temp.*/csrc/*.d; } |
  grep -oE '[^ ]*/include/(cccl|nv)/[^ ]*' | sort -u > build/cccl_headers.txt
if grep -vF "${cccl_prefix}/" build/cccl_headers.txt; then
  echo "error: the build used CCCL headers from outside ${cccl_prefix}" >&2
  exit 1
fi
