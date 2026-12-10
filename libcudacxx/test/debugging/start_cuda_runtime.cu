// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda_runtime_api.h>

extern "C" int __real_main(int, char**);

// The tests link with --wrap=main, so this runs as main and starts the CUDA runtime first.
//
// Otherwise the runtime could start inside the cudaMemcpy call that an LLDB printer makes to
// read device memory. LLDB cancels such a call after 0.5 seconds, and a cancelled start
// hangs the program.
extern "C" int __wrap_main(int argc, char** argv)
{
  cudaFree(nullptr);
  return __real_main(argc, argv);
}
