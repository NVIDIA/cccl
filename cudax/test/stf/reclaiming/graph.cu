//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/__stf/graph/graph_ctx.cuh>
#include <cuda/experimental/__stf/internal/logical_data.cuh>
#include <cuda/experimental/__stf/internal/slice.cuh>

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <stdlib.h> // NOLINT(modernize-deprecated-headers)

#if !_CCCL_COMPILER(MSVC)
using namespace cuda::experimental::stf;

__global__ void kernel()
{
  // No-op
}
#endif // !_CCCL_COMPILER(MSVC)

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) // NOLINT(misc-const-correctness)
{
// TODO fix setenv
#if !_CCCL_COMPILER(MSVC)
  int nblocks       = 4;
  size_t block_size = 1024 * 1024;

  if (argc > 1)
  {
    nblocks = ::std::stoi(argv[1]);
  }

  if (argc > 2)
  {
    block_size = ::std::stoi(argv[2]);
  }

  // At most 1 buffer is allocated at the same time
  setenv("MAX_ALLOC_CNT", "1", 0);

  graph_ctx ctx;

  ::std::vector<logical_data<slice<char>>> handles(nblocks);

  char* h_buffer = new char[nblocks * block_size];

  for (int i = 0; i < nblocks; i++)
  {
    handles[i] = ctx.logical_data(make_slice(&h_buffer[i * block_size], block_size));
    handles[i].set_symbol("D_" + std::to_string(i));
  }

  // We only 2 buffers, we are forced to reuse the buffer from D0 for D2
  for (int i = 0; i < 3; i++)
  {
    ctx.task(handles[i % nblocks].rw())->*[&](cudaStream_t s, auto /*unused*/) {
      kernel<<<1, 1, 0, s>>>();
    };
  }

  ctx.submit();

  if (argc > 3)
  {
    std::cout << "Generating DOT output in " << argv[3] << '\n';
    ctx.print_to_dot(argv[1]);
  }

  ctx.finalize();
#endif // !_CCCL_COMPILER(MSVC)
}
