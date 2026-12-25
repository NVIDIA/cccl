// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/detail/temporary_storage.cuh>

#include <cuda/std/__exception/cuda_error.h>
#include <cuda/stream>

#include <cstddef>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST_CASE("Temporary storage preserves CUDA errors", "[temporary_storage_error_mapping]", CUB_SMALL)
{
  struct test_memory_resource
  {
    bool fail = false;
    alignas(std::max_align_t) unsigned char buffer[64];

    void* allocate(cuda::stream_ref, std::size_t, std::size_t)
    {
      if (fail)
      {
        throw cuda::cuda_error{cudaErrorInvalidValue, "invalid value"};
      }
      return buffer;
    }

    void deallocate(cuda::stream_ref, void*, std::size_t, std::size_t)
    {
      if (fail)
      {
        throw cuda::cuda_error{cudaErrorInvalidValue, "invalid value"};
      }
    }
  };

  const auto stream = cuda::stream_ref{cudaStream_t{nullptr}};
  test_memory_resource mr;
  constexpr auto bytes = sizeof(mr.buffer);
  void* storage        = nullptr;

  REQUIRE(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaSuccess);
  REQUIRE(storage == mr.buffer);

  mr.fail = true;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaErrorInvalidValue);
  mr.fail = false;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaSuccess);

  mr.fail = true;
  CHECK(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaErrorInvalidValue);
}
