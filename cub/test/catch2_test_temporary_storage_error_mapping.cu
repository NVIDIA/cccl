// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/detail/temporary_storage.cuh>

#include <cuda/std/__exception/cuda_error.h>
#include <cuda/stream>

#include <cstddef>
#include <new>
#include <stdexcept>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST_CASE("Temporary storage preserves CUDA errors", "[temporary_storage_error_mapping]", CUB_SMALL)
{
  enum class failure_mode
  {
    none,
    cuda_error,
    cuda_error_success,
    bad_alloc,
    other
  };

  struct test_memory_resource
  {
    failure_mode fail = failure_mode::none;
    alignas(std::max_align_t) unsigned char buffer[64];

    void maybe_throw() const
    {
      switch (fail)
      {
        case failure_mode::none:
          return;
        case failure_mode::cuda_error:
          throw cuda::cuda_error{cudaErrorInvalidValue, "invalid value"};
        case failure_mode::cuda_error_success:
          throw cuda::cuda_error{cudaSuccess, "success"};
        case failure_mode::bad_alloc:
          throw std::bad_alloc{};
        case failure_mode::other:
          throw std::logic_error{"unexpected error"};
      }
    }

    void* allocate(cuda::stream_ref, std::size_t, std::size_t)
    {
      maybe_throw();
      return buffer;
    }

    void deallocate(cuda::stream_ref, void*, std::size_t, std::size_t)
    {
      maybe_throw();
    }
  };

  const auto stream = cuda::stream_ref{cudaStream_t{nullptr}};
  test_memory_resource mr;
  constexpr auto bytes = sizeof(mr.buffer);
  void* storage        = nullptr;

  REQUIRE(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaSuccess);
  REQUIRE(storage == mr.buffer);

  mr.fail = failure_mode::cuda_error;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaErrorInvalidValue);
  mr.fail = failure_mode::bad_alloc;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaErrorMemoryAllocation);
  mr.fail = failure_mode::other;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaErrorUnknown);
  mr.fail = failure_mode::cuda_error_success;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaErrorUnknown);
  mr.fail = failure_mode::none;
  CHECK(cub::detail::temporary_storage::deallocate(stream, storage, bytes, mr) == cudaSuccess);

  mr.fail = failure_mode::cuda_error;
  CHECK(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaErrorInvalidValue);
  mr.fail = failure_mode::bad_alloc;
  CHECK(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaErrorMemoryAllocation);
  mr.fail = failure_mode::other;
  CHECK(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaErrorUnknown);
  mr.fail = failure_mode::cuda_error_success;
  storage = nullptr;
  CHECK(cub::detail::temporary_storage::allocate(stream, storage, bytes, mr) == cudaErrorUnknown);
  CHECK(storage == nullptr);
}
