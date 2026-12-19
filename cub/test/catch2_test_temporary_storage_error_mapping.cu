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

namespace
{
constexpr std::size_t storage_bytes = 64;

enum class failure
{
  none,
  cuda_error,
  cuda_error_success,
  bad_alloc,
  logic_error
};

struct test_memory_resource
{
  failure error = failure::none;

  void throw_if_requested() const
  {
    switch (error)
    {
      case failure::none:
        return;
      case failure::cuda_error:
        throw cuda::cuda_error{cudaErrorInvalidValue, "invalid value"};
      case failure::cuda_error_success:
        throw cuda::cuda_error{cudaSuccess, "success"};
      case failure::bad_alloc:
        throw std::bad_alloc{};
      case failure::logic_error:
        throw std::logic_error{"unexpected resource error"};
    }
  }

  void* allocate(cuda::stream_ref, std::size_t, std::size_t)
  {
    throw_if_requested();
    alignas(std::max_align_t) static unsigned char buffer[storage_bytes];
    return buffer;
  }

  void deallocate(cuda::stream_ref, void*, std::size_t, std::size_t)
  {
    throw_if_requested();
  }
};
} // namespace

CUB_TEST_CASE("Temporary storage allocation maps exceptions", "[temporary_storage_error_mapping]", CUB_SMALL)
{
  const auto stream = cuda::stream_ref{cudaStream_t{nullptr}};
  test_memory_resource mr;
  void* d_temp_storage = nullptr;

  CHECK(cub::detail::temporary_storage::allocate(stream, d_temp_storage, storage_bytes, mr) == cudaSuccess);
  CHECK(d_temp_storage != nullptr);

  mr.error = failure::cuda_error;
  CHECK(cub::detail::temporary_storage::allocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorInvalidValue);

  mr.error       = failure::cuda_error_success;
  d_temp_storage = nullptr;
  CHECK(cub::detail::temporary_storage::allocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorUnknown);
  CHECK(d_temp_storage == nullptr);

  mr.error = failure::bad_alloc;
  CHECK(cub::detail::temporary_storage::allocate(stream, d_temp_storage, storage_bytes, mr)
        == cudaErrorMemoryAllocation);

  mr.error = failure::logic_error;
  CHECK(cub::detail::temporary_storage::allocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorUnknown);
}

CUB_TEST_CASE("Temporary storage deallocation maps exceptions", "[temporary_storage_error_mapping]", CUB_SMALL)
{
  const auto stream = cuda::stream_ref{cudaStream_t{nullptr}};
  test_memory_resource mr;
  void* d_temp_storage = mr.allocate(stream, storage_bytes, alignof(std::max_align_t));

  CHECK(cub::detail::temporary_storage::deallocate(stream, d_temp_storage, storage_bytes, mr) == cudaSuccess);

  mr.error = failure::cuda_error;
  CHECK(cub::detail::temporary_storage::deallocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorInvalidValue);

  mr.error = failure::cuda_error_success;
  CHECK(cub::detail::temporary_storage::deallocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorUnknown);

  mr.error = failure::bad_alloc;
  CHECK(cub::detail::temporary_storage::deallocate(stream, d_temp_storage, storage_bytes, mr)
        == cudaErrorMemoryAllocation);

  mr.error = failure::logic_error;
  CHECK(cub::detail::temporary_storage::deallocate(stream, d_temp_storage, storage_bytes, mr) == cudaErrorUnknown);
}
