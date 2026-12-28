// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/device/device_adjacent_difference.cuh>
#include <cub/device/dispatch/dispatch_adjacent_difference.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>
#include <driver_types.h>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

template <bool ReadLeft, bool LegacyDispatch, typename OffsetT>
CUB_RUNTIME_FUNCTION cudaError_t adjacent_difference_with_initialized_storage(
  void* temp_storage, std::size_t& temp_storage_bytes, int* data, OffsetT num_items, cudaStream_t stream)
{
  // Missing initialization of tile boundaries must produce incorrect results, rather than depend on old allocation
  // data.
  if (temp_storage != nullptr)
  {
    const auto error = cudaMemsetAsync(temp_storage, 0xa5, temp_storage_bytes, stream);
    if (error != cudaSuccess)
    {
      return error;
    }
  }

  if constexpr (LegacyDispatch)
  {
    using dispatch_t = cub::DispatchAdjacentDifference<
      int*,
      int*,
      cuda::std::minus<>,
      OffsetT,
      cub::MayAlias::Yes,
      ReadLeft ? cub::ReadOption::Left : cub::ReadOption::Right>;
    return dispatch_t::Dispatch(temp_storage, temp_storage_bytes, data, data, num_items, cuda::std::minus<>{}, stream);
  }
  else if constexpr (ReadLeft)
  {
    return cub::DeviceAdjacentDifference::SubtractLeft(
      temp_storage, temp_storage_bytes, data, num_items, cuda::std::minus<>{}, stream);
  }
  else
  {
    return cub::DeviceAdjacentDifference::SubtractRight(
      temp_storage, temp_storage_bytes, data, num_items, cuda::std::minus<>{}, stream);
  }
}

DECLARE_TMPL_LAUNCH_WRAPPER(adjacent_difference_with_initialized_storage,
                            adjacent_difference,
                            ESCAPE_LIST(bool ReadLeft, bool LegacyDispatch),
                            ESCAPE_LIST(ReadLeft, LegacyDispatch));

using offset_types = c2h::type_list<int, std::int64_t, std::uint64_t>;
using bool_types   = c2h::type_list<cuda::std::false_type, cuda::std::true_type>;

CUB_TEST("DeviceAdjacentDifference initializes tile boundaries with 64-bit offsets",
         "[device][adjacent_difference]",
         CUB_SMALL,
         offset_types,
         bool_types,
         bool_types)
{
  using offset_t                 = c2h::get<0, TestType>;
  constexpr bool read_left       = c2h::get<1, TestType>::value;
  constexpr bool legacy_dispatch = c2h::get<2, TestType>::value;

  const auto stream = c2h::make_current_device_stream();
  // Multiple tiles require saved boundary values. A 64-bit count also checks that device launches pack the init
  // kernel's tile count with the correct width, even though the number of tiles fits in an int.
  const int num_items = GENERATE(1, 8192);
  CAPTURE(sizeof(offset_t), read_left, legacy_dispatch, num_items);
  auto input = c2h::make_host_buffer<int>(stream, num_items, cuda::no_init);
  for (int i = 0; i < num_items; ++i)
  {
    input[i] = i + 1;
  }
  auto data     = c2h::make_device_buffer<int>(stream, input);
  auto expected = c2h::make_host_buffer<int>(stream, num_items, read_left ? 1 : -1);
  if constexpr (!read_left)
  {
    expected[num_items - 1] = num_items;
  }

  adjacent_difference<read_left, legacy_dispatch>(data.data(), static_cast<offset_t>(num_items), stream.get());

  REQUIRE_THAT(data, c2h::Equals(stream, expected));
}
