//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX 1

#include <cub/block/block_reduce.cuh>

#include <cuda/__coop/group>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include "group_testing.h"

struct DeviceSegmentedSumKernel
{
  template <class Config, class T, cuda::std::size_t SegmentSize, class GroupFn, class UnitFn>
  __device__ void operator()(
    Config config,
    const T* in,
    T* out,
    cuda::std::integral_constant<cuda::std::size_t, SegmentSize>,
    GroupFn group_fn,
    UnitFn unit_fn)
  {
    constexpr auto nitems_per_thread = SegmentSize / cuda::gpu_thread.static_count(cuda::block, config);

    const auto segment_offset = SegmentSize * cuda::block.rank(cuda::grid, config);

    T items[nitems_per_thread];
    for (cuda::std::size_t i = 0; i < nitems_per_thread; ++i)
    {
      const auto offset = cuda::gpu_thread.rank(cuda::block, config) + i * cuda::gpu_thread.count(cuda::block, config);
      items[i]          = *(in + segment_offset + offset);
    }

    group_fn(coop::this_block{config}, cuda::std::span{items});

    using BlockReduce = cub::BlockReduce<T, static_cast<int>(cuda::gpu_thread.static_count(cuda::block, config))>;
    __shared__ typename BlockReduce::TempStorage scratch;

    const auto result = BlockReduce{scratch}.Sum(items);
    if (cuda::gpu_thread.rank(cuda::block, config) == 0)
    {
      out[cuda::block.rank(cuda::grid, config)] = unit_fn(result);
    }
  }
};

template <class T, cuda::std::size_t SegmentSize, class GroupFn, class UnitFn>
void device_segmented_sum(
  cuda::stream_ref stream,
  const T* in,
  T* out,
  cuda::std::size_t nsegments,
  cuda::std::integral_constant<cuda::std::size_t, SegmentSize> segment_size,
  GroupFn group_fn,
  UnitFn unit_fn)
{
  const auto config =
    cuda::make_config(cuda::grid_dims(dim3{static_cast<unsigned>(nsegments)}), cuda::block_dims<SegmentSize>());
  cuda::launch(stream, config, DeviceSegmentedSumKernel{}, in, out, segment_size, group_fn, unit_fn);
}

struct DoubleItems
{
  template <class Group, class Items>
  __device__ void operator()(Group group, Items items) const
  {
    for (auto& item : items)
    {
      item *= 2;
    }
    group.sync();
  }
};

struct HalveSum
{
  template <class T>
  __device__ T operator()(T value) const
  {
    return value / 2;
  }
};

C2H_TEST("Segmented algorithm", "[group]")
{
  const auto device = cuda::devices[0];

  const cuda::stream stream{device};

  auto in  = cuda::make_device_buffer<int>(stream, device, 1024, 1);
  auto out = cuda::make_buffer<int>(stream, cuda::mr::legacy_pinned_memory_resource{device}, 8, cuda::no_init);

  device_segmented_sum(
    stream, in.data(), out.data(), 8, cuda::std::integral_constant<cuda::std::size_t, 128>{}, DoubleItems{}, HalveSum{});
  stream.sync();

  for (const int sum : out)
  {
    CHECK(sum == 128);
  }
}
