// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_for.cuh>

#include <thrust/count.h>
#include <thrust/sequence.h>

#include <cuda/iterator>

#include <cstdint>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceFor::ForEachCopy, device_for_each_copy);
DECLARE_LAUNCH_WRAPPER(cub::DeviceFor::ForEachCopyN, device_for_each_copy_n);

using offset_type = c2h::type_list<std::int32_t, std::uint32_t, std::uint64_t, std::int64_t>;

struct incrementer_t
{
  int* d_counts;

  template <class OffsetT>
  __device__ void operator()(OffsetT i)
  {
    atomicAdd(d_counts + i, 1); // Check if `i` was served more than once
  }
};

template <class OffsetT>
class offset_proxy_t
{
  OffsetT m_offset;

public:
  __host__ __device__ offset_proxy_t(OffsetT offset)
      : m_offset(offset)
  {}

  __host__ __device__ operator OffsetT() const
  {
    return m_offset;
  }
};

CUB_TEST("Device for each works", "[for_copy][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  using offset_t = int;

  const offset_t num_items = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  auto input =
    c2h::make_device_buffer<offset_proxy_t<offset_t>>(stream, num_items, offset_proxy_t<offset_t>{offset_t{}});
  thrust::sequence(c2h::device_policy.on(stream.get()), input.begin(), input.end(), offset_t{});

  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);

  device_for_each_copy(input.begin(), input.end(), incrementer_t{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));

  REQUIRE(num_of_once_marked_items == num_items);
}

CUB_TEST("Device for each works with unaligned vectors", "[for_copy][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const int num_items = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  const int offset = GENERATE(1, 2, 3);

  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);
  auto input  = c2h::make_device_buffer<int>(stream, num_items + offset, 0);
  thrust::sequence(c2h::device_policy.on(stream.get()), input.begin() + offset, input.end());

  int* d_input = input.data() + offset;

  device_for_each_copy(d_input, d_input + num_items, incrementer_t{counts.data()}, stream);

  const int num_of_once_marked_items =
    static_cast<int>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));

  REQUIRE(num_of_once_marked_items == num_items);
}

CUB_TEST("Device for each n works", "[for_copy][device]", CUB_SMALL, offset_type)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t = c2h::get<0, TestType>;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const auto num_items = static_cast<offset_t>(GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    })));

  auto input =
    c2h::make_device_buffer<offset_proxy_t<offset_t>>(stream, num_items, offset_proxy_t<offset_t>{offset_t{}});
  thrust::sequence(c2h::device_policy.on(stream.get()), input.begin(), input.end(), offset_t{});

  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);

  device_for_each_copy_n(input.begin(), num_items, incrementer_t{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));

  REQUIRE(num_of_once_marked_items == num_items);
}

CUB_TEST("Device for each n works with unaligned vectors", "[for_copy][device]", CUB_SMALL, offset_type)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t = c2h::get<0, TestType>;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const auto num_items = static_cast<offset_t>(GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    })));

  const int offset = GENERATE(1, 2, 3);

  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);
  auto input  = c2h::make_device_buffer<int>(stream, num_items + offset, 0);
  thrust::sequence(c2h::device_policy.on(stream.get()), input.begin() + offset, input.end());

  int* d_input = input.data() + offset;

  device_for_each_copy_n(d_input, num_items, incrementer_t{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));

  REQUIRE(num_of_once_marked_items == num_items);
}

CUB_TEST("Device for each works with counting iterator", "[for][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t               = int;
  constexpr offset_t max_items = 5000000;
  constexpr offset_t min_items = 1;
  const offset_t num_items     = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  const auto it = cuda::counting_iterator<int>{0};
  auto counts   = c2h::make_device_buffer<int>(stream, num_items, 0);
  device_for_each_copy(it, it + num_items, incrementer_t{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));
  REQUIRE(num_of_once_marked_items == num_items);
}
