// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_select.cuh>

#include <cuda/buffer>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::If, select_if);

using types = c2h::type_list<
  // Type large enough to dispatch to the fallback policy
  c2h::custom_type_t<c2h::equal_comparable_t, c2h::less_comparable_t, c2h::huge_data<256>::type>,
  // Type large enough to require virtual shared memory
  c2h::custom_type_t<c2h::equal_comparable_t, c2h::less_comparable_t, c2h::huge_data<512>::type>>;

template <typename T>
struct less_than_t
{
  T compare;

  explicit __host__ less_than_t(T compare)
      : compare(compare)
  {}

  __host__ __device__ bool operator()(const T& a) const
  {
    return a < compare;
  }
};

CUB_TEST("DeviceSelect::If works for large types", "[select_if][vsmem][device]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 10000)));
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  // Run test
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);
  select_if(in.data(), out.data(), num_selected_out.data(), num_items, le, stream);

  // Ensure that we create the same output as std.
  const auto num_selected = static_cast<std::size_t>(std::count_if(input.h_items.begin(), input.h_items.end(), le));
  auto reference          = c2h::make_host_buffer<type>(stream, num_selected, cuda::no_init);
  std::copy_if(input.h_items.begin(), input.h_items.end(), reference.begin(), le);
  REQUIRE(c2h::read_single(stream, num_selected_out) == static_cast<int>(num_selected));
  auto actual = c2h::make_host_buffer<type>(stream, num_selected, cuda::no_init);
  c2h::copy_to_host(stream, out.first(num_selected), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(reference));
}
