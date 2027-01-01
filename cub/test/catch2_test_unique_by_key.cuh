// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>

#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <typename KeyT, typename ValueT, typename EqualityOp = cuda::std::equal_to<>>
std::size_t compute_unique_by_key_reference(
  cuda::host_buffer<KeyT>& keys, cuda::host_buffer<ValueT>& values, EqualityOp equality_op = {})
{
  const auto first    = cuda::make_zip_iterator(keys.begin(), values.begin());
  const auto last     = cuda::make_zip_iterator(keys.end(), values.end());
  const auto boundary = std::unique(first, last, [&](const auto& lhs, const auto& rhs) {
    return equality_op(cuda::std::get<0>(lhs), cuda::std::get<0>(rhs));
  });
  return static_cast<std::size_t>(boundary - first);
}

template <typename T, typename U>
void require_unique_by_key_prefix(
  cuda::stream_ref stream,
  const cuda::device_buffer<T>& output,
  const cuda::host_buffer<U>& reference,
  std::size_t num_selected)
{
  // A default stream does not identify its device.
  auto actual = c2h::make_host_buffer<T>(stream, c2h::current_device(), num_selected, cuda::no_init);
  c2h::copy_to_host(stream, output.first(num_selected), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(reference.first(num_selected)));
}
