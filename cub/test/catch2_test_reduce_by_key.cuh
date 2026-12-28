// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "catch2_test_device_reduce.cuh"
#include <c2h/buffer_generators.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>

// Assign each segment its index, matching c2h::init_key_segments, and keep a host copy for the reference.
// host_offsets must be ready for host access before this call.
template <typename Key, typename HostOffsets>
c2h::device_host_buffers<Key> make_reduce_by_key_keys(cuda::stream_ref stream, const HostOffsets& host_offsets)
{
  auto host_keys = c2h::make_host_buffer<Key>(stream, host_offsets.back(), cuda::no_init);
  if constexpr (cuda::std::is_base_of_v<c2h::custom_type_state_t, Key>)
  {
    // Initialize the policy members, huge-key storage and padding before whole-object copies.
    std::memset(static_cast<void*>(host_keys.data()), 0, host_keys.size() * sizeof(Key));
  }
  for (std::size_t segment = 0; segment + 1 < host_offsets.size(); ++segment)
  {
    const auto first = host_offsets[segment];
    const auto last  = host_offsets[segment + 1];
    if constexpr (cuda::std::is_base_of_v<c2h::custom_type_state_t, Key>)
    {
      for (auto i = first; i < last; ++i)
      {
        host_keys[i].key = segment;
        host_keys[i].val = segment;
      }
    }
    else
    {
      std::fill(host_keys.begin() + first, host_keys.begin() + last, static_cast<Key>(segment));
    }
  }
  auto device_keys = c2h::make_device_buffer<Key>(stream, cuda::std::as_const(host_keys));
  return {cuda::std::move(device_keys), cuda::std::move(host_keys)};
}

// Use the existing host reference implementation without its legacy-vector copy overloads.
template <typename InputIt, typename HostOffsets, typename Op, typename Init, typename OutputIt>
void compute_reduce_by_key_reference(InputIt values, const HostOffsets& host_offsets, Op op, Init init, OutputIt output)
{
  const auto offsets_it = host_offsets.cbegin();
  const auto sizes_it = cuda::transform_iterator(cuda::counting_iterator(std::size_t{0}), [offsets_it](std::size_t i) {
    return offsets_it[i + 1] - offsets_it[i];
  });
  compute_host_reference(values, offsets_it, sizes_it, host_offsets.size() - 1, op, init, output);
}

// Compare only the produced prefix; the rest of the output allocation may be uninitialized.
template <typename T, typename HostExpected>
void check_reduce_by_key_prefix(
  cuda::stream_ref stream, const cuda::device_buffer<T>& output, const HostExpected& expected)
{
  REQUIRE(expected.size() <= output.size());
  auto actual = c2h::make_host_buffer<T>(stream, output.first(expected.size()));
  stream.sync();
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    CAPTURE(i);
    REQUIRE(actual[i] == expected[i]);
  }
}
