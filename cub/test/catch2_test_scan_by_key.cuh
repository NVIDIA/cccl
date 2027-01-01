// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/buffer>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstring>

#include <c2h/buffer_generators.cuh>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/generator_common.h>

// Assign each segment its index, matching c2h::init_key_segments. Keep the host keys for reference computation.
template <typename Key, typename Offset>
c2h::device_host_buffers<Key> make_scan_by_key_keys(
  cuda::stream_ref stream, c2h::seed_t seed, Offset num_items, Offset min_segment_size, Offset max_segment_size)
{
  const auto offsets = c2h::gen_uniform_offsets_buffers(stream, seed, num_items, min_segment_size, max_segment_size);
  auto host_keys     = c2h::make_host_buffer<Key>(stream, num_items, cuda::no_init);

  if constexpr (cuda::std::is_base_of_v<c2h::custom_type_state_t, Key>)
  {
    // Initialize policy members and padding before copying the complete objects to the device.
    std::memset(static_cast<void*>(host_keys.data()), 0, host_keys.size() * sizeof(Key));
  }
  for (std::size_t segment = 0; segment + 1 < offsets.size(); ++segment)
  {
    const auto first = offsets.h_items[segment];
    const auto last  = offsets.h_items[segment + 1];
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
