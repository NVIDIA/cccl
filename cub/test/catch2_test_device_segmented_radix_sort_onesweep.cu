// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/dispatch/dispatch_segmented_radix_sort_onesweep.cuh>

#include <thrust/memory.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

namespace
{
namespace segmented_onesweep = cub::detail::segmented_radix_sort::onesweep;

template <typename KeyT, typename ValueT, bool Descending, std::uint64_t MaxPortionItems>
void test_segmented_onesweep(int begin_bit, int end_bit)
{
  constexpr bool has_values = !std::is_same_v<ValueT, cub::NullType>;
  constexpr auto key_guard  = static_cast<KeyT>(0x1234);
  constexpr auto key_mask   = static_cast<KeyT>(0x7ff);
  const c2h::host_vector<std::int64_t> begins{3, 4, 17, 8200, 79001, 92000};
  const c2h::host_vector<std::int64_t> ends{3, 3, 8187, 78505, 91810, 222000};
  const auto num_items = ends.back() + 11;

  c2h::host_vector<KeyT> input_keys(num_items);
  c2h::host_vector<std::uint64_t> input_values(has_values ? num_items : 0);
  for (std::int64_t i = 0; i < num_items; ++i)
  {
    input_keys[i] = static_cast<KeyT>((static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL) >> 32) & key_mask;
    if constexpr (has_values)
    {
      input_values[i] = num_items - i;
    }
  }

  const KeyT digit_mask = (KeyT{1} << (end_bit - begin_bit)) - KeyT{1};
  c2h::host_vector<KeyT> expected_keys(num_items, key_guard);
  c2h::host_vector<std::uint64_t> expected_values(input_values.size(), 0);
  for (std::size_t segment = 0; segment < begins.size(); ++segment)
  {
    std::vector<std::pair<KeyT, std::uint64_t>> records;
    for (auto i = begins[segment]; i < ends[segment]; ++i)
    {
      records.emplace_back(input_keys[i], has_values ? input_values[i] : 0);
    }
    std::stable_sort(records.begin(), records.end(), [&](const auto& lhs, const auto& rhs) {
      const KeyT l = (lhs.first >> begin_bit) & digit_mask;
      const KeyT r = (rhs.first >> begin_bit) & digit_mask;
      return Descending ? l > r : l < r;
    });
    for (std::size_t i = 0; i < records.size(); ++i)
    {
      expected_keys[begins[segment] + i] = records[i].first;
      if constexpr (has_values)
      {
        expected_values[begins[segment] + i] = records[i].second;
      }
    }
  }

  c2h::device_vector<std::int64_t> d_begins = begins;
  c2h::device_vector<std::int64_t> d_ends   = ends;
  c2h::device_vector<KeyT> d_input_keys     = input_keys;
  c2h::device_vector<KeyT> d_output_keys(num_items, key_guard);
  c2h::device_vector<std::uint64_t> d_input_values = input_values;
  c2h::device_vector<std::uint64_t> d_output_values(input_values.size(), 0);

  const ValueT* values_in = nullptr;
  ValueT* values_out      = nullptr;
  if constexpr (has_values)
  {
    values_in  = thrust::raw_pointer_cast(d_input_values.data());
    values_out = thrust::raw_pointer_cast(d_output_values.data());
  }

  const auto invoke = [&](void* storage, std::size_t& bytes) {
    return segmented_onesweep::dispatch<Descending, MaxPortionItems>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_input_keys.data()),
      thrust::raw_pointer_cast(d_output_keys.data()),
      values_in,
      values_out,
      num_items,
      static_cast<std::int64_t>(begins.size()),
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      begin_bit,
      end_bit,
      false,
      nullptr);
  };
  std::size_t bytes = 0;
  const auto status = invoke(nullptr, bytes);
  if (status == cudaErrorNotSupported)
  {
    SKIP("This architecture uses the multi-pass radix-sort policy.");
  }
  REQUIRE(status == cudaSuccess);
  c2h::device_vector<unsigned char> scratch(bytes);
  for (int trial = 0; trial < 2; ++trial)
  {
    REQUIRE(invoke(thrust::raw_pointer_cast(scratch.data()), bytes) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(d_output_keys == expected_keys);
    if constexpr (has_values)
    {
      REQUIRE(d_output_values == expected_values);
    }
  }
  REQUIRE(d_input_keys == input_keys);
  if constexpr (has_values)
  {
    REQUIRE(d_input_values == input_values);
  }
}
} // namespace

CUB_TEST("Segmented OneSweep isolates the lookback and preserves stable pairs", "[segmented][sort][device]", CUB_SMALL)
{
  test_segmented_onesweep<std::uint32_t, std::uint64_t, false, segmented_onesweep::max_unrounded_portion_items>(0, 11);
  // Force multiple portions without requiring hundreds of millions of test items.
  test_segmented_onesweep<std::uint64_t, std::uint64_t, true, 32768>(2, 10);
}

CUB_TEST("Segmented OneSweep handles keys-only and empty bit ranges", "[segmented][sort][device]", CUB_SMALL)
{
  const int end_bit = GENERATE(0, 11);
  test_segmented_onesweep<std::uint32_t, cub::NullType, false, 32768>(0, end_bit);
}
