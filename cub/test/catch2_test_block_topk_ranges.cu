// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_topk.cuh>
#include <cub/block/specializations/block_topk_air.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <algorithm>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

namespace
{
template <bool Unroll, bool Memoize, bool SelectMax, bool Pairs, bool Full>
__global__ void topk_range_kernel(
  cuda::std::span<const unsigned> input,
  cuda::std::span<unsigned> output,
  cuda::std::span<unsigned> payload,
  int k,
  int valid,
  int begin_bit,
  int end_bit,
  bool default_range)
{
  using value_t            = cuda::std::conditional_t<Pairs, unsigned, cub::NullType>;
  using topk_t             = cub::detail::block_topk_air<unsigned, 128, 2, value_t, 8, Unroll, Memoize>;
  constexpr auto direction = SelectMax ? cub::detail::topk::select::max : cub::detail::topk::select::min;
  __shared__ typename topk_t::TempStorage storage;
  const int thread_offset = static_cast<int>(threadIdx.x) * 2;
  unsigned keys[2];
  [[maybe_unused]] unsigned values[2];
  for (int i = 0; i < 2; ++i)
  {
    const int index = thread_offset + i;
    keys[i]         = index < valid ? input[index] : (SelectMax ? ~0u : 0u);
    if constexpr (Pairs)
    {
      values[i] = static_cast<unsigned>(index);
    }
  }
  if constexpr (Pairs)
  {
    if (default_range)
    {
      topk_t(storage).template select_pairs<direction, Full>(keys, values, k, valid);
    }
    else
    {
      topk_t(storage).template select_pairs<direction, Full>(keys, values, k, valid, begin_bit, end_bit);
    }
  }
  else
  {
    if (default_range)
    {
      topk_t(storage).template select_keys<direction, Full>(keys, k, valid);
    }
    else
    {
      topk_t(storage).template select_keys<direction, Full>(keys, k, valid, begin_bit, end_bit);
    }
  }
  for (int i = 0; i < 2; ++i)
  {
    const int index = thread_offset + i;
    if (index < k)
    {
      output[index] = keys[i];
      if constexpr (Pairs)
      {
        payload[index] = values[i];
      }
    }
  }
}
} // namespace

using topk_option = c2h::type_list<cuda::std::false_type, cuda::std::true_type>;

CUB_TEST("block_topk_air preserves bit ranges across implementation options",
         "[block][topk][bit-ranges]",
         CUB_SMALL,
         topk_option,
         topk_option,
         topk_option,
         topk_option,
         topk_option)
{
  constexpr bool unroll     = c2h::get<0, TestType>::value;
  constexpr bool memoize    = c2h::get<1, TestType>::value;
  constexpr bool select_max = c2h::get<2, TestType>::value;
  constexpr bool pairs      = c2h::get<3, TestType>::value;
  constexpr bool full       = c2h::get<4, TestType>::value;
  constexpr int valid       = full ? 256 : 157;
  const int range           = GENERATE(0, 1, 2, 3);
  const int k               = range == 3 ? 47 : 17;
  const int begin_bit       = range >= 2 ? 3 : 0;
  const int end_bit         = range == 3 ? 6 : (range == 2 ? 12 : 32);
  const unsigned mask       = range == 3 ? 7u : (range == 2 ? 511u : ~0u);
  CAPTURE(unroll, memoize, select_max, pairs, full, range);

  c2h::host_vector<unsigned> input(valid);
  for (int i = 0; i < valid; ++i)
  {
    // The nine-bit range has unique digits; the three-bit range ties at the k boundary.
    // The high bits reverse the full-key order.
    input[i] = (static_cast<unsigned>(255 - i) << 20) | (static_cast<unsigned>(((i * 73) % 256) + 1) << 3)
             | static_cast<unsigned>(i % 8);
  }
  auto reference = input;
  std::sort(reference.begin(), reference.end(), [=](unsigned lhs, unsigned rhs) {
    const unsigned lhs_rank = (lhs >> begin_bit) & mask;
    const unsigned rhs_rank = (rhs >> begin_bit) & mask;
    return select_max ? lhs_rank > rhs_rank : lhs_rank < rhs_rank;
  });
  reference.resize(k);
  if (range == 3)
  {
    for (auto& key : reference)
    {
      key = (key >> begin_bit) & mask;
    }
  }
  std::sort(reference.begin(), reference.end());

  c2h::device_vector<unsigned> device_input(input);
  c2h::device_vector<unsigned> device_output(k, thrust::no_init);
  c2h::device_vector<unsigned> device_payload(pairs ? k : 0, thrust::no_init);
  topk_range_kernel<unroll, memoize, select_max, pairs, full><<<1, 128>>>(
    cuda::std::span<const unsigned>(thrust::raw_pointer_cast(device_input.data()), device_input.size()),
    cuda::std::span<unsigned>(thrust::raw_pointer_cast(device_output.data()), device_output.size()),
    cuda::std::span<unsigned>(thrust::raw_pointer_cast(device_payload.data()), device_payload.size()),
    k,
    valid,
    begin_bit,
    end_bit,
    range == 0);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  c2h::host_vector<unsigned> output(device_output);
  if constexpr (pairs)
  {
    const c2h::host_vector<unsigned> payload(device_payload);
    for (int i = 0; i < k; ++i)
    {
      REQUIRE(payload[i] < static_cast<unsigned>(valid));
      REQUIRE(output[i] == input[payload[i]]);
    }
  }
  std::sort(output.begin(), output.end());
  if (range == 3)
  {
    REQUIRE(std::adjacent_find(output.begin(), output.end()) == output.end());
    for (auto& key : output)
    {
      REQUIRE(std::find(input.begin(), input.end(), key) != input.end());
      key = (key >> begin_bit) & mask;
    }
    std::sort(output.begin(), output.end());
  }
  REQUIRE(output == reference);
}

namespace
{
template <typename Key, int BlockThreads, int ItemsPerThread, bool Pairs>
__global__ void topk_wrapper_kernel(
  const Key* input, Key* output, unsigned* indices, bool select_max, int k, int valid, int begin_bit, int end_bit)
{
  using value_t = cuda::std::conditional_t<Pairs, unsigned, cub::NullType>;
  using topk_t  = cub::detail::block_topk<Key, BlockThreads, ItemsPerThread, value_t>;
  __shared__ typename topk_t::TempStorage storage;
  Key keys[ItemsPerThread];
  [[maybe_unused]] unsigned values[ItemsPerThread];
  const unsigned offset = threadIdx.x * ItemsPerThread;
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    keys[i] = input[offset + i];
    if constexpr (Pairs)
    {
      values[i] = offset + i;
    }
  }
  topk_t topk(storage);
  if constexpr (Pairs)
  {
    if (select_max)
    {
      topk.template max_pairs<false>(keys, values, k, valid, begin_bit, end_bit);
    }
    else
    {
      topk.template min_pairs<false>(keys, values, k, valid, begin_bit, end_bit);
    }
  }
  else if (select_max)
  {
    topk.template max_keys<false>(keys, k, valid, begin_bit, end_bit);
  }
  else
  {
    topk.template min_keys<false>(keys, k, valid, begin_bit, end_bit);
  }

  for (int i = 0; i < ItemsPerThread; ++i)
  {
    if (offset + i < static_cast<unsigned>(k))
    {
      output[offset + i] = keys[i];
      if constexpr (Pairs)
      {
        indices[offset + i] = values[i];
      }
    }
  }
}
} // namespace

CUB_TEST("block_topk selects transformed key bits and preserves payloads",
         "[block][topk][bit-ranges]",
         CUB_SMALL,
         c2h::type_list<int, float, cuda::std::uint64_t>,
         c2h::type_list<cuda::std::integral_constant<int, 64>, cuda::std::integral_constant<int, 128>>,
         topk_option)
{
  using key_t           = c2h::get<0, TestType>;
  using bits_t          = cuda::std::conditional_t<sizeof(key_t) == 4, cuda::std::uint32_t, cuda::std::uint64_t>;
  constexpr int width   = sizeof(key_t) * 8;
  constexpr bits_t sign = bits_t{1} << (width - 1);
  const int begin_bit   = GENERATE(false, true) ? width - 9 : 0;
  const int end_bit     = begin_bit == 0 ? 8 : width;

  constexpr int threads = c2h::get<1, TestType>::value;
  constexpr int items   = threads == 64 ? 1 : 2;
  constexpr bool pairs  = c2h::get<2, TestType>::value;
  constexpr int count   = threads * items;
  constexpr int valid   = count - 5;
  constexpr int k       = 13;
  const bool select_max = GENERATE(false, true);
  CAPTURE(threads, items, pairs, select_max, begin_bit, end_bit);

  c2h::host_vector<key_t> input(count);
  for (unsigned i = 0; i < count; ++i)
  {
    // Include both zeros, signed subnormals and NaNs in the floating-point case.
    const bits_t patterns[] = {0, sign, 1, sign | 1, ~bits_t{0}, (~bits_t{0}) >> 1};
    const bits_t raw        = i < 6 ? patterns[i] : (bits_t{i * 37u} << (width - 8)) | bits_t{i * 11u};
    input[i]                = cuda::std::bit_cast<key_t>(raw);
  }
  const auto ordered_bits = [=](key_t key) {
    const bits_t raw = cuda::std::bit_cast<bits_t>(key);
    if constexpr (cuda::std::is_floating_point_v<key_t>)
    {
      const bits_t normalized = raw == sign ? 0 : raw;
      return (normalized & sign) ? ~normalized : normalized ^ sign;
    }
    else if constexpr (cuda::std::is_signed_v<key_t>)
    {
      return raw ^ sign;
    }
    else
    {
      return raw;
    }
  };
  const auto rank = [=](key_t key) {
    return (ordered_bits(key) >> begin_bit) & ((bits_t{1} << (end_bit - begin_bit)) - 1);
  };
  c2h::host_vector<bits_t> expected(valid);
  std::transform(input.begin(), input.begin() + valid, expected.begin(), rank);
  std::sort(expected.begin(), expected.end());
  if (select_max)
  {
    expected.erase(expected.begin(), expected.end() - k);
  }
  else
  {
    expected.resize(k);
  }

  c2h::device_vector<key_t> device_input(input);
  c2h::device_vector<key_t> device_output(k, thrust::no_init);
  c2h::device_vector<unsigned> device_indices(pairs ? k : 0, thrust::no_init);
  topk_wrapper_kernel<key_t, threads, items, pairs><<<1, threads>>>(
    thrust::raw_pointer_cast(device_input.data()),
    thrust::raw_pointer_cast(device_output.data()),
    thrust::raw_pointer_cast(device_indices.data()),
    select_max,
    k,
    valid,
    begin_bit,
    end_bit);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  const c2h::host_vector<key_t> output(device_output);
  if constexpr (pairs)
  {
    c2h::host_vector<unsigned> indices(device_indices);
    for (int i = 0; i < k; ++i)
    {
      REQUIRE(indices[i] < valid);
      REQUIRE(cuda::std::bit_cast<bits_t>(output[i]) == cuda::std::bit_cast<bits_t>(input[indices[i]]));
    }
    std::sort(indices.begin(), indices.end());
    REQUIRE(std::adjacent_find(indices.begin(), indices.end()) == indices.end());
  }
  c2h::host_vector<bits_t> actual(k);
  std::transform(output.begin(), output.end(), actual.begin(), rank);
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual == expected);
}
