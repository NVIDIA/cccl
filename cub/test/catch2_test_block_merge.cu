// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_load.cuh>
#include <cub/block/block_merge.cuh>
#include <cub/block/block_store.cuh>
#include <cub/block/specializations/block_merge_ping_pong.cuh>
#include <cub/block/specializations/block_merge_register_staged.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/util_ptx.cuh>

#include <thrust/detail/raw_pointer_cast.h>
#include <thrust/device_vector.h>

#include <cuda/cmath>
#include <cuda/memory>
#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/generator_common.h>
#include <c2h/vector_generators.h>

// %PARAM% GEOMETRY geometry 0:1:2:3:4
#ifndef GEOMETRY
#  define GEOMETRY 0
#endif // GEOMETRY

template <int X, int Y, int Z, int Items>
struct merge_geometry
{
  static constexpr int x     = X;
  static constexpr int y     = Y;
  static constexpr int z     = Z;
  static constexpr int items = Items;
};

using geometries =
  c2h::type_list<merge_geometry<128, 1, 1, 3>,
                 merge_geometry<256, 1, 1, 7>,
                 merge_geometry<8, 4, 2, 2>,
                 merge_geometry<7, 3, 2, 3>,
                 merge_geometry<512, 1, 1, 1>>;
using geometry      = c2h::get<GEOMETRY, geometries>;
using algorithms    = c2h::enum_type_list<cub::BlockMergeAlgorithm,
                                          cub::BlockMergeAlgorithm::PING_PONG,
                                          cub::BlockMergeAlgorithm::REGISTER_STAGED>;
using stable_key    = c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>;
using all_key_types = c2h::type_list<int8_t, uint32_t, int64_t, float, double, stable_key>;

inline constexpr int max_runs      = 32;
inline constexpr int offset_stride = max_runs + 1;
inline constexpr int reuse_count   = 2;

// The larger payload needs a smaller tile to fit in shared memory. Test its fixed geometry only in variant 0.
using key_types = cuda::std::conditional_t<GEOMETRY == 0, all_key_types, c2h::remove<all_key_types, stable_key>>;

template <typename T>
using test_geometry =
  cuda::std::conditional_t<cuda::std::is_same_v<T, stable_key>, merge_geometry<64, 1, 1, 3>, geometry>;

struct merge_order
{
  bool descending;
  template <typename T>
  __host__ __device__ bool operator()(const T& lhs, const T& rhs) const
  {
    return descending ? rhs < lhs : lhs < rhs;
  }
};

template <typename T, typename Geometry, cub::BlockMergeAlgorithm Algorithm, bool PrivateStorage>
_CCCL_KERNEL_ATTRIBUTES void merge_runs(
  T* input,
  const int* boundaries,
  T* output,
  int* shared_results,
  merge_order compare,
  bool shared_output,
  bool global_input,
  bool global_offsets,
  bool const_input)
{
  constexpr int threads = Geometry::x * Geometry::y * Geometry::z;
  constexpr int count   = threads * Geometry::items;
  using merge_t         = cub::BlockMerge<T, Geometry::x, Geometry::items, Algorithm, Geometry::y, Geometry::z>;
  struct input_storage
  {
    T keys[count + 1];
    int offsets[offset_stride];
  };
  __shared__ cub::Uninitialized<input_storage> shared;
  __shared__ typename merge_t::TempStorage temporary;
  auto& data      = shared.Alias();
  const int tid   = cub::RowMajorTid(Geometry::x, Geometry::y, Geometry::z);
  const int block = static_cast<int>(blockIdx.x);
  const int runs  = block + 1;

  for (int i = tid; i <= runs; i += threads)
  {
    data.offsets[i] = boundaries[(block * offset_stride) + i];
  }

  // Repeat using the same storage to cover synchronization before shared-memory reuse.
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int repeat = 0; repeat < reuse_count; ++repeat)
  {
    if (!global_input)
    {
      for (int i = tid; i <= count; i += threads)
      {
        data.keys[i] = i < count ? input[(block * count) + i] : T{};
      }
    }
    ::__syncthreads();
    T items[Geometry::items];
    const T* merged = nullptr;
    auto merge      = PrivateStorage ? merge_t{} : merge_t{temporary};

    T* keys            = global_input ? input + (block * count) : data.keys;
    const int* offsets = global_offsets ? boundaries + (block * offset_stride) : data.offsets;

    if (shared_output)
    {
      merged = const_input ? merge.MergeToShared(static_cast<const T*>(keys), offsets, runs, compare)
                           : merge.MergeToShared(keys, offsets, runs, compare);
    }
    else if (const_input)
    {
      merge.Merge(static_cast<const T*>(keys), offsets, runs, items, compare);
    }
    else
    {
      merge.Merge(keys, offsets, runs, items, compare);
    }
    if (tid == 0)
    {
      const bool valid_output =
        !shared_output || cuda::device::is_address_from(merged, cuda::device::address_space::shared);
      const bool input_preserved =
        !const_input || global_input || cuda::std::equal(data.keys, data.keys + count, input + (block * count));
      shared_results[block] = valid_output && input_preserved;
    }

    if (shared_output)
    {
      cub::LoadDirectBlocked(tid, merged, items, data.offsets[runs], T{});
    }
    const int output_offset = ((block * reuse_count) + repeat) * count;
    cub::StoreDirectBlocked(tid, output + output_offset, items);
    ::__syncthreads();
  }
}

// Generate values once per scenario; stable payloads identify their input order.
template <typename T>
[[nodiscard]] static c2h::host_vector<T> make_keys(c2h::seed_t seed, int count)
{
  c2h::device_vector<T> generated(count, thrust::default_init);

  if constexpr (cuda::std::is_arithmetic_v<T>)
  {
    c2h::gen(seed, generated, T{0}, T{31});
  }
  else
  {
    c2h::gen(seed, generated);
  }

  c2h::host_vector<T> keys = generated;

  if constexpr (cuda::std::is_same_v<T, stable_key>)
  {
    constexpr int distinct_keys = 7;

    for (std::size_t i = 0; i < keys.size(); ++i)
    {
      keys[i].key %= distinct_keys;
      keys[i].val = i;
    }
  }

  return keys;
}

[[nodiscard]] static c2h::host_vector<int> even_boundaries(int total)
{
  c2h::host_vector<int> boundaries(max_runs * offset_stride, 0);

  for (int runs = 1; runs <= max_runs; ++runs)
  {
    const auto cuts = boundaries.begin() + (runs - 1) * offset_stride;
    for (int run = 0; run <= runs; ++run)
    {
      cuts[run] = total * run / runs;
    }
  }

  return boundaries;
}

[[nodiscard]] static c2h::host_vector<int> random_boundaries(c2h::seed_t seed, int total)
{
  c2h::host_vector<int> boundaries(max_runs * offset_stride, 0);
  std::mt19937 random(static_cast<std::mt19937::result_type>(seed.get()));
  std::uniform_int_distribution<int> offset(0, total);

  for (int runs = 1; runs <= max_runs; ++runs)
  {
    const auto cuts = boundaries.begin() + (runs - 1) * offset_stride;
    cuts[runs]      = total;

    for (int run = 1; run < runs; ++run)
    {
      cuts[run] = offset(random);
    }

    std::sort(cuts, cuts + runs + 1);
  }

  return boundaries;
}

[[nodiscard]] static c2h::host_vector<int> single_run_boundaries(int total)
{
  c2h::host_vector<int> boundaries(max_runs * offset_stride, 0);

  for (int runs = 1; runs <= max_runs; ++runs)
  {
    const int populated_run = runs / 2;
    const auto cuts         = boundaries.begin() + (runs - 1) * offset_stride;
    cuda::std::fill(cuts + populated_run + 1, cuts + runs + 1, total);
  }

  return boundaries;
}

template <typename T, typename Geometry, cub::BlockMergeAlgorithm Algorithm>
static void check_runs(
  c2h::host_vector<T> input,
  const c2h::host_vector<int>& boundaries,
  bool descending,
  bool shared_output,
  bool private_storage,
  bool global_input   = false,
  bool global_offsets = false,
  bool const_input    = false)
{
  constexpr int capacity = Geometry::x * Geometry::y * Geometry::z * Geometry::items;
  CAPTURE(static_cast<int>(Algorithm),
          capacity,
          descending,
          shared_output,
          private_storage,
          global_input,
          global_offsets,
          const_input);
  c2h::host_vector<T> expected(max_runs * capacity * reuse_count, T{});
  const merge_order compare{descending};

  for (int runs = 1; runs <= max_runs; ++runs)
  {
    const int tile  = runs - 1;
    const auto keys = input.begin() + tile * capacity;
    const auto cuts = boundaries.begin() + tile * offset_stride;
    const int total = cuts[runs];

    for (int run = 0; run < runs; ++run)
    {
      std::stable_sort(keys + cuts[run], keys + cuts[run + 1], compare);
    }

    const auto merged = expected.begin() + tile * reuse_count * capacity;
    std::copy_n(keys, total, merged);
    std::stable_sort(merged, merged + total, compare);

    for (int repeat = 1; repeat < reuse_count; ++repeat)
    {
      std::copy_n(merged, capacity, merged + repeat * capacity);
    }
  }

  c2h::device_vector<T> d_input        = input;
  c2h::device_vector<int> d_boundaries = boundaries;
  c2h::device_vector<T> d_output(expected.size(), thrust::default_init);
  c2h::device_vector<int> shared_results(max_runs, thrust::no_init);
  const dim3 block(Geometry::x, Geometry::y, Geometry::z);

  if (private_storage)
  {
    merge_runs<T, Geometry, Algorithm, true><<<max_runs, block>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_boundaries.data()),
      thrust::raw_pointer_cast(d_output.data()),
      thrust::raw_pointer_cast(shared_results.data()),
      compare,
      shared_output,
      global_input,
      global_offsets,
      const_input);
  }
  else
  {
    merge_runs<T, Geometry, Algorithm, false><<<max_runs, block>>>(
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_boundaries.data()),
      thrust::raw_pointer_cast(d_output.data()),
      thrust::raw_pointer_cast(shared_results.data()),
      compare,
      shared_output,
      global_input,
      global_offsets,
      const_input);
  }

  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  REQUIRE(expected == d_output);
  REQUIRE(boundaries == d_boundaries);
  const c2h::host_vector<int> expected_spaces(max_runs, 1);
  REQUIRE(expected_spaces == shared_results);
  if (global_input)
  {
    REQUIRE(input == d_input);
  }
}

CUB_TEST("BlockMerge merges evenly sized runs", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = even_boundaries(capacity);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges uneven runs", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = random_boundaries(seed, capacity);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges a single populated run", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = single_run_boundaries(capacity);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges a partial tile", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const int live_keys        = (capacity / 2) + 1;
  const auto boundaries      = random_boundaries(seed, live_keys);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges a single live key", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = single_run_boundaries(1);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges empty runs", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(seed, max_runs * capacity);
  const c2h::host_vector<int> boundaries(max_runs * offset_stride, 0);

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges equivalent keys", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  auto input                 = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = random_boundaries(seed, capacity);

  // Keep payload positions distinct while making every comparison key equal.
  if constexpr (cuda::std::is_same_v<type, stable_key>)
  {
    for (auto& key : input)
    {
      key.key = 1;
    }
  }
  else
  {
    cuda::std::fill(input.begin(), input.end(), type{1});
  }

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST("BlockMerge merges already ordered runs", "[block][merge]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const auto seed            = C2H_SEED(2);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  auto input                 = make_keys<type>(seed, max_runs * capacity);
  const auto boundaries      = random_boundaries(seed, capacity);

  const merge_order compare{descending};

  for (int tile = 0; tile < max_runs; ++tile)
  {
    const auto first = input.begin() + tile * capacity;
    std::stable_sort(first, first + capacity, compare);
  }

  check_runs<type, test_geometry_t, algorithm>(input, boundaries, descending, shared_output, private_storage);
}

CUB_TEST(
  "BlockMerge dispatches shared and global input", "[block][merge][address-space]", CUB_SMALL, key_types, algorithms)
{
  using type                 = c2h::get<0, TestType>;
  using test_geometry_t      = test_geometry<type>;
  constexpr auto algorithm   = c2h::get<1, TestType>::value;
  constexpr int capacity     = test_geometry_t::x * test_geometry_t::y * test_geometry_t::z * test_geometry_t::items;
  const int total            = GENERATE_COPY(0, 1, capacity / 2, capacity);
  const bool global_input    = GENERATE(false, true);
  const bool global_offsets  = GENERATE(false, true);
  const bool const_input     = GENERATE(false, true);
  const bool descending      = GENERATE(false, true);
  const bool shared_output   = GENERATE(false, true);
  const bool private_storage = GENERATE(false, true);
  const auto input           = make_keys<type>(C2H_SEED(1), max_runs * capacity);
  const auto boundaries      = even_boundaries(total);

  check_runs<type, test_geometry_t, algorithm>(
    input, boundaries, descending, shared_output, private_storage, global_input, global_offsets, const_input);
}

#if GEOMETRY == 0

template <int Items>
_CCCL_KERNEL_ATTRIBUTES void pair_windows(cub::detail::block_merge_window* windows)
{
  using layout    = cub::detail::block_merge_layout<256, Items, true>;
  const int count = static_cast<int>(blockIdx.x);
  const int lane  = static_cast<int>(threadIdx.x);
  for (int log_threads = 0; log_threads <= 8; ++log_threads)
  {
    const int threads = 1 << log_threads;
    if (lane < threads)
    {
      windows[(count * 511) + threads - 1 + lane] = layout::pair_window(count, log_threads, lane);
    }
  }
}

CUB_TEST("BlockMerge pair windows preserve odd and even IPT layouts",
         "[block][merge][layout]",
         CUB_SMALL,
         c2h::enum_type_list<int, 3, 4>)
{
  constexpr int items    = c2h::get<0, TestType>::value;
  constexpr int capacity = 256 * items;
  c2h::device_vector<cub::detail::block_merge_window> actual((capacity + 1) * 511, thrust::no_init);
  pair_windows<items><<<capacity + 1, 256>>>(thrust::raw_pointer_cast(actual.data()));
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  const c2h::host_vector<cub::detail::block_merge_window> windows = actual;
  for (int count = 0; count <= capacity; ++count)
  {
    for (int log_threads = 0; log_threads <= 8; ++log_threads)
    {
      const int threads = 1 << log_threads;
      int previous_end  = 0;
      for (int lane = 0; lane < threads; ++lane)
      {
        const auto window = windows[(count * 511) + threads - 1 + lane];
        int begin;
        int end;
        if (count <= items * threads)
        {
          begin = (std::min) (items * lane, count);
          end   = (std::min) (begin + items, count);
        }
        else
        {
          const int stride    = count <= (items + 1) * threads ? items : ((count / threads) - 1) | 1;
          const int remainder = count - (stride * threads);
          const int pairs     = remainder / 2;
          const int odd       = remainder % 2;
          begin               = (stride * lane) + (2 * (std::min) (lane, pairs)) + (lane > pairs ? odd : 0);
          end                 = begin + stride + (lane < pairs ? 2 : (lane == pairs ? odd : 0));
        }
        REQUIRE(window.begin == begin);
        REQUIRE(window.end == end);
        REQUIRE(window.begin == previous_end);
        previous_end = window.end;
      }
      REQUIRE(previous_end == count);
    }
  }
}

template <int Threads, int Items>
_CCCL_KERNEL_ATTRIBUTES void large_pair_window(cub::detail::block_merge_window* windows)
{
  using layout         = cub::detail::block_merge_layout<Threads, Items, true>;
  windows[threadIdx.x] = layout::pair_window(Threads * Items, cuda::ilog2(Threads), static_cast<int>(threadIdx.x));
}

CUB_TEST("BlockMerge layout accepts representable large capacities", "[block][merge][layout]", CUB_SMALL)
{
  constexpr int max_int = (cuda::std::numeric_limits<int>::max)();
  constexpr int items   = (max_int - 1) / 256;
  c2h::device_vector<cub::detail::block_merge_window> actual(256, thrust::no_init);
  large_pair_window<256, items><<<1, 256>>>(thrust::raw_pointer_cast(actual.data()));
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  c2h::host_vector<cub::detail::block_merge_window> windows = actual;
  for (int lane = 0; lane < 256; ++lane)
  {
    REQUIRE(windows[lane].begin == lane * items);
    REQUIRE(windows[lane].end == (lane + 1) * items);
  }
  large_pair_window<1, max_int - 2><<<1, 1>>>(thrust::raw_pointer_cast(actual.data()));
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  windows = actual;
  REQUIRE(windows[0].begin == 0);
  REQUIRE(windows[0].end == max_int - 2);
}

template <cub::BlockMergeAlgorithm Algorithm>
_CCCL_KERNEL_ATTRIBUTES void
merge_paired_runs(const int* input, const int* offsets, int runs, bool shared_output, int* output)
{
  using policy  = cub::detail::block_merge_policy<int, 128, 5, true>;
  using backend = cuda::std::conditional_t<Algorithm == cub::BlockMergeAlgorithm::PING_PONG,
                                           cub::detail::block_merge_ping_pong<policy>,
                                           cub::detail::block_merge_register_staged<policy>>;
  __shared__ int keys[641];
  __shared__ typename backend::storage_t storage;

  const int tid = static_cast<int>(threadIdx.x);
  for (int index = tid; index < 640; index += 128)
  {
    keys[index] = input[index];
  }
  if (tid == 0)
  {
    keys[640] = 0;
  }
  ::__syncthreads();
  backend merge{storage, tid};
  if (shared_output)
  {
    const int* result = merge.merge_to_shared(keys, offsets, runs, cuda::std::less<>{});
    for (int index = tid; index < 640; index += 128)
    {
      output[index] = result[index];
    }
  }
  else
  {
    int items[5];
    merge.merge(keys, offsets, runs, items, cuda::std::less<>{});
    cub::StoreDirectBlocked(tid, output, items);
  }
}

CUB_TEST("BlockMerge pair scheduling supports balanced and skewed runs", "[block][merge][pairs]", CUB_SMALL, algorithms)
{
  constexpr auto algorithm = c2h::get<0, TestType>::value;
  const int runs           = GENERATE(1, 2, 4, 7, 8, 9);
  const bool skewed        = GENERATE(false, true);
  const bool shared_output = GENERATE(false, true);
  c2h::host_vector<int> input(640, thrust::no_init);
  for (int index = 0; index < 640; ++index)
  {
    input[index] = (index * 37) % 101;
  }
  c2h::host_vector<int> offsets(runs + 1, 0);
  for (int run = 1; run <= runs; ++run)
  {
    offsets[run] = skewed ? (run == runs ? 640 : 0) : 640 * run / runs;
    std::sort(input.begin() + offsets[run - 1], input.begin() + offsets[run]);
  }
  auto expected = input;
  std::sort(expected.begin(), expected.end());
  c2h::device_vector<int> d_input   = input;
  c2h::device_vector<int> d_offsets = offsets;
  c2h::device_vector<int> output(640, thrust::no_init);
  merge_paired_runs<algorithm><<<1, 128>>>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_offsets.data()),
    runs,
    shared_output,
    thrust::raw_pointer_cast(output.data()));
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  REQUIRE(expected == output);
}

_CCCL_KERNEL_ATTRIBUTES void
check_run_order(const int* keys, const int* offsets, int* results, int runs, int total, bool descending)
{
  using policy  = cub::detail::block_merge_policy<int, 32, 2>;
  const int tid = static_cast<int>(threadIdx.x);
  results[tid]  = policy::is_sorted(keys, offsets, runs, total, tid, merge_order{descending});
}

CUB_TEST("BlockMerge validates order within each run", "[block][merge][preconditions]", CUB_SMALL)
{
  const bool descending = GENERATE(false, true);
  const bool unsorted   = GENERATE(false, true);
  const bool empty      = GENERATE(false, true);
  c2h::host_vector<int> keys{2, 3, 0, 1, 1, 4};
  if (descending)
  {
    for (auto& key : keys)
    {
      key = -key;
    }
  }
  if (unsorted)
  {
    std::swap(keys[0], keys[1]);
  }
  // Empty runs and inversions between different runs are valid.
  const c2h::host_vector<int> offsets =
    empty ? c2h::host_vector<int>{0, 0, 0, 0, 0} : c2h::host_vector<int>{0, 2, 2, 4, 6};
  c2h::device_vector<int> input      = keys;
  c2h::device_vector<int> boundaries = offsets;
  c2h::device_vector<int> results(32, thrust::no_init);
  check_run_order<<<1, 32>>>(
    thrust::raw_pointer_cast(input.data()),
    thrust::raw_pointer_cast(boundaries.data()),
    thrust::raw_pointer_cast(results.data()),
    4,
    empty ? 0 : static_cast<int>(keys.size()),
    descending);
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  const c2h::host_vector<int> actual = results;
  const bool all_sorted              = std::all_of(actual.begin(), actual.end(), [](int value) {
    return value != 0;
  });
  REQUIRE(all_sorted == (empty || !unsorted));
}

#endif // GEOMETRY == 0
