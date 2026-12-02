// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Focused checks for capacity mapping, ID partitioning, and the internal segmented sorting path.

#include <cub/agent/agent_segmented_sort_tiny.cuh>
#include <cub/device/dispatch/dispatch_segmented_sort_lrb.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort_group_merge.cuh>

#include <thrust/copy.h>
#include <thrust/fill.h>

#include <cuda/cmath>
#include <cuda/iterator>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

namespace capacity    = cub::detail::segmented_sort_lrb;
constexpr int sm90_cc = cuda::compute_capability{9, 0}.get();
using sort_orders     = c2h::enum_type_list<cub::SortOrder, cub::SortOrder::Ascending, cub::SortOrder::Descending>;

// Exercise host/device projections with architecture-dependent private settings.
template <typename Key>
struct test_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const
  {
    auto policy                                   = capacity::policy_selector<Key>{}(cc);
    policy.partition.threads_per_block            = cc >= cuda::compute_capability{10, 0} ? 128 : 256;
    policy.group_merge.warp.min_items_per_thread  = cc >= cuda::compute_capability{10, 0} ? 10 : 9;
    policy.group_merge.large.grid_size_multiplier = 1;
    return policy;
  }
};

// Irregular capacities exercise bin selection independently of rectangular tuning.
struct irregular_expansion
{
  using capacities = capacity::capacity_list<36, 80, 144>;
  template <int Bin>
  using shape_for_bin = cuda::std::tuple_element_t<
    Bin,
    cuda::std::tuple<capacity::bin_shape<4, 9>, capacity::bin_shape<8, 10>, capacity::bin_shape<16, 9>>>;
};

// One block sorts every segment, one per logical warp, over as many passes as needed.
template <int LogicalWarpThreads, typename Key>
__global__ void tiny_sort_kernel(const int* begins, const int* ends, unsigned num_segments, const Key* in, Key* out)
{
  using sorter_t = capacity::agent_tiny_sort<Key>;
  __shared__ typename sorter_t::temp_storage storage;
  constexpr unsigned segments_per_pass = capacity::tiny_walk_constants::threads_per_block / LogicalWarpThreads;
  for (unsigned pass_begin = 0; pass_begin < num_segments; pass_begin += segments_per_pass)
  {
    const unsigned segment_id = pass_begin + (threadIdx.x / LogicalWarpThreads);
    const bool is_valid       = segment_id < num_segments;
    sorter_t::template sort_segment<LogicalWarpThreads, false>(
      storage, is_valid ? segment_id : 0, is_valid, begins, ends, in, out);
    __syncwarp();
  }
}

// Check every length up to each logical warp's capacity, with partial final passes and untouched gaps.
CUB_TEST("Tiny sort sorts each segment within its logical warp capacity",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<int, double>)
{
  using key_type   = c2h::get<0, TestType>;
  const auto check = [](auto logical_warp_threads) {
    constexpr int threads    = decltype(logical_warp_threads)::value;
    constexpr int max_length = threads * capacity::tiny_walk_constants::items_per_thread;
    c2h::host_vector<int> begins;
    c2h::host_vector<int> ends;
    c2h::host_vector<key_type> input;
    std::mt19937 random{threads};
    std::uniform_int_distribution<int> random_key{-1000, 1000};
    for (int repeat = 0; repeat < 3; ++repeat)
    {
      for (int length = 0; length <= max_length; ++length)
      {
        input.push_back(key_type{-99});
        begins.push_back(static_cast<int>(input.size()));
        for (int i = 0; i < length; ++i)
        {
          const int value = repeat == 1 ? random_key(random) % 5 : random_key(random);
          input.push_back(static_cast<key_type>(value) / key_type{4});
        }
        ends.push_back(static_cast<int>(input.size()));
      }
    }
    auto expected = input;
    for (size_t segment = 0; segment < begins.size(); ++segment)
    {
      std::sort(expected.begin() + begins[segment], expected.begin() + ends[segment]);
    }
    c2h::device_vector<key_type> d_in = input;
    c2h::device_vector<key_type> d_out(input.size(), key_type{-99});
    c2h::device_vector<int> d_begins = begins;
    c2h::device_vector<int> d_ends   = ends;
    tiny_sort_kernel<threads><<<1, capacity::tiny_walk_constants::threads_per_block>>>(
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(begins.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()));
    REQUIRE(cudaGetLastError() == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  };
  check(cuda::std::integral_constant<int, 1>{});
  check(cuda::std::integral_constant<int, 2>{});
  check(cuda::std::integral_constant<int, 4>{});
}

struct tiny_walk_result
{
  c2h::host_vector<unsigned> counts;
  unsigned deferred_count;
  c2h::host_vector<unsigned> deferred_ids;
};

template <typename Capacities, typename Key>
tiny_walk_result
run_tiny_walk(const c2h::host_vector<unsigned>& begins, const c2h::host_vector<unsigned>& ends, const Key* in, Key* out)
{
  using walk_t                          = capacity::tiny_walk_constants;
  const auto num_segments               = static_cast<unsigned>(begins.size());
  constexpr unsigned tile_segments      = walk_t::threads_per_block * walk_t::segments_per_thread;
  c2h::device_vector<unsigned> d_begins = begins;
  c2h::device_vector<unsigned> d_ends   = ends;
  c2h::device_vector<unsigned> d_counts(Capacities::size + 1, 0);
  c2h::device_vector<unsigned> d_deferred_count(1, 0);
  c2h::device_vector<unsigned> d_deferred_ids(num_segments, ~0u);
  capacity::tiny_walk_kernel<Capacities, cub::SortOrder::Ascending>
    <<<cuda::ceil_div(num_segments, tile_segments), walk_t::threads_per_block>>>(
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      num_segments,
      in,
      out,
      thrust::raw_pointer_cast(d_counts.data()),
      thrust::raw_pointer_cast(d_deferred_count.data()),
      thrust::raw_pointer_cast(d_deferred_ids.data()),
      num_segments);
  REQUIRE(cudaGetLastError() == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  return {d_counts, c2h::host_vector<unsigned>(d_deferred_count)[0], d_deferred_ids};
}

// The walk's counts size the bins; scattering its queue must fill each bin with exactly the deferred segments
// first_fit assigns to it, advance each cursor to the bin's end, and leave ID slots past the last bin unwritten.
template <typename Capacities>
void check_compact_scatter(const c2h::host_vector<unsigned>& begins,
                           const c2h::host_vector<unsigned>& ends,
                           const tiny_walk_result& walk,
                           unsigned grid_size)
{
  const auto num_segments               = static_cast<unsigned>(begins.size());
  c2h::device_vector<unsigned> d_begins = begins;
  c2h::device_vector<unsigned> d_ends   = ends;
  c2h::device_vector<unsigned> d_counts = walk.counts;
  c2h::device_vector<unsigned> d_deferred_count(1, walk.deferred_count);
  c2h::device_vector<unsigned> d_deferred_ids = walk.deferred_ids;
  c2h::device_vector<unsigned> d_offsets(Capacities::size + 2);
  c2h::device_vector<unsigned> d_cursors(Capacities::size + 1);
  c2h::device_vector<unsigned> d_ids(num_segments, ~0u);
  capacity::segment_prefix_kernel<Capacities><<<1, cub::detail::warp_threads>>>(
    thrust::raw_pointer_cast(d_counts.data()),
    thrust::raw_pointer_cast(d_offsets.data()),
    thrust::raw_pointer_cast(d_cursors.data()));
  capacity::compact_scatter_kernel<Capacities><<<grid_size, capacity::partition_policy{}.threads_per_block>>>(
    thrust::raw_pointer_cast(d_begins.data()),
    thrust::raw_pointer_cast(d_ends.data()),
    thrust::raw_pointer_cast(d_deferred_count.data()),
    thrust::raw_pointer_cast(d_deferred_ids.data()),
    num_segments,
    thrust::raw_pointer_cast(d_cursors.data()),
    thrust::raw_pointer_cast(d_ids.data()));
  REQUIRE(cudaGetLastError() == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  const c2h::host_vector<unsigned> offsets = d_offsets;
  const c2h::host_vector<unsigned> cursors = d_cursors;
  const c2h::host_vector<unsigned> ids     = d_ids;
  for (int bin_idx = 0; bin_idx <= Capacities::size; ++bin_idx)
  {
    std::vector<unsigned> bin_ids(ids.begin() + offsets[bin_idx], ids.begin() + offsets[bin_idx + 1]);
    std::vector<unsigned> expected_ids;
    for (unsigned segment = 0; segment < num_segments; ++segment)
    {
      if (ends[segment] > begins[segment]
          && ends[segment] - begins[segment] >= unsigned{capacity::tiny_walk_constants::inline_cutoff}
          && Capacities::first_fit(ends[segment] - begins[segment]) == bin_idx)
      {
        expected_ids.push_back(segment);
      }
    }
    std::sort(bin_ids.begin(), bin_ids.end());
    REQUIRE(bin_ids == expected_ids);
    REQUIRE(cursors[bin_idx] == offsets[bin_idx + 1]);
  }
  REQUIRE(std::all_of(ids.begin() + offsets.back(), ids.end(), [](unsigned id) {
    return id == ~0u;
  }));
}

// Tiny segments and singletons are written and never queued; deferred segments are counted and queued, then
// scattered into their capacity bins, and their keys are not written.
CUB_TEST("Tiny walk sorts short segments and bins deferred ones by capacity",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<int, double>)
{
  using key_type   = c2h::get<0, TestType>;
  using capacities = irregular_expansion::capacities;
  using walk_t     = capacity::tiny_walk_constants;
  std::vector<int> lengths{0, 1, 2, 9, 10, 18, 19, 35, 36, 37, 80, 81, 144, 145};
  std::mt19937 random{12345};
  // Whole tiles of tiny segments skip the count flush; mixed tiles cover several blocks.
  std::uniform_int_distribution<int> tiny_length{0, walk_t::inline_cutoff - 1};
  std::uniform_int_distribution<int> any_length{0, 160};
  for (int i = 0; i < 300; ++i)
  {
    lengths.push_back(tiny_length(random));
  }
  for (int i = 0; i < 600; ++i)
  {
    lengths.push_back(any_length(random));
  }
  // Unsigned offsets: a reversed range must stay empty rather than wrap to a huge length.
  c2h::host_vector<unsigned> begins;
  c2h::host_vector<unsigned> ends;
  c2h::host_vector<key_type> input;
  std::uniform_int_distribution<int> random_key{-1000, 1000};
  for (const int length : lengths)
  {
    input.push_back(key_type{-99});
    begins.push_back(static_cast<unsigned>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      input.push_back(static_cast<key_type>(random_key(random)) / key_type{4});
    }
    ends.push_back(static_cast<unsigned>(input.size()));
  }
  lengths.push_back(0);
  begins.push_back(ends.back());
  ends.push_back(ends.back() - 5);
  c2h::host_vector<key_type> expected(input.size(), key_type{-99});
  c2h::host_vector<unsigned> expected_counts(capacities::size + 1, 0);
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    if (ends[segment] <= begins[segment])
    {
      continue;
    }
    if (lengths[segment] >= walk_t::inline_cutoff)
    {
      ++expected_counts[capacities::first_fit(lengths[segment])];
      continue;
    }
    std::copy(input.begin() + begins[segment], input.begin() + ends[segment], expected.begin() + begins[segment]);
    std::sort(expected.begin() + begins[segment], expected.begin() + ends[segment]);
  }
  c2h::device_vector<key_type> d_in = input;
  c2h::device_vector<key_type> d_out(input.size(), key_type{-99});
  const auto num_segments = static_cast<unsigned>(lengths.size());
  const auto walk         = run_tiny_walk<capacities>(
    begins, ends, thrust::raw_pointer_cast(d_in.data()), thrust::raw_pointer_cast(d_out.data()));
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  REQUIRE(walk.counts == expected_counts);
  std::vector<unsigned> deferred(walk.deferred_ids.begin(), walk.deferred_ids.begin() + walk.deferred_count);
  std::sort(deferred.begin(), deferred.end());
  std::vector<unsigned> expected_deferred;
  for (unsigned segment = 0; segment < num_segments; ++segment)
  {
    if (lengths[segment] >= walk_t::inline_cutoff)
    {
      expected_deferred.push_back(segment);
    }
  }
  REQUIRE(deferred == expected_deferred);
  REQUIRE(std::all_of(walk.deferred_ids.begin() + walk.deferred_count, walk.deferred_ids.end(), [](unsigned id) {
    return id == ~0u;
  }));
  check_compact_scatter<capacities>(begins, ends, walk, 1);
}

// Deferred segments from many walk blocks arrive in atomic order; small scatter grids stride over the queue
// many times.
CUB_TEST("Compact scatter bins a scattered deferred queue", "[segmented][sort][device]", CUB_SMALL)
{
  using capacities = irregular_expansion::capacities;
  std::mt19937 random{777};
  std::uniform_int_distribution<int> any_length{0, 160};
  c2h::host_vector<unsigned> begins;
  c2h::host_vector<unsigned> ends;
  unsigned num_keys = 0;
  for (int i = 0; i < 20000; ++i)
  {
    // Mostly deferred segments, with tiny ones interleaved.
    const int length = i % 4 == 0 ? any_length(random) % capacity::tiny_walk_constants::inline_cutoff
                                  : capacity::tiny_walk_constants::inline_cutoff + any_length(random);
    begins.push_back(num_keys);
    num_keys += length;
    ends.push_back(num_keys);
  }
  c2h::device_vector<int> d_in(num_keys, 0);
  c2h::device_vector<int> d_out(num_keys, 0);
  const auto walk = run_tiny_walk<capacities>(
    begins, ends, thrust::raw_pointer_cast(d_in.data()), thrust::raw_pointer_cast(d_out.data()));
  REQUIRE(walk.deferred_count == 15000);
  for (const unsigned grid_size : {1u, 3u, 64u})
  {
    check_compact_scatter<capacities>(begins, ends, walk, grid_size);
  }
}

// Check generic bounds, irregular configuration mapping, sorted tiny segments, untouched overflow, and
// empty-workspace reuse.
CUB_TEST("Tiny walk dispatch bins deferred segments by arbitrary bounds", "[segmented][sort][device]", CUB_SMALL)
{
  for (int bin_idx = 0; bin_idx < 3; ++bin_idx)
  {
    const auto config = capacity::lookup_bin_config<irregular_expansion>(bin_idx);
    REQUIRE(config.threads_per_segment == (4 << bin_idx));
    REQUIRE(config.items_per_thread == (bin_idx == 1 ? 10 : 9));
  }
  using policies     = test_policy_selector<int>;
  using kernels      = capacity::group_merge_sort_kernels_t<int, policies>;
  using sm90_policy  = cub::detail::policy_getter<policies, cuda::compute_capability{9, 0}.get()>;
  using sm100_policy = cub::detail::policy_getter<policies, cuda::compute_capability{10, 0}.get()>;
  static_assert(sm90_policy{}().partition.threads_per_block == 256);
  static_assert(sm100_policy{}().partition.threads_per_block == 128);
  static_assert(kernels::capacities_t<sm90_policy>::size == 63);
  static_assert(kernels::capacities_t<sm100_policy>::size == 59);
  static_assert(capacity::tiny_walk_constants::inline_cutoff == 36);

  using capacities = capacity::capacity_list<3, 10, 21>;
  static_assert(capacities::first_fit(3) == 0 && capacities::first_fit(4) == 1);
  static_assert(capacities::first_fit(21) == 2 && capacities::first_fit(22) == 3);
  // Unsigned and 64-bit offsets take the same route as int.
  static_assert(capacities::first_fit(21u) == 2 && capacities::first_fit(22u) == 3);
  static_assert(capacities::first_fit(3ll) == 0 && capacities::first_fit(~0ull) == 3);
  using walk_capacities = irregular_expansion::capacities;
  // A reversed range first, then lengths around the cutoff and each bound; the last one overflows.
  const std::vector<int> lengths{0, 1, 2, 35, 36, 37, 80, 81, 144, 145};
  c2h::host_vector<int> begins{5};
  c2h::host_vector<int> ends{4};
  c2h::host_vector<int> input(5, -99);
  for (const int length : lengths)
  {
    input.push_back(-99);
    begins.push_back(static_cast<int>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      input.push_back(length - i);
    }
    ends.push_back(static_cast<int>(input.size()));
  }
  auto expected = c2h::host_vector<int>(input.size(), -99);
  for (size_t segment = 0; segment < begins.size(); ++segment)
  {
    if (ends[segment] - begins[segment] < capacity::tiny_walk_constants::inline_cutoff)
    {
      for (int i = begins[segment]; i < ends[segment]; ++i)
      {
        expected[i] = (i - begins[segment]) + 1;
      }
    }
  }
  c2h::device_vector<int> d_begins = begins;
  c2h::device_vector<int> d_ends   = ends;
  c2h::device_vector<int> d_in     = input;
  c2h::device_vector<int> d_out(input.size(), -99);
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage, unsigned count) {
    return capacity::dispatch_tiny_sort_and_partition<walk_capacities, cub::SortOrder::Ascending>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      count,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  REQUIRE(run(nullptr, static_cast<unsigned>(begins.size())) == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data()), static_cast<unsigned>(begins.size())) == cudaSuccess);
  c2h::host_vector<unsigned> offsets(walk_capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>{0, 1, 3, 5, 6});
  REQUIRE(c2h::host_vector<int>(d_out) == expected);
  c2h::host_vector<unsigned> ids(offsets.back());
  REQUIRE(
    cudaMemcpy(ids.data(), result.segment_ids, ids.size() * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int bin_idx = 0; bin_idx <= walk_capacities::size; ++bin_idx)
  {
    for (unsigned i = offsets[bin_idx]; i < offsets[bin_idx + 1]; ++i)
    {
      REQUIRE(walk_capacities::first_fit(ends[ids[i]] - begins[ids[i]]) == bin_idx);
    }
  }
  std::sort(ids.begin(), ids.end());
  REQUIRE(ids == c2h::host_vector<unsigned>{5, 6, 7, 8, 9, 10});
  // Reuse the same workspace with no segments; every range must become empty.
  REQUIRE(run(thrust::raw_pointer_cast(storage.data()), 0) == cudaSuccess);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>(walk_capacities::size + 2, 0));
}

// Non-overlapping segments within num_items keys defer at most num_items / inline_cutoff segments, so both ID
// buffers are sized by that bound, and the bound is reached when every segment has exactly the cutoff length.
CUB_TEST("Tiny walk dispatch bounds ID buffers by the number of items", "[segmented][sort][device]", CUB_SMALL)
{
  using capacities      = irregular_expansion::capacities;
  constexpr int cutoff  = capacity::tiny_walk_constants::inline_cutoff;
  const auto query_size = [](cuda::std::int64_t num_items, unsigned num_segments) {
    size_t bytes = 0;
    capacity::partition_result result;
    REQUIRE(
      capacity::dispatch_tiny_sort_and_partition<capacities, cub::SortOrder::Ascending>(
        nullptr,
        bytes,
        static_cast<const int*>(nullptr),
        static_cast<const int*>(nullptr),
        num_segments,
        num_items,
        static_cast<const int*>(nullptr),
        static_cast<int*>(nullptr),
        result)
      == cudaSuccess);
    return bytes;
  };
  REQUIRE(query_size(10 * cutoff, 1000000) == query_size(10 * cutoff, 10));
  REQUIRE(query_size((10 * cutoff) + cutoff - 1, 1000000) == query_size(10 * cutoff, 10));
  REQUIRE(query_size(cuda::std::int64_t{1000000} * cutoff, 10) == query_size(10 * cutoff, 10));
  REQUIRE(query_size(cuda::std::int64_t{1000000} * cutoff, 1000000) > query_size(10 * cutoff, 10));
  REQUIRE(query_size(cutoff - 1, 1000) == query_size(0, 0));
  REQUIRE(query_size(-1, 1000) == query_size(0, 0));

  const auto run =
    [](const c2h::host_vector<int>& begins,
       const c2h::host_vector<int>& ends,
       c2h::device_vector<int>& d_in,
       c2h::device_vector<int>& d_out) {
      c2h::device_vector<int> d_begins = begins;
      c2h::device_vector<int> d_ends   = ends;
      const auto num_items             = static_cast<cuda::std::int64_t>(d_in.size());
      const auto num_segments          = static_cast<unsigned>(begins.size());
      capacity::partition_result result;
      size_t bytes      = 0;
      const auto launch = [&](void* storage) {
        return capacity::dispatch_tiny_sort_and_partition<capacities, cub::SortOrder::Ascending>(
          storage,
          bytes,
          thrust::raw_pointer_cast(d_begins.data()),
          thrust::raw_pointer_cast(d_ends.data()),
          num_segments,
          num_items,
          thrust::raw_pointer_cast(d_in.data()),
          thrust::raw_pointer_cast(d_out.data()),
          result);
      };
      REQUIRE(launch(nullptr) == cudaSuccess);
      c2h::device_vector<unsigned char> storage(bytes);
      REQUIRE(launch(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
      REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
      c2h::host_vector<unsigned> offsets(capacities::size + 2);
      REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
              == cudaSuccess);
      c2h::host_vector<unsigned> ids(offsets.back());
      REQUIRE(cudaMemcpy(ids.data(), result.segment_ids, ids.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
              == cudaSuccess);
      return std::pair{offsets, ids};
    };

  // Every segment is deferred, so both buffers fill to exactly num_items / cutoff entries; the trailing keys
  // belong to no segment. num_full - 1 IDs fill whole 256-byte blocks, so a bound one short shrinks the storage.
  constexpr int num_full = 3009;
  REQUIRE(query_size((num_full * cutoff) + cutoff - 1, num_full) - query_size(0, 0) >= 2 * sizeof(unsigned) * num_full);
  c2h::host_vector<int> begins(num_full);
  c2h::host_vector<int> ends(num_full);
  for (int segment = 0; segment < num_full; ++segment)
  {
    begins[segment] = segment * cutoff;
    ends[segment]   = begins[segment] + cutoff;
  }
  c2h::device_vector<int> d_in((num_full * cutoff) + cutoff - 1, 1);
  c2h::device_vector<int> d_out(d_in.size(), 0);
  const auto [offsets, ids] = run(begins, ends, d_in, d_out);
  REQUIRE(offsets == c2h::host_vector<unsigned>{0, num_full, num_full, num_full, num_full});
  auto sorted_ids = ids;
  std::sort(sorted_ids.begin(), sorted_ids.end());
  c2h::host_vector<unsigned> expected_ids(num_full);
  std::iota(expected_ids.begin(), expected_ids.end(), 0u);
  REQUIRE(sorted_ids == expected_ids);

  // Fewer keys than the cutoff: no segment can be deferred and the ID buffers are empty, but tiny segments
  // are still sorted.
  const c2h::host_vector<int> tiny_begins{0, 1, 3, 20};
  const c2h::host_vector<int> tiny_ends{1, 3, 20, 35};
  c2h::host_vector<int> tiny_input(cutoff - 1);
  for (int i = 0; i < cutoff - 1; ++i)
  {
    tiny_input[i] = cutoff - i;
  }
  c2h::host_vector<int> tiny_expected = tiny_input;
  for (size_t segment = 0; segment < tiny_begins.size(); ++segment)
  {
    std::sort(tiny_expected.begin() + tiny_begins[segment], tiny_expected.begin() + tiny_ends[segment]);
  }
  c2h::device_vector<int> d_tiny_in = tiny_input;
  c2h::device_vector<int> d_tiny_out(tiny_input.size(), 0);
  const auto [tiny_offsets, tiny_ids] = run(tiny_begins, tiny_ends, d_tiny_in, d_tiny_out);
  REQUIRE(tiny_offsets == c2h::host_vector<unsigned>(capacities::size + 2, 0));
  REQUIRE(c2h::host_vector<int>(d_tiny_out) == tiny_expected);
}

// Overlapping segments violate the contract and can defer more segments than num_items / inline_cutoff. The walk
// must drop the surplus: nothing is written past the ID buffers, and the bins hold exactly the queued IDs.
CUB_TEST("Tiny walk dispatch keeps surplus deferred segments inside the ID buffers",
         "[segmented][sort][device]",
         CUB_SMALL)
{
  using capacities                = irregular_expansion::capacities;
  constexpr int cutoff            = capacity::tiny_walk_constants::inline_cutoff;
  constexpr unsigned max_deferred = 5;
  constexpr unsigned num_segments = 1000;
  // Every segment covers the same cutoff keys.
  const c2h::device_vector<int> d_begins(num_segments, 0);
  const c2h::device_vector<int> d_ends(num_segments, cutoff);
  const c2h::device_vector<int> d_in(max_deferred * cutoff, 1);
  c2h::device_vector<int> d_out(d_in.size(), 0);
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    return capacity::dispatch_tiny_sort_and_partition<capacities, cub::SortOrder::Ascending>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      num_segments,
      static_cast<cuda::std::int64_t>(d_in.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  // The guard holds one ID per segment, so an unbounded queue would land in it and not past the allocation.
  constexpr unsigned char guard_byte = 0xA5;
  const size_t guard_bytes           = sizeof(unsigned) * num_segments;
  c2h::device_vector<unsigned char> storage(bytes + guard_bytes, guard_byte);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>{0, max_deferred, max_deferred, max_deferred, max_deferred});
  c2h::host_vector<unsigned> ids(max_deferred);
  REQUIRE(
    cudaMemcpy(ids.data(), result.segment_ids, ids.size() * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(!ids.empty());
  REQUIRE(*std::max_element(ids.begin(), ids.end()) < num_segments);
  const c2h::host_vector<unsigned char> guard(storage.begin() + static_cast<std::ptrdiff_t>(bytes), storage.end());
  REQUIRE(guard == c2h::host_vector<unsigned char>(guard_bytes, guard_byte));
}

// Storage smaller than the queried size fails before any launch and leaves out unwritten; an unaligned pointer
// with the queried size succeeds.
CUB_TEST("Tiny walk dispatch rejects too-small temporary storage", "[segmented][sort][device]", CUB_SMALL)
{
  using capacities     = irregular_expansion::capacities;
  constexpr int cutoff = capacity::tiny_walk_constants::inline_cutoff;
  const c2h::host_vector<int> begins{1, 4, 4 + cutoff + 1};
  const c2h::host_vector<int> ends{3, 4 + cutoff, 4 + cutoff + 1};
  c2h::host_vector<int> input(ends.back(), -99);
  for (size_t segment = 0; segment < begins.size(); ++segment)
  {
    for (int i = begins[segment]; i < ends[segment]; ++i)
    {
      input[i] = ends[segment] - i;
    }
  }
  auto expected = c2h::host_vector<int>(input.size(), -99);
  std::copy(input.begin() + begins[0], input.begin() + ends[0], expected.begin() + begins[0]);
  std::sort(expected.begin() + begins[0], expected.begin() + ends[0]);
  c2h::device_vector<int> d_begins = begins;
  c2h::device_vector<int> d_ends   = ends;
  c2h::device_vector<int> d_in     = input;
  c2h::device_vector<int> d_out(input.size(), -99);
  capacity::partition_result result;
  const auto run = [&](void* storage, size_t& bytes) {
    return capacity::dispatch_tiny_sort_and_partition<capacities, cub::SortOrder::Ascending>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(begins.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  size_t required_bytes = 0;
  REQUIRE(run(nullptr, required_bytes) == cudaSuccess);
  REQUIRE(required_bytes > 0);
  c2h::device_vector<unsigned char> storage(required_bytes + 1);
  for (const size_t too_small : {size_t{0}, required_bytes - 1})
  {
    size_t bytes = too_small;
    REQUIRE(run(thrust::raw_pointer_cast(storage.data()), bytes) == cudaErrorInvalidValue);
  }
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(c2h::host_vector<int>(d_out) == c2h::host_vector<int>(input.size(), -99));
  size_t bytes = required_bytes;
  REQUIRE(run(thrust::raw_pointer_cast(storage.data()) + 1, bytes) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(c2h::host_vector<int>(d_out) == expected);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>{0, 1, 1, 1, 1});
}

// Segments past 2^32 keys, one straddling it, must be read and written with the full 64-bit offsets.
CUB_TEST("Capacity sort indexes keys past 2^32 with 64-bit offsets",
         "[segmented][sort][device][skip-cs-memcheck][skip-cs-racecheck][skip-cs-initcheck]",
         CUB_LARGE)
try
{
  using key_type   = cuda::std::uint8_t; // minimize memory footprint to support a wider range of GPUs
  using capacities = capacity::group_merge_sort_kernels_t<key_type>::template capacities_t<
    cub::detail::policy_getter<capacity::policy_selector<key_type>, sm90_cc>>;
  constexpr int walk_ipt = capacity::tiny_walk_constants::items_per_thread;
  // The first segment straddles 2^32 and the last one overflows.
  std::vector<int> lengths{
    capacity::tiny_walk_constants::inline_cutoff + 1, 0, 1, 2, walk_ipt, walk_ipt + 1, 2 * walk_ipt, (2 * walk_ipt) + 1};
  for (const int bound : capacities::bounds)
  {
    for (const int delta : {-1, 0, 1})
    {
      lengths.push_back(bound + delta);
    }
  }
  constexpr long long window_begin = (1ll << 32) - 2;
  constexpr key_type gap_key       = 0xA5;
  c2h::host_vector<long long> begins;
  c2h::host_vector<long long> ends;
  long long position = window_begin;
  for (const int length : lengths)
  {
    begins.push_back(position);
    position += length;
    ends.push_back(position);
    ++position;
  }
  const long long num_items = position;
  CAPTURE(num_items, lengths.size());
  c2h::host_vector<key_type> window(num_items - window_begin, gap_key);
  std::mt19937 random{12345};
  std::uniform_int_distribution<int> random_key{0, 255};
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    for (long long i = begins[segment]; i < ends[segment]; ++i)
    {
      window[i - window_begin] = static_cast<key_type>(random_key(random));
    }
  }
  c2h::host_vector<key_type> expected(window.size(), gap_key);
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    const auto first = begins[segment] - window_begin;
    const auto last  = ends[segment] - window_begin;
    std::copy(window.begin() + first, window.begin() + last, expected.begin() + first);
    std::sort(expected.begin() + first, expected.begin() + last);
  }
  c2h::device_vector<key_type> d_in(num_items);
  c2h::device_vector<key_type> d_out(num_items);
  thrust::copy(window.begin(), window.end(), d_in.begin() + window_begin);
  thrust::fill(d_out.begin() + window_begin, d_out.end(), gap_key);
  c2h::device_vector<long long> d_begins = begins;
  c2h::device_vector<long long> d_ends   = ends;
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    return capacity::dispatch<cub::SortOrder::Ascending>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(num_items),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  const auto query_status = run(nullptr);
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<key_type>(cc))
  {
    REQUIRE(query_status == cudaErrorNotSupported);
    return;
  }
  REQUIRE(query_status == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  c2h::host_vector<key_type> output(window.size());
  thrust::copy(d_out.begin() + window_begin, d_out.end(), output.begin());
  REQUIRE(output == expected);
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

// Leading segments are empty at offset zero; the rest come from a short list.
struct listed_segment_offset_op
{
  unsigned first_listed;
  const int* listed_offsets;

  __host__ __device__ int operator()(unsigned segment) const
  {
    return segment < first_listed ? 0 : listed_offsets[segment - first_listed];
  }
};

// With UINT_MAX segments the last tile ends at the largest segment count, so tile bounds and segment IDs must not
// wrap. Begin and end offsets come from separate generated iterators.
CUB_TEST("Capacity sort handles UINT_MAX segments",
         "[segmented][sort][device][skip-cs-memcheck][skip-cs-racecheck][skip-cs-initcheck]",
         CUB_LARGE)
{
  using capacities = capacity::group_merge_sort_kernels_t<int>::template capacities_t<
    cub::detail::policy_getter<capacity::policy_selector<int>, sm90_cc>>;
  constexpr int cutoff = capacity::tiny_walk_constants::inline_cutoff;
  // The last listed segment overflows.
  const std::vector<int> lengths{
    0, 1, 2, cutoff - 1, cutoff, cutoff + 1, capacities::bounds.back(), capacities::bounds.back() + 1};
  constexpr unsigned num_segments = (cuda::std::numeric_limits<unsigned>::max)();
  const unsigned first_listed     = num_segments - static_cast<unsigned>(lengths.size());
  c2h::host_vector<int> begins;
  c2h::host_vector<int> ends;
  c2h::host_vector<int> input(1, -99);
  for (const int length : lengths)
  {
    begins.push_back(static_cast<int>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      input.push_back(length - i);
    }
    ends.push_back(static_cast<int>(input.size()));
    input.push_back(-99);
  }
  c2h::host_vector<int> expected(input.size(), -99);
  // The partition storage is reused for each window of INT_MAX segments, so only the last window's queue remains. It
  // holds the window-local IDs of the segments that the tiny walk did not sort.
  constexpr unsigned window_size       = (cuda::std::numeric_limits<int>::max)();
  constexpr unsigned last_window_begin = ((num_segments - 1) / window_size) * window_size;
  std::vector<unsigned> expected_ids;
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    const unsigned global_id = first_listed + static_cast<unsigned>(segment);
    if (lengths[segment] >= cutoff && global_id >= last_window_begin)
    {
      expected_ids.push_back(global_id - last_window_begin);
    }
    std::copy(input.begin() + begins[segment], input.begin() + ends[segment], expected.begin() + begins[segment]);
    std::sort(expected.begin() + begins[segment], expected.begin() + ends[segment]);
  }
  c2h::device_vector<int> d_listed_begins = begins;
  c2h::device_vector<int> d_listed_ends   = ends;
  c2h::device_vector<int> d_in            = input;
  c2h::device_vector<int> d_out(input.size(), -99);
  const auto d_begins = cuda::transform_iterator(
    cuda::counting_iterator(0u),
    listed_segment_offset_op{first_listed, thrust::raw_pointer_cast(d_listed_begins.data())});
  const auto d_ends = cuda::transform_iterator(
    cuda::counting_iterator(0u),
    listed_segment_offset_op{first_listed, thrust::raw_pointer_cast(d_listed_ends.data())});
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    return capacity::dispatch<cub::SortOrder::Ascending>(
      storage,
      bytes,
      d_begins,
      d_ends,
      num_segments,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  const auto query_status = run(nullptr);
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<int>(cc))
  {
    REQUIRE(query_status == cudaErrorNotSupported);
    return;
  }
  REQUIRE(query_status == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(c2h::host_vector<int>(d_out) == expected);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets.back() - offsets[capacities::size] == 1);
  c2h::host_vector<unsigned> ids(offsets.back());
  REQUIRE(
    cudaMemcpy(ids.data(), result.segment_ids, ids.size() * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<unsigned> sorted_ids(ids.begin(), ids.end());
  std::sort(sorted_ids.begin(), sorted_ids.end());
  REQUIRE(sorted_ids == expected_ids);
}

// Retry one sorting kernel with a reduced grid and check that it restores exactly its segment ranges.
template <int KernelIndex, cub::SortOrder Order, typename Key>
static void check_kernel_retry(
  capacity::partition_result bins,
  const c2h::host_vector<long long>& begins,
  const c2h::host_vector<long long>& ends,
  const c2h::host_vector<Key>& expected,
  long long* d_begins,
  long long* d_ends,
  const Key* d_in,
  c2h::device_vector<Key>& d_out,
  cudaStream_t stream)
{
  using kernels_t           = capacity::group_merge_sort_kernels_t<Key>;
  using sort_policy_t       = cub::detail::policy_getter<capacity::policy_selector<Key>, sm90_cc>;
  using capacities          = typename kernels_t::template capacities_t<sort_policy_t>;
  using kernel_t            = typename kernels_t::template kernel_t<KernelIndex>;
  using policy_getter_t     = cub::detail::policy_getter<typename kernel_t::policy_selector, sm90_cc>;
  using kernel_capacities_t = typename kernel_t::template capacities_t<policy_getter_t>;
  constexpr int first_bin   = kernels_t::template kernel_bin_begin_idx<sort_policy_t>(KernelIndex);
  // Lengths below the walk's cutoff are never binned, so the warp kernel does not rewrite them.
  constexpr int lower_bound = first_bin ? capacities::bounds[static_cast<size_t>(first_bin - 1)]
                                        : capacity::tiny_walk_constants::inline_cutoff - 1;
  auto retry                = expected;
  for (size_t segment = 0; segment < begins.size(); ++segment)
  {
    const auto length = ends[segment] - begins[segment];
    if (length > lower_bound && length <= kernel_capacities_t::bounds.back())
    {
      std::fill(retry.begin() + begins[segment], retry.begin() + ends[segment], Key{-99});
    }
  }
  d_out = retry;
  REQUIRE(capacity::configure_sort_kernel<kernel_t, Order, Key, long long*, long long*>(
            cub::detail::TripleChevronFactory{}, policy_getter_t{})
          == cudaSuccess);
  REQUIRE(
    capacity::launch_sort_kernel<kernel_t, Order>(
      {bins.bin_offsets + first_bin, bins.segment_ids},
      d_begins,
      d_ends,
      d_in,
      thrust::raw_pointer_cast(d_out.data()),
      1,
      stream,
      cub::detail::TripleChevronFactory{},
      policy_getter_t{})
    == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<Key>(d_out) == expected);
}

template <cub::SortOrder Order, typename... Args>
static void check_kernel_retries(Args&&... args)
{
  check_kernel_retry<0, Order>(args...);
  check_kernel_retry<1, Order>(args...);
  check_kernel_retry<2, Order>(args...);
}

// Exercise capacity boundaries and all launch groups, including repeated work and radix overflow.
CUB_TEST("Capacity sort reconstructs work prefixes in each CTA",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<int, double>,
         sort_orders)
{
  using key_type   = c2h::get<0, TestType>;
  using order_t    = c2h::get<1, TestType>;
  using compare_op = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;
  using kernels_t  = capacity::group_merge_sort_kernels_t<key_type>;
  using capacities =
    typename kernels_t::template capacities_t<cub::detail::policy_getter<capacity::policy_selector<key_type>, sm90_cc>>;
  using warp_kernel_t        = typename kernels_t::template kernel_t<0>;
  using warp_policy_getter_t = cub::detail::policy_getter<typename warp_kernel_t::policy_selector, sm90_cc>;
  using warp_expansion       = typename warp_kernel_t::template expansion_t<warp_policy_getter_t>;
  const int bin_idx          = warp_expansion::capacities::first_fit(37);
  const auto config          = capacity::lookup_bin_config<warp_expansion>(bin_idx);
  REQUIRE(config.threads_per_segment == 4);
  REQUIRE(config.items_per_thread == 10);
  // Walk boundaries: empty, singleton, and the first and last length of each logical warp size. The
  // capacity bounds below add the cutoff (35, 36, 37).
  constexpr int walk_ipt = capacity::tiny_walk_constants::items_per_thread;
  std::vector<int> lengths{0, 1, 2, walk_ipt, walk_ipt + 1, 2 * walk_ipt, (2 * walk_ipt) + 1};
  static_assert(capacities::bounds[0] == capacity::tiny_walk_constants::inline_cutoff);
  for (const int bound : capacities::bounds)
  {
    for (const int delta : {-1, 0, 1})
    {
      lengths.push_back(bound + delta);
    }
  }
  // A partially filled final group, many work iterations, and absent bins.
  lengths.insert(lengths.end(), 4097, warp_expansion::capacities::bounds.back());
  using small_kernel_t        = typename kernels_t::template kernel_t<1>;
  using small_policy_getter_t = cub::detail::policy_getter<typename small_kernel_t::policy_selector, sm90_cc>;
  using small_capacities      = typename small_kernel_t::template capacities_t<small_policy_getter_t>;
  lengths.insert(lengths.end(), 1000, small_capacities::bounds.back());
  lengths.insert(lengths.end(), 7, capacities::bounds.back() - 1);
  c2h::host_vector<long long> begins;
  c2h::host_vector<long long> ends;
  c2h::host_vector<key_type> input;
  c2h::host_vector<key_type> expected;
  std::mt19937 random{12345};
  std::uniform_int_distribution<int> random_key{-100000, 100000};
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    const int length = lengths[segment];
    // Gaps also verify that only each requested range is written.
    input.push_back(key_type{-99});
    begins.push_back(input.size());
    for (int i = 0; i < length; ++i)
    {
      // Alternate random, duplicate-heavy, and descending inputs, including negative doubles.
      const int value = segment % 3 == 0 ? random_key(random)
                      : segment % 3 == 1 ? random_key(random) % 7
                                         : ((length - i) % 257) - 128;
      input.push_back(static_cast<key_type>(value) / key_type{4});
    }
    ends.push_back(input.size());
  }
  expected.assign(input.size(), key_type{-99});
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    std::copy(input.begin() + begins[segment], input.begin() + ends[segment], expected.begin() + begins[segment]);
    std::stable_sort(expected.begin() + begins[segment], expected.begin() + ends[segment], compare_op{});
  }
  c2h::device_vector<key_type> d_in = input;
  c2h::device_vector<key_type> d_out(input.size(), key_type{-99});
  c2h::device_vector<long long> d_begins = begins;
  c2h::device_vector<long long> d_ends   = ends;
  capacity::partition_result result;
  unsigned num_segments     = static_cast<unsigned>(lengths.size());
  size_t bytes              = 0;
  const auto stream_owner   = c2h::make_current_device_stream();
  const cudaStream_t stream = stream_owner.get();
  const auto run            = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      num_segments,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  const auto query_status = run(nullptr);
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<key_type>(cc))
  {
    REQUIRE(query_status == cudaErrorNotSupported);
    return;
  }
  REQUIRE(query_status == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets.back() - offsets[capacities::size] == 1);
  REQUIRE(c2h::host_vector<key_type>(d_in) == input);
  // Force scratch reuse and cross-bin work iterations independently in every sorting kernel.
  check_kernel_retries<order_t::value>(
    result,
    begins,
    ends,
    expected,
    thrust::raw_pointer_cast(d_begins.data()),
    thrust::raw_pointer_cast(d_ends.data()),
    thrust::raw_pointer_cast(d_in.data()),
    d_out,
    stream);
  // A different private aggregate must drive matching partition and sorting settings on both sides.
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  const auto run_custom = [&](void* workspace) {
    return capacity::dispatch<order_t::value,
                              key_type,
                              long long*,
                              long long*,
                              cub::detail::TripleChevronFactory,
                              test_policy_selector<key_type>>(
      workspace,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  REQUIRE(run_custom(nullptr) == cudaSuccess);
  storage.resize(bytes);
  REQUIRE(run_custom(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  // Restore the default workspace size before testing default-policy reuse.
  REQUIRE(run(nullptr) == cudaSuccess);
  storage.resize(bytes);
  // Prefixes and scatter cursors must reset on a subsequent invocation.
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);

  // Sort the same mix of bounded and overflow segments starting in buffer 1.
  cub::DoubleBuffer<key_type> keys(thrust::raw_pointer_cast(d_out.data()), thrust::raw_pointer_cast(d_in.data()));
  keys.selector          = 1;
  size_t buffer_bytes    = 0;
  const auto run_buffers = [&](void* workspace) {
    return capacity::dispatch<order_t::value>(
      workspace,
      buffer_bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      keys,
      true,
      result,
      stream);
  };
  REQUIRE(run_buffers(nullptr) == cudaSuccess);
  REQUIRE(keys.selector == 1);
  REQUIRE(buffer_bytes < bytes);
  c2h::device_vector<unsigned char> buffer_storage(buffer_bytes);
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  for (int iteration = 0; iteration < 2; ++iteration)
  {
    REQUIRE(run_buffers(thrust::raw_pointer_cast(buffer_storage.data())) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(c2h::host_vector<key_type>(keys.selector ? d_in : d_out) == expected);
  }

  // An empty sort launches nothing, keeps the keys, and resets the partition views.
  num_segments = 0;
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(result.bin_offsets == nullptr);
  REQUIRE(result.segment_ids == nullptr);
  REQUIRE(c2h::host_vector<key_type>(d_out) == c2h::host_vector<key_type>(input.size(), key_type{-99}));
}

CUB_TEST("LRB partition storage is capped at one window", "[segmented][sort][device]", CUB_SMALL)
{
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<int>(cc))
  {
    SKIP("LRB is not supported on this architecture.");
  }

  capacity::partition_result result;
  size_t bytes                    = 0;
  int* ptr                        = nullptr;
  constexpr std::int64_t int_max  = std::numeric_limits<int>::max();
  constexpr std::int64_t uint_max = std::numeric_limits<unsigned>::max();
  // The ID queues hold at most one entry per tiny-walk cutoff's worth of keys, so the input must be large enough to
  // fill a whole window. Overwrite is allowed so that the size does not include an alternate key buffer.
  constexpr std::int64_t num_items = uint_max * 64;
  cub::DoubleBuffer<int> keys(ptr, ptr);
  const auto query = [&](std::int64_t num_segments) {
    return capacity::dispatch<cub::SortOrder::Ascending>(
      nullptr, bytes, ptr, ptr, num_segments, num_items, keys, true, result);
  };
  REQUIRE(query(-1) == cudaErrorInvalidValue);
  REQUIRE(query(int_max - 1) == cudaSuccess);
  const auto below_limit = bytes;
  REQUIRE(query(int_max) == cudaSuccess);
  const auto at_limit = bytes;
  REQUIRE(at_limit >= below_limit);
  REQUIRE(at_limit >= sizeof(unsigned) * static_cast<size_t>(int_max));
  for (const auto count : {int_max + 1, uint_max - 1, uint_max, uint_max + 1, std::numeric_limits<std::int64_t>::max()})
  {
    CAPTURE(count);
    REQUIRE(query(count) == cudaSuccess);
    REQUIRE(bytes == at_limit);
  }

  // An empty input never fills the ID queue, so its query must not reserve a full window of IDs.
  size_t empty_bytes = 0;
  REQUIRE(
    capacity::dispatch<cub::SortOrder::Ascending>(nullptr, empty_bytes, ptr, ptr, uint_max + 1, 0, ptr, ptr, result)
    == cudaSuccess);
  REQUIRE(empty_bytes < sizeof(unsigned) * static_cast<size_t>(int_max));
}

CUB_TEST("LRB reuses partition storage across segment windows",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<std::uint16_t, std::uint32_t>,
         c2h::enum_type_list<cub::SortOrder, cub::SortOrder::Ascending, cub::SortOrder::Descending>)
{
  using key_type   = c2h::get<0, TestType>;
  using order_t    = c2h::get<1, TestType>;
  using compare_op = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<key_type>(cc))
  {
    SKIP("LRB is not supported on this architecture.");
  }

  constexpr int window_size = 4;
  // Two mixed windows, an empty window, and a partial window with both sort paths.
  const std::vector<int> lengths{0, 16001, 2, 0, 3, 0, 16000, 1, 0, 0, 0, 0, 5, 16004};
  c2h::host_vector<int> begins;
  c2h::host_vector<int> ends;
  c2h::host_vector<key_type> input;
  for (const auto length : lengths)
  {
    input.push_back(17); // Gap between segments.
    begins.push_back(static_cast<int>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      // Full-width keys make every radix pass change the order, so a wrong final buffer is visible.
      input.push_back(static_cast<key_type>(static_cast<std::uint32_t>(i) * 2654435761u));
    }
    ends.push_back(static_cast<int>(input.size()));
  }
  auto expected = input;
  for (size_t i = 0; i < lengths.size(); ++i)
  {
    std::sort(expected.begin() + begins[i], expected.begin() + ends[i], compare_op{});
  }

  const bool overwrite                 = GENERATE(false, true);
  const int initial_selector           = GENERATE(0, 1);
  c2h::device_vector<int> d_begins     = begins;
  c2h::device_vector<int> d_ends       = ends;
  c2h::device_vector<key_type> d_input = input;
  c2h::device_vector<key_type> d_alternate(input.size(), key_type{17});
  auto* in        = thrust::raw_pointer_cast(d_input.data());
  auto* alternate = thrust::raw_pointer_cast(d_alternate.data());
  cub::DoubleBuffer<key_type> keys(initial_selector ? alternate : in, initial_selector ? in : alternate);
  keys.selector = initial_selector;
  capacity::partition_result result;
  size_t bytes            = 0;
  const auto stream_owner = c2h::make_current_device_stream();
  const auto run          = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<std::int64_t>(lengths.size()),
      static_cast<std::int64_t>(input.size()),
      keys,
      overwrite,
      result,
      stream_owner.get(),
      cub::detail::TripleChevronFactory{},
      window_size);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  REQUIRE(keys.selector == initial_selector);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream_owner.get()) == cudaSuccess);
  const auto& output = keys.Current() == in ? d_input : d_alternate;
  REQUIRE(c2h::host_vector<key_type>(output) == expected);
  if (!overwrite)
  {
    REQUIRE(keys.Current() == alternate);
    REQUIRE(c2h::host_vector<key_type>(d_input) == input);
  }

  // The final window holds a tiny segment (sorted by the walk, never queued) and an overflow segment. Only the
  // overflow segment is queued, with its window-local ID.
  unsigned ids[1]{};
  REQUIRE(cudaMemcpy(ids, result.segment_ids, sizeof(ids), cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(ids[0] == 1);
}

// Check supported floating-point comparisons without imposing radix-sort signed-zero ordering.
// The first segment is sorted by the tiny walk; the second repeats its keys to reach GroupMerge.
CUB_TEST("Capacity sort orders infinities and treats signed zeros as equivalent",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<float, double>,
         sort_orders)
{
  using key_type          = c2h::get<0, TestType>;
  using order_t           = c2h::get<1, TestType>;
  const key_type infinity = std::numeric_limits<key_type>::infinity();
  const c2h::host_vector<key_type> keys{infinity, -key_type{0}, 3, -infinity, key_type{0}, -7, -1, 1};
  const c2h::host_vector<key_type> sorted_keys =
    order_t::value == cub::SortOrder::Ascending
      ? c2h::host_vector<key_type>{-infinity, -7, -1, 0, 0, 1, 3, infinity}
      : c2h::host_vector<key_type>{infinity, 3, 1, 0, 0, -1, -7, -infinity};
  constexpr int repeats = 5;
  const auto num_keys   = static_cast<int>(keys.size());
  static_assert(repeats * 8 >= capacity::tiny_walk_constants::inline_cutoff);
  c2h::host_vector<key_type> input    = keys;
  c2h::host_vector<key_type> expected = sorted_keys;
  for (int repeat = 0; repeat < repeats; ++repeat)
  {
    input.insert(input.end(), keys.begin(), keys.end());
  }
  for (const key_type key : sorted_keys)
  {
    expected.insert(expected.end(), repeats, key);
  }
  c2h::device_vector<key_type> d_in = input;
  c2h::device_vector<key_type> d_out(input.size());
  c2h::device_vector<int> d_offsets = c2h::host_vector<int>{0, num_keys, static_cast<int>(input.size())};
  const auto stream_owner           = c2h::make_current_device_stream();
  const cudaStream_t stream         = stream_owner.get();
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    const auto* offsets = thrust::raw_pointer_cast(d_offsets.data());
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      offsets,
      offsets + 1,
      2,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  const auto query_status = run(nullptr);
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<key_type>(cc))
  {
    REQUIRE(query_status == cudaErrorNotSupported);
    return;
  }
  REQUIRE(query_status == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  const c2h::host_vector<key_type> output = d_out;
  REQUIRE(output == expected);
  // Both zero signs are preserved and adjacent; their relative order is unspecified.
  REQUIRE(std::signbit(output[3]) != std::signbit(output[4]));
  const auto zeros_begin = output.begin() + num_keys + (3 * repeats);
  REQUIRE(std::count_if(zeros_begin,
                        zeros_begin + (2 * repeats),
                        [](key_type key) {
                          return std::signbit(key);
                        })
          == repeats);
}

// Thrust device iterators yield proxy references. The walk, the scatter, GroupMerge, and the radix kernel must all
// read the offsets by value.
CUB_TEST("Capacity sort accepts Thrust device iterators as segment offsets",
         "[segmented][sort][device]",
         CUB_SMALL,
         sort_orders)
{
  using order_t    = c2h::get<0, TestType>;
  using compare_op = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;
  using capacities = capacity::group_merge_sort_kernels_t<int>::template capacities_t<
    cub::detail::policy_getter<capacity::policy_selector<int>, sm90_cc>>;
  constexpr int cutoff = capacity::tiny_walk_constants::inline_cutoff;
  // Empty, singleton, each logical warp size, the first bins, the last bin, and overflow.
  const std::vector<int> lengths{
    0,
    1,
    2,
    9,
    10,
    18,
    19,
    cutoff - 1,
    cutoff,
    cutoff + 1,
    300,
    capacities::bounds.back(),
    capacities::bounds.back() + 1};
  c2h::host_vector<int> begins;
  c2h::host_vector<int> ends;
  c2h::host_vector<int> input;
  for (const int length : lengths)
  {
    input.push_back(-99);
    begins.push_back(static_cast<int>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      input.push_back(((i * 7919) % 1009) - 500);
    }
    ends.push_back(static_cast<int>(input.size()));
  }
  c2h::host_vector<int> expected(input.size(), -99);
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    std::copy(input.begin() + begins[segment], input.begin() + ends[segment], expected.begin() + begins[segment]);
    std::sort(expected.begin() + begins[segment], expected.begin() + ends[segment], compare_op{});
  }
  const c2h::device_vector<int> d_begins = begins;
  const c2h::device_vector<int> d_ends   = ends;
  const c2h::device_vector<int> d_in     = input;
  c2h::device_vector<int> d_out(input.size(), -99);
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      d_begins.cbegin(),
      d_ends.cbegin(),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result);
  };
  const auto query_status = run(nullptr);
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (!capacity::can_use_lrb<int>(cc))
  {
    REQUIRE(query_status == cudaErrorNotSupported);
    return;
  }
  REQUIRE(query_status == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(c2h::host_vector<int>(d_out) == expected);
}
