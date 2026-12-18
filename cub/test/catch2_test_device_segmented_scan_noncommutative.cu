// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/device/device_segmented_scan.cuh>
#include <cub/device/dispatch/dispatch_segmented_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_scan.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/memory.h>
#include <thrust/tabulate.h>

#include <cuda/devices>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>

#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

/* Consider free monoid with two generators, ``q`` and ``p``, modulo defining relationship (``p * q == 1``).
 * Elements of this algebra are ``q^m * p^n``, identified by a pair of integral exponents. The identity
 * element is ``1 == q^0 * p^0``, which maps to pair of zeros ``e = (0, 0)``.
 *
 * The product is defined by concatenation:
 *     q^m * p^n * q^r * p^s == q^m * p^{n-1} * p * q * q^{r-1} * p^s
 *                           == q^m * p^{n-1} * q^{r-1} * p^s
 *
 * This reduction can be performed ``min(n, r)`` times resulting in
 *
 *     q^m * p^n * q^r * p^s == q^{m + r - min(n, r)} * p^{s + n - min(n, r)}
 *
 * Hence this is a monoid, known as bicyclic monoid.
 * This operation of pairs of integers is associative (since concatenation is), but non-commutative.
 *
 *    Ref: https://en.wikipedia.org/wiki/Bicyclic_semigroup
 *    Ref: https://en.wikipedia.org/wiki/Monoid
 */

namespace impl
{
template <typename UnsignedIntegralT>
using pair_t = cuda::std::pair<UnsignedIntegralT, UnsignedIntegralT>;

// bicyclid monoid operator is associative and non-commutative
template <typename UnsignedIntegralT>
struct bicyclic_monoid_op
{
  static_assert(cuda::std::is_integral_v<UnsignedIntegralT>);
  static_assert(cuda::std::is_unsigned_v<UnsignedIntegralT>);

  using pair_t = pair_t<UnsignedIntegralT>;
  using min_t  = cuda::minimum<>;

  pair_t __host__ __device__ operator()(pair_t v1, pair_t v2)
  {
    auto [m, n] = v1;
    auto [r, s] = v2;
    auto min_nr = min_t{}(n, r);
    return {m + r - min_nr, s + n - min_nr};
  }
};

template <typename UnsignedIntegralT>
struct populate_input
{
  static_assert(cuda::std::is_integral_v<UnsignedIntegralT>);
  static_assert(cuda::std::is_unsigned_v<UnsignedIntegralT>);

  using pair_t = pair_t<UnsignedIntegralT>;

  __host__ __device__ pair_t operator()(size_t id) const
  {
    static constexpr pair_t short_seq[] = {
      {0, 1}, {2, 3}, {4, 1}, {2, 5}, {7, 1}, {1, 1}, {0, 4}, {3, 1}, {1, 2}, {3, 2}, {4, 5}, {3, 5},
      {1, 9}, {0, 1}, {0, 1}, {0, 1}, {1, 0}, {1, 0}, {1, 0}, {2, 2}, {2, 2}, {0, 0}, {1, 1}, {2, 3},
      {2, 4}, {4, 3}, {1, 3}, {0, 3}, {1, 1}, {5, 1}, {2, 3}, {4, 7}, {2, 6}, {8, 3}, {1, 0}, {0, 8}};

    static constexpr size_t nelems = sizeof(short_seq) / sizeof(pair_t);

    return short_seq[id % nelems];
  }
};
}; // namespace impl

CUB_TEST("Device inclusive segmented scan works with non-commutative operator", "[segmented][scan][device]", CUB_SMALL)
{
  using op_t   = impl::bicyclic_monoid_op<unsigned>;
  using pair_t = op_t::pair_t;

  const unsigned num_items = 1'234'567;
  c2h::device_vector<unsigned> offsets{0, num_items / 4, num_items / 2, num_items - (num_items / 4), num_items};
  const size_t num_segments = offsets.size() - 1;

  c2h::device_vector<pair_t> input(num_items);
  thrust::tabulate(input.begin(), input.end(), impl::populate_input<unsigned>{});
  c2h::device_vector<pair_t> output(input.size());

  pair_t* d_input     = thrust::raw_pointer_cast(input.data());
  pair_t* d_output    = thrust::raw_pointer_cast(output.data());
  unsigned* d_offsets = thrust::raw_pointer_cast(offsets.data());

  size_t tmp_size{};
  const cudaError_t status1 = cub::DeviceSegmentedScan::InclusiveSegmentedScan(
    nullptr,
    tmp_size,
    d_input,
    d_output,
    d_offsets,
    d_offsets + 1,
    static_cast<::cuda::std::int64_t>(num_segments),
    op_t{});
  REQUIRE(cudaSuccess == status1);
  REQUIRE(tmp_size > 0);

  using cuda::std::byte;

  c2h::device_vector<byte> tmp(tmp_size, thrust::no_init);
  byte* d_tmp = thrust::raw_pointer_cast(tmp.data());

  REQUIRE(d_tmp != nullptr);

  const cudaError_t status2 = cub::DeviceSegmentedScan::InclusiveSegmentedScan(
    d_tmp,
    tmp_size,
    d_input,
    d_output,
    d_offsets,
    d_offsets + 1,
    static_cast<::cuda::std::int64_t>(num_segments),
    op_t{});
  REQUIRE(cudaSuccess == status2);

  // transfer to host_vector is synchronizing
  const c2h::host_vector<pair_t> h_output(output);
  c2h::host_vector<pair_t> h_input(input);
  c2h::host_vector<pair_t> h_expected(input.size());
  c2h::host_vector<unsigned> h_offsets(offsets);

  for (unsigned segment_id = 0; segment_id < num_segments; ++segment_id)
  {
    compute_inclusive_scan_reference(
      h_input.begin() + h_offsets[segment_id],
      h_input.begin() + h_offsets[segment_id + 1], // NOLINT(bugprone-misplaced-widening-cast)
      h_expected.begin() + h_offsets[segment_id],
      op_t{},
      pair_t{0, 0});
  }

  REQUIRE(h_expected == h_output);
}

CUB_TEST("Device inclusive segmented scan with schedule properties works with non-commutative operator",
         "[segmented][scan][device]",
         CUB_SMALL)
{
  using op_t   = impl::bicyclic_monoid_op<unsigned>;
  using pair_t = op_t::pair_t;

  // Segments of 1 to 40 items over the first half of the input, then one segment that holds the other half.
  const unsigned num_items = 300'000;
  c2h::host_vector<unsigned> h_offsets{0};
  while (h_offsets.back() < num_items / 2)
  {
    h_offsets.push_back(h_offsets.back() + static_cast<unsigned>(h_offsets.size() * 7 % 40) + 1);
  }
  h_offsets.push_back(num_items);
  const c2h::device_vector<unsigned> offsets = h_offsets;
  const auto num_segments                    = static_cast<::cuda::std::int64_t>(h_offsets.size() - 1);

  c2h::device_vector<pair_t> input(num_items);
  thrust::tabulate(input.begin(), input.end(), impl::populate_input<unsigned>{});
  c2h::device_vector<pair_t> output(num_items);

  const pair_t* d_input     = thrust::raw_pointer_cast(input.data());
  pair_t* d_output          = thrust::raw_pointer_cast(output.data());
  const unsigned* d_offsets = thrust::raw_pointer_cast(offsets.data());

  const c2h::host_vector<pair_t> h_input(input);
  c2h::host_vector<pair_t> h_expected(num_items);
  for (::cuda::std::int64_t segment_id = 0; segment_id < num_segments; ++segment_id)
  {
    compute_inclusive_scan_reference(
      h_input.begin() + h_offsets[segment_id],
      h_input.begin() + h_offsets[segment_id + 1],
      h_expected.begin() + h_offsets[segment_id],
      op_t{},
      pair_t{0, 0});
  }

  // No scan of this input reaches the canary.
  const pair_t canary{~0u, ~0u};
  const auto run = [&](const auto& env) {
    thrust::fill(c2h::device_policy, output.begin(), output.end(), canary);
    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
              d_input, d_output, d_offsets, d_offsets + 1, num_segments, op_t{}, env));
    REQUIRE(h_expected == c2h::host_vector<pair_t>(output));
  };
  run(cuda::std::execution::env{cub::segmented_scan_num_items(num_items)});
  run(cuda::std::execution::env{cub::segmented_scan_load_balancing});
  run(cuda::std::execution::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing});
}

template <int MaxSegments>
struct max_segments_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const
    -> cub::SegmentedScanPolicy
  {
    return cub::SegmentedScanPolicy{cub::SegmentedScanBlockPolicy{
      128,
      4,
      cub::BLOCK_LOAD_WARP_TRANSPOSE,
      cub::LOAD_DEFAULT,
      cub::BLOCK_STORE_WARP_TRANSPOSE,
      cub::BLOCK_SCAN_WARP_SCANS,
      MaxSegments}};
  }
};

using segments_per_block_list =
  c2h::type_list<cuda::std::integral_constant<int, 2>, cuda::std::integral_constant<int, 4>>;

CUB_TEST("Device segmented scan with num_items works with non-commutative operator and several segments per block",
         "[segmented][scan][device]",
         CUB_SMALL,
         segments_per_block_list)
{
  using op_t   = impl::bicyclic_monoid_op<unsigned>;
  using pair_t = op_t::pair_t;

  constexpr int segments_per_block = c2h::get<0, TestType>::value;
  constexpr unsigned tile_items    = 128 * 4;
  constexpr unsigned input_gap     = 3;
  constexpr unsigned output_gap    = 5;

  // 101 segments of up to 40 items, some of them empty, and three longer than a tile. Segment 13 is empty with its end
  // before its begin. Segment 100 is alone in the last block.
  c2h::host_vector<unsigned> sizes(101);
  for (size_t i = 0; i < sizes.size(); ++i)
  {
    sizes[i] = static_cast<unsigned>(i * 7 % 41);
  }
  sizes[5]                = (3 * tile_items) + 17;
  sizes[13]               = 0;
  sizes[50]               = tile_items + 1;
  sizes[100]              = (2 * tile_items) - 3;
  const auto num_segments = static_cast<::cuda::std::int64_t>(sizes.size());

  // Segments in order, with a gap before each in the input and in the output.
  c2h::host_vector<unsigned> h_begins(num_segments);
  c2h::host_vector<unsigned> h_ends(num_segments);
  c2h::host_vector<unsigned> h_out_begins(num_segments);
  unsigned num_input             = input_gap;
  unsigned num_output            = output_gap;
  ::cuda::std::int64_t num_items = 0;
  for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
  {
    h_begins[segment]     = num_input;
    h_ends[segment]       = num_input + sizes[segment];
    h_out_begins[segment] = num_output;
    num_input += sizes[segment] + input_gap;
    num_output += sizes[segment] + output_gap;
    num_items += sizes[segment];
  }
  h_ends[13] = h_begins[13] - 1;

  // The policy's maximum is the segments per block that num_items selects, so the last block holds one segment.
  REQUIRE(cub::detail::segmented_scan::segments_per_block_for_mean(
            static_cast<int>(tile_items), segments_per_block, num_segments, num_items)
          == segments_per_block);
  REQUIRE(num_segments % segments_per_block == 1);

  const c2h::device_vector<unsigned> d_begins     = h_begins;
  const c2h::device_vector<unsigned> d_ends       = h_ends;
  const c2h::device_vector<unsigned> d_out_begins = h_out_begins;
  const unsigned* d_begins_it                     = thrust::raw_pointer_cast(d_begins.data());
  const unsigned* d_ends_it                       = thrust::raw_pointer_cast(d_ends.data());
  const unsigned* d_out_begins_it                 = thrust::raw_pointer_cast(d_out_begins.data());

  c2h::device_vector<pair_t> input(num_input);
  thrust::tabulate(input.begin(), input.end(), impl::populate_input<unsigned>{});
  const c2h::host_vector<pair_t> h_input(input);
  const pair_t* d_input = thrust::raw_pointer_cast(input.data());

  // No scan of this input reaches the canary, which stays in the gaps between output segments.
  const pair_t canary{~0u, ~0u};
  c2h::device_vector<pair_t> output(num_output, canary);
  pair_t* d_output = thrust::raw_pointer_cast(output.data());
  c2h::host_vector<pair_t> expected(num_output, canary);

  const pair_t init{1, 2};
  const auto env = cuda::std::execution::env{cub::segmented_scan_num_items(num_items),
                                             cuda::execution::tune(max_segments_policy_selector<segments_per_block>{})};

  SECTION("inclusive scan")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_inclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        op_t{},
        pair_t{0, 0});
    }
    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
              d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, num_segments, op_t{}, env));
    REQUIRE(expected == c2h::host_vector<pair_t>(output));
  }

  SECTION("exclusive scan")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_exclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        init,
        op_t{});
    }
    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
              d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, num_segments, op_t{}, init, env));
    REQUIRE(expected == c2h::host_vector<pair_t>(output));
  }

  SECTION("inclusive scan with init")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_inclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        op_t{},
        init);
    }
    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
              d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, num_segments, op_t{}, init, env));
    REQUIRE(expected == c2h::host_vector<pair_t>(output));
  }
}

// A warp-transpose tuning with 128-item tiles
struct transpose_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const
    -> cub::SegmentedScanLoadBalancedPolicy
  {
    return cub::SegmentedScanLoadBalancedPolicy{
      64,
      2,
      cub::BLOCK_LOAD_WARP_TRANSPOSE,
      cub::LOAD_DEFAULT,
      cub::BLOCK_STORE_WARP_TRANSPOSE,
      cub::BLOCK_SCAN_WARP_SCANS};
  }
};

CUB_TEST("Device segmented scan with load balancing works with non-commutative operator and ranges ending in partial "
         "tiles",
         "[segmented][scan][device]",
         CUB_SMALL)
{
  using op_t   = impl::bicyclic_monoid_op<unsigned>;
  using pair_t = op_t::pair_t;

  constexpr auto policy         = transpose_policy_selector{}(::cuda::compute_capability{});
  constexpr int tile_items      = policy.threads_per_block * policy.items_per_thread;
  const auto device             = c2h::current_device();
  const int max_resident_blocks = device.attribute(cuda::device_attributes::multiprocessor_count)
                                * device.attribute(cuda::device_attributes::max_blocks_per_multiprocessor);

  // One segment of three and a half tiles per block the device can hold, so that every range spans several full tiles
  // on any GPU. One more item keeps the total from being a whole number of tiles, so some range ends in a partial tile.
  const auto num_items = static_cast<unsigned>((max_resident_blocks * (7 * tile_items / 2)) + 1);
  const c2h::device_vector<unsigned> offsets{0, num_items};
  const unsigned* d_offsets = thrust::raw_pointer_cast(offsets.data());

  c2h::device_vector<pair_t> input(num_items);
  thrust::tabulate(input.begin(), input.end(), impl::populate_input<unsigned>{});
  const c2h::host_vector<pair_t> h_input(input);
  const pair_t* d_input = thrust::raw_pointer_cast(input.data());
  c2h::device_vector<pair_t> output(num_items);

  c2h::host_vector<pair_t> expected(num_items);
  compute_inclusive_scan_reference(h_input.begin(), h_input.end(), expected.begin(), op_t{}, pair_t{0, 0});

  const auto env =
    cuda::std::execution::env{cub::segmented_scan_load_balancing, cuda::execution::tune(transpose_policy_selector{})};
  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
            d_input, thrust::raw_pointer_cast(output.data()), d_offsets, d_offsets + 1, 1, op_t{}, env));
  REQUIRE(expected == c2h::host_vector<pair_t>(output));
}

CUB_TEST("Device segmented scan with load balancing works with non-commutative operator and segments across ranges",
         "[segmented][scan][device]",
         CUB_SMALL)
{
  using op_t   = impl::bicyclic_monoid_op<unsigned>;
  using pair_t = op_t::pair_t;

  // The load-balanced grid gives every tile its own range when the work is a whole number of tiles and the resident
  // blocks can hold them.
  constexpr unsigned range_items = 64 * 2;
  const unsigned input_gap       = GENERATE(values({0u, 3u}));
  const unsigned output_gap      = GENERATE(values({0u, 5u}));

  // Short segments, some of them empty, so that ranges begin inside segments. Then a segment that begins at a range
  // boundary and spans six ranges, an empty segment with its end before its begin, and more short segments. The last
  // segment pads the work to a whole number of ranges.
  c2h::host_vector<unsigned> sizes;
  unsigned num_items = 0;
  const auto push    = [&](unsigned size) {
    sizes.push_back(size);
    num_items += size;
  };
  for (unsigned i = 0; i < 60; ++i)
  {
    push(i * 7 % 41);
  }
  push(range_items - (num_items % range_items));
  const auto boundary_head = num_items;
  push((5 * range_items) + 17);
  const size_t reversed_segment = sizes.size();
  push(0);
  for (unsigned i = 0; i < 40; ++i)
  {
    push(i * 11 % 37);
  }
  push(range_items - (num_items % range_items));
  REQUIRE(boundary_head % range_items == 0);
  REQUIRE(num_items % range_items == 0);
  const auto num_segments = static_cast<::cuda::std::int64_t>(sizes.size());

  // Segments in order, with a gap before each in the input and in the output.
  c2h::host_vector<unsigned> h_begins(num_segments);
  c2h::host_vector<unsigned> h_ends(num_segments);
  c2h::host_vector<unsigned> h_out_begins(num_segments);
  unsigned num_input  = input_gap;
  unsigned num_output = output_gap;
  for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
  {
    h_begins[segment]     = num_input;
    h_ends[segment]       = num_input + sizes[segment];
    h_out_begins[segment] = num_output;
    num_input += sizes[segment] + input_gap;
    num_output += sizes[segment] + output_gap;
  }
  h_ends[reversed_segment] = h_begins[reversed_segment] - 1;

  const c2h::device_vector<unsigned> d_begins     = h_begins;
  const c2h::device_vector<unsigned> d_ends       = h_ends;
  const c2h::device_vector<unsigned> d_out_begins = h_out_begins;
  const unsigned* d_begins_it                     = thrust::raw_pointer_cast(d_begins.data());
  const unsigned* d_ends_it                       = thrust::raw_pointer_cast(d_ends.data());
  const unsigned* d_out_begins_it                 = thrust::raw_pointer_cast(d_out_begins.data());

  c2h::device_vector<pair_t> input(num_input);
  thrust::tabulate(input.begin(), input.end(), impl::populate_input<unsigned>{});
  const c2h::host_vector<pair_t> h_input(input);
  const pair_t* d_input = thrust::raw_pointer_cast(input.data());

  // No scan of this input reaches the canary, which stays in the gaps between output segments.
  const pair_t canary{~0u, ~0u};
  c2h::device_vector<pair_t> output(num_output);
  pair_t* d_output = thrust::raw_pointer_cast(output.data());
  c2h::host_vector<pair_t> expected(num_output, canary);

  const pair_t init{1, 2};
  const auto tuning            = cuda::execution::tune(transpose_policy_selector{});
  const auto load_balanced_env = cuda::std::execution::env{cub::segmented_scan_load_balancing, tuning};
  const auto both_env =
    cuda::std::execution::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing, tuning};

  // gcc 7 ICEs when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& scan, const auto& env) {
    thrust::fill(c2h::device_policy, output.begin(), output.end(), canary);
    REQUIRE(cudaSuccess == scan(num_segments, env));
    REQUIRE(expected == c2h::host_vector<pair_t>(output));
  };
  const auto check = [&](const auto& scan) {
    run(scan, load_balanced_env);
    run(scan, both_env);
  };

  SECTION("inclusive scan")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_inclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        op_t{},
        pair_t{0, 0});
    }
    check([&](::cuda::std::int64_t segments, const auto& env) {
      return cub::DeviceSegmentedScan::InclusiveSegmentedScan(
        d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, segments, op_t{}, env);
    });
  }

  SECTION("exclusive scan")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_exclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        init,
        op_t{});
    }
    check([&](::cuda::std::int64_t segments, const auto& env) {
      return cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
        d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, segments, op_t{}, init, env);
    });
  }

  SECTION("inclusive scan with init")
  {
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      compute_inclusive_scan_reference(
        h_input.begin() + h_begins[segment],
        h_input.begin() + h_begins[segment] + sizes[segment],
        expected.begin() + h_out_begins[segment],
        op_t{},
        init);
    }
    check([&](::cuda::std::int64_t segments, const auto& env) {
      return cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
        d_input, d_output, d_begins_it, d_ends_it, d_out_begins_it, segments, op_t{}, init, env);
    });
  }
}
