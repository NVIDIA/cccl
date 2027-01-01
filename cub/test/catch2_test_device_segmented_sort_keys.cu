// SPDX-FileCopyrightText: Copyright (c) 2011-2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_radix_rank.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/detail/choose_offset.cuh> // IWYU pragma: keep
#include <cub/detail/double_buffer.cuh> // IWYU pragma: keep
#include <cub/detail/launcher/cuda_runtime.cuh> // IWYU pragma: keep
#include <cub/detail/null_type.cuh> // IWYU pragma: keep
#include <cub/detail/segmented_sort_lrb.cuh> // IWYU pragma: keep
#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/dispatch/dispatch_common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/dispatch_segmented_sort.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/dispatch_segmented_sort_lrb.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_segmented_sort.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep
#include <cub/util_type.cuh>
#include <cub/warp/warp_load.cuh> // IWYU pragma: keep
#include <cub/warp/warp_store.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h> // IWYU pragma: keep
#include <thrust/memory.h> // IWYU pragma: keep

#include <cuda/cmath> // IWYU pragma: keep
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator> // IWYU pragma: keep
#include <cuda/std/execution> // IWYU pragma: keep
#include <cuda/std/limits> // IWYU pragma: keep
#include <cuda/std/type_traits> // IWYU pragma: keep

#include <algorithm> // IWYU pragma: keep
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <functional> // IWYU pragma: keep

#include "catch2_radix_sort_helper.cuh" // IWYU pragma: keep
#include "catch2_segmented_sort_helper.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/bfloat16.cuh> // IWYU pragma: keep
#include <c2h/catch2_allocation_failure.h> // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/half.cuh> // IWYU pragma: keep
#include <c2h/vector_generators.h> // IWYU pragma: keep

// FIXME: Graph launch disabled, algorithm syncs internally. WAR exists for device-launch, figure out how to enable for
// graph launch.
// %PARAM% TEST_LAUNCH lid 0:1
// %PARAM% TEST_TYPES types 0:1

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedSort::StableSortKeys, stable_sort_keys);

// Register the public API and the legacy backend in each executable, so a legacy case that the public API already
// covers can skip independently.
using test_algorithms = c2h::enum_type_list<test_algorithm, test_algorithm::existing, test_algorithm::legacy>;

#if TEST_TYPES == 0
using key_types = c2h::type_list<bool, std::uint8_t>;
#elif TEST_TYPES == 1
using key_types =
  c2h::type_list<std::uint64_t,
                 float,
                 double
#  if TEST_HALF_T()
                 ,
                 half_t
#  endif // TEST_HALF_T()
#  if TEST_BF_T()
                 ,
                 bfloat16_t
#  endif // TEST_BF_T()
                 >;
#endif

#if TEST_TYPES == 0

CUB_TEST("DeviceSegmentedSortKeys: No segments", "[keys][segmented][sort][device]", CUB_SMALL, test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<0, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  // Type doesn't affect the escape logic, so it should be fine
  // to test only one set of types here.

  using KeyT = std::uint8_t;

  const bool stable_sort     = GENERATE(unstable, stable);
  const bool sort_descending = GENERATE(ascending, descending);
  const bool sort_buffer     = GENERATE(pointers, double_buffer);

  cub::DoubleBuffer<KeyT> keys_buffer(nullptr, nullptr); // NOLINT(misc-const-correctness)
  cub::DoubleBuffer<cub::NullType> values_buffer(nullptr, nullptr);
  values_buffer.selector = 1;

  call_cub_segmented_sort_api<KeyT, cub::NullType, selected_algorithm>(
    sort_descending,
    sort_buffer,
    stable_sort,
    static_cast<KeyT*>(nullptr),
    static_cast<KeyT*>(nullptr),
    static_cast<cub::NullType*>(nullptr),
    static_cast<cub::NullType*>(nullptr),
    int{},
    int{},
    nullptr,
    nullptr,
    &keys_buffer.selector,
    &values_buffer.selector);

  REQUIRE(keys_buffer.selector == 0);
  REQUIRE(values_buffer.selector == 1);
}

CUB_TEST("DeviceSegmentedSortKeys: Empty segments", "[keys][segmented][sort][device]", CUB_SMALL, test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<0, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  // Type doesn't affect the escape logic, so it should be fine
  // to test only one set of types here.

  using KeyT = std::uint8_t;

  const int num_segments     = GENERATE(take(2, random(1 << 2, 1 << 22)));
  const bool sort_stable     = GENERATE(unstable, stable);
  const bool sort_descending = GENERATE(ascending, descending);
  const bool sort_buffer     = GENERATE(pointers, double_buffer);

  c2h::device_vector<int> offsets(num_segments + 1, int{});
  const int* d_offsets = thrust::raw_pointer_cast(offsets.data());

  cub::DoubleBuffer<KeyT> keys_buffer(nullptr, nullptr); // NOLINT(misc-const-correctness)
  cub::DoubleBuffer<cub::NullType> values_buffer(nullptr, nullptr);
  values_buffer.selector = 1;

  call_cub_segmented_sort_api<KeyT, cub::NullType, selected_algorithm>(
    sort_descending,
    sort_buffer,
    sort_stable,
    static_cast<KeyT*>(nullptr),
    static_cast<KeyT*>(nullptr),
    static_cast<cub::NullType*>(nullptr),
    static_cast<cub::NullType*>(nullptr),
    int{},
    num_segments,
    d_offsets,
    d_offsets + 1,
    &keys_buffer.selector,
    &values_buffer.selector);

  REQUIRE(keys_buffer.selector == 0);
  REQUIRE(values_buffer.selector == 1);
}

#endif // TEST_TYPES == 0

CUB_TEST("DeviceSegmentedSortKeys: Same size segments, derived keys",
         "[keys][segmented][sort][device][skip-cs-racecheck]",
         CUB_SMALL,
         key_types,
         test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  using KeyT = c2h::get<0, TestType>;

  // Use adjust_seed_count to limit the number of passes run during sanitizer tests.
  const int segment_size = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(1 << 0, 1 << 5)), //
    take(c2h::adjust_seed_count(2), random(1 << 5, 1 << 10)),
    take(c2h::adjust_seed_count(2), random(1 << 10, 1 << 15)));

  const int segments = GENERATE_COPY( //
    take(c2h::adjust_seed_count(2), random(1 << 0, 1 << 5)), //
    take(c2h::adjust_seed_count(2), random(1 << 5, 1 << 10)));

  test_same_size_segments_derived<KeyT, cub::NullType, selected_algorithm>(segment_size, segments);
}

CUB_TEST("DeviceSegmentedSortKeys: Randomly sized segments, derived keys",
         "[keys][segmented][sort][device][skip-cs-racecheck]",
         CUB_SMALL,
         key_types,
         test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  using KeyT = c2h::get<0, TestType>;

  const int max_items   = 1 << 22;
  const int max_segment = 6000;

  // Use adjust_seed_count to limit the number of passes run during sanitizer tests.
  const int segments = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(1 << 0, 1 << 5)), //
    take(c2h::adjust_seed_count(2), random(1 << 5, 1 << 10)),
    take(c2h::adjust_seed_count(2), random(1 << 10, 1 << 15)),
    take(c2h::adjust_seed_count(2), random(1 << 15, 1 << 20)));

  test_random_size_segments_derived<KeyT, cub::NullType, selected_algorithm>(
    C2H_SEED(1), max_items, max_segment, segments);
}

CUB_TEST("DeviceSegmentedSortKeys: Randomly sized segments, random keys",
         "[keys][segmented][sort][device][skip-cs-initcheck][skip-cs-racecheck]",
         CUB_SMALL,
         key_types,
         test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  using KeyT = c2h::get<0, TestType>;

  const int max_items   = 1 << 22;
  const int max_segment = 6000;

  // Use adjust_seed_count to limit the number of passes run during sanitizer tests.
  const int segments = GENERATE_COPY(take(c2h::adjust_seed_count(2), random(1 << 15, 1 << 20)));

  test_random_size_segments_random<KeyT, cub::NullType, selected_algorithm>(
    C2H_SEED(1), max_items, max_segment, segments);
}

CUB_TEST("DeviceSegmentedSortKeys: Edge case segments, random keys",
         "[keys][segmented][sort][device]",
         CUB_SMALL,
         key_types,
         test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  using KeyT = c2h::get<0, TestType>;
  test_edge_case_segments_random<KeyT, cub::NullType, selected_algorithm>(C2H_SEED(4));
}

CUB_TEST("DeviceSegmentedSortKeys: Unspecified segments, random keys",
         "[keys][segmented][sort][device]",
         CUB_SMALL,
         key_types,
         test_algorithms)
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  using KeyT = c2h::get<0, TestType>;
  test_unspecified_segments_random<KeyT, cub::NullType, selected_algorithm>(C2H_SEED(4));
}

#if TEST_TYPES == 0

CUB_TEST("DeviceSegmentedSortKeys: very large number of segments",
         "[keys][segmented][sort][device][skip-cs-memcheck][skip-cs-racecheck][skip-cs-initcheck]",
         CUB_LARGE,
         all_offset_types,
         test_algorithms)
try
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  if constexpr (selected_algorithm == test_algorithm::legacy && !test_host_launch)
  {
    SKIP("A device launch of the public API already sorts with the legacy backend.");
  }
  else
  {
    using key_t              = cuda::std::uint8_t; // minimize memory footprint to support a wider range of GPUs
    using segment_offset_t   = std::int64_t;
    using offset_t           = c2h::get<0, TestType>;
    using segment_iterator_t = segment_index_to_offset_op<offset_t, segment_offset_t>;
    constexpr std::size_t segment_size = 1000000;
    constexpr std::size_t uint32_max   = cuda::std::numeric_limits<std::uint32_t>::max();
    constexpr std::size_t num_items =
      (sizeof(offset_t) == 8) ? uint32_max + (1 << 20) : cuda::std::numeric_limits<offset_t>::max();
    constexpr segment_offset_t num_empty_segments = uint32_max;
    const segment_offset_t num_segments           = num_empty_segments + cuda::ceil_div(num_items, segment_size);
    CAPTURE(c2h::type_name<offset_t>(), num_items, num_segments);

    c2h::device_vector<key_t> in_keys(num_items);
    c2h::device_vector<key_t> out_keys(num_items);

    // Generate input keys
    constexpr auto max_histo_size = 250;
    const segmented_verification_helper<key_t> verification_helper{max_histo_size};
    verification_helper.prepare_input_data(in_keys);

    auto offsets = cuda::transform_iterator(
      cuda::counting_iterator(std::size_t{0}),
      segment_iterator_t{num_empty_segments, num_segments, segment_size, num_items});

    if constexpr (selected_algorithm == test_algorithm::legacy)
    {
      launch(legacy_sort_launcher_t<cub::SortOrder::Ascending>{},
             thrust::raw_pointer_cast(in_keys.data()),
             thrust::raw_pointer_cast(out_keys.data()),
             static_cast<cuda::std::int64_t>(num_items),
             num_segments,
             offsets,
             offsets + 1);
    }
    else
    {
      stable_sort_keys(
        thrust::raw_pointer_cast(in_keys.data()),
        thrust::raw_pointer_cast(out_keys.data()),
        static_cast<offset_t>(num_items),
        static_cast<segment_offset_t>(num_segments),
        offsets,
        offsets + 1);
    }

    // Verify the keys are sorted correctly
    verification_helper.verify_sorted(out_keys, offsets + num_empty_segments, num_segments - num_empty_segments);
  }
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

CUB_TEST("DeviceSegmentedSort::SortKeys: very large segments",
         "[keys][segmented][sort][device][skip-cs-memcheck][skip-cs-racecheck][skip-cs-initcheck]",
         CUB_LARGE,
         all_offset_types,
         test_algorithms)
try
{
  constexpr auto selected_algorithm = c2h::get<1, TestType>::value;
  INFO("Algorithm: " << (selected_algorithm == test_algorithm::existing ? "public API" : "legacy backend"));

  if constexpr (selected_algorithm == test_algorithm::legacy && !test_host_launch)
  {
    SKIP("A device launch of the public API already sorts with the legacy backend.");
  }
  else
  {
    using key_t                      = cuda::std::uint8_t; // minimize memory footprint to support a wider range of GPUs
    using segment_offset_t           = std::int32_t;
    using offset_t                   = c2h::get<0, TestType>;
    constexpr std::size_t uint32_max = cuda::std::numeric_limits<std::uint32_t>::max();
    constexpr int num_key_seeds      = 1;
    constexpr std::size_t num_items =
      (sizeof(offset_t) == 8) ? uint32_max + (1 << 20) : cuda::std::numeric_limits<offset_t>::max();
    const segment_offset_t num_segments = 2;
    CAPTURE(c2h::type_name<offset_t>(), num_items, num_segments);

    c2h::device_vector<key_t> in_keys(num_items);
    c2h::device_vector<key_t> out_keys(num_items);
    c2h::gen(C2H_SEED(num_key_seeds), in_keys);
    c2h::device_vector<offset_t> offsets(num_segments + 1);
    offsets[0] = 0;
    offsets[1] = static_cast<offset_t>(num_items);
    offsets[2] = static_cast<offset_t>(num_items);

    // Prepare information for later verification
    short_key_verification_helper<key_t> verification_helper{};
    verification_helper.prepare_verification_data(in_keys);

    if constexpr (selected_algorithm == test_algorithm::legacy)
    {
      launch(legacy_sort_launcher_t<cub::SortOrder::Ascending>{},
             thrust::raw_pointer_cast(in_keys.data()),
             thrust::raw_pointer_cast(out_keys.data()),
             static_cast<cuda::std::int64_t>(num_items),
             num_segments,
             thrust::raw_pointer_cast(offsets.data()),
             offsets.cbegin() + 1);
    }
    else
    {
      stable_sort_keys(
        thrust::raw_pointer_cast(in_keys.data()),
        thrust::raw_pointer_cast(out_keys.data()),
        static_cast<offset_t>(num_items),
        static_cast<segment_offset_t>(num_segments),
        thrust::raw_pointer_cast(offsets.data()),
        offsets.cbegin() + 1);
    }

    // Verify the keys are sorted correctly
    verification_helper.verify_sorted(out_keys);
  }
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

// Restates the default policy with another selector type. DeviceSegmentedSort treats it as a custom policy.
template <typename KeyT>
struct restated_default_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::SegmentedSortPolicy
  {
    return cub::detail::segmented_sort::policy_selector_from_types<KeyT, cub::NullType>{}(cc);
  }
};

// The types of a keys-only call select the backend: LRB for keys wider than one byte without a custom policy, the
// legacy backend for 1-byte keys and with a custom policy. Above the partitioning threshold the two backends reserve
// different partition storage, so the temporary storage query of a host call shows which backend the call selected.
CUB_TEST("DeviceSegmentedSort selects the backend from the types of the call",
         "[keys][segmented][sort][device]",
         CUB_SMALL)
{
  using key_t = std::uint32_t;
  STATIC_REQUIRE(cub::detail::segmented_sort::uses_lrb_backend<key_t, cuda::std::execution::env<>>);
  // 1-byte keys stay on the legacy backend.
  STATIC_REQUIRE_FALSE(cub::detail::segmented_sort::uses_lrb_backend<std::uint8_t, cuda::std::execution::env<>>);
  STATIC_REQUIRE_FALSE(cub::detail::segmented_sort::uses_lrb_backend<bool, cuda::std::execution::env<>>);

  constexpr std::int64_t num_items    = 1 << 20;
  constexpr std::int64_t num_segments = 1 << 12;
  // A query does not read the keys or the offsets.
  key_t* const keys  = nullptr;
  int* const offsets = nullptr;

  std::size_t legacy_bytes = 0;
  cub::DoubleBuffer<key_t> key_buffers(keys, keys);
  cub::DoubleBuffer<cub::NullType> value_buffers;
  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_sort::dispatch<cub::SortOrder::Ascending, cub::detail::choose_signed_offset_t<int>>(
      nullptr,
      legacy_bytes,
      key_buffers,
      value_buffers,
      num_items,
      num_segments,
      offsets,
      offsets,
      false,
      cudaStream_t{}));

  std::size_t default_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedSort::SortKeys(
            nullptr, default_bytes, keys, keys, num_items, num_segments, offsets, offsets));
  REQUIRE(default_bytes != legacy_bytes);
#  if TEST_LAUNCH == 0
  // Only a build without CUDA dynamic parallelism can call the host-only LRB dispatch outside the public API.
  std::size_t lrb_bytes = 0;
  cub::detail::segmented_sort_lrb::partition_result lrb_views;
  REQUIRE(cudaSuccess
          == cub::detail::segmented_sort_lrb::dispatch<cub::SortOrder::Ascending>(
            nullptr, lrb_bytes, offsets, offsets, num_segments, num_items, keys, keys, lrb_views));
  REQUIRE(default_bytes == lrb_bytes);
#  endif // TEST_LAUNCH == 0

  std::size_t tuned_bytes = 0;
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedSort::SortKeys(
      nullptr,
      tuned_bytes,
      keys,
      keys,
      num_items,
      num_segments,
      offsets,
      offsets,
      cuda::execution::tune(restated_default_tuning<key_t>{})));
  REQUIRE(tuned_bytes == legacy_bytes);
}

// A host call of the public API sorts keys with the LRB backend in each launch variant of this file. The variant with
// the device launcher builds with CUDA dynamic parallelism. There the LRB dispatch is only in the host branch of the
// API, and the device pass must still instantiate each LRB kernel. The input reaches each of them: 100 segments are
// not partitioned, and 2000 segments have lengths for each GroupMerge kernel and for the radix overflow.
CUB_TEST("DeviceSegmentedSort sorts keys in a host call",
         "[keys][segmented][sort][device]",
         CUB_SMALL,
         c2h::enum_type_list<cub::SortOrder, cub::SortOrder::Ascending, cub::SortOrder::Descending>)
{
  using key_t                 = std::uint32_t;
  constexpr bool is_ascending = c2h::get<0, TestType>::value == cub::SortOrder::Ascending;
  const int num_segments      = GENERATE(100, 2000);

  c2h::host_vector<int> offsets{0};
  for (int segment = 0; segment < num_segments; ++segment)
  {
    const int length = segment % 97 == 0 ? 40000 : segment % 31 == 0 ? 9000 : segment % 7 == 0 ? 700 : segment % 41;
    offsets.push_back(offsets.back() + length);
  }
  const int num_items = offsets.back();
  c2h::device_vector<key_t> keys_in(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(1), keys_in);
  c2h::device_vector<key_t> keys_out(num_items, thrust::no_init);
  const c2h::device_vector<int> d_offsets = offsets;
  const int* const begins                 = thrust::raw_pointer_cast(d_offsets.data());

  const cudaError_t status =
    is_ascending
      ? cub::DeviceSegmentedSort::SortKeys(
          thrust::raw_pointer_cast(keys_in.data()),
          thrust::raw_pointer_cast(keys_out.data()),
          num_items,
          num_segments,
          begins,
          begins + 1)
      : cub::DeviceSegmentedSort::SortKeysDescending(
          thrust::raw_pointer_cast(keys_in.data()),
          thrust::raw_pointer_cast(keys_out.data()),
          num_items,
          num_segments,
          begins,
          begins + 1);
  REQUIRE(status == cudaSuccess);

  c2h::host_vector<key_t> expected(keys_in);
  for (int segment = 0; segment < num_segments; ++segment)
  {
    std::sort(expected.begin() + offsets[segment], expected.begin() + offsets[segment + 1], [](key_t lhs, key_t rhs) {
      return is_ascending ? lhs < rhs : lhs > rhs;
    });
  }
  REQUIRE((c2h::host_vector<key_t>(keys_out) == expected));
}

#endif // TEST_TYPES == 0

#if TEST_TYPES == 0 && TEST_LAUNCH == 0
// More radix digits (2^7) than threads per block (64) in the large-segment radix sort, so each thread tracks multiple
// bins. This exercises the reversal of the bin offsets of descending sorts.
struct multiple_bins_per_thread_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::SegmentedSortPolicy
  {
    return cub::SegmentedSortPolicy{
      cub::SegmentedSortRadixSortPolicy{
        64, 4, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 7},
      cub::SegmentedSortSubWarpMergeSortPolicy{
        64, 32, 1, cub::WARP_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::WARP_STORE_DIRECT},
      cub::SegmentedSortSubWarpMergeSortPolicy{
        64, 4, 1, cub::WARP_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::WARP_STORE_DIRECT},
      1000000};
  }
};

CUB_TEST("DeviceSegmentedSort::SortKeysDescending works with multiple radix bins per thread",
         "[segmented_sort][keys][device]",
         CUB_SMALL)
{
  // a single segment spanning many large-segment tiles, so the multi-pass radix sort is used
  constexpr int num_items = 4096;
  c2h::device_vector<int> keys_in(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), keys_in);
  c2h::device_vector<int> keys_out(num_items, thrust::no_init);
  const c2h::device_vector<int> offsets{0, num_items};

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedSort::SortKeysDescending(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      num_items,
      1,
      thrust::raw_pointer_cast(offsets.data()),
      thrust::raw_pointer_cast(offsets.data()) + 1,
      cuda::execution::tune(multiple_bins_per_thread_tuning{})));

  c2h::host_vector<int> expected(keys_in);
  std::sort(expected.begin(), expected.end(), std::greater<>{});
  REQUIRE(c2h::host_vector<int>(keys_out) == expected);
}
#endif // TEST_TYPES == 0 && TEST_LAUNCH == 0
