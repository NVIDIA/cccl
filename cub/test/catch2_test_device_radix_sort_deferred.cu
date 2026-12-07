// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"
// above header needs to be included first

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

#include <thrust/detail/raw_pointer_cast.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>

#include <cuda/argument>
#include <cuda/execution>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "catch2_large_array_sort_helper.cuh"
#include "catch2_radix_sort_helper.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/generators.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortKeys, sort_keys);
DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortKeysDescending, sort_keys_descending);
DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortPairs, sort_pairs);
DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortPairsDescending, sort_pairs_descending);

// Small onesweep tiles make small inputs use many thread blocks. The test_ prefix prevents MSVC warning C4459: a
// global must not have the same name as a local variable of the dispatch.
constexpr int test_threads_per_block = 128;
constexpr int test_items_per_thread  = 4;
constexpr int tile_items             = test_threads_per_block * test_items_per_thread;

template <typename KeyT, typename ValueT = cub::NullType>
struct small_tile_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const
    -> cub::RadixSortPolicy
  {
    auto policy = cub::detail::radix_sort::policy_selector_from_types<KeyT, ValueT, std::uint32_t, true>{}(cc);
    policy.onesweep.threads_per_block = test_threads_per_block;
    policy.onesweep.items_per_thread  = test_items_per_thread;
    return policy;
  }
};

// The upper bound selects the single-tile kernel or the onesweep kernels
constexpr int single_tile_max_num_items = 200;
constexpr int onesweep_max_num_items    = (100 * tile_items) + 13;

// Only onesweep supports a deferred number of items, so the default policy must select it on all architectures and for
// all key sizes. Before SM75, the default for an immediate number of small keys is the multi-pass algorithm.
using deferred_byte_policy_selector =
  cub::detail::radix_sort::policy_selector_from_types<std::uint8_t, cub::NullType, std::uint32_t, true>;
using immediate_int_policy_selector =
  cub::detail::radix_sort::policy_selector_from_types<std::int32_t, cub::NullType, std::uint32_t>;
using deferred_int_policy_selector =
  cub::detail::radix_sort::policy_selector_from_types<std::int32_t, cub::NullType, std::uint32_t, true>;
static_assert(deferred_byte_policy_selector{}(cuda::compute_capability{7, 0}).algorithm
              == cub::RadixSortAlgorithm::onesweep);
static_assert(deferred_byte_policy_selector{}(cuda::compute_capability{12, 0}).algorithm
              == cub::RadixSortAlgorithm::onesweep);

// The default policy for a deferred number of items has one more difference: the number of resident blocks per SM that
// it requests for the onesweep kernel. The kernel then has the same occupancy as for an immediate number of items.
[[nodiscard]] constexpr bool only_differs_in_min_blocks_per_sm(
  cub::RadixSortPolicy deferred_policy, const cub::RadixSortPolicy& immediate_policy, int min_blocks_per_sm)
{
  if (deferred_policy.onesweep.min_blocks_per_sm != min_blocks_per_sm)
  {
    return false;
  }
  deferred_policy.onesweep.min_blocks_per_sm = immediate_policy.onesweep.min_blocks_per_sm;
  return deferred_policy == immediate_policy;
}
static_assert(immediate_int_policy_selector{}(cuda::compute_capability{12, 0}).onesweep.min_blocks_per_sm == 0);
static_assert(only_differs_in_min_blocks_per_sm(
  deferred_int_policy_selector{}(cuda::compute_capability{12, 0}),
  immediate_int_policy_selector{}(cuda::compute_capability{12, 0}),
  3));
// An architecture without a measured value requests none
static_assert(only_differs_in_min_blocks_per_sm(
  deferred_int_policy_selector{}(cuda::compute_capability{8, 0}),
  immediate_int_policy_selector{}(cuda::compute_capability{8, 0}),
  0));
// A 4-byte custom key type requests no minimum occupancy so complex decomposers do not spill
struct custom_key_4b
{
  std::uint32_t key;
};
using immediate_custom_4b_policy_selector =
  cub::detail::radix_sort::policy_selector_from_types<custom_key_4b, cub::NullType, std::uint32_t>;
using deferred_custom_4b_policy_selector =
  cub::detail::radix_sort::policy_selector_from_types<custom_key_4b, cub::NullType, std::uint32_t, true>;
static_assert(only_differs_in_min_blocks_per_sm(
  deferred_custom_4b_policy_selector{}(cuda::compute_capability{12, 0}),
  immediate_custom_4b_policy_selector{}(cuda::compute_capability{12, 0}),
  0));

using key_types   = c2h::type_list<std::uint8_t, std::int32_t, double>;
using count_types = c2h::type_list<std::int32_t, std::uint32_t, std::int64_t, std::uint64_t>;

CUB_TEST("DeviceRadixSort::SortKeys sorts a deferred number of keys",
         "[keys][radix][sort][device][deferred]",
         CUB_SMALL,
         key_types)
{
  using key_t = c2h::get<0, TestType>;

  const bool is_descending = GENERATE(false, true);
  const int max_num_items  = GENERATE(single_tile_max_num_items, onesweep_max_num_items);
  const int num_items      = GENERATE_COPY(filter(
    [=](int n) {
      return n <= max_num_items;
    },
    values({0, 1, tile_items - 1, tile_items, tile_items + 1, max_num_items / 3, max_num_items - 1, max_num_items})));
  CAPTURE(c2h::type_name<key_t>(), is_descending, max_num_items, num_items);

  c2h::device_vector<key_t> in_keys(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(max_num_items, key_t{42});
  c2h::gen(C2H_SEED(2), in_keys);
  const c2h::host_vector<key_t> h_in_keys = in_keys;
  const auto ref_keys =
    radix_sort_reference(c2h::device_vector<key_t>(in_keys.begin(), in_keys.begin() + num_items), is_descending);

  c2h::device_vector<int> d_num_items(1, num_items);
  const auto deferred_num_items =
    cuda::args::deferred{thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds(0, max_num_items)};
  const auto env = cuda::execution::tune(small_tile_policy_selector<key_t>{});

  if (is_descending)
  {
    sort_keys_descending(
      thrust::raw_pointer_cast(in_keys.data()),
      thrust::raw_pointer_cast(out_keys.data()),
      deferred_num_items,
      begin_bit<key_t>(),
      end_bit<key_t>(),
      env);
  }
  else
  {
    sort_keys(thrust::raw_pointer_cast(in_keys.data()),
              thrust::raw_pointer_cast(out_keys.data()),
              deferred_num_items,
              begin_bit<key_t>(),
              end_bit<key_t>(),
              env);
  }

  const c2h::host_vector<key_t> h_out_keys = out_keys;
  REQUIRE(std::equal(ref_keys.begin(), ref_keys.end(), h_out_keys.begin()));

  // The sort does not write output items after the number of items
  REQUIRE(std::all_of(h_out_keys.begin() + num_items, h_out_keys.end(), [](key_t key) {
    return key == key_t{42};
  }));
  REQUIRE(h_in_keys == in_keys);
}

CUB_TEST("DeviceRadixSort updates DoubleBuffer selectors for the upper bound of a deferred number of items",
         "[radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t   = std::uint32_t;
  using value_t = std::uint64_t;

  // On all architectures, the default policy sorts the larger upper bound with more than one onesweep block
  const int max_num_items  = GENERATE(single_tile_max_num_items, 300'000);
  const int num_items      = GENERATE_COPY(0, 1, max_num_items / 3, max_num_items);
  const bool is_descending = GENERATE(false, true);
  const bool with_values   = GENERATE(false, true);
  CAPTURE(max_num_items, num_items, is_descending, with_values);

  c2h::device_vector<key_t> in_keys(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(max_num_items, key_t{42});
  c2h::device_vector<value_t> in_values(max_num_items, thrust::no_init);
  c2h::device_vector<value_t> out_values(max_num_items, value_t{42});
  c2h::gen(C2H_SEED(2), in_keys);
  thrust::sequence(c2h::device_policy, in_values.begin(), in_values.end());
  const c2h::host_vector<key_t> h_in_keys = in_keys;
  const auto ref                          = radix_sort_reference(
    c2h::device_vector<key_t>(in_keys.begin(), in_keys.begin() + num_items),
    c2h::device_vector<value_t>(in_values.begin(), in_values.begin() + num_items),
    is_descending);

  c2h::device_vector<int> d_num_items(1, num_items);
  const auto deferred_num_items =
    cuda::args::deferred{thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds(0, max_num_items)};

  // Sorts the first num_items items of the buffers. Returns the selector of the sorted buffers.
  const auto sort = [&](auto num_items_arg) {
    const cub::DoubleBuffer<key_t> key_buffer(
      thrust::raw_pointer_cast(in_keys.data()), thrust::raw_pointer_cast(out_keys.data()));
    const cub::DoubleBuffer<value_t> value_buffer(
      thrust::raw_pointer_cast(in_values.data()), thrust::raw_pointer_cast(out_values.data()));
    double_buffer_sort_t action(is_descending);
    action.initialize();
    if (with_values)
    {
      launch(action, key_buffer, value_buffer, num_items_arg, begin_bit<key_t>(), end_bit<key_t>());
    }
    else
    {
      launch(action, key_buffer, num_items_arg, begin_bit<key_t>(), end_bit<key_t>());
    }
    const int selector = action.selector();
    action.finalize();
    return selector;
  };

  const int selector = sort(deferred_num_items);

  const c2h::host_vector<key_t> h_sorted_keys = selector == 0 ? in_keys : out_keys;
  REQUIRE(std::equal(ref.first.begin(), ref.first.end(), h_sorted_keys.begin()));
  if (with_values)
  {
    const c2h::host_vector<value_t> h_sorted_values = selector == 0 ? in_values : out_values;
    REQUIRE(std::equal(ref.second.begin(), ref.second.end(), h_sorted_values.begin()));
  }

  // The sort only uses the first num_items items of the two buffers
  const c2h::host_vector<key_t> h_in_keys_after  = in_keys;
  const c2h::host_vector<key_t> h_out_keys_after = out_keys;
  REQUIRE(std::equal(h_in_keys.begin() + num_items, h_in_keys.end(), h_in_keys_after.begin() + num_items));
  REQUIRE(std::all_of(h_out_keys_after.begin() + num_items, h_out_keys_after.end(), [](key_t key) {
    return key == key_t{42};
  }));

  // The host sets the selector as for an immediate number of items that is equal to the upper bound
  REQUIRE(selector == sort(max_num_items));
}

CUB_TEST("DeviceRadixSort::SortPairs stably sorts a deferred number of pairs and preserves the input",
         "[pairs][radix][sort][device][deferred]",
         CUB_SMALL,
         count_types)
{
  using key_t       = std::uint32_t;
  using value_t     = std::uint32_t;
  using num_items_t = c2h::get<0, TestType>;

  constexpr num_items_t max_num_items = (60 * tile_items) + 7;
  const bool is_descending            = GENERATE(false, true);
  const num_items_t num_items =
    GENERATE_COPY(values<num_items_t>({0, 1, tile_items + 1, max_num_items - 1, max_num_items}));
  // A sort of a small number of bits gives many equal keys. With no bits to sort, the sort only copies the input.
  const int end_bit   = GENERATE(0, 7, 32);
  const int begin_bit = end_bit == 0 ? 0 : 3;
  CAPTURE(c2h::type_name<num_items_t>(), is_descending, num_items, begin_bit, end_bit);

  c2h::device_vector<key_t> in_keys(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(max_num_items, key_t{42});
  c2h::device_vector<value_t> in_values(max_num_items, thrust::no_init);
  c2h::device_vector<value_t> out_values(max_num_items, value_t{42});
  c2h::gen(C2H_SEED(2), in_keys);
  thrust::sequence(c2h::device_policy, in_values.begin(), in_values.end());
  const c2h::host_vector<key_t> h_in_keys     = in_keys;
  const c2h::host_vector<value_t> h_in_values = in_values;
  const auto ref                              = radix_sort_reference(
    c2h::device_vector<key_t>(in_keys.begin(), in_keys.begin() + num_items),
    c2h::device_vector<value_t>(in_values.begin(), in_values.begin() + num_items),
    is_descending,
    begin_bit,
    end_bit);

  c2h::device_vector<num_items_t> d_num_items(1, num_items);
  const auto deferred_num_items = cuda::args::deferred{
    thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds<num_items_t{0}, max_num_items>()};
  const auto env = cuda::execution::tune(small_tile_policy_selector<key_t, value_t>{});

  if (is_descending)
  {
    sort_pairs_descending(
      thrust::raw_pointer_cast(in_keys.data()),
      thrust::raw_pointer_cast(out_keys.data()),
      thrust::raw_pointer_cast(in_values.data()),
      thrust::raw_pointer_cast(out_values.data()),
      deferred_num_items,
      begin_bit,
      end_bit,
      env);
  }
  else
  {
    sort_pairs(
      thrust::raw_pointer_cast(in_keys.data()),
      thrust::raw_pointer_cast(out_keys.data()),
      thrust::raw_pointer_cast(in_values.data()),
      thrust::raw_pointer_cast(out_values.data()),
      deferred_num_items,
      begin_bit,
      end_bit,
      env);
  }

  const c2h::host_vector<key_t> h_out_keys     = out_keys;
  const c2h::host_vector<value_t> h_out_values = out_values;
  REQUIRE(std::equal(ref.first.begin(), ref.first.end(), h_out_keys.begin()));
  REQUIRE(std::equal(ref.second.begin(), ref.second.end(), h_out_values.begin()));

  // The sort does not write output items after the number of items
  REQUIRE(std::all_of(h_out_keys.begin() + num_items, h_out_keys.end(), [](key_t key) {
    return key == key_t{42};
  }));
  REQUIRE(std::all_of(h_out_values.begin() + num_items, h_out_values.end(), [](value_t value) {
    return value == value_t{42};
  }));

  REQUIRE(h_in_keys == in_keys);
  REQUIRE(h_in_values == in_values);
}

CUB_TEST("DeviceRadixSort::SortKeys accepts deferred span and fancy-iterator sources",
         "[keys][radix][sort][device][deferred]",
         CUB_SMALL,
         count_types)
{
  using key_t       = std::uint32_t;
  using num_items_t = c2h::get<0, TestType>;

  constexpr num_items_t max_num_items = 40 * tile_items;
  constexpr num_items_t num_items     = max_num_items - (3 * tile_items) - 1;

  c2h::device_vector<key_t> in_keys(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(max_num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), in_keys);
  const auto ref_keys =
    radix_sort_reference(c2h::device_vector<key_t>(in_keys.begin(), in_keys.begin() + num_items), false);

  c2h::device_vector<num_items_t> d_num_items(1, num_items);
  const num_items_t* const d_num_items_ptr = thrust::raw_pointer_cast(d_num_items.data());

  const auto test_source = [&](auto source) {
    const auto deferred_num_items = cuda::args::deferred{source, cuda::args::bounds(num_items_t{0}, max_num_items)};
    // Reset the output. Without this, a sort that writes nothing passes with the result of the previous source.
    thrust::fill(c2h::device_policy, out_keys.begin(), out_keys.end(), key_t{42});
    sort_keys(thrust::raw_pointer_cast(in_keys.data()),
              thrust::raw_pointer_cast(out_keys.data()),
              deferred_num_items,
              begin_bit<key_t>(),
              end_bit<key_t>(),
              cuda::execution::tune(small_tile_policy_selector<key_t>{}));
    const c2h::host_vector<key_t> h_out_keys = out_keys;
    REQUIRE(std::equal(ref_keys.begin(), ref_keys.end(), h_out_keys.begin()));
  };
  test_source(d_num_items_ptr);
  test_source(cuda::std::span<const num_items_t, 1>{d_num_items_ptr, 1});
  test_source(cuda::transform_iterator{d_num_items_ptr, cuda::std::identity{}});
}

CUB_TEST("DeviceRadixSort::SortKeys sorts a deferred number of keys across portions",
         "[large][keys][radix][sort][device][deferred][skip-cs-synccheck][skip-cs-initcheck][skip-cs-racecheck]",
         CUB_LARGE)
{
  using key_t       = std::uint8_t;
  using num_items_t = std::uint64_t;

  // Onesweep sorts portions of less than 2^28 items. The first portion is full, the second portion is partially full,
  // and all blocks of the third portion are surplus.
  constexpr num_items_t max_portion_num_items = num_items_t{1} << 28;
  constexpr num_items_t max_num_items         = (3 * max_portion_num_items) - 4096;
  constexpr num_items_t num_items             = max_portion_num_items + 123'456;
  const bool is_descending                    = GENERATE(false, true);
  CAPTURE(is_descending);

  try
  {
    large_array_sort_helper<key_t> arrays;
    arrays.initialize_for_unstable_key_sort(C2H_SEED(1), num_items, is_descending);

    c2h::device_vector<num_items_t> d_num_items(1, num_items);
    const auto deferred_num_items = cuda::args::deferred{
      thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds(num_items_t{0}, max_num_items)};

    double_buffer_sort_t action(is_descending);
    action.initialize();
    launch(action, arrays.keys_buffer, deferred_num_items, begin_bit<key_t>(), end_bit<key_t>());
    arrays.keys_buffer.selector = action.selector();
    action.finalize();

    auto& sorted_keys = arrays.keys_buffer.selector == 0 ? arrays.keys_in : arrays.keys_out;
    arrays.verify_unstable_key_sort(num_items, is_descending, sorted_keys);
  }
  catch (...)
  {
    c2h::skip_if_allocation_failure("Skipping deferred radix sort test across portions: insufficient device memory");
  }
}

CUB_TEST("DeviceRadixSort::SortKeys copies a deferred number of keys at the 32-bit limit",
         "[large][keys][radix][sort][device][deferred][skip-cs-synccheck][skip-cs-initcheck][skip-cs-racecheck]",
         CUB_LARGE)
{
  using key_t       = std::uint8_t;
  using num_items_t = std::uint32_t;

  // With no bits to sort, a sort that keeps its input copies the input to the output. The index of the copy must not
  // wrap around at the largest number of items.
  constexpr num_items_t num_items = cuda::std::numeric_limits<num_items_t>::max();

  try
  {
    c2h::device_vector<key_t> in_keys(num_items, thrust::no_init);
    c2h::device_vector<key_t> out_keys(num_items, key_t{42});
    thrust::sequence(c2h::device_policy, in_keys.begin(), in_keys.end());

    c2h::device_vector<num_items_t> d_num_items(1, num_items);
    const auto deferred_num_items = cuda::args::deferred{
      thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds<num_items_t{0}, num_items>()};

    sort_keys(
      thrust::raw_pointer_cast(in_keys.data()), thrust::raw_pointer_cast(out_keys.data()), deferred_num_items, 0, 0);

    REQUIRE(thrust::equal(c2h::device_policy, in_keys.begin(), in_keys.end(), out_keys.begin()));
  }
  catch (...)
  {
    c2h::skip_if_allocation_failure("Skipping deferred radix sort test at the 32-bit limit: insufficient device "
                                    "memory");
  }
}

#if TEST_LAUNCH == 0

CUB_TEST("DeviceRadixSort sizes its temporary storage for the upper bound of a deferred number of items",
         "[radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t   = std::uint32_t;
  using value_t = std::uint64_t;

  const int max_num_items = GENERATE(0, single_tile_max_num_items, onesweep_max_num_items, 1 << 29);
  const int end_bit       = GENERATE(0, 7, 32);
  CAPTURE(max_num_items, end_bit);

  // A temporary storage size query reads neither the items nor the number of items
  const auto deferred_num_items =
    cuda::args::deferred{static_cast<const int*>(nullptr), cuda::args::bounds(0, max_num_items)};
  key_t* const d_keys     = nullptr;
  value_t* const d_values = nullptr;
  cub::DoubleBuffer<key_t> key_buffer;
  cub::DoubleBuffer<value_t> value_buffer;

  std::size_t deferred_bytes{};
  std::size_t immediate_bytes{};
  REQUIRE(
    cudaSuccess == cub::DeviceRadixSort::SortKeys(nullptr, deferred_bytes, key_buffer, deferred_num_items, 0, end_bit));
  REQUIRE(
    cudaSuccess == cub::DeviceRadixSort::SortKeys(nullptr, immediate_bytes, key_buffer, max_num_items, 0, end_bit));
  REQUIRE(deferred_bytes == immediate_bytes);
  REQUIRE(key_buffer.selector == 0);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            nullptr, deferred_bytes, key_buffer, value_buffer, deferred_num_items, 0, end_bit));
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            nullptr, immediate_bytes, key_buffer, value_buffer, max_num_items, 0, end_bit));
  REQUIRE(deferred_bytes == immediate_bytes);

  // A sort that keeps its input also stores the items between passes
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            nullptr, deferred_bytes, d_keys, d_keys, d_values, d_values, deferred_num_items, 0, end_bit));
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            nullptr, immediate_bytes, d_keys, d_keys, d_values, d_values, max_num_items, 0, end_bit));
  REQUIRE(deferred_bytes == immediate_bytes);
}

CUB_TEST("DeviceRadixSort rejects an upper bound whose temporary storage size cannot be represented",
         "[radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t       = std::uint32_t;
  using num_items_t = std::uint64_t;

  // A sort that keeps its input stores the keys between passes. This uses four bytes per key.
  const num_items_t max_num_items = GENERATE(num_items_t{1} << 62, cuda::std::numeric_limits<num_items_t>::max());
  CAPTURE(max_num_items);

  const auto deferred_num_items =
    cuda::args::deferred{static_cast<const num_items_t*>(nullptr), cuda::args::bounds(num_items_t{0}, max_num_items)};
  key_t* const d_keys = nullptr;

  std::size_t temp_storage_bytes{};
  REQUIRE(cudaErrorInvalidValue
          == cub::DeviceRadixSort::SortKeys(nullptr, temp_storage_bytes, d_keys, d_keys, deferred_num_items));
}

CUB_TEST("DeviceRadixSort with a deferred number of items replays in a graph with changing numbers of items",
         "[keys][radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t = std::uint32_t;

  constexpr int max_num_items = (50 * tile_items) + 37;
  constexpr int begin_bit     = 0;
  constexpr int end_bit       = 24;
  const bool preserve_input   = GENERATE(false, true);
  CAPTURE(preserve_input);

  c2h::device_vector<key_t> in_keys(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(max_num_items, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_keys);
  const c2h::host_vector<key_t> h_in_keys = in_keys;
  c2h::device_vector<int> d_num_items(1, 0);
  cub::DoubleBuffer<key_t> key_buffer(
    thrust::raw_pointer_cast(in_keys.data()), thrust::raw_pointer_cast(out_keys.data()));

  const cuda::stream stream = c2h::make_current_device_stream();
  const auto deferred_num_items =
    cuda::args::deferred{thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds<0, max_num_items>()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(small_tile_policy_selector<key_t>{})};
  const auto sort = [&](void* d_temp_storage, std::size_t& temp_storage_bytes) {
    return preserve_input
           ? cub::DeviceRadixSort::SortKeysDescending(
               d_temp_storage,
               temp_storage_bytes,
               thrust::raw_pointer_cast(in_keys.data()),
               thrust::raw_pointer_cast(out_keys.data()),
               deferred_num_items,
               begin_bit,
               end_bit,
               env)
           : cub::DeviceRadixSort::SortKeysDescending(
               d_temp_storage, temp_storage_bytes, key_buffer, deferred_num_items, begin_bit, end_bit, env);
  };

  std::size_t temp_storage_bytes{};
  REQUIRE(cudaSuccess == sort(nullptr, temp_storage_bytes));
  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
  REQUIRE(cudaSuccess == sort(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes));
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));
  cudaGraphExec_t graph_exec{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // The graph capture sets the selector. The selector does not depend on the number of items.
  const auto& sorted_keys = preserve_input || key_buffer.selector == 1 ? out_keys : in_keys;

  for (const int num_items : {max_num_items, 0, 1, (3 * tile_items) + 7, max_num_items, 0})
  {
    CAPTURE(num_items);
    // Reset the two buffers. Without this, a replay passes with the result of the previous number of items.
    in_keys = h_in_keys;
    thrust::fill(c2h::device_policy, out_keys.begin(), out_keys.end(), key_t{42});
    d_num_items[0] = num_items;
    REQUIRE(cudaSuccess == cudaGraphLaunch(graph_exec, stream.get()));
    stream.sync();

    const auto ref_keys = radix_sort_reference(
      c2h::device_vector<key_t>(h_in_keys.begin(), h_in_keys.begin() + num_items), true, begin_bit, end_bit);
    const c2h::host_vector<key_t> h_sorted_keys = sorted_keys;
    REQUIRE(std::equal(ref_keys.begin(), ref_keys.end(), h_sorted_keys.begin()));

    // The sort neither reads nor writes items after the number of items. Without items, the buffers do not change.
    const c2h::host_vector<key_t> h_in_keys_after  = in_keys;
    const c2h::host_vector<key_t> h_out_keys_after = out_keys;
    REQUIRE(std::equal(h_in_keys.begin() + num_items, h_in_keys.end(), h_in_keys_after.begin() + num_items));
    REQUIRE(std::all_of(h_out_keys_after.begin() + num_items, h_out_keys_after.end(), [](key_t key) {
      return key == key_t{42};
    }));
    if (preserve_input)
    {
      REQUIRE(h_in_keys == in_keys);
    }
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(graph_exec));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}

struct is_multiple_of_three
{
  _CCCL_HOST_DEVICE_API bool operator()(std::uint32_t value) const
  {
    return value % 3 == 0;
  }
};

CUB_TEST("DeviceRadixSort::SortKeys consumes a count produced by DeviceSelect::If",
         "[keys][radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t = std::uint32_t;

  constexpr int max_num_items = 40'000;
  c2h::device_vector<key_t> input(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> selected(max_num_items, thrust::no_init);
  c2h::device_vector<key_t> sorted(max_num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), input);
  c2h::device_vector<int> d_num_selected(1, -1);

  const c2h::host_vector<key_t> h_input = input;
  c2h::host_vector<key_t> h_selected(max_num_items);
  h_selected.erase(std::copy_if(h_input.begin(), h_input.end(), h_selected.begin(), is_multiple_of_three{}),
                   h_selected.end());
  const auto ref_keys = radix_sort_reference(c2h::device_vector<key_t>(h_selected), false);

  // The selection and the sort use the same stream, so the sort reads the count after the selection writes it
  const cuda::stream stream     = c2h::make_current_device_stream();
  const auto env                = cuda::std::execution::env{cuda::stream_ref{stream}};
  int* const d_num_selected_ptr = thrust::raw_pointer_cast(d_num_selected.data());
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      thrust::raw_pointer_cast(input.data()),
      thrust::raw_pointer_cast(selected.data()),
      d_num_selected_ptr,
      max_num_items,
      is_multiple_of_three{},
      env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      thrust::raw_pointer_cast(selected.data()),
      thrust::raw_pointer_cast(sorted.data()),
      cuda::args::deferred{d_num_selected_ptr, cuda::args::bounds(0, max_num_items)},
      begin_bit<key_t>(),
      end_bit<key_t>(),
      env));
  stream.sync();

  const c2h::host_vector<key_t> h_sorted = sorted;
  REQUIRE(std::equal(ref_keys.begin(), ref_keys.end(), h_sorted.begin()));
}

struct custom_key_decomposer_t
{
  template <template <typename> class... Policies>
  _CCCL_HOST_DEVICE_API cuda::std::tuple<std::size_t&> operator()(c2h::custom_type_t<Policies...>& key) const
  {
    return {key.key};
  }
};

CUB_TEST("DeviceRadixSort decomposer and environment overloads accept a deferred number of items",
         "[radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t = c2h::custom_type_t<c2h::equal_comparable_t>;
  // nvcc 12.0 emits DoubleBuffer<std::uint32_t> as DoubleBuffer<key_t>, which the tests above use. key_t is a different
  // type here, so the values must not be 32-bit integers.
  using value_t = std::uint64_t;

  constexpr int max_num_items = 30 * tile_items;
  constexpr int num_items     = max_num_items - tile_items - 3;
  const bool is_descending    = GENERATE(false, true);
  const bool preserve_input   = GENERATE(false, true);
  const bool with_values      = GENERATE(false, true);
  CAPTURE(is_descending, preserve_input, with_values);

  c2h::device_vector<key_t> in_keys(max_num_items);
  c2h::device_vector<key_t> out_keys(max_num_items);
  c2h::device_vector<value_t> in_values(max_num_items, thrust::no_init);
  c2h::device_vector<value_t> out_values(max_num_items, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_keys);
  thrust::sequence(c2h::device_policy, in_values.begin(), in_values.end());

  const c2h::host_vector<key_t> h_in_keys = in_keys;
  c2h::host_vector<value_t> ref_values(num_items);
  thrust::sequence(ref_values.begin(), ref_values.end());
  std::stable_sort(ref_values.begin(), ref_values.end(), [&](value_t lhs, value_t rhs) {
    return is_descending ? h_in_keys[lhs].key > h_in_keys[rhs].key : h_in_keys[lhs].key < h_in_keys[rhs].key;
  });

  c2h::device_vector<int> d_num_items(1, num_items);
  const auto deferred_num_items =
    cuda::args::deferred{thrust::raw_pointer_cast(d_num_items.data()), cuda::args::bounds<0, max_num_items>()};
  const auto env = cuda::execution::tune(small_tile_policy_selector<key_t, value_t>{});
  const custom_key_decomposer_t decomposer{};

  key_t* const d_in_keys      = thrust::raw_pointer_cast(in_keys.data());
  key_t* const d_out_keys     = thrust::raw_pointer_cast(out_keys.data());
  value_t* const d_in_values  = thrust::raw_pointer_cast(in_values.data());
  value_t* const d_out_values = thrust::raw_pointer_cast(out_values.data());
  cub::DoubleBuffer<key_t> key_buffer(d_in_keys, d_out_keys);
  cub::DoubleBuffer<value_t> value_buffer(d_in_values, d_out_values);

  cudaError_t error = cudaErrorUnknown;
  if (preserve_input && with_values)
  {
    error = is_descending
            ? cub::DeviceRadixSort::SortPairsDescending(
                d_in_keys, d_out_keys, d_in_values, d_out_values, deferred_num_items, decomposer, env)
            : cub::DeviceRadixSort::SortPairs(
                d_in_keys, d_out_keys, d_in_values, d_out_values, deferred_num_items, decomposer, env);
  }
  else if (preserve_input)
  {
    error = is_descending
            ? cub::DeviceRadixSort::SortKeysDescending(d_in_keys, d_out_keys, deferred_num_items, decomposer, env)
            : cub::DeviceRadixSort::SortKeys(d_in_keys, d_out_keys, deferred_num_items, decomposer, env);
  }
  else if (with_values)
  {
    error = is_descending
            ? cub::DeviceRadixSort::SortPairsDescending(key_buffer, value_buffer, deferred_num_items, decomposer, env)
            : cub::DeviceRadixSort::SortPairs(key_buffer, value_buffer, deferred_num_items, decomposer, env);
  }
  else
  {
    error = is_descending ? cub::DeviceRadixSort::SortKeysDescending(key_buffer, deferred_num_items, decomposer, env)
                          : cub::DeviceRadixSort::SortKeys(key_buffer, deferred_num_items, decomposer, env);
  }
  REQUIRE(cudaSuccess == error);

  c2h::host_vector<key_t> ref_keys(num_items);
  thrust::gather(ref_values.begin(), ref_values.end(), h_in_keys.begin(), ref_keys.begin());
  const c2h::host_vector<key_t> h_sorted_keys = preserve_input || key_buffer.selector == 1 ? out_keys : in_keys;
  REQUIRE(std::equal(ref_keys.begin(), ref_keys.end(), h_sorted_keys.begin()));
  if (with_values)
  {
    const c2h::host_vector<value_t> h_sorted_values =
      preserve_input || value_buffer.selector == 1 ? out_values : in_values;
    REQUIRE(std::equal(ref_values.begin(), ref_values.end(), h_sorted_values.begin()));
  }
  if (preserve_input)
  {
    REQUIRE(h_in_keys == in_keys);
  }
}

CUB_TEST("DeviceRadixSort environment overloads accept immediate and constant count wrappers",
         "[keys][radix][sort][device][deferred]",
         CUB_SMALL)
{
  using key_t             = std::uint32_t;
  constexpr int num_items = 3 * tile_items + 5;

  c2h::device_vector<key_t> in_keys(num_items, thrust::no_init);
  c2h::device_vector<key_t> out_keys(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(3), in_keys);
  const auto ref_keys = radix_sort_reference(in_keys, false);

  const auto env   = cuda::execution::tune(small_tile_policy_selector<key_t>{});
  const auto check = [&](auto count_arg) {
    thrust::fill(c2h::device_policy, out_keys.begin(), out_keys.end(), key_t{42});
    REQUIRE(cudaSuccess
            == cub::DeviceRadixSort::SortKeys(
              thrust::raw_pointer_cast(in_keys.data()),
              thrust::raw_pointer_cast(out_keys.data()),
              count_arg,
              begin_bit<key_t>(),
              end_bit<key_t>(),
              env));
    REQUIRE(ref_keys == out_keys);
  };
  check(cuda::args::immediate{num_items});
  check(cuda::args::constant<num_items>{});
}

#endif // TEST_LAUNCH == 0
