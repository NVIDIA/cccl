// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/util_type.cuh>

#include <thrust/scatter.h> // IWYU pragma: keep
#include <thrust/transform.h>

#include <cuda/buffer>
#include <cuda/iterator> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>

#if TEST_KEY_BITS == 32 || TEST_KEY_BITS == 64
#  include <cuda/std/bit>
#  define TEST_FLOAT_DOUBLE_KEY_CASES
#endif // TEST_KEY_BITS == 32 || TEST_KEY_BITS == 64

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

#include "catch2_large_array_sort_helper.cuh"
#include "catch2_radix_sort_helper.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>
#include <c2h/extended_types.h> // IWYU pragma: keep

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortKeys, sort_keys);
DECLARE_LAUNCH_WRAPPER(cub::DeviceRadixSort::SortKeysDescending, sort_keys_descending);

// %PARAM% TEST_KEY_BITS key_bits 8:16:32:64

// TODO:
// - int128
// - uint128

// The unsigned integer for the given byte count should be first:
#if TEST_KEY_BITS == 8
using key_types            = c2h::type_list<cuda::std::uint8_t, cuda::std::int8_t, bool, char>;
using bit_window_key_types = c2h::type_list<cuda::std::uint8_t, cuda::std::int8_t, char>;
#elif TEST_KEY_BITS == 16
// clang-format off
using key_types = c2h::type_list<
    cuda::std::uint16_t
  , cuda::std::int16_t
#if TEST_HALF_T()
  , half_t
#endif // TEST_HALF_T()
#if TEST_BF_T()
  , bfloat16_t
#endif // TEST_BF_T()
  >;
// clang-format on
using bit_window_key_types = c2h::type_list<cuda::std::uint16_t, cuda::std::int16_t>;
#elif TEST_KEY_BITS == 32
using key_types            = c2h::type_list<cuda::std::uint32_t, cuda::std::int32_t, float>;
using bit_window_key_types = c2h::type_list<cuda::std::uint32_t, cuda::std::int32_t>;
using fp_key_types         = c2h::type_list<float>;
#elif TEST_KEY_BITS == 64
using key_types            = c2h::type_list<cuda::std::uint64_t, cuda::std::int64_t, double>;
using bit_window_key_types = c2h::type_list<cuda::std::uint64_t, cuda::std::int64_t>;
using fp_key_types         = c2h::type_list<double>;
#endif

// Used for tests that just need a single type for testing:
using single_key_type = c2h::type_list<c2h::get<0, key_types>>;

// Index types used for NumItemsT testing. cub::detail::ChooseOffsetT only selects 32/64 bit unsigned types:
using num_items_types = c2h::type_list<cuda::std::uint32_t, cuda::std::uint64_t>;

CUB_TEST("DeviceRadixSort::SortKeys: basic testing", "[keys][radix][sort][device]", CUB_SMALL, key_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t = c2h::get<0, TestType>;

  constexpr std::size_t min_num_items = 1 << 5;
  constexpr std::size_t max_num_items = 1 << 20;
  const std::size_t num_items =
    GENERATE_COPY(std::size_t{0}, std::size_t{1}, take(8, random(min_num_items, max_num_items)));

  auto key_buffers   = c2h::gen_buffers<key_t>(stream, C2H_SEED(3), num_items);
  auto& in_keys      = key_buffers.d_items;
  const auto& h_keys = key_buffers.h_items;

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  REQUIRE_THAT_QUIET(out_keys, c2h::Equals(stream, ref_keys));
}

CUB_TEST("DeviceRadixSort::SortKeys: bit windows", "[keys][radix][sort][device]", CUB_SMALL, bit_window_key_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t = c2h::get<0, TestType>;

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));

  constexpr int num_bits = sizeof(key_t) * CHAR_BIT;
  // Explicitly use values<>({}) to workaround bug catchorg/Catch2#2040:
  const int begin_bit = GENERATE_COPY(values<int>({0, num_bits / 3, 3 * num_bits / 4, num_bits}));
  const int end_bit   = GENERATE_COPY(values<int>({0, num_bits / 3, 3 * num_bits / 4, num_bits}));
  if (end_bit < begin_bit || (begin_bit == 0 && end_bit == num_bits))
  {
    // SKIP(); Not available until Catch2 3.3.0
    return;
  }

  auto key_buffers   = c2h::gen_buffers<key_t>(stream, C2H_SEED(1), num_items);
  auto& in_keys      = key_buffers.d_items;
  const auto& h_keys = key_buffers.h_items;

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending, begin_bit, end_bit);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit, end_bit, stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit, end_bit, stream);
  }

  REQUIRE_THAT_QUIET(out_keys, c2h::Equals(stream, ref_keys));
}

#ifdef TEST_FLOAT_DOUBLE_KEY_CASES

CUB_TEST("DeviceRadixSort::SortKeys: negative zero handling", "[keys][radix][sort][device]", CUB_SMALL, fp_key_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t  = c2h::get<0, TestType>;
  using bits_t = typename cub::Traits<key_t>::UnsignedBits;

  constexpr std::size_t num_bits = sizeof(key_t) * CHAR_BIT;
  const key_t positive_zero      = cuda::std::bit_cast<key_t>(bits_t(0));
  const key_t negative_zero      = cuda::std::bit_cast<key_t>(bits_t(1) << (num_bits - 1));

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));
  auto in_keys                        = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), in_keys);

  // Sprinkle some positive and negative zeros randomly throughout the keys:
  {
    const size_t num_indices = num_items / 128;
    auto indices             = c2h::make_device_buffer<std::size_t>(stream, num_indices, cuda::no_init);
    for (int i = 0; i < 2; ++i)
    {
      c2h::gen(C2H_SEED(1), indices, std::size_t{0}, num_items - 1);
      auto begin = cuda::constant_iterator(i == 0 ? positive_zero : negative_zero);
      auto end   = begin + num_indices;
      thrust::scatter(c2h::device_policy.on(stream.get()), begin, end, indices.data(), in_keys.data());
    }
  }

  auto h_keys = c2h::make_host_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, in_keys, h_keys);

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  // Perform a bitwise comparison to ensure that 0 != -0:
  auto actual = c2h::make_host_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, out_keys, actual);
  REQUIRE_THAT_QUIET(actual, detail::BitwiseEqualsRange(ref_keys));
}

CUB_TEST("DeviceRadixSort::SortKeys: NaN handling", "[keys][radix][sort][device]", CUB_SMALL, fp_key_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t    = c2h::get<0, TestType>;
  using limits_t = cuda::std::numeric_limits<key_t>;

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));
  auto in_keys                        = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), in_keys);

  // Sprinkle some NaNs randomly throughout the keys:
  {
    const size_t num_indices = num_items / 128;
    auto indices             = c2h::make_device_buffer<std::size_t>(stream, num_indices, cuda::no_init);
    bool has_nans            = false;
    for (int i = 0; i < 2; ++i)
    {
      const bool supported = i == 0 ? limits_t::has_signaling_NaN : limits_t::has_quiet_NaN;
      const key_t nan_val  = i == 0 ? limits_t::signaling_NaN() : limits_t::quiet_NaN();

      if (supported)
      {
        has_nans = true;
        c2h::gen(C2H_SEED(1), indices, std::size_t{0}, num_items - 1);
        auto begin = cuda::constant_iterator(nan_val);
        auto end   = begin + num_indices;
        thrust::scatter(c2h::device_policy.on(stream.get()), begin, end, indices.data(), in_keys.data());
      }
    }
    if (!has_nans)
    {
      // SKIP(); Not available until Catch2 3.3.0
      return;
    }
  }

  auto h_keys = c2h::make_host_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, in_keys, h_keys);

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  auto actual = c2h::make_host_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, out_keys, actual);
  REQUIRE_THAT_QUIET(actual, detail::NaNEqualsRange(ref_keys));
}

#endif // TEST_FLOAT_DOUBLE_KEY_CASES

CUB_TEST("DeviceRadixSort::SortKeys: entropy reduction", "[keys][radix][sort][device]", CUB_SMALL, single_key_type)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t = c2h::get<0, TestType>;

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));
  auto in_keys                        = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), in_keys);

  // Repeatedly bitwise-and random keys together. This increases the likelihood
  // of duplicate keys.
  const int entropy_reduction = GENERATE(1, 3, 9, 15);
  {
    auto tmp = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);
    for (int i = 0; i < entropy_reduction; ++i)
    {
      c2h::gen(C2H_SEED(1), tmp);
      thrust::transform(
        c2h::device_policy.on(stream.get()),
        in_keys.data(),
        in_keys.data() + in_keys.size(),
        tmp.data(),
        in_keys.data(),
        cuda::std::bit_and<key_t>{});
    }
  }

  auto h_keys = c2h::make_host_buffer<key_t>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, in_keys, h_keys);

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  REQUIRE_THAT_QUIET(out_keys, c2h::Equals(stream, ref_keys));
}

CUB_TEST("DeviceRadixSort::SortKeys: uniform values", "[keys][radix][sort][device]", CUB_SMALL, key_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t = c2h::get<0, TestType>;

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));
  const auto h_keys                   = c2h::make_host_buffer<key_t>(stream, num_items, key_t(4));
  const auto in_keys                  = c2h::make_device_buffer<key_t>(stream, h_keys);

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  REQUIRE_THAT_QUIET(out_keys, c2h::Equals(stream, ref_keys));
}

CUB_TEST(
  "DeviceRadixSort::SortKeys: NumItemsT", "[keys][radix][sort][device]", CUB_SMALL, single_key_type, num_items_types)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t       = c2h::get<0, TestType>;
  using num_items_t = c2h::get<1, TestType>;

  constexpr num_items_t min_num_items = 1 << 5;
  constexpr num_items_t max_num_items = 1 << 20;
  const num_items_t num_items =
    GENERATE_COPY(num_items_t{0}, num_items_t{1}, take(8, random(min_num_items, max_num_items)));

  auto key_buffers   = c2h::gen_buffers<key_t>(stream, C2H_SEED(1), num_items);
  auto& in_keys      = key_buffers.d_items;
  const auto& h_keys = key_buffers.h_items;

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  if (is_descending)
  {
    sort_keys_descending(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }
  else
  {
    sort_keys(in_keys.data(), out_keys.data(), num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);
  }

  REQUIRE_THAT_QUIET(out_keys, c2h::Equals(stream, ref_keys));
}

CUB_TEST("DeviceRadixSort::SortKeys: DoubleBuffer API", "[keys][radix][sort][device]", CUB_SMALL, single_key_type)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t = c2h::get<0, TestType>;

  constexpr std::size_t max_num_items = 1 << 18;
  const std::size_t num_items         = GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)));

  auto key_buffers   = c2h::gen_buffers<key_t>(stream, C2H_SEED(1), num_items);
  auto& in_keys      = key_buffers.d_items;
  const auto& h_keys = key_buffers.h_items;

  const bool is_descending = GENERATE(false, true);

  auto ref_keys = radix_sort_reference(stream, h_keys, is_descending);
  auto out_keys = c2h::make_device_buffer<key_t>(stream, num_items, cuda::no_init);

  cub::DoubleBuffer<key_t> key_buffer(in_keys.data(), out_keys.data());

  double_buffer_sort_t action(is_descending);
  action.initialize();
  launch(action, key_buffer, num_items, begin_bit<key_t>(), end_bit<key_t>(), stream);

  key_buffer.selector = action.selector();
  action.finalize();

  auto& keys = key_buffer.selector == 0 ? in_keys : out_keys;

  REQUIRE_THAT_QUIET(keys, c2h::Equals(stream, ref_keys));
}

template <typename KeyT, typename NumItemsT>
void do_large_offset_test(std::size_t num_items)
{
  const bool is_descending = GENERATE(false, true);

  CAPTURE(num_items, is_descending);

  const std::string allocation_failure_message =
    std::string{"Skipping radix sort test with "} + std::to_string(num_items) + " elements ("
    + std::to_string(num_items * sizeof(KeyT)) + " bytes): insufficient device memory";

  try
  {
    const auto stream = c2h::make_current_device_stream();
    large_array_sort_helper<KeyT> arrays(stream);
    arrays.initialize_for_unstable_key_sort(C2H_SEED(1), num_items, is_descending);

    TIME(c2h::cpu_timer timer);

    double_buffer_sort_t action(is_descending);
    action.initialize();
    const NumItemsT typed_num_items = static_cast<NumItemsT>(num_items);
    auto& keys_buffer               = arrays.key_double_buffer();
    launch(action, keys_buffer, typed_num_items, begin_bit<KeyT>(), end_bit<KeyT>(), stream);

    keys_buffer.selector = action.selector();
    action.finalize();

    TIME(timer.print_elapsed_seconds_and_reset("Device sort"));

    arrays.verify_unstable_key_sort(num_items, is_descending);
  }
  catch (...)
  {
    c2h::skip_if_allocation_failure(allocation_failure_message);
  }
}

CUB_TEST("DeviceRadixSort::SortKeys: 32-bit overflow check",
         "[large][keys][radix][sort][device][skip-cs-synccheck][skip-cs-initcheck][skip-cs-racecheck]",
         CUB_LARGE,
         single_key_type)
{
  using key_t       = c2h::get<0, TestType>;
  using num_items_t = std::uint32_t;

  // Test problem sizes near and at the maximum offset value to ensure that internal calculations
  // do not overflow.
  constexpr std::size_t max_offset    = cuda::std::numeric_limits<num_items_t>::max();
  constexpr std::size_t min_num_items = max_offset - 5;
  constexpr std::size_t max_num_items = max_offset;
  const std::size_t num_items         = GENERATE_COPY(min_num_items, max_num_items);

  do_large_offset_test<key_t, num_items_t>(num_items);
}

CUB_TEST("DeviceRadixSort::SortKeys: Large Offsets",
         "[large][keys][radix][sort][device][skip-cs-synccheck][skip-cs-initcheck][skip-cs-racecheck]",
         CUB_LARGE,
         single_key_type)
{
  using key_t       = c2h::get<0, TestType>;
  using num_items_t = std::uint64_t;

  constexpr std::size_t min_num_items = std::size_t{1} << 32;
  constexpr std::size_t max_num_items = std::size_t{1} << 33;
  const std::size_t num_items         = GENERATE_COPY(take(2, random(min_num_items, max_num_items)));

  do_large_offset_test<key_t, num_items_t>(num_items);
}
