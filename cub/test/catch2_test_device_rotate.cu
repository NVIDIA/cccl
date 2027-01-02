// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_rotate.cuh>

#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/memory.h>
#include <thrust/sequence.h>

#include <cuda/__cccl_config>
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/iterator>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <numeric>
#include <vector>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/device_policy.h>
#include <c2h/test_util_vec.h> // IWYU pragma: keep
#include <c2h/vector.h>
#include <c2h/vector_generators.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceRotate::Rotate, rotate);

// Rotates random items on the device and compares against std::rotate
template <typename T>
void test_rotate(std::int64_t num_items, std::int64_t middle)
{
  CAPTURE(c2h::type_name<T>(), num_items, middle);

  c2h::device_vector<T> d_data(num_items, thrust::default_init);
  c2h::gen(C2H_SEED(1), d_data);

  c2h::host_vector<T> h_reference = d_data;
  std::rotate(h_reference.begin(), h_reference.begin() + middle, h_reference.end());

  rotate(thrust::raw_pointer_cast(d_data.data()), num_items, middle);

  const c2h::host_vector<T> h_result(d_data); // copy outside REQUIRE() to propagate a potential bad_alloc
  REQUIRE(h_reference == h_result);
}

// Rotation distances that are interesting for a sequence of the given size, without duplicates
std::vector<std::int64_t> interesting_middles(std::int64_t num_items)
{
  std::vector<std::int64_t> middles{
    0, // nothing to do
    1, // smallest left rotation
    2,
    3,
    15,
    16, // a multiple of the 16 bytes that memory is transferred in
    17,
    255,
    256, // a multiple of a thread block
    257,
    num_items / 3,
    (num_items / 2) - 1,
    num_items / 2, // swaps both halves
    (num_items / 2) + 1,
    num_items * 618 / 1000, // close to the golden ratio, the worst case for Euclid-style decompositions
    num_items - 257,
    num_items - 256,
    num_items - 16,
    num_items - 2,
    num_items - 1, // smallest right rotation
    num_items}; // nothing to do
  middles.erase(std::remove_if(middles.begin(),
                               middles.end(),
                               [&](std::int64_t middle) {
                                 return middle < 0 || middle > num_items;
                               }),
                middles.end());
  std::sort(middles.begin(), middles.end());
  middles.erase(std::unique(middles.begin(), middles.end()), middles.end());
  return middles;
}

using value_types =
  c2h::type_list<std::uint8_t,
                 std::int16_t,
                 uchar3, // size is not a power of two
                 std::uint32_t,
                 float,
                 std::int64_t,
                 double,
// WAR bug in vec type handling in NVCC 12.0 + GCC 11.4 + C++20
#if !(_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0) && _CCCL_COMPILER(GCC, ==, 11, 4) && _CCCL_STD_VER == 2020)
#  if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
#endif // !(NVCC 12.0 and GCC 11.4 and C++20)
                 c2h::custom_type_t<c2h::equal_comparable_t>>;

CUB_TEST("DeviceRotate::Rotate works for various value types", "[rotate][device]", CUB_SMALL, value_types)
{
  using value_t = c2h::get<0, TestType>;

  const std::int64_t num_items =
    GENERATE(values<std::int64_t>({1, 1000, 100'003}), take(2, random(std::int64_t{2}, std::int64_t{1'000'000})));
  const std::int64_t middle =
    GENERATE_COPY(values<std::int64_t>({1, num_items / 2, num_items - 1}), take(2, random(std::int64_t{0}, num_items)));
  test_rotate<value_t>(num_items, middle);
}

CUB_TEST("DeviceRotate::Rotate works for interesting sizes and rotation distances", "[rotate][device]", CUB_SMALL)
{
  const std::int64_t num_items = GENERATE(
    0,
    1,
    2,
    3,
    16,
    255,
    256,
    257,
    511,
    512,
    513,
    4099, // prime
    65'536,
    1'000'000,
    (1 << 22) + 1);
  for (const std::int64_t middle : interesting_middles(num_items))
  {
    test_rotate<std::int32_t>(num_items, middle);
  }
}

CUB_TEST("DeviceRotate::Rotate works for all rotation distances of small sequences", "[rotate][device]", CUB_SMALL)
{
  using value_t = std::int32_t;

  const int num_items = GENERATE(range(0, 20), 31, 32, 33, 64);
  std::vector<value_t> h_sequence(num_items);
  std::iota(h_sequence.begin(), h_sequence.end(), value_t{1});

  for (int middle = 0; middle <= num_items; ++middle)
  {
    CAPTURE(num_items, middle);
    c2h::device_vector<value_t> d_data(h_sequence.begin(), h_sequence.end());
    rotate(thrust::raw_pointer_cast(d_data.data()), num_items, middle);

    c2h::host_vector<value_t> h_reference(h_sequence.begin(), h_sequence.end());
    std::rotate(h_reference.begin(), h_reference.begin() + middle, h_reference.end());
    const c2h::host_vector<value_t> h_result(d_data);
    REQUIRE(h_reference == h_result);
  }
}

CUB_TEST("DeviceRotate::Rotate by a and then by b equals rotating by a + b", "[rotate][device]", CUB_SMALL)
{
  using value_t = std::uint16_t;

  const std::int64_t num_items = GENERATE(take(3, random(1, 2'000'000)));
  const std::int64_t first     = GENERATE_COPY(take(2, random(std::int64_t{0}, num_items)));
  const std::int64_t second    = GENERATE_COPY(take(2, random(std::int64_t{0}, num_items)));
  CAPTURE(num_items, first, second);

  c2h::device_vector<value_t> d_data(num_items, thrust::default_init);
  c2h::gen(C2H_SEED(1), d_data);
  const c2h::device_vector<value_t> d_original = d_data;

  c2h::device_vector<value_t> d_rotated_twice = d_original;
  rotate(thrust::raw_pointer_cast(d_rotated_twice.data()), num_items, first);
  rotate(thrust::raw_pointer_cast(d_rotated_twice.data()), num_items, second);

  rotate(thrust::raw_pointer_cast(d_data.data()), num_items, (first + second) % num_items);
  REQUIRE(d_data == d_rotated_twice);

  // rotating back by the remaining distance restores the input
  rotate(thrust::raw_pointer_cast(d_data.data()), num_items, num_items - ((first + second) % num_items));
  REQUIRE(d_data == d_original);
}

CUB_TEST("DeviceRotate::Rotate only modifies the given range, at any alignment",
         "[rotate][device]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t, std::uint16_t, std::uint64_t>)
{
  using value_t = c2h::get<0, TestType>;

  // The items before the range also shift the alignment of the range's begin and end
  const std::int64_t num_items_before = GENERATE(0, 1, 3, 7, 8, 13, 16, 31);
  const std::int64_t num_items_after  = GENERATE(0, 1, 5, 16);
  const std::int64_t num_items        = GENERATE(0, 1, 15, 16, 17, 1000, 70'001);
  const std::int64_t middle =
    GENERATE_COPY(values<std::int64_t>({0, num_items / 3, num_items - (num_items / 7), num_items}));
  CAPTURE(c2h::type_name<value_t>(), num_items_before, num_items_after, num_items, middle);

  c2h::device_vector<value_t> d_data(num_items_before + num_items + num_items_after, thrust::default_init);
  c2h::gen(C2H_SEED(1), d_data);

  c2h::host_vector<value_t> h_reference = d_data;
  const auto h_first                    = h_reference.begin() + num_items_before;
  std::rotate(h_first, h_first + middle, h_first + num_items);

  rotate(thrust::raw_pointer_cast(d_data.data()) + num_items_before, num_items, middle);

  const c2h::host_vector<value_t> h_result(d_data);
  REQUIRE(h_reference == h_result);
}

CUB_TEST("DeviceRotate::Rotate works with iterators", "[rotate][device]", CUB_SMALL)
{
  using value_t = std::int32_t;

  const std::int64_t num_items = 12'345;
  const std::int64_t middle    = GENERATE(0, 1, 4321, 12'344, 12'345);
  CAPTURE(num_items, middle);

  c2h::device_vector<value_t> d_data(num_items, thrust::default_init);
  thrust::sequence(c2h::device_policy, d_data.begin(), d_data.end());
  c2h::host_vector<value_t> h_reference = d_data;

  SECTION("device_vector iterator")
  {
    rotate(d_data.begin(), num_items, middle);
    std::rotate(h_reference.begin(), h_reference.begin() + middle, h_reference.end());
    REQUIRE(h_reference == c2h::host_vector<value_t>(d_data));
  }

  SECTION("reverse iterator")
  {
    // rotating the reversed sequence to the left rotates the sequence to the right
    rotate(cuda::std::make_reverse_iterator(thrust::raw_pointer_cast(d_data.data()) + num_items), num_items, middle);
    std::rotate(h_reference.rbegin(), h_reference.rbegin() + middle, h_reference.rend());
    REQUIRE(h_reference == c2h::host_vector<value_t>(d_data));
  }

  SECTION("permutation iterator")
  {
    // only rotates the items at the even indices
    const auto even_indices = cuda::make_strided_iterator(cuda::make_counting_iterator(std::int64_t{0}), 2);
    const auto even_items   = cuda::make_permutation_iterator(thrust::raw_pointer_cast(d_data.data()), even_indices);
    const auto num_even     = (num_items + 1) / 2;
    const auto even_middle  = middle / 2;
    rotate(even_items, num_even, even_middle);

    c2h::host_vector<value_t> h_even(num_even);
    for (std::int64_t i = 0; i < num_even; ++i)
    {
      h_even[i] = h_reference[2 * i];
    }
    std::rotate(h_even.begin(), h_even.begin() + even_middle, h_even.end());
    for (std::int64_t i = 0; i < num_even; ++i)
    {
      h_reference[2 * i] = h_even[i];
    }
    REQUIRE(h_reference == c2h::host_vector<value_t>(d_data));
  }

  SECTION("zip iterator")
  {
    // rotates two sequences of different value types at once
    c2h::device_vector<std::uint8_t> d_other(num_items, thrust::default_init);
    c2h::gen(C2H_SEED(1), d_other);
    c2h::host_vector<std::uint8_t> h_other_reference = d_other;

    rotate(cuda::make_zip_iterator(thrust::raw_pointer_cast(d_data.data()), thrust::raw_pointer_cast(d_other.data())),
           num_items,
           middle);

    std::rotate(h_reference.begin(), h_reference.begin() + middle, h_reference.end());
    std::rotate(h_other_reference.begin(), h_other_reference.begin() + middle, h_other_reference.end());
    REQUIRE(h_reference == c2h::host_vector<value_t>(d_data));
    REQUIRE(h_other_reference == c2h::host_vector<std::uint8_t>(d_other));
  }
}

// Item `i` of the large sequence. Neighboring items and items at a distance of a power of two differ, so a rotation by
// a wrong distance, e.g. from a truncated offset, is detected.
struct index_to_item_op
{
  __host__ __device__ auto operator()(std::int64_t i) const -> std::uint8_t
  {
    return static_cast<std::uint8_t>((static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull) >> 56);
  }
};

// Item `i` of the range `[first, first + num_items)` of the large sequence after rotating that range
struct index_to_rotated_item_op
{
  std::int64_t first;
  std::int64_t num_items;
  std::int64_t middle;

  __host__ __device__ auto operator()(std::int64_t i) const -> std::uint8_t
  {
    const std::int64_t remaining = num_items - middle;
    return index_to_item_op{}(first + (i < remaining ? i + middle : i - remaining));
  }
};

CUB_TEST("DeviceRotate::Rotate works for large number of items",
         "[rotate][device][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_LARGE)
try
{
  // sizes around the largest 32-bit offset, and twice that
  constexpr std::int64_t uint32_max = 0xffffffff;
  const std::int64_t num_items =
    GENERATE_COPY(values({uint32_max - 1, uint32_max, uint32_max + 1, uint32_max + 1'000'004, 2 * uint32_max}));
  const std::int64_t middle =
    GENERATE_COPY(values<std::int64_t>({1, 1'000'003, (std::int64_t{1} << 31) + 12'345, num_items / 2, num_items - 1}));
  // items before the range, which shift its alignment
  const std::int64_t num_items_before = GENERATE(0, 1);
  CAPTURE(num_items, middle, num_items_before);

  const auto items = cuda::make_transform_iterator(cuda::make_counting_iterator(std::int64_t{0}), index_to_item_op{});
  c2h::device_vector<std::uint8_t> d_data(items, items + num_items_before + num_items);

  rotate(thrust::raw_pointer_cast(d_data.data()) + num_items_before, num_items, middle);

  const auto expected = cuda::make_transform_iterator(
    cuda::make_counting_iterator(std::int64_t{0}), index_to_rotated_item_op{num_items_before, num_items, middle});
  const bool all_equal = thrust::equal(c2h::device_policy, d_data.cbegin() + num_items_before, d_data.cend(), expected);
  REQUIRE(all_equal);
  const bool items_before_untouched =
    thrust::equal(c2h::device_policy, d_data.cbegin(), d_data.cbegin() + num_items_before, items);
  REQUIRE(items_before_untouched);
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

CUB_TEST("DeviceRotate::Rotate works for random sizes of every order of magnitude",
         "[rotate][device][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_LARGE,
         c2h::type_list<std::uint8_t, std::uint64_t>)
try
{
  using value_t = c2h::get<0, TestType>;

  // up to 1 GiB of items
  constexpr std::int64_t max_num_items = (std::int64_t{1} << 30) / static_cast<std::int64_t>(sizeof(value_t));
  const int order_of_magnitude         = GENERATE(range(1, 9));
  std::int64_t min_num_items           = 1;
  for (int i = 0; i < order_of_magnitude; ++i)
  {
    min_num_items *= 10;
  }
  const std::int64_t num_items =
    GENERATE_COPY(take(2, random(min_num_items, std::min(10 * min_num_items, max_num_items))));
  const std::int64_t middle = GENERATE_COPY(take(2, random(std::int64_t{0}, num_items)));
  test_rotate<value_t>(num_items, middle);
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

#if TEST_LAUNCH == 0

// The temporary storage query does not go through the launch wrapper, so it is identical for all launch ids

CUB_TEST("DeviceRotate::Rotate does not access the sequence when querying the temporary storage size",
         "[rotate][device]",
         CUB_SMALL)
{
  const std::int64_t num_items = GENERATE(values<std::int64_t>({0, 1, 1000, std::int64_t{1} << 40}));
  const std::int64_t middle    = GENERATE_COPY(values<std::int64_t>({0, num_items / 2, num_items}));

  std::size_t temp_storage_bytes = 0;
  std::int32_t* const d_invalid  = nullptr;
  REQUIRE(cudaSuccess == cub::DeviceRotate::Rotate(nullptr, temp_storage_bytes, d_invalid, num_items, middle));
  REQUIRE(temp_storage_bytes > 0);
}

#endif // TEST_LAUNCH == 0
