// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cuda/experimental/__cuco/dynamic_map.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <stdexcept>

#include <testing.cuh>

#include "test_common.cuh"

using small_pair = cuda::std::pair<cuda::std::int32_t, cuda::std::int32_t>;
using large_pair = cuda::std::pair<cuda::std::int64_t, cuda::std::int64_t>;

C2H_TEST("dynamic_map type aliases and special members", "[container][capacity]")
{
  using map_type = cudax::cuco::dynamic_map<cuda::std::int32_t, cuda::std::int64_t>;
  static_assert(cuda::std::is_same_v<map_type::key_type, cuda::std::int32_t>);
  static_assert(cuda::std::is_same_v<map_type::mapped_type, cuda::std::int64_t>);
  static_assert(cuda::std::is_same_v<map_type::value_type, cuda::std::pair<cuda::std::int32_t, cuda::std::int64_t>>);
  static_assert(cuda::std::is_same_v<map_type::size_type, cuda::std::size_t>);
  static_assert(cuda::std::is_same_v<map_type::key_equal, cuda::std::equal_to<cuda::std::int32_t>>);
  static_assert(cuda::std::is_same_v<map_type::hasher, cuda::hash<cuda::std::int32_t>>);
  static_assert(!cuda::std::is_default_constructible_v<map_type>);
  static_assert(!cuda::std::is_copy_constructible_v<map_type>);
  static_assert(!cuda::std::is_copy_assignable_v<map_type>);
  static_assert(cuda::std::is_nothrow_move_constructible_v<map_type>);
  static_assert(cuda::std::is_nothrow_move_assignable_v<map_type>);
}

template <class Pair>
void check_capacity(test_context& context, cuda::std::size_t requested, cuda::std::size_t expected)
{
  const auto map = context.make_map<map_of<Pair>>(requested);
  REQUIRE(map.capacity() == expected);
  REQUIRE(map.size() == 0);
  REQUIRE(map.load_factor() == 0.0);
}

C2H_TEST("dynamic_map capacity", "[container][capacity]")
{
  test_context context;
  // A request is rounded up to a power of two number of stripes, each a prime number, at least 503, of 128-byte
  // probe windows.
  check_capacity<small_pair>(context, 0, 8'048);
  check_capacity<small_pair>(context, 5'000, 8'048);
  check_capacity<small_pair>(context, 1'000'000, 1'000'448);
  check_capacity<large_pair>(context, 0, 4'024);
  check_capacity<large_pair>(context, 5'000, 5'048);
  check_capacity<large_pair>(context, 1'000'000, 1'000'448);

  // This map draws its seed and constructs its key equality predicate itself.
  map_of<large_pair> map{
    context.stream,
    context.mr,
    0,
    cudax::cuco::empty_key{cuda::std::int64_t{-1}},
    cudax::cuco::empty_value{cuda::std::int64_t{-1}}};
  const auto rows        = rows_from<large_pair>(0);
  constexpr int num_half = 2'012;
  REQUIRE(map.insert(context.stream, rows, rows + num_half) == num_half);
  REQUIRE(map.load_factor() == 0.5);

#if _CCCL_HAS_EXCEPTIONS()
  REQUIRE_THROWS_AS(context.make_map<map_of<large_pair>>(cuda::std::numeric_limits<cuda::std::size_t>::max()),
                    std::invalid_argument);
#endif // _CCCL_HAS_EXCEPTIONS()
}

C2H_TEST("dynamic_map move construction and assignment", "[container]")
{
  constexpr int num_keys = 30'000;
  test_context context;
  const auto rows = rows_from<small_pair>(0);
  const auto keys = cuda::counting_iterator<cuda::std::int32_t>{0};
  auto found      = cuda::make_buffer<int>(context.stream, context.mr, 4 * num_keys, 7);

  // The second call doubles the map, so that the moves carry storage of more than one allocation.
  auto source = context.make_map<map_of<small_pair>>(0);
  REQUIRE(source.insert(context.stream, rows, rows + num_keys) == num_keys);
  REQUIRE(source.insert(context.stream, rows + num_keys, rows + 2 * num_keys) == num_keys);

  auto moved{cuda::std::move(source)};
  REQUIRE(moved.size() == 2 * num_keys);
  REQUIRE(moved.insert(context.stream, rows + 2 * num_keys, rows + 3 * num_keys) == num_keys);

  auto target = context.make_map<map_of<small_pair>>(0);
  REQUIRE(target.insert(context.stream, rows, rows + 100) == 100);
  target = cuda::std::move(moved);
  REQUIRE(target.size() == 3 * num_keys);
  target.contains(context.stream, keys, keys + 4 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 4 * num_keys, 3 * num_keys));
}
