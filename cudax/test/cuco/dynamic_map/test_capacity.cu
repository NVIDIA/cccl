// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/__cuco/dynamic_map.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <new>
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
  // A request is rounded up to a power of two number of submaps, each a prime number, at least 503, of 128-byte
  // probe strides.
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
  const auto pairs       = pairs_from<large_pair>(0);
  constexpr int num_half = 2'012;
  REQUIRE(map.insert(context.stream, pairs, pairs + num_half) == num_half);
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
  const auto pairs = pairs_from<small_pair>(0);
  const auto keys  = cuda::counting_iterator<cuda::std::int32_t>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, 4 * num_keys, 7);

  // The second call doubles the map, so that the moves carry storage of more than one allocation.
  auto source = context.make_map<map_of<small_pair>>(0);
  REQUIRE(source.insert(context.stream, pairs, pairs + num_keys) == num_keys);
  REQUIRE(source.insert(context.stream, pairs + num_keys, pairs + 2 * num_keys) == num_keys);

  auto moved{cuda::std::move(source)};
  REQUIRE(moved.size() == 2 * num_keys);
  REQUIRE(moved.insert(context.stream, pairs + 2 * num_keys, pairs + 3 * num_keys) == num_keys);

  auto target = context.make_map<map_of<small_pair>>(0);
  REQUIRE(target.insert(context.stream, pairs, pairs + 100) == 100);
  target = cuda::std::move(moved);
  REQUIRE(target.size() == 3 * num_keys);
  target.contains(context.stream, keys, keys + 4 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 4 * num_keys, 3 * num_keys));
}

#if _CCCL_HAS_EXCEPTIONS()
// Allocates from the default memory pool unless `*out_of_memory`.
struct limited_resource
{
  cuda::device_memory_pool_ref upstream;
  const bool* out_of_memory;

  _CCCL_HOST_API void check() const
  {
    if (*out_of_memory)
    {
      throw std::bad_alloc{};
    }
  }

  [[nodiscard]] _CCCL_HOST_API void* allocate_sync(cuda::std::size_t bytes, cuda::std::size_t alignment)
  {
    check();
    return upstream.allocate_sync(bytes, alignment);
  }

  [[nodiscard]] _CCCL_HOST_API void*
  allocate(cuda::stream_ref stream, cuda::std::size_t bytes, cuda::std::size_t alignment)
  {
    check();
    return upstream.allocate(stream, bytes, alignment);
  }

  _CCCL_HOST_API void deallocate_sync(void* pointer, cuda::std::size_t bytes, cuda::std::size_t alignment) noexcept
  {
    upstream.deallocate_sync(pointer, bytes, alignment);
  }

  _CCCL_HOST_API void
  deallocate(cuda::stream_ref stream, void* pointer, cuda::std::size_t bytes, cuda::std::size_t alignment) noexcept
  {
    upstream.deallocate(stream, pointer, bytes, alignment);
  }

  [[nodiscard]] _CCCL_HOST_API bool operator==(const limited_resource& other) const noexcept
  {
    return upstream == other.upstream && out_of_memory == other.out_of_memory;
  }

  [[nodiscard]] _CCCL_HOST_API bool operator!=(const limited_resource& other) const noexcept
  {
    return !(*this == other);
  }

  _CCCL_HOST_API friend void get_property(const limited_resource&, cuda::mr::device_accessible) noexcept {}
};

C2H_TEST("dynamic_map stays usable when an allocation fails", "[container][capacity]")
{
  using map_type =
    cudax::cuco::dynamic_map<cuda::std::int32_t,
                             cuda::std::int32_t,
                             cuda::std::equal_to<cuda::std::int32_t>,
                             cuda::hash<cuda::std::int32_t>,
                             4,
                             limited_resource>;

  // The map has room for a part of the pairs, inserts it, and cannot grow for the rest.
  constexpr cuda::std::size_t capacity = 1'000'448;
  constexpr int num_keys               = 1'000'000;
  bool out_of_memory                   = false;
  test_context context;
  map_type map{context.stream,
               limited_resource{context.mr, &out_of_memory},
               capacity,
               cudax::cuco::empty_key{-1},
               cudax::cuco::empty_value{-1}};
  const auto pairs = pairs_from<small_pair>(0);
  const auto keys  = cuda::counting_iterator<cuda::std::int32_t>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, num_keys, 7);

  out_of_memory = true;
  REQUIRE_THROWS_AS(map.insert(context.stream, pairs, pairs + num_keys), std::bad_alloc);
  REQUIRE(map.capacity() == capacity);
  const auto num_inserted = static_cast<int>(map.size());
  REQUIRE(num_inserted > 0);
  REQUIRE(num_inserted < num_keys);
  map.contains(context.stream, keys, keys + num_keys, found.begin());
  REQUIRE(context.matches(found.data(), num_keys, num_inserted));

  out_of_memory = false;
  REQUIRE(
    map.insert(context.stream, pairs, pairs + num_keys) == static_cast<cuda::std::size_t>(num_keys - num_inserted));
  map.contains(context.stream, keys, keys + num_keys, found.begin());
  REQUIRE(context.matches(found.data(), num_keys, num_keys));
}
#endif // _CCCL_HAS_EXCEPTIONS()
