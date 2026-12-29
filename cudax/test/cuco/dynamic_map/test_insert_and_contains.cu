// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/__exception/cuda_error.h>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/__cuco/detail/utility/cuda.cuh> // IWYU pragma: keep
#include <cuda/experimental/__cuco/dynamic_map.cuh> // IWYU pragma: keep

#include <stdexcept> // IWYU pragma: keep

#include <testing.cuh>

#include "test_common.cuh"

// %PARAM% TEST_PAIR_TYPE pair 0:1:2:3:4

using all_pair_types =
  c2h::type_list<cuda::std::pair<cuda::std::int32_t, cuda::std::int32_t>,
                 cuda::std::pair<cuda::std::int32_t, float>,
                 cuda::std::pair<cuda::std::int32_t, cuda::std::int64_t>,
                 cuda::std::pair<cuda::std::int64_t, cuda::std::int32_t>,
                 cuda::std::pair<cuda::std::int64_t, cuda::std::int64_t>>;
using pair_types = c2h::type_list<c2h::get<TEST_PAIR_TYPE, all_pair_types>>;
using cg_sizes   = c2h::type_list<int_c<1>, int_c<4>>;

// Pair `i` repeats one of 17 keys from `first_key` on.
template <class Pair>
struct duplicate_iota_pair
{
  int first_key;

  [[nodiscard]] _CCCL_HOST_DEVICE_API Pair operator()(int i) const noexcept
  {
    return iota_pair<Pair>{}(first_key + (i % 17));
  }
};

C2H_TEST("dynamic_map insert and contains", "[container]", pair_types, cg_sizes)
{
  using pair_type       = c2h::get<0, TestType>;
  using key_type        = typename pair_type::first_type;
  constexpr int cg_size = c2h::get<1, TestType>::value;
  using map_type        = map_of<pair_type, cg_size>;

  constexpr int num_keys    = 100'000;
  constexpr int num_queries = 2 * num_keys;
  test_context context;
  auto map         = context.make_map<map_type>(0);
  const auto pairs = pairs_from<pair_type>(0);
  const auto keys  = cuda::counting_iterator<key_type>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, num_queries + 17, 7);
  const auto empty = map.capacity();

  REQUIRE(map.insert(context.stream, pairs, pairs) == 0);
  map.contains(context.stream, keys, keys, found.begin());
  map.contains_async(context.stream, keys, keys, found.begin());
  REQUIRE(context.all_equal(found.data(), num_queries, 7));
  REQUIRE(map.size() == 0);
  REQUIRE(map.capacity() == empty);

  map.contains(context.stream, keys, keys + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, 0));

  // The first call fits. From then on the map holds pairs, so it grows by doubling.
  constexpr int num_first = 2'000;
  REQUIRE(map.insert(context.stream, pairs, pairs + num_first) == num_first);
  REQUIRE(map.capacity() == empty);
  constexpr int num_per_call = 14'000;
  for (int first = num_first; first < num_keys; first += num_per_call)
  {
    REQUIRE(map.insert(context.stream, pairs + first, pairs + first + num_per_call) == num_per_call);
    REQUIRE(map.size() == static_cast<cuda::std::size_t>(first + num_per_call));
  }
  REQUIRE(map.capacity() % empty == 0);
  REQUIRE(cuda::is_power_of_two(map.capacity() / empty));
  REQUIRE(map.capacity() >= 8 * empty);
  map.contains(context.stream, keys, keys + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));
  map.contains_async(context.stream, keys + num_keys, keys + num_queries, found.begin());
  REQUIRE(context.all_equal(found.data(), num_keys, 0));

  REQUIRE(map.insert(context.stream, pairs, pairs + num_keys) == 0);
  REQUIRE(map.size() == num_keys);

  // Duplicates within one launch must be counted once even under contention.
  const auto duplicates =
    cuda::transform_iterator{cuda::counting_iterator<int>{0}, duplicate_iota_pair<pair_type>{num_keys}};
  REQUIRE(map.insert(context.stream, duplicates, duplicates + 400) == 17);
  REQUIRE(map.size() == num_keys + 17);
  map.contains(context.stream, keys, keys + num_queries + 17, found.begin());
  REQUIRE(context.matches(found.data(), num_queries + 17, num_keys + 17));
}

#if TEST_PAIR_TYPE == 1 || TEST_PAIR_TYPE == 2
using all_small_pair_types = c2h::type_list<cuda::std::pair<cuda::std::int8_t, cuda::std::int8_t>,
                                            cuda::std::pair<cuda::std::int16_t, cuda::std::int16_t>>;
using small_pair_types     = c2h::type_list<c2h::get<TEST_PAIR_TYPE - 1, all_small_pair_types>>;

C2H_TEST("dynamic_map with slots of two and four bytes", "[container]", small_pair_types, cg_sizes)
{
  using pair_type       = c2h::get<0, TestType>;
  using key_type        = typename pair_type::first_type;
  constexpr int cg_size = c2h::get<1, TestType>::value;
  // Nearly every value of the key type: the keys of 8 bits fit the smallest map, those of 16 bits double it.
  constexpr int num_queries = cuda::std::numeric_limits<key_type>::max() - 7;
  constexpr int num_keys    = num_queries - (num_queries / 16);
  constexpr int num_first   = num_keys / 3;
  test_context context;
  auto map         = context.make_map<map_of<pair_type, cg_size>>(0);
  const auto pairs = pairs_from<pair_type>(0);
  const auto keys  = cuda::counting_iterator<key_type>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 7);

  REQUIRE(map.insert(context.stream, pairs, pairs + num_first) == num_first);
  REQUIRE(map.insert(context.stream, pairs + num_first, pairs + num_keys) == num_keys - num_first);
  REQUIRE(map.size() == num_keys);
  map.contains(context.stream, keys, keys + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));
}
#endif // TEST_PAIR_TYPE == 1 || TEST_PAIR_TYPE == 2

#if TEST_PAIR_TYPE == 0
#  if _CCCL_HAS_EXCEPTIONS()
C2H_TEST("dynamic_map contains reports launch failures", "[container]")
{
  using pair_type       = cuda::std::pair<cuda::std::int32_t, cuda::std::int32_t>;
  using index_type      = cuda::std::int64_t;
  constexpr int cg_size = 4;
  test_context context;
  auto map = context.make_map<map_of<pair_type, cg_size>>(0);
  context.stream.sync();

  // Constant and discard iterators describe a large range without allocating it. Its grid exceeds the device limit
  // but fits the unsigned launch dimension, so the launch is rejected before a key is read or a result is written.
  const auto max_grid_x           = cuda::device_attributes::max_grid_dim_x(context.stream.device());
  const index_type invalid_grid_x = static_cast<index_type>(max_grid_x) + 1;
  REQUIRE(invalid_grid_x <= cuda::std::numeric_limits<unsigned>::max());
  const index_type num_queries =
    invalid_grid_x * cudax::cuco::detail::__default_stride * cudax::cuco::detail::__default_block_size / cg_size;
  REQUIRE(cudax::cuco::detail::__grid_size(num_queries, cg_size) == static_cast<cuda::std::size_t>(invalid_grid_x));

  const auto first   = cuda::constant_iterator<cuda::std::int32_t, index_type>{0};
  const auto discard = cuda::discard_iterator{};
  REQUIRE_THROWS_AS(map.contains_async(context.stream, first, first + num_queries, discard), cuda::cuda_error);
  REQUIRE_THROWS_AS(map.contains(context.stream, first, first + num_queries, discard), cuda::cuda_error);

  constexpr int num_keys = 100;
  const auto pairs       = pairs_from<pair_type>(0);
  const auto keys        = cuda::counting_iterator<cuda::std::int32_t>{0};
  auto found             = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, 7);
  REQUIRE(map.insert(context.stream, pairs, pairs + num_keys) == num_keys);
  map.contains(context.stream, keys, keys + 2 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys));
}
#  endif // _CCCL_HAS_EXCEPTIONS()

C2H_TEST("dynamic_map operations on another stream", "[container][stream]")
{
  using pair_type        = cuda::std::pair<cuda::std::int32_t, cuda::std::int32_t>;
  constexpr int num_keys = 20'000;
  test_context context;
  const cuda::stream other{context.stream.device()};
  auto map         = context.make_map<map_of<pair_type>>(0);
  const auto pairs = pairs_from<pair_type>(0);
  const auto keys  = cuda::counting_iterator<cuda::std::int32_t>{0};
  auto found       = cuda::make_buffer<int>(other, context.mr, 4 * num_keys, 0);
  // CCCL construction is asynchronous: establish the dependency before switching streams.
  context.stream.sync();
  // The map holds no pair, so this replaces the storage that the constructor allocated on the first stream.
  REQUIRE(map.insert(other, pairs, pairs + num_keys) == num_keys);
  map.contains(context.stream, keys, keys + 4 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 4 * num_keys, num_keys));

  // The map doubles: it now holds storage that was allocated on both streams.
  REQUIRE(map.insert(context.stream, pairs + num_keys, pairs + 2 * num_keys) == num_keys);
  map.contains(other, keys, keys + 4 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 4 * num_keys, 2 * num_keys));
}
#endif // TEST_PAIR_TYPE == 0

#if TEST_PAIR_TYPE == 4
C2H_TEST("dynamic_map one insert call much larger than the map", "[container]")
{
  using pair_type = cuda::std::pair<cuda::std::int64_t, cuda::std::int64_t>;
  // The map makes room for a part of the call, counts the pairs that it added, and grows again for the rest.
  constexpr int num_keys = 300'000;
  test_context context;
  auto map         = context.make_map<map_of<pair_type>>(0);
  const auto pairs = pairs_from<pair_type>(0);
  const auto keys  = cuda::counting_iterator<cuda::std::int64_t>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, 7);

  REQUIRE(map.insert(context.stream, pairs, pairs + num_keys) == num_keys);
  REQUIRE(map.size() == num_keys);
  map.contains(context.stream, keys, keys + 2 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys));
}

// A hash whose low `Shift` bits are zero: it selects one submap in `2^Shift`.
template <int Shift>
struct shifted_hash
{
  cuda::std::uint64_t seed;

  _CCCL_HOST_DEVICE_API explicit constexpr shifted_hash(cuda::std::uint64_t value) noexcept
      : seed{value}
  {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint64_t operator()(cuda::std::int64_t key) const noexcept
  {
    return cuda::hash<cuda::std::int64_t>{seed}(key) << Shift;
  }
};

C2H_TEST("dynamic_map with a hash that does not spread the keys", "[container][hash]")
{
  using pair_type = cuda::std::pair<cuda::std::int64_t, cuda::std::int64_t>;
  test_context context;
  const auto pairs = pairs_from<pair_type>(0);
  const auto keys  = cuda::counting_iterator<cuda::std::int64_t>{0};
  // Eight submaps, of which the hashes below select one.
  constexpr cuda::std::size_t capacity = 32'192;
  constexpr int num_keys               = 6'000;
  auto found                           = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, 7);

  SECTION("growth spreads the keys")
  {
    auto map = context.make_map<map_of<pair_type, 4, shifted_hash<3>>>(capacity);
    REQUIRE(map.capacity() == capacity);
    // The submap is full long before the map is: another seed does not help, twice the submaps do.
    REQUIRE(map.insert(context.stream, pairs, pairs + num_keys) == num_keys);
    REQUIRE(map.size() == num_keys);
    REQUIRE(map.capacity() == 2 * capacity);
    map.contains(context.stream, keys, keys + 2 * num_keys, found.begin());
    REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys));
  }

#  if _CCCL_HAS_EXCEPTIONS()
  SECTION("growth does not spread the keys")
  {
    // Every key belongs to the same submap, whatever the number of submaps. The first call fills it.
    constexpr int num_fitting = static_cast<int>(capacity / 8);
    auto map                  = context.make_map<map_of<pair_type, 4, shifted_hash<32>>>(capacity);
    REQUIRE(map.insert(context.stream, pairs, pairs + num_fitting) == num_fitting);
    REQUIRE(map.capacity() == capacity);
    REQUIRE_THROWS_AS(map.insert(context.stream, pairs + num_fitting, pairs + num_keys), std::runtime_error);
    // The map stays usable.
    REQUIRE(map.size() == num_fitting);
    map.contains(context.stream, keys, keys + 2 * num_keys, found.begin());
    REQUIRE(context.matches(found.data(), 2 * num_keys, num_fitting));
  }
#  endif // _CCCL_HAS_EXCEPTIONS()
}
#endif // TEST_PAIR_TYPE == 4
