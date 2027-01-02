// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/__exception/cuda_error.h> // IWYU pragma: keep
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits> // IWYU pragma: keep
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/detail/utility/cuda.cuh> // IWYU pragma: keep
#include <cuda/experimental/__cuco/fixed_capacity_map.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <stdexcept> // IWYU pragma: keep

#include <cooperative_groups.h>
#include <testing.cuh>

namespace cudax = cuda::experimental;

template <int N>
using int_c = cuda::std::integral_constant<int, N>;

// %PARAM% TEST_KEY_TYPE key 0:1
// %PARAM% TEST_MAPPED_TYPE mapped 0:1

using word_types    = c2h::type_list<cuda::std::int32_t, cuda::std::int64_t>;
using key_types     = c2h::type_list<c2h::get<TEST_KEY_TYPE, word_types>>;
using mapped_types  = c2h::type_list<c2h::get<TEST_MAPPED_TYPE, word_types>>;
using cg_sizes      = c2h::type_list<int_c<1>, int_c<2>>;
using bucket_sizes  = c2h::type_list<int_c<1>, int_c<2>>;
using probing_kinds = c2h::type_list<int_c<0>, int_c<1>>; // 0 = linear probing, 1 = double hashing

template <class Pair>
struct make_pair
{
  int offset;

  [[nodiscard]] _CCCL_HOST_DEVICE_API Pair operator()(int i) const noexcept
  {
    return Pair{static_cast<typename Pair::first_type>(i), static_cast<typename Pair::second_type>(i + offset)};
  }
};

template <class Key, int NumKeys>
struct repeated_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API Key operator()(int i) const noexcept
  {
    return static_cast<Key>(i % NumKeys);
  }
};

// Keys `[0, num_kept)` map to `key + kept_offset`, keys `[num_kept, num_stored)` to `key + new_offset`.
template <class Value>
struct expected_value
{
  int num_kept;
  int kept_offset;
  int num_stored;
  int new_offset;

  [[nodiscard]] _CCCL_HOST_DEVICE_API Value operator()(int key) const noexcept
  {
    return static_cast<Value>(key < num_kept ? key + kept_offset : key < num_stored ? key + new_offset : -1);
  }
};

struct erase_repeatedly
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref, cuda::std::span<int> counts) const
  {
    const auto num_keys = static_cast<int>(counts.size());
    const auto group    = cooperative_groups::tiled_partition<Ref::cg_size>(cooperative_groups::this_thread_block());
    const auto index    = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x) / Ref::cg_size;
    const auto key      = index % num_keys;
    bool erased         = false;
    if constexpr (Ref::cg_size == 1)
    {
      erased = key % 2 == 0 ? ref.erase(key) : ref.erase(group, key);
    }
    else
    {
      erased = ref.erase(group, key);
    }
    if (erased)
    {
      cuda::atomic_ref<int, cuda::thread_scope_device>{counts[key]}.fetch_add(1, cuda::memory_order_relaxed);
    }
  }
};

C2H_TEST(
  "fixed_capacity_map erase", "[container][erase]", key_types, mapped_types, cg_sizes, bucket_sizes, probing_kinds)
{
  using key_type                              = c2h::get<0, TestType>;
  using mapped_type                           = c2h::get<1, TestType>;
  [[maybe_unused]] constexpr int cg_size      = c2h::get<2, TestType>::value;
  [[maybe_unused]] constexpr int bucket_size  = c2h::get<3, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<4, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, cuda::hash<key_type>>,
                             cudax::cuco::double_hashing<cg_size, cuda::hash<key_type>>>;
  using map_type = cudax::cuco::fixed_capacity_map<
    key_type,
    mapped_type,
    cuda::std::dynamic_extent,
    cuda::thread_scope_device,
    cuda::std::equal_to<key_type>,
    probing_type,
    bucket_size>;
  using value_type = typename map_type::value_type;

  constexpr int num_keys    = 41;
  constexpr int num_kept    = num_keys / 2;
  constexpr int num_erased  = num_keys - num_kept;
  constexpr int num_queries = 2 * num_keys;

  const cuda::stream stream{cuda::device_ref{0}};
  auto mr           = cuda::device_default_memory_pool(stream.device());
  const auto policy = cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  const auto keys   = cuda::counting_iterator<key_type>{0};
  const auto pairs  = [](int offset) {
    return cuda::transform_iterator{cuda::counting_iterator<int>{0}, make_pair<value_type>{offset}};
  };
  const auto make_map = [&](int capacity) {
    return map_type{
      stream,
      mr,
      static_cast<cuda::std::size_t>(capacity),
      cudax::cuco::empty_key{key_type{-1}},
      cudax::cuco::empty_value{mapped_type{-1}},
      cudax::cuco::erased_key{key_type{-2}}};
  };
  auto found = cuda::make_buffer<mapped_type>(stream, mr, num_queries, mapped_type{0});
  // The size equals the number of distinct keys found, so no key is stored twice.
  const auto holds = [&](const map_type& map, const expected_value<mapped_type>& expected) {
    map.find(stream, keys, keys + num_queries, found.begin());
    return map.size(stream) == static_cast<cuda::std::size_t>(expected.num_stored)
        && cuda::std::equal(
             policy, found.begin(), found.end(), cuda::transform_iterator{cuda::counting_iterator<int>{0}, expected});
  };

  auto map = make_map(2 * num_keys);
  REQUIRE(map.insert(stream, pairs(7), pairs(7) + num_keys) == num_keys);

  SECTION("empty input and missing keys erase nothing")
  {
    map.erase(stream, keys, keys);
    map.erase_async(stream, keys, keys);
    map.erase(stream, keys + num_keys, keys + num_queries);
    REQUIRE(holds(map, {num_keys, 7, num_keys, 7}));
  }
  SECTION("erased keys are gone and can be inserted again with a new value")
  {
    map.erase(stream, keys + num_kept, keys + num_queries);
    REQUIRE(holds(map, {num_kept, 7, num_kept, 7}));

    REQUIRE(map.insert(stream, pairs(19), pairs(19) + num_keys) == num_erased);
    REQUIRE(holds(map, {num_kept, 7, num_keys, 19}));

    map.erase_async(stream, keys + num_kept, keys + num_keys);
    REQUIRE(holds(map, {num_kept, 7, num_kept, 7}));

    map.insert_or_assign(stream, pairs(31) + num_kept, pairs(31) + num_keys);
    REQUIRE(holds(map, {num_kept, 7, num_keys, 31}));
  }
  SECTION("duplicate keys")
  {
    const auto duplicates =
      cuda::transform_iterator{cuda::counting_iterator<int>{0}, repeated_key<key_type, num_kept>{}};
    map.erase(stream, duplicates, duplicates + 400);
    REQUIRE(map.size(stream) == num_erased);
    REQUIRE(map.insert(stream, pairs(19), pairs(19) + num_keys) == num_kept);
    REQUIRE(holds(map, {num_kept, 19, num_keys, 7}));
  }
  SECTION("full map")
  {
    auto full          = make_map(num_keys);
    const int capacity = static_cast<int>(full.capacity());
    REQUIRE(capacity <= num_queries);
    // The kept keys are inserted last, so some are stored behind slots erased below.
    REQUIRE(full.insert(stream, pairs(7) + num_kept, pairs(7) + capacity)
            == static_cast<cuda::std::size_t>(capacity - num_kept));
    REQUIRE(full.insert(stream, pairs(7), pairs(7) + num_kept) == num_kept);
    full.erase(stream, keys + num_kept, keys + capacity);
    REQUIRE(holds(full, {num_kept, 7, num_kept, 7}));
    REQUIRE(full.insert(stream, pairs(19), pairs(19) + num_kept) == 0);
    REQUIRE(full.insert(stream, pairs(19) + num_kept, pairs(19) + capacity)
            == static_cast<cuda::std::size_t>(capacity - num_kept));
    REQUIRE(holds(full, {num_kept, 7, capacity, 19}));
  }
  SECTION("device erase reports each key once")
  {
    auto counts = cuda::make_buffer<int>(stream, mr, num_queries, 0);
    cuda::launch(stream,
                 cuda::make_config(cuda::grid_dims<16>(), cuda::block_dims<128>()),
                 erase_repeatedly{},
                 map.ref(),
                 cuda::std::span<int>{counts.data(), counts.size()});
    REQUIRE(cuda::std::all_of(policy, counts.begin(), counts.begin() + num_keys, cuda::equal_to_value<int>{cg_size}));
    REQUIRE(cuda::std::all_of(policy, counts.begin() + num_keys, counts.end(), cuda::equal_to_value<int>{0}));
    REQUIRE(holds(map, {0, 0, 0, 0}));
  }
}

#if TEST_KEY_TYPE == 0 && TEST_MAPPED_TYPE == 0
struct query_key
{
  int value;
};

struct query_hash
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(int key) const noexcept
  {
    return static_cast<cuda::std::uint32_t>(cuda::hash<int>{}(key));
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(query_key key) const noexcept
  {
    return (*this)(key.value);
  }
};

struct query_equal
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(int lhs, int rhs) const noexcept
  {
    return lhs == rhs;
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(query_key lhs, int rhs) const noexcept
  {
    return lhs.value == rhs;
  }
};

struct make_query_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API query_key operator()(int i) const noexcept
  {
    return {i};
  }
};

C2H_TEST("fixed_capacity_map erase heterogeneous keys", "[container][erase]", cg_sizes)
{
  constexpr int cg_size = c2h::get<0, TestType>::value;
  using map_type        = cudax::cuco::fixed_capacity_map<
    int,
    int,
    cuda::std::dynamic_extent,
    cuda::thread_scope_device,
    query_equal,
    cudax::cuco::linear_probing<cg_size, query_hash>>;
  constexpr int num_keys = 41;

  const cuda::stream stream{cuda::device_ref{0}};
  auto mr = cuda::device_default_memory_pool(stream.device());
  map_type map{
    stream,
    mr,
    cuda::std::size_t{100},
    cudax::cuco::empty_key{-1},
    cudax::cuco::empty_value{-1},
    cudax::cuco::erased_key{-2}};
  const auto pairs =
    cuda::transform_iterator{cuda::counting_iterator<int>{0}, make_pair<typename map_type::value_type>{7}};
  const auto queries = cuda::transform_iterator{cuda::counting_iterator<int>{0}, make_query_key{}};

  REQUIRE(map.insert(stream, pairs, pairs + num_keys) == num_keys);
  map.erase(stream, queries + 1, queries + 2 * num_keys);
  REQUIRE(map.size(stream) == 1);
  auto found = cuda::make_buffer<int>(stream, mr, num_keys, 0);
  map.find(stream, queries, queries + num_keys, found.begin());
  REQUIRE(cuda::std::equal(
    cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr),
    found.begin(),
    found.end(),
    cuda::transform_iterator{cuda::counting_iterator<int>{0}, expected_value<int>{1, 7, 1, 7}}));
}

#  if _CCCL_HAS_EXCEPTIONS()
using default_map_type = cudax::cuco::fixed_capacity_map<int, int>;

C2H_TEST("fixed_capacity_map erase reports launch failures", "[container][erase]")
{
  using index_type = cuda::std::int64_t;

  const cuda::stream stream{cuda::device_ref{0}};
  const auto mr = cuda::device_default_memory_pool(stream.device());
  default_map_type map{
    stream,
    mr,
    cuda::std::size_t{16},
    cudax::cuco::empty_key{-1},
    cudax::cuco::empty_value{-1},
    cudax::cuco::erased_key{-2}};

  // The grid of this range exceeds the device limit but fits the unsigned launch dimension, so the
  // driver rejects the launch before the input is read.
  const auto invalid_grid_x = static_cast<index_type>(cuda::device_attributes::max_grid_dim_x(stream.device())) + 1;
  REQUIRE(invalid_grid_x <= (cuda::std::numeric_limits<unsigned>::max)());
  const index_type num_inputs = invalid_grid_x * cudax::cuco::detail::__default_stride
                              * cudax::cuco::detail::__default_block_size / default_map_type::cg_size;
  REQUIRE(cudax::cuco::detail::__grid_size(num_inputs, default_map_type::cg_size)
          == static_cast<cuda::std::size_t>(invalid_grid_x));

  const auto keys = cuda::constant_iterator<int, index_type>{0};
  REQUIRE_THROWS_AS(map.erase_async(stream, keys, keys + num_inputs), cuda::cuda_error);
  REQUIRE_THROWS_AS(map.erase(stream, keys, keys + num_inputs), cuda::cuda_error);
  REQUIRE_NOTHROW(map.erase(stream, keys, keys + 1));
}

C2H_TEST("fixed_capacity_map erase requires an erased key sentinel", "[container][erase]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  const auto mr = cuda::device_default_memory_pool(stream.device());
  default_map_type map{stream, mr, cuda::std::size_t{16}, cudax::cuco::empty_key{-1}, cudax::cuco::empty_value{-1}};

  const auto keys = cuda::counting_iterator<int>{0};
  REQUIRE_THROWS_AS(map.erase(stream, keys, keys + 1), std::logic_error);
  REQUIRE_THROWS_AS(map.erase_async(stream, keys, keys), std::logic_error);
}
#  endif // _CCCL_HAS_EXCEPTIONS()
#endif // TEST_KEY_TYPE == 0 && TEST_MAPPED_TYPE == 0
