// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_multiset.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <stdexcept>

#include <testing.cuh>

namespace cuco = cuda::experimental::cuco;

template <int N>
using int_c = cuda::std::integral_constant<int, N>;

using key_types     = c2h::type_list<cuda::std::int32_t, cuda::std::int64_t>;
using cg_sizes      = c2h::type_list<int_c<1>, int_c<2>>;
using probing_kinds = c2h::type_list<cuda::std::false_type, cuda::std::true_type>;

template <class Key, class Probing>
using multiset_type = cuco::
  fixed_capacity_multiset<Key, cuda::std::dynamic_extent, cuda::thread_scope_device, cuda::std::equal_to<Key>, Probing>;

struct test_context
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool_ref mr = cuda::device_default_memory_pool(stream.device());

  [[nodiscard]] _CCCL_HOST_API auto policy()
  {
    return cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  }

  // A successful lookup alone cannot tell how many copies were stored.
  template <class Multiset>
  [[nodiscard]] _CCCL_HOST_API cuda::std::size_t copies(const Multiset& keys, typename Multiset::key_type key)
  {
    const auto* slots = keys.data();
    return static_cast<cuda::std::size_t>(cuda::std::count(policy(), slots, slots + keys.capacity(), key));
  }

  [[nodiscard]] _CCCL_HOST_API bool all_equal(const int* results, int count, int expected)
  {
    return cuda::std::count(policy(), results, results + count, expected) == count;
  }
};

C2H_TEST("fixed_capacity_multiset insert and contains", "[container]", key_types, cg_sizes, probing_kinds)
{
  using key_type                = c2h::get<0, TestType>;
  constexpr int cg_size         = c2h::get<1, TestType>::value;
  constexpr bool double_hashing = c2h::get<2, TestType>::value;
  using hash                    = cuda::hash<key_type, cuda::hash_algorithm::xxhash_32>;
  using probing =
    cuda::std::conditional_t<double_hashing, cuco::double_hashing<cg_size, hash>, cuco::linear_probing<cg_size, hash>>;
  using multiset = multiset_type<key_type, probing>;
  test_context context;
  const auto empty = cuco::empty_key<key_type>{-1};

#if _CCCL_HAS_EXCEPTIONS()
  SECTION("The load factor must be greater than zero and at most one")
  {
    constexpr double invalid_factors[] = {-0.1, 0.0, 1.1};
    for (const auto factor : invalid_factors)
    {
      REQUIRE_THROWS_AS((multiset{context.stream, context.mr, 10, factor, empty}), std::invalid_argument);
    }
  }
#endif // _CCCL_HAS_EXCEPTIONS()

  constexpr int num_keys = 400;
  multiset keys{context.stream, context.mr, num_keys, empty};
  // Double hashing rounds the number of probe groups up to a prime (211 or 101).
  constexpr cuda::std::size_t expected_capacity = double_hashing ? (cg_size == 1 ? 422 : 404) : 400;
  REQUIRE(keys.capacity() == expected_capacity);

  SECTION("Inserting 300 different keys uses 300 slots")
  {
    const auto first = cuda::counting_iterator<key_type>{0};
    keys.insert(context.stream, first, first + 300);
    REQUIRE(context.copies(keys, -1) == expected_capacity - 300);
  }

  SECTION("Inserting the same key 300 times uses 300 slots")
  {
    const auto first = cuda::constant_iterator<key_type>{0};
    keys.insert(context.stream, first, first + 300);
    REQUIRE(context.copies(keys, 0) == 300);
  }

  SECTION("Every key is absent before insertion and present afterward")
  {
    const auto first = cuda::counting_iterator<key_type>{0};
    auto found       = cuda::make_buffer<int>(context.stream, context.mr, num_keys, -1);
    keys.contains(context.stream, first, first + num_keys, found.begin());
    REQUIRE(context.all_equal(found.data(), num_keys, 0));
    keys.insert(context.stream, first, first + num_keys);
    keys.contains(context.stream, first, first + num_keys, found.begin());
    REQUIRE(context.all_equal(found.data(), num_keys, 1));
  }
}

C2H_TEST("fixed_capacity_multiset operations on another stream", "[container][stream]", key_types)
{
  using key_type         = c2h::get<0, TestType>;
  using probing          = cuco::linear_probing<1, cuda::hash<key_type, cuda::hash_algorithm::xxhash_32>>;
  constexpr int num_keys = 500'000;
  test_context context;
  const cuda::stream constructor_stream{context.stream.device()};
  multiset_type<key_type, probing> keys{constructor_stream, context.mr, 2 * num_keys, cuco::empty_key<key_type>{-1}};
  const auto first = cuda::counting_iterator<key_type>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, num_keys, -1);

  SECTION("Insert and look up on the second stream")
  {
    // Construction queues the initial fill on the first stream.
    constructor_stream.sync();
    keys.insert(context.stream, first, first + num_keys);
  }

  SECTION("Insert on the first stream and look up on the second")
  {
    keys.insert(constructor_stream, first, first + num_keys);
  }

  keys.contains(context.stream, first, first + num_keys, found.begin());
  REQUIRE(context.all_equal(found.data(), num_keys, 1));
}

C2H_TEST("fixed_capacity_multiset keeps each copy across bulk inserts", "[container]")
{
  using multiset = cuco::fixed_capacity_multiset<int>;
  using probing  = cuco::double_hashing<4, cuda::hash<int, cuda::hash_algorithm::xxhash_32>>;
  static_assert(cuda::std::is_same_v<multiset::probing_scheme_type, probing>);
  static_assert(multiset::bucket_size == 2);
  static_assert(!cuda::std::is_copy_constructible_v<multiset>);
  static_assert(!cuda::std::is_copy_assignable_v<multiset>);
  static_assert(cuda::std::is_nothrow_move_constructible_v<multiset>);
  static_assert(cuda::std::is_nothrow_move_assignable_v<multiset>);

  test_context context;
  multiset keys{context.stream, context.mr, cuda::std::size_t{6}, 0.5, cuco::empty_key{-1}};
  REQUIRE(keys.capacity() == cuco::make_valid_capacity<probing, 2>(cuda::std::size_t{6}, 0.5));

  const auto first = cuda::counting_iterator<int>{0};
  auto found       = cuda::make_buffer<int>(context.stream, context.mr, 4, 7);
  keys.insert(context.stream, first, first);
  REQUIRE(context.copies(keys, -1) == keys.capacity());
  keys.contains(context.stream, first, first, found.begin());
  REQUIRE(context.all_equal(found.data(), 4, 7));

  keys.insert(context.stream, first, first + 3);
  REQUIRE(context.copies(keys, -1) == keys.capacity() - 3);
  keys.insert_async(context.stream, first, first + 3);
  keys.contains_async(context.stream, first, first + 4, found.begin());

  for (int key = 0; key < 3; ++key)
  {
    REQUIRE(context.copies(keys, key) == 2);
  }
  int results[4]{};
  cuda::copy_bytes(context.stream, found, cuda::std::span<int>{results});
  context.stream.sync();
  REQUIRE(results[0] == 1);
  REQUIRE(results[1] == 1);
  REQUIRE(results[2] == 1);
  REQUIRE(results[3] == 0);

  keys.clear_async(context.stream);
  keys.contains(context.stream, first, first + 4, found.begin());
  REQUIRE(context.all_equal(found.data(), 4, 0));
  keys.insert(context.stream, first, first + 3);
  REQUIRE(context.copies(keys, -1) == keys.capacity() - 3);
  REQUIRE(context.copies(keys, 0) == 1);
}

template <class Multiset>
void check_full_multiset(Multiset& keys, test_context& context)
{
  using key_type      = typename Multiset::key_type;
  const auto first    = cuda::constant_iterator<key_type>{key_type{7}};
  const auto capacity = keys.capacity();
  keys.insert(context.stream, first, first + capacity + 1);
  REQUIRE(context.copies(keys, 7) == capacity);
  const auto extra = cuda::constant_iterator<key_type>{key_type{8}};
  keys.insert(context.stream, extra, extra + 1);
  REQUIRE(context.copies(keys, 8) == 0);
  REQUIRE(context.copies(keys, 7) == capacity);

  // A miss in a full table must stop after one trip through the probe sequence.
  const auto queries = cuda::counting_iterator<key_type>{7};
  auto found         = cuda::make_buffer<int>(context.stream, context.mr, 2, -1);
  keys.contains(context.stream, queries, queries + 2, found.begin());
  int results[2]{};
  cuda::copy_bytes(context.stream, found, cuda::std::span<int>{results});
  context.stream.sync();
  REQUIRE(results[0] == 1);
  REQUIRE(results[1] == 0);

  keys.clear(context.stream);
  REQUIRE(keys.capacity() == capacity);
  REQUIRE(context.copies(keys, keys.empty_key_sentinel()) == capacity);
  keys.insert(context.stream, first, first + 2);
  REQUIRE(context.copies(keys, 7) == 2);
}

C2H_TEST("fixed_capacity_multiset inserts repeated keys until all slots are full", "[container]")
{
  test_context context;

  SECTION("cooperative insertion")
  {
    cuco::fixed_capacity_multiset<int> keys{context.stream, context.mr, cuda::std::size_t{101}, cuco::empty_key{-1}};
    REQUIRE(keys.capacity() >= 101);
    check_full_multiset(keys, context);
  }

  SECTION("scalar insertion into subword slots")
  {
    using key_type       = cuda::std::uint8_t;
    using probing        = cuco::linear_probing<1, cuda::hash<key_type, cuda::hash_algorithm::xxhash_32>>;
    constexpr auto slots = cuco::make_valid_capacity<probing, 1>(cuda::std::size_t{31});
    using multiset       = cuco::
      fixed_capacity_multiset<key_type, slots, cuda::thread_scope_device, cuda::std::equal_to<key_type>, probing, 1>;
    multiset keys{context.stream, context.mr, cuco::empty_key<key_type>{255}, cuco::erased_key<key_type>{254}};
    REQUIRE(keys.ref().capacity() == slots);
    REQUIRE(keys.ref().erased_key_sentinel() == 254);
    check_full_multiset(keys, context);
  }
}
