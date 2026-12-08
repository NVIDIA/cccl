// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/__exception/cuda_error.h>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/detail/utility/cuda.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_set.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <testing.cuh>

#include "test_common.cuh"

using key_types     = c2h::type_list<cuda::std::uint8_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;
using cg_sizes      = c2h::type_list<int_c<1>, int_c<2>>;
using bucket_sizes  = c2h::type_list<int_c<1>, int_c<2>>;
using probing_kinds = c2h::type_list<int_c<0>, int_c<1>>;

template <class Key>
struct duplicate_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API Key operator()(int i) const noexcept
  {
    return static_cast<Key>(i % 17);
  }
};

struct is_odd
{
  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int value) const noexcept
  {
    return value % 2 != 0;
  }
};

struct matches_even_membership
{
  const int* results;
  int num_present;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    return results[i] == static_cast<int>(i < num_present && i % 2 == 0);
  }
};

// A selected query `i` finds the stored key `key_scale * i` when `i < num_present`; every other
// query writes the sentinel. Query `i` is selected when `i + select_offset` is a multiple of
// `select_every`.
template <class Key>
struct matches_find
{
  const Key* results{};
  int num_present = 0;
  Key sentinel{};
  int select_every  = 1;
  int select_offset = 0;
  int key_scale     = 1;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    const bool found = i < num_present && (i + select_offset) % select_every == 0;
    return results[i] == (found ? static_cast<Key>(key_scale * i) : sentinel);
  }
};

struct is_even
{
  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    return i % 2 == 0;
  }
};

// Input `i` finds the stored key `key_scale * i` when `i < num_stored`, and the sentinel otherwise.
// It reports an insertion only when `num_existing <= i < num_stored`.
template <class Key>
struct matches_insert_and_find
{
  const Key* found{};
  const int* inserted{};
  int num_existing{};
  int num_stored{};
  Key sentinel{};
  int key_scale = 1;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    const bool stored      = i < num_stored;
    const Key expected_key = stored ? static_cast<Key>(key_scale * i) : sentinel;
    return found[i] == expected_key && inserted[i] == static_cast<int>(i >= num_existing && stored);
  }
};

// Counts the callbacks per stored key through a non-const call operator. With `stride == 2`, only
// even keys are counted, at index `key / 2`, so a callback given an odd query key is not counted.
template <class Key>
struct record_visit
{
  int* visits{};
  int stride = 1;
  int calls  = 0;

  _CCCL_DEVICE_API void operator()(Key key) noexcept
  {
    ++calls;
    const int value = static_cast<int>(key);
    if (value % stride == 0)
    {
      cuda::atomic_ref<int, cuda::thread_scope_device>{visits[value / stride]}.fetch_add(1, cuda::memory_order_relaxed);
    }
  }
};

template <class Key>
struct is_below
{
  int bound;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(Key key) const noexcept
  {
    return static_cast<int>(key) < bound;
  }
};

struct is_negative
{
  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int value) const noexcept
  {
    return value < 0;
  }
};

C2H_TEST("fixed_capacity_set insert and contains", "[container]", key_types, cg_sizes, bucket_sizes, probing_kinds)
{
  using key_type                              = c2h::get<0, TestType>;
  [[maybe_unused]] constexpr int cg_size      = c2h::get<1, TestType>::value;
  [[maybe_unused]] constexpr int bucket_size  = c2h::get<2, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<3, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, cuda::hash<key_type>>,
                             cudax::cuco::double_hashing<cg_size, cuda::hash<key_type>>>;
  using set_type = cudax::cuco::fixed_capacity_set<
    key_type,
    cuda::std::dynamic_extent,
    cuda::thread_scope_device,
    cuda::std::equal_to<key_type>,
    probing_type,
    bucket_size>;

  // Both present and absent query keys fit the smallest key type, with room for sentinels.
  constexpr int num_keys    = 41;
  constexpr int num_queries = 2 * num_keys;
  test_context context;
  set_type set{
    context.stream, context.mr, cuda::std::size_t{num_keys} * 2, cudax::cuco::empty_key{static_cast<key_type>(-1)}};
  const auto first    = cuda::counting_iterator<key_type>{0};
  const auto sentinel = static_cast<key_type>(-1);
  const auto indices  = cuda::counting_iterator<int>{0};
  // Offset from the keys so that `pred(query_stencil[i])` and `pred(first[i])` disagree.
  constexpr int stencil_offset = 1;
  const auto query_stencil     = cuda::counting_iterator<int>{stencil_offset};
  auto found                   = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 7);
  auto found_keys              = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, key_type{7});
  const auto find_matches      = [&](int num_present, int select_every) {
    return cuda::std::all_of(
      context.policy(),
      indices,
      indices + num_queries,
      matches_find<key_type>{found_keys.data(), num_present, sentinel, select_every, stencil_offset});
  };
  const auto insert_and_find_matches = [&](int count, int num_existing, int num_stored) {
    return cuda::std::all_of(
      context.policy(),
      indices,
      indices + count,
      matches_insert_and_find<key_type>{found_keys.data(), found.data(), num_existing, num_stored, sentinel});
  };

  REQUIRE(set.insert(context.stream, first, first) == 0);
  set.insert_async(context.stream, first, first);
  set.contains(context.stream, first, first, found.begin());
  set.contains_async(context.stream, first, first, found.begin());
  set.contains_if(context.stream, first, first, query_stencil, is_odd{}, found.begin());
  set.contains_if_async(context.stream, first, first, query_stencil, is_odd{}, found.begin());
  set.insert_and_find(context.stream, first, first, found_keys.begin(), found.begin());
  set.insert_and_find_async(context.stream, first, first, found_keys.begin(), found.begin());
  REQUIRE(context.all_equal(found.data(), num_queries, 7));
  set.find(context.stream, first, first, found_keys.begin());
  set.find_async(context.stream, first, first, found_keys.begin());
  set.find_if(context.stream, first, first, query_stencil, is_even{}, found_keys.begin());
  set.find_if_async(context.stream, first, first, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(cuda::std::all_of(context.policy(), found_keys.begin(), found_keys.end(), cuda::equal_to_value{key_type{7}}));

  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, 0));
  set.find(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(0, 1));
  REQUIRE(set.insert(context.stream, first, first + num_keys / 2) == num_keys / 2);
  set.insert_async(context.stream, first + num_keys / 2, first + num_keys);
  set.contains_async(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));
  set.contains_if(context.stream, first, first + num_queries, query_stencil, is_odd{}, found.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(),
    cuda::counting_iterator<int>{0},
    cuda::counting_iterator<int>{num_queries},
    matches_even_membership{found.data(), num_keys}));
  set.find(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(num_keys, 1));
  set.find_if_async(context.stream, first, first + num_queries, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(find_matches(num_keys, 2));
  set.find_if(context.stream, first, first + num_queries, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(find_matches(num_keys, 2));
  set.find_async(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(num_keys, 1));
  REQUIRE(set.insert(context.stream, first, first + num_keys) == 0);
  auto retrieved           = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, cuda::no_init);
  const auto retrieved_end = set.retrieve_all(context.stream, retrieved.data());
  REQUIRE(retrieved_end - retrieved.data() == num_keys);
  cuda::std::sort(context.policy(), retrieved.data(), retrieved_end);
  REQUIRE(cuda::std::equal(context.policy(), retrieved.data(), retrieved_end, first));

  // Each present key is visited exactly once; absent keys and empty ranges invoke no callback.
  auto visits = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 0);
  set.for_each(context.stream, first, first, record_visit<key_type>{visits.data()});
  set.for_each_async(context.stream, first, first, record_visit<key_type>{visits.data()});
  set.for_each_async(context.stream, first, first + num_queries, record_visit<key_type>{visits.data()});
  REQUIRE(context.matches(visits.data(), num_queries, num_keys));
  set.contains(context.stream, first, first + num_queries, cuda::discard_iterator{});
  set.find(context.stream, first, first + num_queries, cuda::discard_iterator{});

  set.clear_async(context.stream);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, 0));
  set.for_each(context.stream, first, first + num_queries, record_visit<key_type>{visits.data()});
  REQUIRE(context.matches(visits.data(), num_queries, num_keys));
  REQUIRE(set.retrieve_all(context.stream, retrieved.data()) == retrieved.data());

  // Duplicates within one launch must be counted once even under contention.
  const auto duplicates = cuda::transform_iterator{cuda::counting_iterator<int>{0}, duplicate_key<key_type>{}};
  REQUIRE(set.insert(context.stream, duplicates, duplicates + 400) == 17);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, 17));

  // Every duplicate finds the stored key, and exactly one input per distinct key is inserted.
  set.clear(context.stream);
  set.insert_and_find(context.stream, duplicates, duplicates + num_queries, found_keys.begin(), found.begin());
  REQUIRE(cuda::std::equal(context.policy(), found_keys.begin(), found_keys.end(), duplicates));
  REQUIRE(cuda::std::count(context.policy(), found.data(), found.data() + num_queries, 1) == 17);

  // The 17 stored keys are found without insertion; the remaining keys are new.
  set.insert_and_find_async(context.stream, first, first + num_queries, found_keys.begin(), found.begin());
  REQUIRE(insert_and_find_matches(num_queries, 17, num_queries));

  set.clear(context.stream);
  set.insert_async(context.stream, first, first + num_keys);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));

  const auto initial_capacity = set.capacity();
  set.rehash(context.stream);
  set.rehash_async(context.stream);
  REQUIRE(set.capacity() == initial_capacity);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));
  set.rehash(context.stream, 2 * initial_capacity);
  REQUIRE(set.capacity() >= 2 * initial_capacity);
  set.rehash_async(context.stream, initial_capacity);
  REQUIRE(set.capacity() == initial_capacity);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys));
  REQUIRE(set.insert(context.stream, first, first + num_keys) == 0);

  // The stencil is negative only for the first half while every key is nonnegative, so the stencil, not the key,
  // selects the first half.
  const auto stencil = cuda::counting_iterator<int>{-num_keys / 2};
  set.clear(context.stream);
  REQUIRE(set.insert_if(context.stream, first, first + num_keys, stencil, is_negative{}) == num_keys / 2);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys / 2));

  set.clear(context.stream);
  set.insert_if_async(context.stream, first, first + num_keys, stencil, is_negative{});
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_keys / 2));

  set_type full{context.stream, context.mr, cuda::std::size_t{13}, cudax::cuco::empty_key{static_cast<key_type>(-1)}};
  const int capacity = static_cast<int>(full.capacity());
  REQUIRE(full.insert(context.stream, first, first + capacity) == full.capacity());
  REQUIRE(full.insert(context.stream, first, first + capacity) == 0);
  REQUIRE(full.insert(context.stream, first + capacity, first + capacity + 1) == 0);
  const auto full_end = full.retrieve_all(context.stream, retrieved.data());
  REQUIRE(full_end - retrieved.data() == capacity);
  cuda::std::sort(context.policy(), retrieved.data(), full_end);
  REQUIRE(cuda::std::equal(context.policy(), retrieved.data(), full_end, first));
  full.insert_async(context.stream, first + capacity, first + capacity + 1);
  full.contains(context.stream, first, first + capacity + 1, found.begin());
  REQUIRE(context.matches(found.data(), capacity + 1, capacity));
  full.find(context.stream, first, first + capacity + 1, found_keys.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(), indices, indices + capacity + 1, matches_find<key_type>{found_keys.data(), capacity, sentinel}));
  full.insert_and_find(context.stream, first, first + capacity + 1, found_keys.begin(), found.begin());
  REQUIRE(insert_and_find_matches(capacity + 1, capacity, capacity));
}

#if _CCCL_HAS_EXCEPTIONS()
C2H_TEST("fixed_capacity_set insert_and_find reports launch failures", "[container]")
{
  using key_type     = cuda::std::int32_t;
  using probing_type = cudax::cuco::linear_probing<1, cuda::hash<key_type>>;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    probing_type>;
  using index_type = cuda::std::int64_t;

  const test_context context{};
  set_type set{context.stream, context.mr, cuda::std::size_t{16}, cudax::cuco::empty_key{key_type{-1}}};
  context.stream.sync();

  // Constant/discard iterators describe a large range without allocating it. Its
  // grid exceeds the device limit but fits the unsigned launch dimension, so the
  // driver rejects the launch before executing any input or output access.
  const auto max_grid_x           = cuda::device_attributes::max_grid_dim_x(context.stream.device());
  const index_type invalid_grid_x = static_cast<index_type>(max_grid_x) + 1;
  REQUIRE(invalid_grid_x <= cuda::std::numeric_limits<unsigned>::max());
  const index_type num_inputs =
    invalid_grid_x * cudax::cuco::detail::__default_stride * cudax::cuco::detail::__default_block_size;
  REQUIRE(
    cudax::cuco::detail::__grid_size(num_inputs, set_type::cg_size) == static_cast<cuda::std::size_t>(invalid_grid_x));

  const auto first   = cuda::constant_iterator<key_type, index_type>{key_type{0}};
  const auto last    = first + num_inputs;
  const auto discard = cuda::discard_iterator{};
  REQUIRE_THROWS_AS(set.insert_and_find_async(context.stream, first, last, discard, discard), cuda::cuda_error);
  REQUIRE_THROWS_AS(set.insert_and_find(context.stream, first, last, discard, discard), cuda::cuda_error);
  REQUIRE_NOTHROW(set.insert_and_find(context.stream, first, first + 1, discard, discard));
}
#endif // _CCCL_HAS_EXCEPTIONS()

struct insert_key
{
  int value;

  [[nodiscard]] _CCCL_HOST_DEVICE_API explicit operator int() const noexcept
  {
    return value;
  }
};

// No conversion to the stored key type: lookup must use the supplied hash and equality.
struct query_key
{
  int value;
};

struct heterogeneous_hash
{
  cuda::std::uint32_t seed = 0;

  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(int value) const noexcept
  {
    return static_cast<cuda::std::uint32_t>(value / 2) ^ seed;
  }

  template <class Key>
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(Key key) const noexcept
  {
    return operator()(key.value);
  }
};

struct heterogeneous_equal
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(int lhs, int rhs) const noexcept
  {
    return lhs / 2 == rhs / 2;
  }

  template <class Key>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(Key lhs, int rhs) const noexcept
  {
    return operator()(lhs.value, rhs);
  }
};

template <class Key>
struct make_heterogeneous_key
{
  int offset;

  [[nodiscard]] _CCCL_HOST_DEVICE_API Key operator()(int i) const noexcept
  {
    return Key{(2 * i) + offset};
  }
};

C2H_TEST(
  "fixed_capacity_set heterogeneous keys and custom equivalence", "[container][heterogeneous]", cg_sizes, probing_kinds)
{
  [[maybe_unused]] constexpr int cg_size      = c2h::get<0, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<1, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, heterogeneous_hash>,
                             cudax::cuco::double_hashing<cg_size, heterogeneous_hash>>;
  using set_type = cudax::cuco::
    fixed_capacity_set<int, cuda::std::dynamic_extent, cuda::thread_scope_device, heterogeneous_equal, probing_type>;
  constexpr int num_keys = 37;
  test_context context;
  set_type set{context.stream, context.mr, cuda::std::size_t{100}, cudax::cuco::empty_key{-100}, {}, probing_type{}};
  const auto first      = cuda::counting_iterator<int>{0};
  const auto input      = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{0}};
  const auto equivalent = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{1}};
  const auto queries    = cuda::transform_iterator{first, make_heterogeneous_key<query_key>{1}};
  auto found            = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, -1);

  set.contains(context.stream, queries, queries + 2 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 2 * num_keys, 0));
  REQUIRE(set.insert(context.stream, input, input + num_keys) == num_keys);
  REQUIRE(set.insert(context.stream, equivalent, equivalent + num_keys) == 0);
  set.contains_async(context.stream, queries, queries + 2 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys));

  // find returns the stored key `2 * i`, not the equivalent query `2 * i + 1`.
  set.find(context.stream, queries, queries + 2 * num_keys, found.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(), first, first + 2 * num_keys, matches_find<int>{found.data(), num_keys, -100, 1, 0, 2}));

  // insert_and_find returns the stored key `2 * i`, not the equivalent input `2 * i + 1`.
  auto inserted = cuda::make_buffer<int>(context.stream, context.mr, num_keys, -1);
  set.insert_and_find(context.stream, equivalent, equivalent + num_keys, found.begin(), inserted.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(),
    first,
    first + num_keys,
    matches_insert_and_find<int>{found.data(), inserted.data(), num_keys, num_keys, -100, 2}));

  // The callback receives the stored even key, not the odd query.
  auto visits = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, 0);
  set.for_each(context.stream, queries, queries + 2 * num_keys, record_visit<int>{visits.data(), 2});
  REQUIRE(context.matches(visits.data(), 2 * num_keys, num_keys));
}

C2H_TEST("fixed_capacity_set operations on another stream", "[container][stream]", key_types)
{
  using key_type         = c2h::get<0, TestType>;
  constexpr int num_keys = 100;
  const auto first       = cuda::counting_iterator<key_type>{0};
  test_context context;
  const cuda::stream other{context.stream.device()};
  cudax::cuco::fixed_capacity_set<key_type> set{
    context.stream, context.mr, num_keys * 2, cudax::cuco::empty_key{static_cast<key_type>(-1)}};
  auto found = cuda::make_buffer<int>(other, context.mr, num_keys, 0);
  // CCCL construction is asynchronous: establish the dependency before switching streams.
  context.stream.sync();
  REQUIRE(set.insert(other, first, first + num_keys) == num_keys);
  set.contains(other, first, first + num_keys, found.begin());
  REQUIRE(context.all_equal(found.data(), num_keys, 1));

  set.clear(context.stream);
  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);
  set.contains(other, first, first + num_keys, found.begin());
  REQUIRE(context.all_equal(found.data(), num_keys, 1));
}

struct hashed_key
{
  cuda::std::uint32_t hash;
  cuda::std::int32_t value;
};

struct stored_hash
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(hashed_key key) const noexcept
  {
    return key.hash;
  }
};

struct distinct_keys
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(hashed_key, hashed_key) const noexcept
  {
    return false;
  }
};

struct make_hashed_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API hashed_key operator()(cuda::std::int32_t value) const noexcept
  {
    return {static_cast<cuda::std::uint32_t>(cuda::hash<cuda::std::int32_t>{}(value)), value};
  }
};

C2H_TEST("fixed_capacity_set custom key atomic storage regression", "[container][atomic]")
{
  // cuCollections regression for spark-rapids#12586 / cudf#18587: a key storing its
  // hash must remain valid when copied through the packed atomic representation.
  using set_type =
    cudax::cuco::fixed_capacity_set<hashed_key,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    distinct_keys,
                                    cudax::cuco::linear_probing<1, stored_hash>>;
  constexpr int num_keys = 100'000;
  const test_context context{};
  set_type set{context.stream,
               context.mr,
               num_keys,
               0.5,
               cudax::cuco::empty_key{hashed_key{cuda::std::numeric_limits<cuda::std::uint32_t>::max(), -1}}};
  const auto first = cuda::transform_iterator{cuda::counting_iterator<cuda::std::int32_t>{0}, make_hashed_key{}};
  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);
}

C2H_TEST("fixed_capacity_set large input regression", "[container][.large]", cg_sizes)
{
  // The upstream 1.2B-key regression needs about 30 GiB. Opt in with '[.large]'.
  using key_type        = cuda::std::int64_t;
  constexpr int cg_size = c2h::get<0, TestType>::value;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    cudax::cuco::double_hashing<cg_size, cuda::hash<key_type>>>;
  constexpr cuda::std::size_t num_keys = 1'200'000'000;
  test_context context;
  set_type set{context.stream, context.mr, num_keys * 2, cudax::cuco::empty_key<key_type>{-1}};
  const auto first = cuda::counting_iterator<key_type>{0};
  auto found       = cuda::make_buffer<bool>(context.stream, context.mr, num_keys, cuda::no_init);
  set.contains(context.stream, first, first + num_keys, found.begin());
  REQUIRE(cuda::std::none_of(context.policy(), found.begin(), found.end(), cuda::std::identity{}));
  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);
  set.contains(context.stream, first, first + num_keys, found.begin());
  REQUIRE(cuda::std::all_of(context.policy(), found.begin(), found.end(), cuda::std::identity{}));
  auto retrieved           = cuda::make_buffer<key_type>(context.stream, context.mr, num_keys, cuda::no_init);
  const auto retrieved_end = set.retrieve_all(context.stream, retrieved.data());
  REQUIRE(static_cast<cuda::std::size_t>(retrieved_end - retrieved.data()) == num_keys);
  REQUIRE(cuda::std::all_of(
    context.policy(), retrieved.data(), retrieved_end, is_below<key_type>{static_cast<int>(num_keys)}));
}

// Scalar bulk find stages its results in shared memory, which must not default construct the key.
struct no_default_ctor_key
{
  cuda::std::int32_t value;

  _CCCL_HOST_DEVICE_API constexpr explicit no_default_ctor_key(cuda::std::int32_t value) noexcept
      : value{value}
  {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(no_default_ctor_key lhs, no_default_ctor_key rhs) noexcept
  {
    return lhs.value == rhs.value;
  }
};

static_assert(!cuda::std::is_default_constructible_v<no_default_ctor_key>);

struct make_no_default_ctor_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API no_default_ctor_key operator()(cuda::std::int32_t value) const noexcept
  {
    return no_default_ctor_key{value};
  }
};

C2H_TEST("fixed_capacity_set find supports a key without a default constructor", "[container]")
{
  using key_type = no_default_ctor_key;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    cudax::cuco::linear_probing<1, cuda::hash<key_type>>>;
  constexpr int num_queries = 100;
  constexpr key_type sentinel{-1};
  test_context context;
  const set_type set{context.stream, context.mr, cuda::std::size_t{num_queries}, cudax::cuco::empty_key{sentinel}};
  const auto indices = cuda::counting_iterator<int>{0};
  const auto first   = cuda::transform_iterator{indices, make_no_default_ctor_key{}};
  auto found         = cuda::make_buffer<key_type>(context.stream, context.mr, 2 * num_queries, cuda::no_init);

  // Host compilers without the bit_cast builtin cannot insert such a key, so the set stays empty
  // and every query writes the sentinel.
  set.find(context.stream, first, first + num_queries, found.begin());
  set.find_if(context.stream, first, first + num_queries, indices, is_even{}, found.begin() + num_queries);
  REQUIRE(cuda::std::all_of(context.policy(), found.begin(), found.end(), cuda::equal_to_value{sentinel}));
}
