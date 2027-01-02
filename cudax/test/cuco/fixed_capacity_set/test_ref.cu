// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda_fp16.h>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/launch>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/type_traits>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_set.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_set_ref.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <cooperative_groups.h>
#include <testing.cuh>

#include "test_common.cuh"
#include <cooperative_groups/reduce.h>

// %PARAM% TEST_CG_SIZE cg 1:2

using key_types = c2h::type_list<cuda::std::uint8_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;
using cg_sizes  = c2h::type_list<int_c<TEST_CG_SIZE>>;
using scopes    = c2h::type_list<cuda::std::integral_constant<cuda::thread_scope, cuda::thread_scope_device>,
                                 cuda::std::integral_constant<cuda::thread_scope, cuda::thread_scope_block>>;
using extents   = c2h::type_list<cuda::std::false_type, cuda::std::true_type>;

struct half_key
{
  __half2 bits{};
};

// This test deliberately uses representation equality, including NaN and signed-zero bits.
template <>
inline constexpr bool cuda::is_bitwise_comparable_v<half_key> = true;
static_assert(cuda::is_trivially_copyable_v<half_key>);

template <class Key>
[[nodiscard]] _CCCL_HOST_DEVICE_API Key make_ref_key(int value) noexcept
{
  if constexpr (cuda::std::is_same_v<Key, half_key>)
  {
    return cuda::std::bit_cast<half_key>(static_cast<cuda::std::uint32_t>(value));
  }
  else
  {
    return static_cast<Key>(value);
  }
}

struct half_equal
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(half_key lhs, half_key rhs) const noexcept
  {
    return cuda::std::bit_cast<cuda::std::uint32_t>(lhs) == cuda::std::bit_cast<cuda::std::uint32_t>(rhs);
  }
};

struct half_hash
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(half_key key) const noexcept
  {
    return cuda::std::bit_cast<cuda::std::uint32_t>(key);
  }
};

struct constant_hash
{
  template <class Key>
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(Key) const noexcept
  {
    return 0;
  }
};

// Whether `insert_and_find` returned the expected insertion status and an iterator to a stored key equivalent to
// `key`.
template <class Ref, class Result>
[[nodiscard]] _CCCL_DEVICE_API bool
found_stored_key(const Ref& ref, Result result, typename Ref::key_type key, bool expected_inserted)
{
  static_assert(cuda::std::is_same_v<Result, cuda::std::pair<typename Ref::const_iterator, bool>>);
  const auto [found, inserted] = result;
  return inserted == expected_inserted && found >= ref.begin() && found < ref.end() && ref.key_eq()(key, *found);
}

// Counts the callbacks given a key equivalent to `expected` through a non-const call operator.
template <class Ref>
struct count_matches
{
  typename Ref::key_type expected;
  int count = 0;

  _CCCL_DEVICE_API void operator()(typename Ref::key_type key) noexcept
  {
    count += static_cast<int>(typename Ref::key_equal{}(key, expected));
  }
};

// Returns the number of matching callbacks across the group, which is one if `key` is present.
template <bool Cooperative, class Ref, class Group>
[[nodiscard]] _CCCL_DEVICE_API int count_for_each(const Ref& ref, const Group& group, typename Ref::key_type key)
{
  count_matches<Ref> callback{key};
  if constexpr (Cooperative)
  {
    ref.for_each(group, key, callback);
  }
  else
  {
    ref.for_each(key, callback);
  }
  return cooperative_groups::reduce(group, callback.count, cooperative_groups::plus<int>{});
}

// The cooperative count returns a per-thread contribution.
template <class Ref, class Group>
[[nodiscard]] _CCCL_DEVICE_API auto count_across_group(const Ref& ref, const Group& group, typename Ref::key_type key)
{
  return cooperative_groups::reduce(group, ref.count(group, key), cooperative_groups::plus<typename Ref::size_type>{});
}

struct exercise_ref
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref, int* results) const
  {
    using key_type     = typename Ref::key_type;
    const auto group   = cooperative_groups::tiled_partition<Ref::cg_size>(cooperative_groups::this_thread_block());
    const int capacity = static_cast<int>(ref.capacity());
    bool success       = true;
    for (int i = 0; i < capacity; ++i)
    {
      const auto key = make_ref_key<key_type>(i);
      // Odd keys are inserted by insert_and_find, even keys by insert.
      const bool use_insert_and_find = i % 2 != 0;
      success                        = count_across_group(ref, group, key) == 0 && success;
      bool inserted;
      if constexpr (Ref::cg_size == 1)
      {
        success  = !ref.contains(key) && success;
        success  = ref.count(key) == 0 && success;
        success  = count_for_each<false>(ref, group, key) == 0 && success;
        inserted = use_insert_and_find ? found_stored_key(ref, ref.insert_and_find(key), key, true) : ref.insert(key);
      }
      else
      {
        success  = !ref.contains(group, key) && success;
        success  = count_for_each<true>(ref, group, key) == 0 && success;
        inserted = use_insert_and_find ? found_stored_key(ref, ref.insert_and_find(group, key), key, true)
                                       : ref.insert(group, key);
      }
      group.sync();
      success = inserted && success;
      // Also exercise the cooperative overloads when cg_size is one.
      success = ref.contains(group, key) && success;
      success = !ref.insert(group, key) && success;
      success = found_stored_key(ref, ref.insert_and_find(group, key), key, false) && success;
      success = count_across_group(ref, group, key) == 1 && success;
      success = count_for_each<true>(ref, group, key) == 1 && success;
      if constexpr (Ref::cg_size == 1)
      {
        success = found_stored_key(ref, ref.insert_and_find(key), key, false) && success;
        success = ref.count(key) == 1 && success;
        success = count_for_each<false>(ref, group, key) == 1 && success;
      }
      group.sync();
    }

    const auto absent = make_ref_key<key_type>(capacity);
    const auto full   = cuda::std::pair{typename Ref::const_iterator{ref.end()}, false};
    success           = !ref.insert(group, absent) && success;
    success           = !ref.contains(group, absent) && success;
    success           = ref.insert_and_find(group, absent) == full && success;
    success           = count_across_group(ref, group, absent) == 0 && success;
    success           = count_for_each<true>(ref, group, absent) == 0 && success;
    if constexpr (Ref::cg_size == 1)
    {
      success = !ref.insert(absent) && success;
      success = !ref.contains(absent) && success;
      success = ref.insert_and_find(absent) == full && success;
      success = ref.count(absent) == 0 && success;
      success = count_for_each<false>(ref, group, absent) == 0 && success;
    }
    group.sync();
    if (group.thread_rank() == 0)
    {
      results[0] = static_cast<int>(success);
    }
  }
};

C2H_TEST("fixed_capacity_set external storage ref", "[container][ref]", key_types, cg_sizes, scopes, extents)
{
  using key_type                                = c2h::get<0, TestType>;
  [[maybe_unused]] constexpr int cg_size        = c2h::get<1, TestType>::value;
  [[maybe_unused]] constexpr auto scope         = c2h::get<2, TestType>::value;
  [[maybe_unused]] constexpr bool static_extent = c2h::get<3, TestType>::value;
  using probing_type                            = cudax::cuco::linear_probing<cg_size, constant_hash>;
  constexpr auto capacity                       = cudax::cuco::make_valid_capacity<probing_type, 1>(17);
  using ref_type                                = cudax::cuco::fixed_capacity_set_ref<
    key_type,
    scope,
    cuda::std::equal_to<key_type>,
    probing_type,
    1,
    static_extent ? capacity : cuda::std::dynamic_extent>;
  static_assert(cuda::std::is_same_v<typename ref_type::key_type, typename ref_type::value_type>);
  static_assert(ref_type::capacity_v == (static_extent ? capacity : cuda::std::dynamic_extent));
  static_assert(ref_type::thread_scope == scope);

  test_context context;
  const auto sentinel = static_cast<key_type>(-1);
  // Subword atomics touch a complete 32-bit word, including the final slot's padding.
  // The ref still sees only the logical capacity, not the padded backing allocation.
  constexpr auto allocation_bytes = (capacity * sizeof(key_type) + 3) / 4 * 4;
  constexpr auto allocation_size  = allocation_bytes / sizeof(key_type);
  constexpr auto alignment        = sizeof(key_type) < 4 ? 4 : sizeof(key_type);
  auto slots                      = cuda::make_buffer<key_type>(context.stream, context.mr, allocation_size, sentinel);
  REQUIRE(reinterpret_cast<cuda::std::uintptr_t>(slots.data()) % alignment == 0);
  auto results = cuda::make_buffer<int>(context.stream, context.mr, 1, 0);
  const ref_type ref{
    cudax::cuco::empty_key{sentinel}, {}, probing_type{}, typename ref_type::storage_span_type{slots.data(), capacity}};
  REQUIRE(ref.capacity() == capacity);
  REQUIRE(ref.data() == slots.data());
  REQUIRE(ref.begin() == slots.data());
  REQUIRE(ref.end() == slots.data() + capacity);
  REQUIRE(ref.empty_key_sentinel() == sentinel);
  REQUIRE(ref.erased_key_sentinel() == sentinel);

  cuda::launch(context.stream,
               cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<cg_size>()),
               exercise_ref{},
               ref,
               results.data());
  REQUIRE(context.all_equal(results.data(), 1, 1));
}

C2H_TEST("fixed_capacity_set CUDA-trivially-copyable key", "[container][ref]", cg_sizes)
{
  [[maybe_unused]] constexpr int cg_size = c2h::get<0, TestType>::value;
  using probing_type                     = cudax::cuco::linear_probing<cg_size, half_hash>;
  using ref_type =
    cudax::cuco::fixed_capacity_set_ref<half_key, cuda::thread_scope_device, half_equal, probing_type, 1>;
  constexpr auto capacity = cudax::cuco::make_valid_capacity<probing_type, 1>(17);
  const auto sentinel     = make_ref_key<half_key>(-1);
  test_context context;
  auto slots   = cuda::make_buffer<half_key>(context.stream, context.mr, capacity, sentinel);
  auto results = cuda::make_buffer<int>(context.stream, context.mr, 1, 0);
  const ref_type ref{cudax::cuco::empty_key{sentinel}, {}, {}, {slots.data(), capacity}};
  cuda::launch(context.stream,
               cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<cg_size>()),
               exercise_ref{},
               ref,
               results.data());
  REQUIRE(context.all_equal(results.data(), 1, 1));
}

// Erases each key of a full set in turn. Every probe starts at the first slot, so the erased slot
// precedes the keys stored behind it, and only that slot can take an insertion.
struct exercise_erase
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref, int* results) const
  {
    using key_type     = typename Ref::key_type;
    const auto group   = cooperative_groups::tiled_partition<Ref::cg_size>(cooperative_groups::this_thread_block());
    const int capacity = static_cast<int>(ref.capacity());
    bool success       = true;
    for (int i = 0; i < capacity; ++i)
    {
      success = ref.insert(group, make_ref_key<key_type>(i)) && success;
    }
    success = !ref.erase(group, make_ref_key<key_type>(capacity)) && success;

    for (int i = 0; i < capacity; ++i)
    {
      const auto key = make_ref_key<key_type>(i);
      // Odd keys also exercise the cooperative erase overload when cg_size is one, and are inserted
      // again by insert; even keys are inserted again by insert_and_find.
      const bool use_group = i % 2 != 0;
      bool erased;
      if constexpr (Ref::cg_size == 1)
      {
        erased = use_group ? ref.erase(group, key) : ref.erase(key);
      }
      else
      {
        erased = ref.erase(group, key);
      }
      success = erased && success;
      success = !ref.contains(group, key) && success;
      success = !ref.erase(group, key) && success;

      // A key stored behind the erased slot is found there instead of being inserted again.
      const auto stored = make_ref_key<key_type>((i + 1) % capacity);
      success           = ref.contains(group, stored) && success;
      success           = count_for_each<true>(ref, group, stored) == 1 && success;
      success           = !ref.insert(group, stored) && success;
      success           = found_stored_key(ref, ref.insert_and_find(group, stored), stored, false) && success;
      if constexpr (Ref::cg_size == 1)
      {
        success = count_for_each<false>(ref, group, stored) == 1 && success;
        success = !ref.insert(stored) && success;
        success = found_stored_key(ref, ref.insert_and_find(stored), stored, false) && success;
      }

      const bool inserted =
        use_group ? ref.insert(group, key) : found_stored_key(ref, ref.insert_and_find(group, key), key, true);
      success = inserted && success;
      success = ref.contains(group, key) && success;
      group.sync();
    }

    // Leave every other key erased, so the keys still stored are behind erased slots.
    for (int i = 0; i < capacity; i += 2)
    {
      success = ref.erase(group, make_ref_key<key_type>(i)) && success;
    }

    if (group.thread_rank() == 0)
    {
      results[0] = static_cast<int>(success);
    }
  }
};

// Inserts every key from each cooperative group of the block, starting at a different key per group.
struct insert_all_keys
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref) const
  {
    using key_type     = typename Ref::key_type;
    const auto block   = cooperative_groups::this_thread_block();
    const auto group   = cooperative_groups::tiled_partition<Ref::cg_size>(block);
    const int capacity = static_cast<int>(ref.capacity());
    const int offset   = static_cast<int>(block.thread_rank()) / Ref::cg_size;
    for (int i = 0; i < capacity; ++i)
    {
      ref.insert(group, make_ref_key<key_type>((i + offset) % capacity));
    }
  }
};

// Keys of at least four bytes need no padded storage.
using word_key_types = c2h::type_list<cuda::std::int32_t, cuda::std::int64_t>;

C2H_TEST("fixed_capacity_set_ref erase", "[container][ref][erase]", word_key_types, cg_sizes, scopes)
{
  using key_type                         = c2h::get<0, TestType>;
  [[maybe_unused]] constexpr int cg_size = c2h::get<1, TestType>::value;
  [[maybe_unused]] constexpr auto scope  = c2h::get<2, TestType>::value;
  using probing_type                     = cudax::cuco::linear_probing<cg_size, constant_hash>;
  using ref_type = cudax::cuco::fixed_capacity_set_ref<key_type, scope, cuda::std::equal_to<key_type>, probing_type, 1>;
  constexpr auto capacity = cudax::cuco::make_valid_capacity<probing_type, 1>(17);

  test_context context;
  const auto empty  = static_cast<key_type>(-1);
  const auto erased = static_cast<key_type>(-2);
  auto slots        = cuda::make_buffer<key_type>(context.stream, context.mr, capacity, empty);
  auto results      = cuda::make_buffer<int>(context.stream, context.mr, 1, 0);
  const ref_type ref{
    cudax::cuco::empty_key{empty}, cudax::cuco::erased_key{erased}, {}, probing_type{}, {slots.data(), capacity}};
  REQUIRE(ref.erased_key_sentinel() == erased);
  REQUIRE(ref.rebind_key_eq(cuda::std::equal_to<key_type>{}).erased_key_sentinel() == erased);
  REQUIRE(ref.rebind_hash_function(constant_hash{}).erased_key_sentinel() == erased);

  cuda::launch(context.stream,
               cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<cg_size>()),
               exercise_erase{},
               ref,
               results.data());
  REQUIRE(context.all_equal(results.data(), 1, 1));

  // Repeated keys compete for the erased slots while the keys stored behind those slots are
  // inserted again: every key ends up stored once.
  cuda::launch(context.stream, cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<256>()), insert_all_keys{}, ref);
  cuda::std::sort(context.policy(), slots.data(), slots.data() + capacity);
  REQUIRE(
    cuda::std::equal(context.policy(), slots.data(), slots.data() + capacity, cuda::counting_iterator<key_type>{0}));
}

struct offset_hash
{
  int offset = 0;
  int seed   = 0;

  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint64_t operator()(int key) const noexcept
  {
    // Index reduction uses the high hash bits, so spread them with a Fibonacci multiplier.
    return (static_cast<cuda::std::uint64_t>(key - offset) * 0x9E3779B97F4A7C15ULL)
         + static_cast<cuda::std::uint64_t>(seed);
  }
};

struct offset_equal
{
  int offset;

  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(int probe_key, int stored_key) const noexcept
  {
    return probe_key - offset == stored_key;
  }
};

// Queries `i + offset` for each `i`, which only the rebound predicate and hash map back to stored key `i`.
struct contains_offset_keys
{
  template <class Ref, class Hash>
  _CCCL_DEVICE_API void operator()(Ref ref, Hash hash, int offset, int* found) const
  {
    const auto group    = cooperative_groups::tiled_partition<Ref::cg_size>(cooperative_groups::this_thread_block());
    const int index     = static_cast<int>(threadIdx.x) / Ref::cg_size;
    const auto rebound  = ref.rebind_key_eq(offset_equal{offset}).rebind_hash_function(hash);
    const bool contains = rebound.contains(group, index + offset);
    if (group.thread_rank() == 0)
    {
      found[index] = static_cast<int>(contains);
    }
  }
};

using probing_kinds = c2h::type_list<int_c<0>, int_c<1>>;

C2H_TEST("fixed_capacity_set_ref rebind", "[container][ref][rebind]", key_types, cg_sizes, probing_kinds)
{
  using key_type                              = c2h::get<0, TestType>;
  [[maybe_unused]] constexpr int cg_size      = c2h::get<1, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<2, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, offset_hash>,
                             cudax::cuco::double_hashing<cg_size, offset_hash>>;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    probing_type>;

  constexpr int num_keys = 32;
  constexpr int offset   = 64;
  test_context context;
  const auto make_hash = [](int hash_offset) {
    if constexpr (probing_kind == 0)
    {
      return offset_hash{hash_offset, 0};
    }
    else
    {
      return cuda::std::tuple<offset_hash, offset_hash>{offset_hash{hash_offset, 0}, offset_hash{hash_offset, 1}};
    }
  };
  set_type set{
    context.stream,
    context.mr,
    cuda::std::size_t{2 * num_keys},
    cudax::cuco::empty_key{static_cast<key_type>(-1)},
    {},
    probing_type{make_hash(0)}};
  const auto first = cuda::counting_iterator<key_type>{0};
  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);

  const auto hash    = make_hash(offset);
  const auto ref     = set.ref();
  const auto rebound = ref.rebind_key_eq(offset_equal{offset}).rebind_hash_function(hash);
  static_assert(cuda::std::is_same_v<typename decltype(rebound)::key_equal, offset_equal>);
  static_assert(cuda::std::is_same_v<typename decltype(rebound)::probing_scheme_type, probing_type>);
  REQUIRE(rebound.data() == ref.data());
  REQUIRE(rebound.capacity() == ref.capacity());
  REQUIRE(rebound.empty_key_sentinel() == ref.empty_key_sentinel());

  auto found = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, -1);
  cuda::launch(
    context.stream,
    cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<2 * num_keys * cg_size>()),
    contains_offset_keys{},
    ref,
    hash,
    offset,
    found.data());
  REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys));
}
