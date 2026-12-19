// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <cuda/experimental/__cuco/fixed_capacity_set.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <testing.cuh>

#include "test_common.cuh"

using key_types     = c2h::type_list<cuda::std::uint8_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;
using cg_sizes      = c2h::type_list<int_c<1>, int_c<2>>;
using bucket_sizes  = c2h::type_list<int_c<1>, int_c<2>>;
using probing_kinds = c2h::type_list<int_c<0>, int_c<1>>;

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

C2H_TEST("fixed_capacity_set find", "[container]", key_types, cg_sizes, bucket_sizes, probing_kinds)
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
  auto found_keys              = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, key_type{7});
  const auto find_matches      = [&](int num_present, int select_every) {
    return cuda::std::all_of(
      context.policy(),
      indices,
      indices + num_queries,
      matches_find<key_type>{found_keys.data(), num_present, sentinel, select_every, stencil_offset});
  };

  set.find(context.stream, first, first, found_keys.begin());
  set.find_async(context.stream, first, first, found_keys.begin());
  set.find_if(context.stream, first, first, query_stencil, is_even{}, found_keys.begin());
  set.find_if_async(context.stream, first, first, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(cuda::std::all_of(context.policy(), found_keys.begin(), found_keys.end(), cuda::equal_to_value{key_type{7}}));

  set.find(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(0, 1));
  set.insert(context.stream, first, first + num_keys);
  set.find(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(num_keys, 1));
  set.find_if_async(context.stream, first, first + num_queries, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(find_matches(num_keys, 2));
  set.find_if(context.stream, first, first + num_queries, query_stencil, is_even{}, found_keys.begin());
  REQUIRE(find_matches(num_keys, 2));
  set.find_async(context.stream, first, first + num_queries, found_keys.begin());
  REQUIRE(find_matches(num_keys, 1));
  set.find(context.stream, first, first + num_queries, cuda::discard_iterator{});

  set_type full{context.stream, context.mr, cuda::std::size_t{13}, cudax::cuco::empty_key{static_cast<key_type>(-1)}};
  const int capacity = static_cast<int>(full.capacity());
  full.insert(context.stream, first, first + capacity);
  full.find(context.stream, first, first + capacity + 1, found_keys.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(), indices, indices + capacity + 1, matches_find<key_type>{found_keys.data(), capacity, sentinel}));
}

C2H_TEST("fixed_capacity_set find heterogeneous keys and custom equivalence",
         "[container][heterogeneous]",
         cg_sizes,
         probing_kinds)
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
  const auto first   = cuda::counting_iterator<int>{0};
  const auto input   = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{0}};
  const auto queries = cuda::transform_iterator{first, make_heterogeneous_key<query_key>{1}};
  auto found         = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, -1);
  set.insert(context.stream, input, input + num_keys);

  // find returns the stored key `2 * i`, not the equivalent query `2 * i + 1`.
  set.find(context.stream, queries, queries + 2 * num_keys, found.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(), first, first + 2 * num_keys, matches_find<int>{found.data(), num_keys, -100, 1, 0, 2}));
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
