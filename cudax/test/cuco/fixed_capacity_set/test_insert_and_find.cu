// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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

C2H_TEST("fixed_capacity_set insert_and_find", "[container]", key_types, cg_sizes, bucket_sizes, probing_kinds)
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
    context.stream,
    context.mr,
    cuda::std::size_t{num_keys} * 2,
    cudax::cuco::empty_key{static_cast<key_type>(-1)},
  };
  const auto first    = cuda::counting_iterator<key_type>{0};
  const auto sentinel = static_cast<key_type>(-1);
  const auto indices  = cuda::counting_iterator<int>{0};
  auto found          = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 7);
  auto found_keys     = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, key_type{7});
  const auto insert_and_find_matches = [&](int count, int num_existing, int num_stored) {
    return cuda::std::all_of(
      context.policy(),
      indices,
      indices + count,
      matches_insert_and_find<key_type>{found_keys.data(), found.data(), num_existing, num_stored, sentinel});
  };

  set.insert_and_find(context.stream, first, first, found_keys.begin(), found.begin());
  set.insert_and_find_async(context.stream, first, first, found_keys.begin(), found.begin());
  REQUIRE(context.all_equal(found.data(), num_queries, 7));
  REQUIRE(cuda::std::all_of(context.policy(), found_keys.begin(), found_keys.end(), cuda::equal_to_value{key_type{7}}));

  // Every duplicate finds the stored key, and exactly one input per distinct key is inserted.
  const auto duplicates = cuda::transform_iterator{cuda::counting_iterator<int>{0}, duplicate_key<key_type>{}};
  set.insert_and_find(context.stream, duplicates, duplicates + num_queries, found_keys.begin(), found.begin());
  REQUIRE(cuda::std::equal(context.policy(), found_keys.begin(), found_keys.end(), duplicates));
  REQUIRE(cuda::std::count(context.policy(), found.data(), found.data() + num_queries, 1) == 17);

  // The 17 stored keys are found without insertion; the remaining keys are new.
  set.insert_and_find_async(context.stream, first, first + num_queries, found_keys.begin(), found.begin());
  REQUIRE(insert_and_find_matches(num_queries, 17, num_queries));

  set_type full{context.stream, context.mr, cuda::std::size_t{13}, cudax::cuco::empty_key{static_cast<key_type>(-1)}};
  const int capacity = static_cast<int>(full.capacity());
  full.insert(context.stream, first, first + capacity);
  // The previous call left zeros in the first 17 flags, the value the next call must write.
  cuda::std::fill(context.policy(), found.begin(), found.end(), 7);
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

C2H_TEST("fixed_capacity_set insert_and_find heterogeneous keys and custom equivalence",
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
  const auto first      = cuda::counting_iterator<int>{0};
  const auto input      = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{0}};
  const auto equivalent = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{1}};
  auto found            = cuda::make_buffer<int>(context.stream, context.mr, num_keys, -1);
  set.insert(context.stream, input, input + num_keys);

  // insert_and_find returns the stored key `2 * i`, not the equivalent input `2 * i + 1`.
  auto inserted = cuda::make_buffer<int>(context.stream, context.mr, num_keys, -1);
  set.insert_and_find(context.stream, equivalent, equivalent + num_keys, found.begin(), inserted.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(),
    first,
    first + num_keys,
    matches_insert_and_find<int>{found.data(), inserted.data(), num_keys, num_keys, -100, 2}));
}
