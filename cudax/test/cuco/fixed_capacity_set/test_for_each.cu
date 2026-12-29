// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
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

C2H_TEST("fixed_capacity_set for_each", "[container]", key_types, cg_sizes, bucket_sizes, probing_kinds)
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
  const auto first = cuda::counting_iterator<key_type>{0};
  set.insert(context.stream, first, first + num_keys);

  // Each present key is visited exactly once; absent keys and empty ranges invoke no callback.
  auto visits = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 0);
  set.for_each(context.stream, first, first, record_visit<key_type>{visits.data()});
  set.for_each_async(context.stream, first, first, record_visit<key_type>{visits.data()});
  set.for_each_async(context.stream, first, first + num_queries, record_visit<key_type>{visits.data()});
  REQUIRE(context.matches(visits.data(), num_queries, num_keys));

  set.clear(context.stream);
  set.for_each(context.stream, first, first + num_queries, record_visit<key_type>{visits.data()});
  REQUIRE(context.matches(visits.data(), num_queries, num_keys));
}

C2H_TEST("fixed_capacity_set for_each heterogeneous keys and custom equivalence",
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
  set.insert(context.stream, input, input + num_keys);

  // The callback receives the stored even key, not the odd query.
  auto visits = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, 0);
  set.for_each(context.stream, queries, queries + 2 * num_keys, record_visit<int>{visits.data(), 2});
  REQUIRE(context.matches(visits.data(), 2 * num_keys, num_keys));
}
