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

C2H_TEST("fixed_capacity_set contains_if", "[container]", key_types, cg_sizes, bucket_sizes, probing_kinds)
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
  // Offset from the keys so that `pred(query_stencil[i])` and `pred(first[i])` disagree.
  const auto query_stencil = cuda::counting_iterator<int>{1};
  auto found               = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 7);

  set.contains_if(context.stream, first, first, query_stencil, is_odd{}, found.begin());
  set.contains_if_async(context.stream, first, first, query_stencil, is_odd{}, found.begin());
  REQUIRE(context.all_equal(found.data(), num_queries, 7));

  set.insert(context.stream, first, first + num_keys);
  set.contains_if(context.stream, first, first + num_queries, query_stencil, is_odd{}, found.begin());
  REQUIRE(cuda::std::all_of(
    context.policy(),
    cuda::counting_iterator<int>{0},
    cuda::counting_iterator<int>{num_queries},
    matches_even_membership{found.data(), num_keys}));
}
