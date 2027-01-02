// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/functional>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_multiset.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <stdexcept>

#include <testing.cuh>

#include "test_common.cuh"

C2H_TEST("fixed_capacity_multiset capacity constructor", "[container][capacity]")
{
  using multiset = cuco::fixed_capacity_multiset<int>;
  using probing  = cuco::double_hashing<4, cuda::hash<int, cuda::hash_algorithm::xxhash_32>>;
  static_assert(cuda::std::is_same_v<multiset::probing_scheme_type, probing>);
  static_assert(multiset::bucket_size == 2);
  static_assert(!cuda::std::is_copy_constructible_v<multiset>);
  static_assert(!cuda::std::is_copy_assignable_v<multiset>);
  static_assert(cuda::std::is_nothrow_move_constructible_v<multiset>);
  static_assert(cuda::std::is_nothrow_move_assignable_v<multiset>);

  const test_context context{};
  const multiset keys{context.stream, context.mr, cuda::std::size_t{6}, 0.5, cuco::empty_key{-1}};
  REQUIRE(keys.capacity() == cuco::make_valid_capacity<probing, 2>(cuda::std::size_t{6}, 0.5));
}

C2H_TEST("fixed_capacity_multiset load factor", "[container][capacity]", key_types, cg_sizes, probing_kinds)
{
  using multiset = typename multiset_config<TestType>::multiset;
  const test_context context{};
  constexpr cuda::std::size_t requested = 10;
  const auto empty                      = cuco::empty_key<typename multiset::key_type>{-1};
  const multiset keys{context.stream, context.mr, requested, 1.0, empty};
  REQUIRE(keys.capacity() == cuco::make_valid_capacity<typename multiset::probing_scheme_type, 2>(requested));

#if _CCCL_HAS_EXCEPTIONS()
  constexpr double invalid_factors[] = {-0.1, 0.0, 1.1};
  for (const auto factor : invalid_factors)
  {
    REQUIRE_THROWS_AS((multiset{context.stream, context.mr, requested, factor, empty}), std::logic_error);
  }
#endif // _CCCL_HAS_EXCEPTIONS()
}
