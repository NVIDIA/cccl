// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CUDAX_TEST_CUCO_FIXED_CAPACITY_MULTISET_TEST_COMMON_CUH
#define CUDAX_TEST_CUCO_FIXED_CAPACITY_MULTISET_TEST_COMMON_CUH

#include <cuda/devices>
#include <cuda/functional>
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

#include <cuda/experimental/__cuco/fixed_capacity_multiset.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>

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

template <class TestType>
struct multiset_config
{
  using key_type                       = c2h::get<0, TestType>;
  static constexpr int cg_size         = c2h::get<1, TestType>::value;
  static constexpr bool double_hashing = c2h::get<2, TestType>::value;
  // With key_type here, NVCC 12.0 also instantiates multiset_config for the stream test's one-element list.
  using hash = cuda::hash<c2h::get<0, TestType>, cuda::hash_algorithm::xxhash_32>;
  using probing =
    cuda::std::conditional_t<double_hashing, cuco::double_hashing<cg_size, hash>, cuco::linear_probing<cg_size, hash>>;
  using multiset = multiset_type<key_type, probing>;
};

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

#endif // CUDAX_TEST_CUCO_FIXED_CAPACITY_MULTISET_TEST_COMMON_CUH
