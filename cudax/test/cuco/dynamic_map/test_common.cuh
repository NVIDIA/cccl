// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CUDAX_TEST_CUCO_DYNAMIC_MAP_TEST_COMMON_CUH
#define CUDAX_TEST_CUCO_DYNAMIC_MAP_TEST_COMMON_CUH

#include <cuda/__cccl_config>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/detail/utility/traits.cuh>
#include <cuda/experimental/__cuco/dynamic_map.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <testing.cuh>

CUDAX_CUCO_DECLARE_BITWISE_COMPARABLE(float);

template <int N>
using int_c = cuda::std::integral_constant<int, N>;

template <class Pair, int CgSize = 4, class Hash = cuda::hash<typename Pair::first_type>>
using map_of =
  cudax::cuco::dynamic_map<typename Pair::first_type,
                           typename Pair::second_type,
                           cuda::std::equal_to<typename Pair::first_type>,
                           Hash,
                           CgSize>;

// Pair `i` has the key `i` and a mapped value that is never the empty value sentinel.
template <class Pair>
struct iota_pair
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API Pair operator()(int i) const noexcept
  {
    return {static_cast<typename Pair::first_type>(i), static_cast<typename Pair::second_type>(i + 1)};
  }
};

template <class Pair>
[[nodiscard]] _CCCL_HOST_API auto pairs_from(int first)
{
  return cuda::transform_iterator{cuda::counting_iterator<int>{first}, iota_pair<Pair>{}};
}

struct matches_membership
{
  const int* results;
  int num_present;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    return results[i] == static_cast<int>(i < num_present);
  }
};

struct equals_value
{
  int expected;

  [[nodiscard]] _CCCL_HOST_DEVICE_API bool operator()(int value) const noexcept
  {
    return value == expected;
  }
};

struct test_context
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool_ref mr = cuda::device_default_memory_pool(stream.device());

  [[nodiscard]] _CCCL_HOST_API auto policy()
  {
    return cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  }

  // The seed is fixed, so that the map hashes the keys of a test the same way in every run.
  template <class Map>
  [[nodiscard]] _CCCL_HOST_API Map make_map(cuda::std::size_t capacity)
  {
    constexpr cuda::std::uint64_t seed = 42;
    return Map{stream,
               mr,
               capacity,
               cudax::cuco::empty_key{static_cast<typename Map::key_type>(-1)},
               cudax::cuco::empty_value{static_cast<typename Map::mapped_type>(-1)},
               typename Map::key_equal{},
               seed};
  }

  // Whether exactly the first `num_present` of `count` results are set.
  [[nodiscard]] _CCCL_HOST_API bool matches(const int* results, int count, int num_present)
  {
    return cuda::std::all_of(
      policy(),
      cuda::counting_iterator<int>{0},
      cuda::counting_iterator<int>{count},
      matches_membership{results, num_present});
  }

  [[nodiscard]] _CCCL_HOST_API bool all_equal(const int* results, int count, int expected)
  {
    return cuda::std::all_of(policy(), results, results + count, equals_value{expected});
  }
};

#endif // CUDAX_TEST_CUCO_DYNAMIC_MAP_TEST_COMMON_CUH
