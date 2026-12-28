// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CUDAX_TEST_CUCO_FIXED_CAPACITY_SET_TEST_COMMON_CUH
#define CUDAX_TEST_CUCO_FIXED_CAPACITY_SET_TEST_COMMON_CUH

#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <testing.cuh>

namespace cudax = cuda::experimental;

template <int N>
using int_c = cuda::std::integral_constant<int, N>;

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

template <class Key>
struct duplicate_key
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API Key operator()(int i) const noexcept
  {
    return static_cast<Key>(i % 17);
  }
};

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

// Input `i` finds the stored key `key_scale * i` when `i < num_stored`, and the sentinel otherwise.
// It reports an insertion only when `num_existing <= i < num_stored`.
template <class Key>
struct matches_insert_and_find
{
  const Key* found{};
  const int* inserted{};
  int num_existing = 0;
  int num_stored   = 0;
  Key sentinel{};
  int key_scale = 1;

  [[nodiscard]] _CCCL_DEVICE_API bool operator()(int i) const noexcept
  {
    const bool stored      = i < num_stored;
    const Key expected_key = stored ? static_cast<Key>(key_scale * i) : sentinel;
    return found[i] == expected_key && inserted[i] == static_cast<int>(i >= num_existing && stored);
  }
};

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

struct test_context
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool_ref mr = cuda::device_default_memory_pool(stream.device());

  [[nodiscard]] _CCCL_HOST_API auto policy()
  {
    return cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  }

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

#endif // CUDAX_TEST_CUCO_FIXED_CAPACITY_SET_TEST_COMMON_CUH
