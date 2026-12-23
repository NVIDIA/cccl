// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/util_type.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_reduce_broadcast.cuh>

#include <thrust/memory.h>

#include <cuda/functional>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/operator.cuh>
#include <c2h/vector_generators.h>

constexpr int block_threads = 64;

// check the results against WarpReduce for the same operator and inputs
template <typename T, int Width, typename Cases>
__global__ void
warp_reduce_broadcast_test_kernel(typename Cases::results_t* results, typename Cases::results_t* reference, Cases cases)
{
  using Reference       = cub::WarpReduce<T, Width>;
  using BroadcastReduce = cub::WarpReduceBroadcast<T, Width>;
  __shared__ typename Reference::TempStorage owner_storage[block_threads / Width];
  __shared__ typename BroadcastReduce::TempStorage broadcast_storage[block_threads / Width];

  const int tid   = static_cast<int>(threadIdx.x);
  const int group = tid / Width;
  // half of the groups are not active
  if (group % 2 == 1)
  {
    const auto ref_result = cases(Reference{owner_storage[group]}, tid, tid % Width);
    if (tid % Width == 0)
    {
      reference[group] = ref_result;
    }
    results[tid] = cases(BroadcastReduce{broadcast_storage[group]}, tid, tid % Width);
  }
}

template <typename T, int Width, typename Cases>
void check_results(Cases cases)
{
  using results_t = typename Cases::results_t;
  // NVCC 12.0 crashes when it compiles device value-initialization for arrays of 128-bit integers.
  c2h::host_vector<results_t> actual(block_threads);
  c2h::host_vector<results_t> expected(block_threads / Width);
  c2h::device_vector<results_t> results   = actual;
  c2h::device_vector<results_t> reference = expected;
  warp_reduce_broadcast_test_kernel<T, Width>
    <<<1, block_threads>>>(thrust::raw_pointer_cast(results.data()), thrust::raw_pointer_cast(reference.data()), cases);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  actual   = results;
  expected = reference;
  for (int tid = 0; tid < block_threads; ++tid)
  {
    // half of the groups are not active
    if ((tid / Width) % 2 == 1)
    {
      CAPTURE(Width, tid);
      REQUIRE(actual[tid] == expected[tid / Width]);
    }
  }
}

struct boolean_cases
{
  using results_t = cuda::std::array<bool, 2>;

  template <typename WarpReduceT>
  __device__ results_t operator()(WarpReduceT reduce, int tid, int lane) const
  {
    const bool flag = lane == 0;
    return {reduce.Reduce(flag, cuda::std::logical_or<>{}), //
            reduce.Reduce(!flag, cuda::std::logical_and<>{})};
  }
};

template <typename T>
struct bitwise_cases
{
  using results_t = cuda::std::array<T, 6>;

  template <typename WarpReduceT>
  __device__ results_t operator()(WarpReduceT reduce, int, int lane) const
  {
    // All lanes share the high bit. The low bits vary across lanes
    constexpr T high_bit = T{1} << (cuda::std::numeric_limits<T>::digits - 1);
    const T value        = static_cast<T>(high_bit | (T{1} << (lane % 5)));
    const T items[]      = {value, static_cast<T>(32 + (lane % 3))};
    return {reduce.Reduce(value, cuda::std::bit_and<>{}),
            reduce.Reduce(value, cuda::std::bit_or<>{}),
            reduce.Reduce(value, cuda::std::bit_xor<>{}),
            reduce.Reduce(items, cuda::std::bit_and<>{}),
            reduce.Reduce(items, cuda::std::bit_or<>{}),
            reduce.Reduce(items, cuda::std::bit_xor<>{})};
  }
};

template <typename T>
struct integer_cases
{
  using results_t = cuda::std::array<T, 6>;

  template <typename BroadcastReduce>
  __device__ results_t operator()(BroadcastReduce reduce, int tid, int) const
  {
    const T value   = static_cast<T>((tid % 6) + 1);
    const T items[] = {value, T{1}};
    return {reduce.Sum(value), //
            reduce.Min(value),
            reduce.Max(value),
            reduce.Sum(items),
            reduce.Min(items),
            reduce.Max(items)};
  }
};

template <typename T, int Width>
struct floating_point_cases
{
  using bits_t    = typename cub::Traits<T>::UnsignedBits;
  using results_t = cuda::std::array<bits_t, 6>;

  template <typename WarpReduceT>
  __device__ results_t operator()(WarpReduceT reduce, int tid, int lane) const
  {
    // All partial sums are exact, even for bfloat16, regardless of the reduction order.
    const T finite  = static_cast<float>((tid % 4) + 1);
    const T items[] = {finite, static_cast<float>((tid % 3) - 1)};
    const T value   = Width > 1 && lane == 0 ? cuda::std::numeric_limits<T>::quiet_NaN() : finite;
    return {cuda::std::bit_cast<bits_t>(reduce.Sum(finite)),
            cuda::std::bit_cast<bits_t>(reduce.Min(value)),
            cuda::std::bit_cast<bits_t>(reduce.Max(value)),
            cuda::std::bit_cast<bits_t>(reduce.Sum(items)),
            cuda::std::bit_cast<bits_t>(reduce.Min(items)),
            cuda::std::bit_cast<bits_t>(reduce.Max(items))};
  }
};

template <typename T, int Width>
__global__ void warp_reduce_broadcast_nan_kernel(T value, cuda::std::array<T, 4>* results)
{
  using Reduce = cub::WarpReduceBroadcast<T, Width>;
  __shared__ typename Reduce::TempStorage storage[block_threads / Width];

  const int tid   = static_cast<int>(threadIdx.x);
  const T items[] = {value, value};
  Reduce reduce{storage[tid / Width]};
  results[tid] = {reduce.Min(value), reduce.Max(value), reduce.Min(items), reduce.Max(items)};
}

template <typename T>
struct random_values_sum_cases
{
  using bits_t    = typename cub::Traits<T>::UnsignedBits;
  using results_t = cuda::std::array<bits_t, 2>;

  const T* inputs;

  template <typename WarpReduceT>
  __device__ results_t operator()(WarpReduceT reduce, int tid, int) const
  {
    const T items[] = {inputs[tid], inputs[tid + block_threads]};
    return {cuda::std::bit_cast<bits_t>(reduce.Sum(items[0])), cuda::std::bit_cast<bits_t>(reduce.Sum(items))};
  }
};

template <typename T, int Width>
void check_random_values_sums()
{
  // Keep the sum of up to 64 items in range, including for uint8_t and __half
  const T lower = static_cast<T>(cuda::std::numeric_limits<T>::is_signed ? -100.0f : 0.0f);
  const T upper = static_cast<T>(sizeof(T) == 1 ? 3.0f : 100.0f);
  c2h::device_vector<T> inputs(2 * block_threads);
  c2h::gen(C2H_SEED(10), inputs, lower, upper);
  check_results<T, Width>(random_values_sum_cases<T>{thrust::raw_pointer_cast(inputs.data())});
}

//----------------------------------------------------------------------------------------------------------------------
// Custom commutative operator

using custom_t =
  c2h::custom_type_t<c2h::accumulateable_t, c2h::equal_comparable_t, c2h::lexicographical_less_comparable_t>;

template <>
inline constexpr bool cuda::is_commutative_v<custom_plus, custom_t> = true;

struct custom_operator_cases
{
  using results_t = cuda::std::array<custom_t, 2>;

  template <typename BroadcastReduce>
  __device__ results_t operator()(BroadcastReduce reduce, int tid, int) const
  {
    custom_t value{};
    value.key = static_cast<unsigned>(tid);
    value.val = value.key + 1;
    const custom_t items[]{value, value};
    return {reduce.Reduce(value, custom_plus{}), reduce.Reduce(items, custom_plus{})};
  }
};

using affine_t = cuda::std::array<unsigned, 2>;

struct compose_affine
{
  // Compose x -> a*x + b in input order. Unsigned arithmetic wraps modulo 2^32.
  __device__ affine_t operator()(affine_t lhs, affine_t rhs) const
  {
    return {lhs[0] * rhs[0], (lhs[1] * rhs[0]) + rhs[1]};
  }
};

struct non_commutative_cases
{
  using results_t = cuda::std::array<affine_t, 2>;

  template <typename BroadcastReduce>
  __device__ results_t operator()(BroadcastReduce reduce, int tid, int) const
  {
    const auto index       = static_cast<unsigned>(tid);
    const affine_t value   = {3u, index};
    const affine_t items[] = {value, {5u, index + 1}, {7u, index + 2}};
    return {reduce.Reduce(value, compose_affine{}), reduce.Reduce(items, compose_affine{})};
  }
};

/***********************************************************************************************************************
 * Logical Warp Sizes and Types
 **********************************************************************************************************************/

using logical_warp_sizes = c2h::enum_type_list<int, 1, 8, 16, 32>;

using integer_types = c2h::type_list<
  uint8_t,
  int16_t,
  uint16_t,
  int32_t,
  uint32_t,
  int64_t,
  uint64_t
#if TEST_INT128()
  ,
  __int128_t,
  __uint128_t
#endif
  >;

using floating_point_types =
  c2h::type_list<float,
                 double
#if TEST_HALF_T()
                 ,
                 __half
#endif
#if TEST_BF_T()
                 ,
                 __nv_bfloat16
#endif
                 >;

/***********************************************************************************************************************
 * Test cases
 **********************************************************************************************************************/

CUB_TEST("WarpReduceBroadcast boolean", "[warp][reduce][broadcast]", CUB_SMALL, logical_warp_sizes)
{
  constexpr int width = c2h::get<0, TestType>::value;
  check_results<bool, width>(boolean_cases{});
}

CUB_TEST("WarpReduceBroadcast bitwise AND, OR, and XOR",
         "[warp][reduce][broadcast]",
         CUB_SMALL,
         integer_types,
         logical_warp_sizes)
{
  using T             = c2h::get<0, TestType>;
  constexpr int width = c2h::get<1, TestType>::value;
  check_results<T, width>(bitwise_cases<T>{});
}

CUB_TEST("WarpReduceBroadcast integer sum, min, and max",
         "[warp][reduce][broadcast]",
         CUB_SMALL,
         integer_types,
         logical_warp_sizes)
{
  using T             = c2h::get<0, TestType>;
  constexpr int width = c2h::get<1, TestType>::value;
  SECTION("Scalar and range sum, min, and max")
  {
    check_results<T, width>(integer_cases<T>{});
  }
  SECTION("Random scalar and range sums match WarpReduce")
  {
    check_random_values_sums<T, width>();
  }
}

CUB_TEST("WarpReduceBroadcast floating-point sum, min, and max",
         "[warp][reduce][broadcast]",
         CUB_SMALL,
         floating_point_types,
         logical_warp_sizes)
{
  using T             = c2h::get<0, TestType>;
  constexpr int width = c2h::get<1, TestType>::value;
  SECTION("Scalar and range sum, min, and max")
  {
    check_results<T, width>(floating_point_cases<T, width>{});
  }
  SECTION("Random scalar and range sums match WarpReduce")
  {
    check_random_values_sums<T, width>();
  }
}

CUB_TEST("WarpReduceBroadcast min and max return NaN when all inputs are NaNs",
         "[warp][reduce][broadcast]",
         CUB_SMALL,
         floating_point_types,
         logical_warp_sizes)
{
  using T             = c2h::get<0, TestType>;
  constexpr int width = c2h::get<1, TestType>::value;
  using results_t     = cuda::std::array<T, 4>;
  c2h::device_vector<results_t> results(block_threads);
  warp_reduce_broadcast_nan_kernel<T, width>
    <<<1, block_threads>>>(cuda::std::numeric_limits<T>::quiet_NaN(), thrust::raw_pointer_cast(results.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<results_t> actual = results;
  for (int tid = 0; tid < block_threads; ++tid)
  {
    CAPTURE(width, tid);
    REQUIRE(cuda::std::isnan(actual[tid][0]));
    REQUIRE(cuda::std::isnan(actual[tid][1]));
    REQUIRE(cuda::std::isnan(actual[tid][2]));
    REQUIRE(cuda::std::isnan(actual[tid][3]));
  }
}

CUB_TEST(
  "WarpReduceBroadcast with a commutative custom operator", "[warp][reduce][broadcast]", CUB_SMALL, logical_warp_sizes)
{
  constexpr int width = c2h::get<0, TestType>::value;
  check_results<custom_t, width>(custom_operator_cases{});
}

CUB_TEST(
  "WarpReduceBroadcast with a non-commutative operator", "[warp][reduce][broadcast]", CUB_SMALL, logical_warp_sizes)
{
  constexpr int width = c2h::get<0, TestType>::value;
  check_results<affine_t, width>(non_commutative_cases{});
}

//----------------------------------------------------------------------------------------------------------------------
// SyncPhysicalWarp

struct physical_warp_results
{
  int sum;
  bool any;
  bool all;
  int partial_sum;
  bool partial_any;
  bool partial_all;
  int head_sum;
  int tail_sum;
};

__global__ void reduce_with_physical_warp_sync(physical_warp_results* results)
{
  using Reduce        = cub::WarpReduce<int, 8, true>;
  using Vote          = cub::WarpReduce<bool, 8, true>;
  using Broadcast     = cub::WarpReduceBroadcast<int, 8, true>;
  using BroadcastVote = cub::WarpReduceBroadcast<bool, 8, true>;

  __shared__ Reduce::TempStorage reduce_storage[4];
  __shared__ Vote::TempStorage vote_storage[4];
  __shared__ Broadcast::TempStorage broadcast_storage[4];
  __shared__ BroadcastVote::TempStorage broadcast_vote_storage[4];

  const int tid   = static_cast<int>(threadIdx.x);
  const int group = tid / 8;
  const int lane  = tid % 8;
  const int count = group + 1;
  // Only the second and fourth groups have a set bit. The last bit is outside the valid prefix.
  const bool flag = tid == 8 || tid == 31;

  Reduce reduce{reduce_storage[group]};
  Vote vote{vote_storage[group]};
  BroadcastVote broadcast_vote{broadcast_vote_storage[group]};
  results[tid].sum = Broadcast{broadcast_storage[group]}.Sum(tid);
  results[tid].any = broadcast_vote.Reduce(flag, cuda::std::logical_or<>{});
  results[tid].all = broadcast_vote.Reduce(!flag, cuda::std::logical_and<>{});

  const int partial_sum  = reduce.Sum(1, count);
  const bool partial_any = vote.Reduce(flag, cuda::std::logical_or<>{}, count);
  const bool partial_all = vote.Reduce(!flag, cuda::std::logical_and<>{}, count);
  const int head_sum     = reduce.HeadSegmentedSum(1, lane == 0 || lane == count);
  const int tail_sum     = reduce.TailSegmentedSum(1, lane == count - 1);
  if (lane == 0)
  {
    results[tid].partial_sum = partial_sum;
    results[tid].partial_any = partial_any;
    results[tid].partial_all = partial_all;
    results[tid].head_sum    = head_sum;
    results[tid].tail_sum    = tail_sum;
  }
}

CUB_TEST("Physical warp synchronization keeps logical warp results separate", "[warp][reduce][broadcast]", CUB_SMALL)
{
  c2h::device_vector<physical_warp_results> results(32);
  reduce_with_physical_warp_sync<<<1, 32>>>(thrust::raw_pointer_cast(results.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<physical_warp_results> actual = results;
  constexpr int sums[]{28, 92, 156, 220};
  for (int tid = 0; tid < 32; ++tid)
  {
    const int group = tid / 8;
    REQUIRE(actual[tid].sum == sums[group]);
    REQUIRE(actual[tid].any == (group % 2 == 1));
    REQUIRE(actual[tid].all == (group % 2 == 0));
    if (tid % 8 == 0)
    {
      REQUIRE(actual[tid].partial_sum == group + 1);
      REQUIRE(actual[tid].partial_any == (group == 1));
      REQUIRE(actual[tid].partial_all == (group != 1));
      REQUIRE(actual[tid].head_sum == group + 1);
      REQUIRE(actual[tid].tail_sum == group + 1);
    }
  }
}
