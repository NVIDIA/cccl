// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/choose_offset.cuh> // IWYU pragma: keep
#include <cub/device/device_scan.cuh>
#include <cub/device/device_transform.cuh>

#include <thrust/device_vector.h>

#include <cuda/__functional/minimum.h>
#include <cuda/__runtime/api_wrapper.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__utility/pair.h>
#include <cuda/std/cstdint>

#include <cstddef>

#include <look_back_helper.cuh> // IWYU pragma: keep
#include <nvbench_helper.cuh>

// %RANGE% TUNE_ITEMS ipt 7:24:1
// %RANGE% TUNE_THREADS tpb 128:1024:32
// %RANGE% TUNE_MAGIC_NS ns 0:2048:4
// %RANGE% TUNE_DELAY_CONSTRUCTOR_ID dcid 0:7:1
// %RANGE% TUNE_L2_WRITE_LATENCY_NS l2w 0:1200:5
// %RANGE% TUNE_TRANSPOSE trp 0:1:1
// %RANGE% TUNE_LOAD ld 0:1:1

#if !TUNE_BASE
#  if TUNE_TRANSPOSE == 0
#    define TUNE_LOAD_ALGORITHM  cub::BLOCK_LOAD_DIRECT
#    define TUNE_STORE_ALGORITHM cub::BLOCK_STORE_DIRECT
#  else // TUNE_TRANSPOSE == 1
#    define TUNE_LOAD_ALGORITHM  cub::BLOCK_LOAD_WARP_TRANSPOSE
#    define TUNE_STORE_ALGORITHM cub::BLOCK_STORE_WARP_TRANSPOSE
#  endif // TUNE_TRANSPOSE

#  if TUNE_LOAD == 0
#    define TUNE_LOAD_MODIFIER cub::LOAD_DEFAULT
#  elif TUNE_LOAD == 1
#    define TUNE_LOAD_MODIFIER cub::LOAD_CA
#  endif // TUNE_LOAD
#endif // !TUNE_BASE

#include "../../policy_selector.h"

namespace impl
{
/* Consider free monoid with two generators, ``q`` and ``p``, modulo defining relationship (``p * q == 1``).
 * Elements of this algebra are ``q^m * p^n``, identified by a pair of integral exponents. The identity
 * element is ``1 == q^0 * p^0``, which maps to pair of zeros ``e = (0, 0)``.
 *
 * The product is defined by concatenation:
 *     q^m * p^n * q^r * p^s == q^m * p^{n-1} * p * q * q^{r-1} * p^s
 *                           == q^m * p^{n-1} * q^{r-1} * p^s
 *
 * This reduction can be performed ``min(n, r)`` times resulting in
 *
 *     q^m * p^n * q^r * p^s == q^{m + r - min(n, r)} * p^{s + n - min(n, r)}
 *
 * Hence this is a monoid, known as bicyclic monoid.
 * This operation of pairs of integers is associative (since concatenation is), but non-commutative.
 *
 *    Ref: https://en.wikipedia.org/wiki/Bicyclic_semigroup
 *    Ref: https://en.wikipedia.org/wiki/Monoid
 */

template <typename UnsignedIntegralT>
struct bicyclic_monoid_op
{
  static_assert(cuda::std::is_integral_v<UnsignedIntegralT>);
  static_assert(cuda::std::is_unsigned_v<UnsignedIntegralT>);

  using pair_t = cuda::std::pair<UnsignedIntegralT, UnsignedIntegralT>;
  using min_t  = cuda::minimum<>;

  // Operator is associative but non-commutative
  pair_t __host__ __device__ operator()(pair_t v1, pair_t v2) const
  {
    auto [m, n]       = v1;
    auto [r, s]       = v2;
    const auto min_nr = min_t{}(n, r);
    return {m + r - min_nr, s + n - min_nr};
  }
};

template <typename T>
struct repack_pair
{
  cuda::std::pair<T, T> __host__ __device__ operator()(const T& v1, const T& v2) const
  {
    return {v1, v2};
  };
};
}; // namespace impl

template <typename T, typename OffsetT>
static void inclusive_scan(nvbench::state& state, nvbench::type_list<T, OffsetT>)
{
  static_assert(cuda::std::is_integral_v<T> && cuda::std::is_unsigned_v<T>, "Unsigned integral type should be used");
  using pair_t                   = cuda::std::pair<T, T>;
  using op_t                     = impl::bicyclic_monoid_op<T>;
  using accum_t [[maybe_unused]] = pair_t;

  const auto elements = static_cast<std::size_t>(state.get_int64("Elements{io}"));

  thrust::device_vector<pair_t> output(elements);

  thrust::device_vector<pair_t> input(elements);
  {
    thrust::device_vector<T> q_exponents = generate(elements);
    thrust::device_vector<T> p_exponents = generate(elements);

    const impl::repack_pair<T> repack_op{};

    cub::DeviceTransform::Transform(
      cuda::std::tuple{q_exponents.begin(), p_exponents.begin()}, input.begin(), elements, repack_op);

    // deallocate temporary arrays at the scope boundary
  }

  pair_t* d_input  = thrust::raw_pointer_cast(input.data());
  pair_t* d_output = thrust::raw_pointer_cast(output.data());

  state.add_element_count(elements);
  state.add_global_memory_reads<pair_t>(elements, "Size");
  state.add_global_memory_writes<pair_t>(elements);

  caching_allocator_t alloc;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    const auto env = cub_bench_env(
      alloc,
      launch
#if !TUNE_BASE
      ,
      cuda::execution::tune(policy_selector<accum_t>{})
#endif // !TUNE_BASE
    );
    _CCCL_TRY_RUNTIME_API(
      cub::DeviceScan::InclusiveScan,
      "InclusiveScan failed",
      d_input,
      d_output,
      op_t{},
      static_cast<OffsetT>(input.size()),
      env);
  });
}

#ifdef TUNE_T
using uint_types = nvbench::type_list<TUNE_T>;
#else
#  if _CCCL_HAS_INT128()
using uint_types = nvbench::type_list<cuda::std::uint32_t, cuda::std::uint64_t, uint128_t>;
#  else
using uint_types = nvbench::type_list<cuda::std::uint32_t, cuda::std::uint64_t>;
#  endif
#endif

NVBENCH_BENCH_TYPES(inclusive_scan, NVBENCH_TYPE_AXES(uint_types, offset_types))
  .set_name("app-bicyclic-monoid")
  .set_type_axes_names({"T{ct}", "OffsetT{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));
