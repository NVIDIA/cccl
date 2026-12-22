// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/device_scan.cuh>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>

#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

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

namespace impl
{
// bicyclid monoid operator is associative and non-commutative
template <typename UnsignedIntegralT>
struct bicyclic_monoid_op
{
  static_assert(cuda::std::is_integral_v<UnsignedIntegralT>);
  static_assert(cuda::std::is_unsigned_v<UnsignedIntegralT>);

  using pair_t = cuda::std::pair<UnsignedIntegralT, UnsignedIntegralT>;
  using min_t  = cuda::minimum<>;

  pair_t __host__ __device__ operator()(pair_t v1, pair_t v2)
  {
    auto [m, n] = v1;
    auto [r, s] = v2;
    auto min_nr = min_t{}(n, r);
    return {m + r - min_nr, s + n - min_nr};
  }
};
}; // namespace impl

CUB_TEST("Device inclusive scan works with non-commutative operator", "[scan][device]", CUB_SMALL)
{
  using pair_t = cuda::std::pair<unsigned, unsigned>;
  using op_t   = impl::bicyclic_monoid_op<unsigned>;

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<pair_t>(
    stream, {{0, 1}, {2, 3}, {4, 1}, {2, 5}, {7, 1}, {1, 1}, {0, 4}, {3, 1}, {1, 2}, {3, 2}, {4, 5}, {3, 5},
             {1, 9}, {0, 1}, {0, 1}, {0, 1}, {1, 0}, {1, 0}, {1, 0}, {2, 2}, {2, 2}, {0, 0}, {1, 1}, {2, 3}});
  auto output = c2h::make_device_buffer<pair_t>(stream, input.size(), pair_t{});

  size_t tmp_size{};
  const cudaError_t status1 =
    cub::DeviceScan::InclusiveScan(nullptr, tmp_size, input.data(), output.data(), op_t{}, input.size(), stream);
  REQUIRE(cudaSuccess == status1);
  REQUIRE(tmp_size > 0);

  using cuda::std::byte;

  auto tmp = c2h::make_device_buffer<byte>(stream, tmp_size, cuda::no_init);

  REQUIRE(tmp.data() != nullptr);

  const cudaError_t status2 =
    cub::DeviceScan::InclusiveScan(tmp.data(), tmp_size, input.data(), output.data(), op_t{}, input.size(), stream);
  REQUIRE(cudaSuccess == status2);

  auto h_input = c2h::make_host_buffer<pair_t>(stream, input);
  stream.sync();
  auto h_expected = c2h::make_host_buffer<pair_t>(stream, input.size(), pair_t{});

  compute_inclusive_scan_reference(h_input.begin(), h_input.end(), h_expected.begin(), op_t{}, pair_t{0, 0});

  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, h_expected));
}
