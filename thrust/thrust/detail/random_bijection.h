// SPDX-FileCopyrightText: Copyright (c) 2008-2025, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! \file random_bijection.h
//! \brief An implementation of a bijective function for use in shuffling

#pragma once

#include <thrust/detail/config.h>

#include <thrust/random/uniform_int_distribution.h>

#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/cstdint>

THRUST_NAMESPACE_BEGIN
namespace detail
{
//! \brief A Feistel cipher for operating on power of two sized problems
class feistel_bijection
{
public:
  using index_type = std::uint64_t;

  // The constructor loop initializes every key.
  template <class URBG>
  _CCCL_HOST_DEVICE_API feistel_bijection(std::uint64_t m, URBG&& g) // NOLINT(cppcoreguidelines-pro-type-member-init)
      : r_bits((total_bits(m) + 1) / 2)
      , l_bits(total_bits(m) / 2)
      , r_mask((std::uint64_t{1} << r_bits) - 1)
      , l_mask((std::uint64_t{1} << l_bits) - 1)
  {
    // NOLINTNEXTLINE(misc-const-correctness)
    thrust::uniform_int_distribution<std::uint32_t> dist{0, static_cast<std::uint32_t>(l_mask)};
    for (auto& k : key)
    {
      k = dist(g);
    }
    const thrust::uniform_int_distribution<std::uint32_t>::param_type gate_params{0, 1};
    gate = dist(g, gate_params);
  }

  _CCCL_HOST_DEVICE_API std::uint64_t size() const
  {
    // Zero denotes the full 64-bit domain, whose cardinality is not representable.
    return (std::uint64_t{1} << l_bits) << r_bits;
  }

  _CCCL_HOST_DEVICE_API std::uint64_t operator()(const std::uint64_t val) const
  {
    // Unfortunately this is duplicated with libcudacxx/include/cuda/__random/feistel_bijection.h
    // We cannot use the above because thrust PRNG generators incorrectly implement URBG requirements.
    // Mitchell, Rory, et al. "Bandwidth-optimal random shuffling for GPUs." ACM Transactions on Parallel Computing 9.1
    // (2022): 1-20.

    // This gate flips the parity of the permutation. Without this the round function only generates even permutations
    const uint64_t gated_val = val + gate;
    uint32_t L               = static_cast<uint32_t>((gated_val >> r_bits) & l_mask);
    uint32_t R               = static_cast<uint32_t>(gated_val & r_mask);
    for (const auto k : key)
    {
      constexpr uint64_t m0  = 0xD2B74407B1CE6E93;
      const uint64_t product = m0 * L;
      const uint32_t F_k     = (product >> 32) ^ k;
      const uint32_t B_k     = static_cast<uint32_t>(product);
      const uint32_t L_prime = F_k ^ R;

      const uint32_t R_prime = (B_k << (r_bits - l_bits)) | (static_cast<uint64_t>(R) >> l_bits);
      L                      = L_prime & l_mask;
      R                      = R_prime & r_mask;
    }
    // Combine the left and right sides together to get result
    return (static_cast<uint64_t>(L) << r_bits) | static_cast<uint64_t>(R);
  }

private:
  _CCCL_HOST_DEVICE_API static constexpr std::uint64_t total_bits(std::uint64_t m)
  {
    // Clamp empty ranges to avoid unsigned underflow.
    const auto max_index = (::cuda::std::max) (std::uint64_t{1}, m) - 1;
    return static_cast<std::uint64_t>((::cuda::std::max) (8, ::cuda::std::bit_width(max_index)));
  }

  static constexpr std::uint32_t num_rounds = 24;
  std::uint64_t r_bits;
  std::uint64_t l_bits;
  std::uint64_t r_mask;
  std::uint64_t l_mask;
  std::uint32_t key[num_rounds];
  std::uint32_t gate;
};

//! \brief Adaptor for a bijection to work with any size problem. It achieves this by iterating the bijection until
//! the result is less than n. For feistel_bijection, the worst case number of iterations required for one call to
//! operator() is O(n) with low probability. It has amortised O(1) complexity.
//! \tparam IndexType The type of the index to shuffle.
//! \tparam Bijection The bijection to use. A low quality random bijection may lead to poor work balancing between calls
//! to the operator().
template <class IndexType, class Bijection = feistel_bijection>
class random_bijection
{
  static_assert(::cuda::std::is_integral_v<IndexType>, "IndexType must be an integral type");
  static_assert(::cuda::std::is_convertible_v<IndexType, typename Bijection::index_type>,
                "IndexType must be convertible to Bijection::index_type");

  Bijection bijection;
  IndexType n;

public:
  using index_type = IndexType;

  template <class URBG>
  _CCCL_HOST_DEVICE_API random_bijection(IndexType n, URBG&& g)
      : bijection(n, ::cuda::std::forward<URBG>(g))
      , n(n)
  {}

  _CCCL_HOST_DEVICE_API IndexType operator()(IndexType i) const
  {
    auto upcast_i       = static_cast<typename Bijection::index_type>(i);
    const auto upcast_n = static_cast<typename Bijection::index_type>(n);

    // If i >= n, then this may loop forever.
    if (upcast_i >= upcast_n)
    { // Avoid infinite loop.
      _CCCL_ASSERT(false, "index out of range");
      return upcast_i;
    }

    do
    {
      upcast_i = bijection(upcast_i);
    } while (upcast_i >= upcast_n);
    return static_cast<IndexType>(upcast_i);
  }

  _CCCL_HOST_DEVICE_API IndexType size() const
  {
    return n;
  }
};
} // namespace detail
THRUST_NAMESPACE_END
