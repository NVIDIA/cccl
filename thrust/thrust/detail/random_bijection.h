// SPDX-FileCopyrightText: Copyright (c) 2008-2025, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! \file random_bijection.h
//! \brief An implementation of a bijective function for use in shuffling

#pragma once

#include <thrust/detail/config.h>

#include <thrust/random/uniform_int_distribution.h>

#include <cuda/__random/feistel_bijection.h>
#include <cuda/__random/quadratic_bijection.h>
#include <cuda/__random/random_bijection.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/cstdint>

THRUST_NAMESPACE_BEGIN
namespace detail
{
// Thrust engines do not meet the URBG requirements of cuda::std::uniform_int_distribution, so these bijections draw
// their keys with thrust::uniform_int_distribution.

//! \brief A Feistel cipher for operating on power of two sized problems. See cuda::__feistel_bijection.
class feistel_bijection : public ::cuda::__feistel_bijection
{
public:
  template <class URBG>
  _CCCL_HOST_DEVICE_API feistel_bijection(std::uint64_t m, URBG&& g)
      : ::cuda::__feistel_bijection(m)
  {
    __init_keys<thrust::uniform_int_distribution>(g);
  }
};

//! \brief A keyed bijection for operating on power of two sized problems. See cuda::__quadratic_bijection.
class quadratic_bijection : public ::cuda::__quadratic_bijection
{
public:
  template <class URBG>
  _CCCL_HOST_DEVICE_API quadratic_bijection(std::uint64_t m, URBG&& g)
      : ::cuda::__quadratic_bijection(m)
  {
    __init_keys<thrust::uniform_int_distribution>(g);
  }
};

//! \brief The rounds of quadratic_bijection with keys derived from a single 64 bit seed. See
//! cuda::__quadratic_bijection_small.
class quadratic_bijection_small : public ::cuda::__quadratic_bijection_small
{
public:
  _CCCL_HOST_DEVICE_API quadratic_bijection_small(std::uint64_t m, std::uint64_t seed)
      : ::cuda::__quadratic_bijection_small(m, seed)
  {}

  template <class URBG,
            ::cuda::std::enable_if_t<!::cuda::std::is_integral_v<::cuda::std::remove_cvref_t<URBG>>, int> = 0>
  _CCCL_HOST_DEVICE_API quadratic_bijection_small(std::uint64_t m, URBG&& g)
      : ::cuda::__quadratic_bijection_small(m, thrust::uniform_int_distribution<std::uint64_t>{}(g))
  {}
};

//! \brief Adaptor for a bijection to work with any size problem. See cuda::random_bijection.
//! \tparam IndexType The type of the index to shuffle.
//! \tparam Bijection The bijection to use. A low quality random bijection may lead to poor work balancing between calls
//! to the operator().
template <class IndexType, class Bijection = feistel_bijection>
class random_bijection : public ::cuda::random_bijection<IndexType, Bijection>
{
public:
  using ::cuda::random_bijection<IndexType, Bijection>::random_bijection;
};
} // namespace detail
THRUST_NAMESPACE_END
