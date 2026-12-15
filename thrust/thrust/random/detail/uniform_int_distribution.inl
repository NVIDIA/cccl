// SPDX-FileCopyrightText: Copyright (c) 2008-2021, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/random/detail/urng_traits.h>
#include <thrust/random/uniform_int_distribution.h>

THRUST_NAMESPACE_BEGIN

namespace random
{
template <typename IntType>
_CCCL_HOST_DEVICE_API uniform_int_distribution<IntType>::uniform_int_distribution(IntType a, IntType b) noexcept
    : base_type(a, b)
{} // end uniform_int_distribution::uniform_int_distribution()

template <typename IntType>
_CCCL_HOST_DEVICE_API uniform_int_distribution<IntType>::uniform_int_distribution(const param_type& parm) noexcept
    : base_type(parm.first, parm.second)
{} // end uniform_int_distribution::uniform_int_distribution()

template <typename IntType>
template <typename UniformRandomNumberGenerator>
_CCCL_HOST_DEVICE_API IntType uniform_int_distribution<IntType>::operator()(UniformRandomNumberGenerator& urng) noexcept
{
  detail::urbg_adaptor<UniformRandomNumberGenerator> adapted{{}, urng};
  return base_type::operator()(adapted);
} // end uniform_int_distribution::operator()()

template <typename IntType>
template <typename UniformRandomNumberGenerator>
_CCCL_HOST_DEVICE_API IntType
uniform_int_distribution<IntType>::operator()(UniformRandomNumberGenerator& urng, const param_type& parm) noexcept
{
  detail::urbg_adaptor<UniformRandomNumberGenerator> adapted{{}, urng};
  return base_type::operator()(adapted, typename base_type::param_type(parm.first, parm.second));
} // end uniform_int_distribution::operator()()

template <typename IntType>
_CCCL_HOST_DEVICE_API typename uniform_int_distribution<IntType>::param_type
uniform_int_distribution<IntType>::param() const noexcept
{
  return param_type(this->a(), this->b());
} // end uniform_int_distribution::param()

template <typename IntType>
_CCCL_HOST_DEVICE_API void uniform_int_distribution<IntType>::param(const param_type& parm) noexcept
{
  base_type::param(typename base_type::param_type(parm.first, parm.second));
} // end uniform_int_distribution::param()
} // namespace random

THRUST_NAMESPACE_END
