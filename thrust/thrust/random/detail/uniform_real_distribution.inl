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

#include <thrust/random/detail/random_core_access.h>
#include <thrust/random/detail/urng_traits.h>
#include <thrust/random/uniform_real_distribution.h>

#include <cuda/std/__cmath/lerp.h>
#include <cuda/std/__cmath/rounding_functions.h>
#include <cuda/std/__host_stdlib/iosfwd>

THRUST_NAMESPACE_BEGIN

namespace random
{
template <typename RealType>
_CCCL_HOST_DEVICE_API uniform_real_distribution<RealType>::uniform_real_distribution(RealType a, RealType b)
    : m_param(a, b)
{} // end uniform_real_distribution::uniform_real_distribution()

template <typename RealType>
_CCCL_HOST_DEVICE_API uniform_real_distribution<RealType>::uniform_real_distribution(const param_type& parm)
    : m_param(parm)
{} // end uniform_real_distribution::uniform_real_distribution()

template <typename RealType>
_CCCL_HOST_DEVICE_API void uniform_real_distribution<RealType>::reset()
{} // end uniform_real_distribution::reset()

template <typename RealType>
template <typename UniformRandomNumberGenerator>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type
uniform_real_distribution<RealType>::operator()(UniformRandomNumberGenerator& urng)
{
  return operator()(urng, m_param);
} // end uniform_real::operator()()

template <typename RealType>
template <typename UniformRandomNumberGenerator>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type
uniform_real_distribution<RealType>::operator()(UniformRandomNumberGenerator& urng, const param_type& parm)
{
  using traits = thrust::random::detail::urng_traits<UniformRandomNumberGenerator>;

  // call the urng & map its result to [0,1)
  result_type result = static_cast<result_type>(urng() - (traits::min) ());

  // adding one to the denominator is meant to keep the interval half-open at 1.0
  // XXX adding 1.0 to a potentially large floating point number seems like a bad idea
  // XXX OTOH adding 1 to what is potentially UINT_MAX also seems like a bad idea
  // XXX we could statically check if 1u + (max - min) is representable and do that, otherwise use the current
  // implementation
  result /= (result_type(1) + static_cast<result_type>((traits::max) () - (traits::min) ()));

  const result_type value = ::cuda::std::lerp(parm.first, parm.second, result);

  // When result_type has fewer digits than the urng's range (e.g. float with a 31 or 32 bit engine), the conversions
  // above round, so result can be exactly 1.0 and lerp then returns b. lerp can also round up to b when result is just
  // below 1.0. Return the largest value below b instead, so the result stays in [a, b).
  if (parm.first < parm.second && !(value < parm.second))
  {
    return ::cuda::std::nextafter(parm.second, parm.first);
  }

  return value;
} // end uniform_real::operator()()

template <typename RealType>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type
uniform_real_distribution<RealType>::a() const
{
  return m_param.first;
} // end uniform_real::a()

template <typename RealType>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type
uniform_real_distribution<RealType>::b() const
{
  return m_param.second;
} // end uniform_real_distribution::b()

template <typename RealType>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::param_type
uniform_real_distribution<RealType>::param() const
{
  return m_param;
  ;
} // end uniform_real_distribution::param()

template <typename RealType>
_CCCL_HOST_DEVICE_API void uniform_real_distribution<RealType>::param(const param_type& parm)
{
  m_param = parm;
} // end uniform_real_distribution::param()

template <typename RealType>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type uniform_real_distribution<RealType>::min
THRUST_PREVENT_MACRO_SUBSTITUTION() const
{
  return a();
} // end uniform_real_distribution::min()

template <typename RealType>
_CCCL_HOST_DEVICE_API typename uniform_real_distribution<RealType>::result_type uniform_real_distribution<RealType>::max
THRUST_PREVENT_MACRO_SUBSTITUTION() const
{
  return b();
} // end uniform_real_distribution::max()

template <typename RealType>
_CCCL_HOST_DEVICE_API bool uniform_real_distribution<RealType>::equal(const uniform_real_distribution& rhs) const
{
  return m_param == rhs.param();
}

template <typename RealType>
template <typename CharT, typename Traits>
_CCCL_HOST_API std::basic_ostream<CharT, Traits>&
uniform_real_distribution<RealType>::stream_out(std::basic_ostream<CharT, Traits>& os) const
{
  using ostream_type = std::basic_ostream<CharT, Traits>;
  using ios_base     = typename ostream_type::ios_base;

  // save old flags and fill character
  const typename ios_base::fmtflags flags = os.flags();
  const CharT fill                        = os.fill();

  const CharT space = os.widen(' ');
  os.flags(ios_base::dec | ios_base::fixed | ios_base::left);
  os.fill(space);

  os << a() << space << b();

  // restore old flags and fill character
  os.flags(flags);
  os.fill(fill);
  return os;
}

template <typename RealType>
template <typename CharT, typename Traits>
_CCCL_HOST_API std::basic_istream<CharT, Traits>&
uniform_real_distribution<RealType>::stream_in(std::basic_istream<CharT, Traits>& is)
{
  using istream_type = std::basic_istream<CharT, Traits>;
  using ios_base     = typename istream_type::ios_base;

  // save old flags
  const typename ios_base::fmtflags flags = is.flags();

  is.flags(ios_base::skipws);

  is >> m_param.first >> m_param.second;

  // restore old flags
  is.flags(flags);
  return is;
}

template <typename RealType>
_CCCL_HOST_DEVICE_API bool
operator==(const uniform_real_distribution<RealType>& lhs, const uniform_real_distribution<RealType>& rhs)
{
  return thrust::random::detail::random_core_access::equal(lhs, rhs);
}

template <typename RealType>
_CCCL_HOST_DEVICE_API bool
operator!=(const uniform_real_distribution<RealType>& lhs, const uniform_real_distribution<RealType>& rhs)
{
  return !(lhs == rhs);
}

template <typename RealType, typename CharT, typename Traits>
_CCCL_HOST_API std::basic_ostream<CharT, Traits>&
operator<<(std::basic_ostream<CharT, Traits>& os, const uniform_real_distribution<RealType>& d)
{
  return thrust::random::detail::random_core_access::stream_out(os, d);
}

template <typename RealType, typename CharT, typename Traits>
_CCCL_HOST_API std::basic_istream<CharT, Traits>&
operator>>(std::basic_istream<CharT, Traits>& is, uniform_real_distribution<RealType>& d)
{
  return thrust::random::detail::random_core_access::stream_in(is, d);
}
} // namespace random

THRUST_NAMESPACE_END
