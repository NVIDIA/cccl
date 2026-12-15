// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file uniform_int_distribution.h
 *  \brief A uniform distribution of integer-valued numbers
 */

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__random/uniform_int_distribution.h>
#include <cuda/std/__utility/pair.h>

THRUST_NAMESPACE_BEGIN

namespace random
{
/*! \addtogroup random_number_distributions Random Number Distributions Class Templates
 *  \ingroup random
 *  \{
 */

/*! \class uniform_int_distribution
 *  \brief A \p uniform_int_distribution random number distribution produces signed or unsigned integer
 *         uniform random numbers from a given range.
 *
 *  \tparam IntType The type of integer to produce.
 *
 *  The following code snippet demonstrates examples of using a \p uniform_int_distribution with a
 *  random number engine to produce random integers drawn from a given range:
 *
 *  \code
 *  #include <thrust/random/linear_congruential_engine.h>
 *  #include <thrust/random/uniform_int_distribution.h>
 *
 *  int main()
 *  {
 *    // create a minstd_rand object to act as our source of randomness
 *    thrust::minstd_rand rng;
 *
 *    // create a uniform_int_distribution to produce ints from [-7,13]
 *    thrust::uniform_int_distribution<int> dist(-7,13);
 *
 *    // write a random number from the range [-7,13] to standard output
 *    std::cout << dist(rng) << '\n';
 *
 *    // write the range of the distribution, just in case we forgot
 *    std::cout << dist.min() << '\n';
 *
 *    // -7 is printed
 *
 *    std::cout << dist.max() << '\n';
 *
 *    // 13 is printed
 *
 *    // write the parameters of the distribution (which happen to be the bounds) to standard output
 *    std::cout << dist.a() << '\n';
 *
 *    // -7 is printed
 *
 *    std::cout << dist.b() << '\n';
 *
 *    // 13 is printed
 *
 *    return 0;
 *  }
 *  \endcode
 */
template <typename IntType = int>
class uniform_int_distribution : public ::cuda::std::uniform_int_distribution<IntType>
{
  using base_type = ::cuda::std::uniform_int_distribution<IntType>;

public:
  /*! \typedef param_type
   *  \brief The type of the object encapsulating this \p uniform_int_distribution's parameters.
   */
  using param_type = ::cuda::std::pair<IntType, IntType>;

  /*! This constructor creates a new \p uniform_int_distribution from two values defining the
   *  range of the distribution.
   *
   *  \param a The smallest integer to potentially produce. Defaults to \c 0.
   *  \param b The largest integer to potentially produce. Defaults to the largest representable integer in
   *           the platform.
   */
  _CCCL_HOST_DEVICE_API explicit uniform_int_distribution(
    IntType a = 0, IntType b = (::cuda::std::numeric_limits<IntType>::max)()) noexcept;

  /*! This constructor creates a new \p uniform_int_distribution from a \p param_type object
   *  encapsulating the range of the distribution.
   *
   *  \param parm A \p param_type object encapsulating the parameters (i.e., the range) of the distribution.
   */
  _CCCL_HOST_DEVICE_API explicit uniform_int_distribution(const param_type& parm) noexcept;

  /*! This method produces a new uniform random integer drawn from this \p uniform_int_distribution's
   *  range using a \p UniformRandomNumberGenerator as a source of randomness.
   *
   *  \param urng The \p UniformRandomNumberGenerator to use as a source of randomness.
   */
  template <typename UniformRandomNumberGenerator>
  _CCCL_HOST_DEVICE_API IntType operator()(UniformRandomNumberGenerator& urng) noexcept;

  /*! This method produces a new uniform random integer as if by creating a new \p uniform_int_distribution
   *  from the given \p param_type object, and calling its <tt>operator()</tt> method with the given
   *  \p UniformRandomNumberGenerator as a source of randomness.
   *
   *  \param urng The \p UniformRandomNumberGenerator to use as a source of randomness.
   *  \param parm A \p param_type object encapsulating the parameters of the \p uniform_int_distribution
   *              to draw from.
   */
  template <typename UniformRandomNumberGenerator>
  _CCCL_HOST_DEVICE_API IntType operator()(UniformRandomNumberGenerator& urng, const param_type& parm) noexcept;

  /*! This method returns a \p param_type object encapsulating the parameters with which this
   *  \p uniform_int_distribution was constructed.
   *
   *  \return A \p param_type object enapsulating the range of this \p uniform_int_distribution.
   */
  _CCCL_HOST_DEVICE_API param_type param() const noexcept;

  /*! This method changes the parameters of this \p uniform_int_distribution using the values encapsulated
   *  in a given \p param_type object.
   *
   *  \param parm A \p param_type object encapsulating the new range of this \p uniform_int_distribution.
   */
  _CCCL_HOST_DEVICE_API void param(const param_type& parm) noexcept;
}; // end uniform_int_distribution

/*! \} // end random_number_distributions
 */
} // namespace random

using random::uniform_int_distribution;

THRUST_NAMESPACE_END

#include <thrust/random/detail/uniform_int_distribution.inl> // IWYU pragma: export
