// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! \file known_operations.h
//! Tells HPX which operations the function objects of thrust and libcu++
//! perform, so that the HPX algorithms the backend calls recognize them as
//! they recognize the function objects of the standard library: the
//! data-parallel algorithms then apply the operation to packs of elements,
//! and the algorithms size their tasks from the operation.
//!
//! Most function objects of thrust (thrust::less, thrust::plus, ...) are
//! aliases of the ones of libcu++ (cuda::std::less, cuda::std::plus, ...),
//! the specializations are for those; thrust::square is thrust's own. The
//! backend wraps the function objects it passes to HPX
//! (hpx_wrapped_function), HPX looks through the wrapper.

#pragma once

#include <thrust/detail/config.h>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/function.h>
#include <thrust/functional.h>

#include <cuda/functional>
#include <cuda/std/functional>

#include <type_traits>

#include <hpx/config.hpp>

// HPX knows these traits from version 2.1 on
#if HPX_VERSION_FULL >= 0x020100

#  include <hpx/modules/functional.hpp>
#  include <hpx/modules/thread_support.hpp>

namespace hpx::traits
{
///////////////////////////////////////////////////////////////////////////////
// the wrapper the backend puts around the function objects it passes to HPX
// calls the wrapped function object with the raw references of its arguments
template <typename Function>
struct wrapped_function_traits<THRUST_NS_QUALIFIER::detail::deduced_wrapped_function<Function>>
{
  using type = Function;

  [[nodiscard]] static constexpr type const&
  unwrap(THRUST_NS_QUALIFIER::detail::deduced_wrapped_function<Function> const& f) noexcept
  {
    return f.m_f;
  }
};

///////////////////////////////////////////////////////////////////////////////
// The operation of each function object, and the type it converts its operands
// to: op<> is op<void>, the transparent one. HPX derives the rest from that:
// the size of a call, and which operation the algorithms may apply themselves.
#  define THRUST_HPX_KNOWN_OPERATION(op)                                        \
    template <typename T>                                                       \
    struct known_operation<::cuda::std::op<T>> : operation_on<operation::op, T> \
    {}

THRUST_HPX_KNOWN_OPERATION(plus);
THRUST_HPX_KNOWN_OPERATION(minus);
THRUST_HPX_KNOWN_OPERATION(multiplies);
THRUST_HPX_KNOWN_OPERATION(divides);
THRUST_HPX_KNOWN_OPERATION(modulus);
THRUST_HPX_KNOWN_OPERATION(negate);
THRUST_HPX_KNOWN_OPERATION(equal_to);
THRUST_HPX_KNOWN_OPERATION(not_equal_to);
THRUST_HPX_KNOWN_OPERATION(less);
THRUST_HPX_KNOWN_OPERATION(greater);
THRUST_HPX_KNOWN_OPERATION(less_equal);
THRUST_HPX_KNOWN_OPERATION(greater_equal);
THRUST_HPX_KNOWN_OPERATION(logical_and);
THRUST_HPX_KNOWN_OPERATION(logical_or);
THRUST_HPX_KNOWN_OPERATION(logical_not);
THRUST_HPX_KNOWN_OPERATION(bit_and);
THRUST_HPX_KNOWN_OPERATION(bit_or);
THRUST_HPX_KNOWN_OPERATION(bit_xor);
THRUST_HPX_KNOWN_OPERATION(bit_not);

#  undef THRUST_HPX_KNOWN_OPERATION

// cuda::std::ranges has transparent comparisons only. less_equal and
// greater_equal are !(b < a) and !(a < b), which differ from <= and >= where a
// value is NaN: the algorithms call them for floating point values.
#  define THRUST_HPX_KNOWN_RANGES_OPERATION(op, floating_point)                                         \
    template <>                                                                                         \
    struct known_operation<::cuda::std::ranges::op> : operation_on<operation::op, void, floating_point> \
    {}

THRUST_HPX_KNOWN_RANGES_OPERATION(equal_to, true);
THRUST_HPX_KNOWN_RANGES_OPERATION(not_equal_to, true);
THRUST_HPX_KNOWN_RANGES_OPERATION(less, true);
THRUST_HPX_KNOWN_RANGES_OPERATION(greater, true);
THRUST_HPX_KNOWN_RANGES_OPERATION(less_equal, false);
THRUST_HPX_KNOWN_RANGES_OPERATION(greater_equal, false);

#  undef THRUST_HPX_KNOWN_RANGES_OPERATION

// cuda::minimum and cuda::maximum compare floating point values as fmin and
// fmax do (a NaN loses against a number), not as a < b ? a : b: the algorithms
// call them for those.
template <typename T>
struct known_operation<::cuda::minimum<T>> : operation_on<operation::minimum, T, false>
{};

template <typename T>
struct known_operation<::cuda::maximum<T>> : operation_on<operation::maximum, T, false>
{};

template <typename T>
struct known_operation<THRUST_NS_QUALIFIER::square<T>> : operation_on<operation::square, T>
{};

///////////////////////////////////////////////////////////////////////////////
// cuda::std::identity gives its argument unchanged
template <>
struct is_identity_projection<::cuda::std::identity> : std::true_type
{};
} // namespace hpx::traits

#endif // HPX_VERSION_FULL >= 0x020100
