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
#include <cuda/type_traits>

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
// ==, < and > (comparison_of takes them from these)
template <typename T>
struct comparator_order<::cuda::std::less<T>, T>
    : std::integral_constant<comparison_order, comparison_order::ascending>
{};

template <typename T>
struct comparator_order<::cuda::std::less<>, T>
    : std::integral_constant<comparison_order, comparison_order::ascending>
{};

template <typename T>
struct comparator_order<::cuda::std::ranges::less, T>
    : std::integral_constant<comparison_order, comparison_order::ascending>
{};

template <typename T>
struct comparator_order<::cuda::std::greater<T>, T>
    : std::integral_constant<comparison_order, comparison_order::descending>
{};

template <typename T>
struct comparator_order<::cuda::std::greater<>, T>
    : std::integral_constant<comparison_order, comparison_order::descending>
{};

template <typename T>
struct comparator_order<::cuda::std::ranges::greater, T>
    : std::integral_constant<comparison_order, comparison_order::descending>
{};

template <typename T>
struct is_equality_predicate<::cuda::std::equal_to<T>, T> : std::true_type
{};

template <typename T>
struct is_equality_predicate<::cuda::std::equal_to<>, T> : std::true_type
{};

template <typename T>
struct is_equality_predicate<::cuda::std::ranges::equal_to, T> : std::true_type
{};

///////////////////////////////////////////////////////////////////////////////
// builtin operations: a call with builtin operands is a nano task; those that
// cost about what moving their operands costs are memory bound (not
// divides, modulus and the logical operations, as for the standard library)
#  define THRUST_HPX_BUILTIN_OPERATION(op)                                        \
    template <>                                                                   \
    struct is_transparent_builtin_operation<::cuda::std::op<>> : std::true_type   \
    {};                                                                           \
                                                                                  \
    template <typename T>                                                         \
    struct is_typed_builtin_operation<::cuda::std::op<T>>                         \
        : std::bool_constant<detail::builtin_operand<T>>                          \
    {}

THRUST_HPX_BUILTIN_OPERATION(plus);
THRUST_HPX_BUILTIN_OPERATION(minus);
THRUST_HPX_BUILTIN_OPERATION(multiplies);
THRUST_HPX_BUILTIN_OPERATION(divides);
THRUST_HPX_BUILTIN_OPERATION(modulus);
THRUST_HPX_BUILTIN_OPERATION(negate);
THRUST_HPX_BUILTIN_OPERATION(equal_to);
THRUST_HPX_BUILTIN_OPERATION(not_equal_to);
THRUST_HPX_BUILTIN_OPERATION(less);
THRUST_HPX_BUILTIN_OPERATION(greater);
THRUST_HPX_BUILTIN_OPERATION(less_equal);
THRUST_HPX_BUILTIN_OPERATION(greater_equal);
THRUST_HPX_BUILTIN_OPERATION(logical_and);
THRUST_HPX_BUILTIN_OPERATION(logical_or);
THRUST_HPX_BUILTIN_OPERATION(logical_not);
THRUST_HPX_BUILTIN_OPERATION(bit_and);
THRUST_HPX_BUILTIN_OPERATION(bit_or);
THRUST_HPX_BUILTIN_OPERATION(bit_xor);
THRUST_HPX_BUILTIN_OPERATION(bit_not);

#  undef THRUST_HPX_BUILTIN_OPERATION

#  define THRUST_HPX_MEMORY_BOUND_OPERATION(op)                                    \
    template <>                                                                   \
    struct is_memory_bound_builtin_operation<::cuda::std::op<>> : std::true_type  \
    {};                                                                           \
                                                                                  \
    template <typename T>                                                         \
    struct is_memory_bound_builtin_operation<::cuda::std::op<T>>                  \
        : std::bool_constant<detail::builtin_operand<T>>                          \
    {}

THRUST_HPX_MEMORY_BOUND_OPERATION(plus);
THRUST_HPX_MEMORY_BOUND_OPERATION(minus);
THRUST_HPX_MEMORY_BOUND_OPERATION(multiplies);
THRUST_HPX_MEMORY_BOUND_OPERATION(negate);
THRUST_HPX_MEMORY_BOUND_OPERATION(bit_and);
THRUST_HPX_MEMORY_BOUND_OPERATION(bit_or);
THRUST_HPX_MEMORY_BOUND_OPERATION(bit_xor);
THRUST_HPX_MEMORY_BOUND_OPERATION(bit_not);
THRUST_HPX_MEMORY_BOUND_OPERATION(equal_to);
THRUST_HPX_MEMORY_BOUND_OPERATION(not_equal_to);
THRUST_HPX_MEMORY_BOUND_OPERATION(less);
THRUST_HPX_MEMORY_BOUND_OPERATION(greater);
THRUST_HPX_MEMORY_BOUND_OPERATION(less_equal);
THRUST_HPX_MEMORY_BOUND_OPERATION(greater_equal);

#  undef THRUST_HPX_MEMORY_BOUND_OPERATION

// cuda::std::ranges has transparent comparisons only
#  define THRUST_HPX_RANGES_OPERATION(op)                                                \
    template <>                                                                          \
    struct is_transparent_builtin_operation<::cuda::std::ranges::op> : std::true_type    \
    {};                                                                                  \
                                                                                         \
    template <>                                                                          \
    struct is_memory_bound_builtin_operation<::cuda::std::ranges::op> : std::true_type   \
    {}

THRUST_HPX_RANGES_OPERATION(equal_to);
THRUST_HPX_RANGES_OPERATION(not_equal_to);
THRUST_HPX_RANGES_OPERATION(less);
THRUST_HPX_RANGES_OPERATION(greater);
THRUST_HPX_RANGES_OPERATION(less_equal);
THRUST_HPX_RANGES_OPERATION(greater_equal);

#  undef THRUST_HPX_RANGES_OPERATION

// cuda::minimum and cuda::maximum compare their operands
#  define THRUST_HPX_MINMAX_OPERATION(op)                                         \
    template <>                                                                   \
    struct is_transparent_builtin_operation<::cuda::op<>> : std::true_type        \
    {};                                                                           \
                                                                                  \
    template <typename T>                                                         \
    struct is_typed_builtin_operation<::cuda::op<T>>                              \
        : std::bool_constant<detail::builtin_operand<T>>                          \
    {};                                                                           \
                                                                                  \
    template <>                                                                   \
    struct is_memory_bound_builtin_operation<::cuda::op<>> : std::true_type       \
    {};                                                                           \
                                                                                  \
    template <typename T>                                                         \
    struct is_memory_bound_builtin_operation<::cuda::op<T>>                       \
        : std::bool_constant<detail::builtin_operand<T>>                          \
    {}

THRUST_HPX_MINMAX_OPERATION(minimum);
THRUST_HPX_MINMAX_OPERATION(maximum);

#  undef THRUST_HPX_MINMAX_OPERATION

// thrust::square multiplies its operand by itself, as multiplies does
template <>
struct is_transparent_builtin_operation<THRUST_NS_QUALIFIER::square<>> : std::true_type
{};

template <typename T>
struct is_typed_builtin_operation<THRUST_NS_QUALIFIER::square<T>> : std::bool_constant<detail::builtin_operand<T>>
{};

template <>
struct is_memory_bound_builtin_operation<THRUST_NS_QUALIFIER::square<>> : std::true_type
{};

template <typename T>
struct is_memory_bound_builtin_operation<THRUST_NS_QUALIFIER::square<T>>
    : std::bool_constant<detail::builtin_operand<T>>
{};

///////////////////////////////////////////////////////////////////////////////
// !=, <= and >=. cuda::std::ranges::less_equal and greater_equal are
// !(b < a) and !(a < b), which differ from <= and >= where a value is NaN:
// they count only for types other than floating point. (==, < and > come
// from is_equality_predicate and comparator_order.)
#  define THRUST_HPX_COMPARISON(op, ranges_exact)                                 \
      template <typename T>                                                         \
      struct comparison_of<::cuda::std::op<T>, T>                                   \
          : std::integral_constant<comparison_kind, comparison_kind::op>            \
      {};                                                                           \
                                                                                    \
      template <typename T>                                                         \
      struct comparison_of<::cuda::std::op<>, T>                                    \
          : std::integral_constant<comparison_kind, comparison_kind::op>            \
      {};                                                                           \
                                                                                    \
      template <typename T>                                                         \
      struct comparison_of<::cuda::std::ranges::op, T>                              \
          : std::integral_constant<comparison_kind,                                 \
                                   (ranges_exact) ? comparison_kind::op : comparison_kind::none> \
      {}

THRUST_HPX_COMPARISON(not_equal_to, true);
THRUST_HPX_COMPARISON(less_equal, !::cuda::is_floating_point_v<T>);
THRUST_HPX_COMPARISON(greater_equal, !::cuda::is_floating_point_v<T>);

#  undef THRUST_HPX_COMPARISON

///////////////////////////////////////////////////////////////////////////////
// the binary operations of libcu++
#  define THRUST_HPX_BINARY_OPERATION(op)                                         \
      template <typename T>                                                         \
      struct binary_operation_of<::cuda::std::op<T>, T>                             \
          : std::integral_constant<binary_operation, binary_operation::op>          \
      {};                                                                           \
                                                                                    \
      template <typename T>                                                         \
      struct binary_operation_of<::cuda::std::op<>, T>                              \
          : std::integral_constant<binary_operation, binary_operation::op>          \
      {}

THRUST_HPX_BINARY_OPERATION(plus);
THRUST_HPX_BINARY_OPERATION(minus);
THRUST_HPX_BINARY_OPERATION(multiplies);
THRUST_HPX_BINARY_OPERATION(divides);
THRUST_HPX_BINARY_OPERATION(modulus);
THRUST_HPX_BINARY_OPERATION(bit_and);
THRUST_HPX_BINARY_OPERATION(bit_or);
THRUST_HPX_BINARY_OPERATION(bit_xor);
THRUST_HPX_BINARY_OPERATION(logical_and);
THRUST_HPX_BINARY_OPERATION(logical_or);

#  undef THRUST_HPX_BINARY_OPERATION

// cuda::minimum and cuda::maximum compare floating point values as fmin and
// fmax do (a NaN loses against a number), not as a < b ? a : b: they count
// only for types other than floating point.
#  define THRUST_HPX_MINMAX_BINARY_OPERATION(op, kind)                            \
      template <typename T>                                                         \
      struct binary_operation_of<::cuda::op<T>, T>                                  \
          : std::integral_constant<binary_operation,                                \
                                   ::cuda::is_floating_point_v<T> ? binary_operation::none \
                                                                  : binary_operation::kind> \
      {};                                                                           \
                                                                                    \
      template <typename T>                                                         \
      struct binary_operation_of<::cuda::op<>, T>                                   \
          : std::integral_constant<binary_operation,                                \
                                   ::cuda::is_floating_point_v<T> ? binary_operation::none \
                                                                  : binary_operation::kind> \
      {}

THRUST_HPX_MINMAX_BINARY_OPERATION(minimum, minimum);
THRUST_HPX_MINMAX_BINARY_OPERATION(maximum, maximum);

#  undef THRUST_HPX_MINMAX_BINARY_OPERATION

///////////////////////////////////////////////////////////////////////////////
// cuda::std::identity gives its argument unchanged
template <>
struct is_identity_projection<::cuda::std::identity> : std::true_type
{};

} // namespace hpx::traits

#endif // HPX_VERSION_FULL >= 0x020100
