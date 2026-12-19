//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.0
//       Copyright (2022) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
// ************************************************************************
//@HEADER

#ifndef _CUDA_STD___LINALG_CONJUGATE_IF_NEEDED_H
#define _CUDA_STD___LINALG_CONJUGATE_IF_NEEDED_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/is_void.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/complex>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

namespace linalg
{
_CCCL_BEGIN_NAMESPACE_CPO(__conj_if_needed)

// [linalg.helpers.concepts]:
#if _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)
// A deleted declaration suppresses ADL on these compilers.
template <class _Type>
_CCCL_HOST_DEVICE void conj(const _Type&);
#else // ^^^ _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC) ^^^ / vvv deleted declaration vvv
template <class _Type>
_CCCL_HOST_DEVICE void conj(const _Type&) = delete;
#endif // _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)

template <class _Type>
using __adl_conj_t _CCCL_NODEBUG = decltype(conj(::cuda::std::declval<const _Type&>())); // NOLINT(cccl-avoid-adl)

// The declaration above returns void, so a void result means that no conj was found by ADL.
template <class _Type>
_CCCL_CONCEPT __has_adl_conj =
  _CCCL_REQUIRES_EXPR((_Type))(typename(__adl_conj_t<_Type>), requires(!is_void_v<__adl_conj_t<_Type>>));

struct __fn
{
  template <class _Type>
  _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(const _Type& __t)
  {
    if constexpr (__has_adl_conj<_Type>)
    {
      using ::cuda::std::conj;
      return conj(__t);
    }
    else
    {
      return __t;
    }
  }
};

_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto conj_if_needed = __conj_if_needed::__fn{};
} // namespace __cpo
} // end namespace linalg

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___LINALG_CONJUGATED_HPP
