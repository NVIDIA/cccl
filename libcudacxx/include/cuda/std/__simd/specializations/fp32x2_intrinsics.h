//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_SPECIALIZATIONS_FP32X2_INTRINSICS_H
#define _CUDA_STD___SIMD_SPECIALIZATIONS_FP32X2_INTRINSICS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// automatic vectorization for float2 is not supported until CUDA 13.2
// TODO(fbusato): extend for other GPU archs in the future
// TODO(fbusato): check 5361571, remove this path once the feature is supported
#if _CCCL_HAS_SIMD_F32X2()

#  include <cuda/std/__cmath/is_ftz_enabled.h>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

#  define _CCCL_SIMD_F32X2_DISPATCH(PTX_BODY, FP32_OP) \
    if (::cuda::std::__is_ftz_enabled())               \
    {                                                  \
      PTX_BODY(FP32_OP ".ftz.f32x2");                  \
    }                                                  \
    else                                               \
    {                                                  \
      PTX_BODY(FP32_OP ".f32x2");                      \
    }

#  define _CCCL_SIMD_F32X2_BINARY(FP32_OP_FULL) \
    asm("{"                                     \
        ".reg .b64 __lhs, __rhs, __result;"     \
        "mov.b64 __lhs, {%2, %3};"              \
        "mov.b64 __rhs, {%4, %5};" /**/         \
        FP32_OP_FULL " __result, __lhs, __rhs;" \
        "mov.b64 {%0, %1}, __result;"           \
        "}"                                     \
        : "=f"(__result.x), "=f"(__result.y)    \
        : "f"(__lhs.x), "f"(__lhs.y), "f"(__rhs.x), "f"(__rhs.y))

#  define _CCCL_SIMD_F32X2_FMA(FP32_OP_FULL)           \
    asm("{"                                            \
        ".reg .b64 __lhs, __rhs, __add, __result;"     \
        "mov.b64 __lhs, {%2, %3};"                     \
        "mov.b64 __rhs, {%4, %5};"                     \
        "mov.b64 __add, {%6, %7};" /**/                \
        FP32_OP_FULL " __result, __lhs, __rhs, __add;" \
        "mov.b64 {%0, %1}, __result;"                  \
        "}"                                            \
        : "=f"(__result.x), "=f"(__result.y)           \
        : "f"(__lhs.x), "f"(__lhs.y), "f"(__rhs.x), "f"(__rhs.y), "f"(__add.x), "f"(__add.y))

[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API inline ::float2
__add_f32x2([[maybe_unused]] const ::float2 __lhs, [[maybe_unused]] const ::float2 __rhs) noexcept
{
  ::float2 __result{};
#  if _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (__result = ::__fadd2_rn(__lhs, __rhs);),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__add_f32x2: Unsupported architecture");))
#  elif _CCCL_HAS_SIMD_F32X2_PTX() // PTX ISA 8.6
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (_CCCL_SIMD_F32X2_DISPATCH(_CCCL_SIMD_F32X2_BINARY, "add")),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__add_f32x2: Unsupported architecture");))
#  endif // _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  return __result;
}

[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API inline ::float2
__mul_f32x2([[maybe_unused]] const ::float2 __lhs, [[maybe_unused]] const ::float2 __rhs) noexcept
{
  ::float2 __result{};
#  if _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (__result = ::__fmul2_rn(__lhs, __rhs);),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__mul_f32x2: Unsupported architecture");))
#  elif _CCCL_HAS_SIMD_F32X2_PTX() // PTX ISA 8.6
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (_CCCL_SIMD_F32X2_DISPATCH(_CCCL_SIMD_F32X2_BINARY, "mul")),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__mul_f32x2: Unsupported architecture");))
#  endif // _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  return __result;
}

[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API inline ::float2
__sub_f32x2([[maybe_unused]] const ::float2 __lhs, [[maybe_unused]] const ::float2 __rhs) noexcept
{
  ::float2 __result{};
#  if _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (__result = ::__fadd2_rn(__lhs, ::float2{-__rhs.x, -__rhs.y});),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__sub_f32x2: Unsupported architecture");))
#  elif _CCCL_HAS_SIMD_F32X2_PTX() // PTX ISA 8.6
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (_CCCL_SIMD_F32X2_DISPATCH(_CCCL_SIMD_F32X2_BINARY, "sub")),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__sub_f32x2: Unsupported architecture");))
#  endif // _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  return __result;
}

[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API inline ::float2 __fma_f32x2(
  [[maybe_unused]] const ::float2 __lhs,
  [[maybe_unused]] const ::float2 __rhs,
  [[maybe_unused]] const ::float2 __add) noexcept
{
  ::float2 __result{};
#  if _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (__result = ::__ffma2_rn(__lhs, __rhs, __add);),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__fma_f32x2: Unsupported architecture");))
#  elif _CCCL_HAS_SIMD_F32X2_PTX() // PTX ISA 8.6
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (_CCCL_SIMD_F32X2_DISPATCH(_CCCL_SIMD_F32X2_FMA, "fma.rn")),
                    (_CCCL_VERIFY(false, "cuda::std::simd::__fma_f32x2: Unsupported architecture");))
#  endif // _CCCL_HAS_SIMD_F32X2_INTRINSICS()
  return __result;
}

#  undef _CCCL_SIMD_F32X2_DISPATCH
#  undef _CCCL_SIMD_F32X2_BINARY
#  undef _CCCL_SIMD_F32X2_FMA

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_SIMD_F32X2()
#endif // _CUDA_STD___SIMD_SPECIALIZATIONS_FP32X2_INTRINSICS_H
