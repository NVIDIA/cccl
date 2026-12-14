// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2022, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * @file
 * Utilities for strong memory operations.
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/util_namespace.cuh>

CUB_NAMESPACE_BEGIN

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document

namespace detail
{
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(uint4* ptr, uint4 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.relaxed.gpu.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(ulonglong2* ptr, ulonglong2 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.relaxed.gpu.v2.u64 [%0], {%1, %2};" : : "l"(ptr), "l"(val.x), "l"(val.y) : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(ushort4* ptr, ushort4 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.relaxed.gpu.v4.u16 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "h"(val.x), "h"(val.y), "h"(val.z), "h"(val.w)
               : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(uint2* ptr, uint2 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.relaxed.gpu.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(val.x), "r"(val.y) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(unsigned long long* ptr, unsigned long long val)
{
  asm volatile("st.relaxed.gpu.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(unsigned int* ptr, unsigned int val)
{
  asm volatile("st.relaxed.gpu.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(unsigned short* ptr, unsigned short val)
{
  asm volatile("st.relaxed.gpu.u16 [%0], %1;" : : "l"(ptr), "h"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_relaxed(unsigned char* ptr, unsigned char val)
{
  asm volatile(
    "{"
    "  .reg .u8 datum;"
    "  cvt.u8.u16 datum, %1;"
    "  st.relaxed.gpu.u8 [%0], datum;"
    "}"
    :
    : "l"(ptr), "h"((unsigned short) val)
    : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(uint4* ptr, uint4 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.release.gpu.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(ulonglong2* ptr, ulonglong2 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.release.gpu.v2.u64 [%0], {%1, %2};" : : "l"(ptr), "l"(val.x), "l"(val.y) : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(ushort4* ptr, ushort4 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.release.gpu.v4.u16 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "h"(val.x), "h"(val.y), "h"(val.z), "h"(val.w)
               : "memory");
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(uint2* ptr, uint2 val) // NOLINT(misc-const-correctness)
{
  asm volatile("st.release.gpu.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(val.x), "r"(val.y) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(unsigned long long* ptr, unsigned long long val)
{
  asm volatile("st.release.gpu.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(unsigned int* ptr, unsigned int val)
{
  asm volatile("st.release.gpu.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(unsigned short* ptr, unsigned short val)
{
  asm volatile("st.release.gpu.u16 [%0], %1;" : : "l"(ptr), "h"(val) : "memory");
}

// NOLINTNEXTLINE(readability-non-const-parameter, misc-const-correctness)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store_release(unsigned char* ptr, unsigned char val)
{
  asm volatile(
    "{"
    "  .reg .u8 datum;"
    "  cvt.u8.u16 datum, %1;"
    "  st.release.gpu.u8 [%0], datum;"
    "}"
    :
    : "l"(ptr), "h"((unsigned short) val)
    : "memory");
}
} // namespace detail

#endif // _CCCL_DOXYGEN_INVOKED

CUB_NAMESPACE_END
