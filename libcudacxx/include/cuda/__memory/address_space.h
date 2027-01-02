//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___MEMORY_ADDRESS_SPACE_H
#define _CUDA___MEMORY_ADDRESS_SPACE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION()

#  include <cuda/std/__memory/addressof.h>
#  include <cuda/std/__utility/to_underlying.h>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

//! @brief Address space enumeration for CUDA device code.
//!
//!        See https://docs.nvidia.com/cuda/parallel-thread-execution/#state-spaces for more details.
enum class address_space
{
  global, //!< Global state space
  shared, //!< Shared state space
  constant, //!< Constant state space
  local, //!< Local state space
  grid_constant, //!< Kernel function parameter in the parameter state space
  cluster_shared, //!< Cluster shared window within the shared state space
  __max,
};

[[nodiscard]] _CCCL_DEVICE_API constexpr bool __cccl_is_valid_address_space(address_space __space) noexcept
{
  const auto __v = ::cuda::std::to_underlying(__space);
  return __v >= 0 && __v < ::cuda::std::to_underlying(address_space::__max);
}

[[nodiscard]] _CCCL_DEVICE_API inline bool __is_smem_valid_ptr(const void* __ptr) noexcept
{
  NV_IF_TARGET(NV_PROVIDES_SM_90, (return __ptr != nullptr;), (return true;));
}

#  define _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED                         \
    (_CCCL_CUDA_COMPILER(NVCC, >=, 12, 9) && _CCCL_CUDA_COMPILER(NVCC, <, 13, 2)) \
      || (_CCCL_CUDA_COMPILER(NVRTC, >=, 12, 9) && _CCCL_CUDA_COMPILER(NVRTC, <, 13, 2))

#  define _CCCL_IS_LOCAL_WORKAROUND_13_1_ENABLED                                  \
    (_CCCL_CUDA_COMPILER(NVCC, >=, 13, 1) && _CCCL_CUDA_COMPILER(NVCC, <, 13, 2)) \
      || (_CCCL_CUDA_COMPILER(NVRTC, >=, 13, 1) && _CCCL_CUDA_COMPILER(NVRTC, <, 13, 2))

// Some code bases define `noinline` as a macro, which would break _CCCL_NOINLINE.
#  ifdef noinline
#    pragma push_macro("noinline")
#    undef noinline
#    define _LIBCUDACXX_POP_MACRO_noinline
#  endif // defined(noinline)

#  if _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED

// NVCC/NVRTC 12.9-13.1 pass typed pointers to the i8* __isShared intrinsic after inlining, which breaks the LLVM
// verifier. Preventing inlining preserves the required generic pointer type.
template <typename = void>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_NOINLINE bool __is_shared_cuda_12_9_workaround(const void* __ptr) noexcept
{
  return static_cast<bool>(::__isShared(__ptr));
}

#  endif // _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED

#  if _CCCL_IS_LOCAL_WORKAROUND_13_1_ENABLED

// __isLocal has the same typed-pointer lowering issue in NVCC/NVRTC 13.1.
template <typename = void>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_NOINLINE bool __is_local_cuda_13_1_workaround(const void* __ptr) noexcept
{
  return static_cast<bool>(::__isLocal(__ptr));
}
#  endif // _CCCL_IS_LOCAL_WORKAROUND_13_1_ENABLED

#  ifdef _LIBCUDACXX_POP_MACRO_noinline
#    pragma pop_macro("noinline")
#    undef _LIBCUDACXX_POP_MACRO_noinline
#  endif // defined(_LIBCUDACXX_POP_MACRO_noinline)

// Skip the assumption when device assertions are enabled on CUDA 13.0-13.3 (issue #10901).
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __assume_address_space([[maybe_unused]] bool __p) noexcept
{
#  if !defined(CCCL_ENABLE_DEVICE_ASSERTIONS)                                          \
    || !((_CCCL_CUDA_COMPILER(NVCC, >=, 13, 0) && _CCCL_CUDA_COMPILER(NVCC, <, 13, 4)) \
         || (_CCCL_CUDA_COMPILER(NVRTC, >=, 13, 0) && _CCCL_CUDA_COMPILER(NVRTC, <, 13, 4)))
  if (__p)
  {
    _CCCL_ASSUME(__p);
  }
#  endif // !CCCL_ENABLE_DEVICE_ASSERTIONS || !(NVCC/NVRTC 13.0-13.3)
}

//! @brief Checks if the given pointer is from the specified address state space.
//! @param __ptr The address to check.
//! @param __space The address state space to check against.
//! @return `true` if the pointer is from the specified address space, `false` otherwise.
[[nodiscard]] _CCCL_DEVICE_API inline bool __internal_is_address_from(const void* __ptr, address_space __space) noexcept
{
  _CCCL_ASSERT(::cuda::device::__cccl_is_valid_address_space(__space), "invalid address space");
  // NVCC and NVRTC < 12.3 have problems tracking the address space of pointers, fallback to inline PTX for them
  switch (__space)
  {
    case address_space::global: {
#  if _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
      unsigned __ret;
      asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  isspacep.global p, %1;\n\t"
        "  selp.u32 %0, 1, 0, p;\n\t"
        "}\n\t"
        : "=r"(__ret)
        : "l"(__ptr));
      return static_cast<bool>(__ret);
#  else // ^^^ _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^ /
        // vvv !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) vvv
      const bool __p = static_cast<bool>(::__isGlobal(__ptr));
      ::cuda::device::__assume_address_space(__p);
      return __p;
#  endif // ^^^ !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^
    }
    case address_space::constant: {
#  if _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
      unsigned __ret;
      asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  isspacep.const p, %1;\n\t"
        "  selp.u32 %0, 1, 0, p;\n\t"
        "}\n\t"
        : "=r"(__ret)
        : "l"(__ptr));
      return static_cast<bool>(__ret);
#  else // ^^^ _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^ /
        // vvv !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) vvv
      const bool __p = static_cast<bool>(::__isConstant(__ptr));
      ::cuda::device::__assume_address_space(__p);
      return __p;
#  endif // ^^^ !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^
    }
    case address_space::local: {
      // __isLocal is buggy until CUDA 13.1, see nvbug 5254298
#  if _CCCL_CUDA_COMPILER(NVCC, <, 13, 1) || _CCCL_CUDA_COMPILER(NVRTC, <, 13, 1)
      unsigned __ret;
      asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  isspacep.local p, %1;\n\t"
        "  selp.u32 %0, 1, 0, p;\n\t"
        "}\n\t"
        : "=r"(__ret)
        : "l"(__ptr));
      return static_cast<bool>(__ret);
#  else // ^^^ NVCC/NVRTC < 13.1 ^^^ / vvv NVCC/NVRTC >= 13.1 vvv
#    if _CCCL_IS_LOCAL_WORKAROUND_13_1_ENABLED
      bool __p = ::cuda::device::__is_local_cuda_13_1_workaround(__ptr);
#    else // ^^^ _CCCL_IS_LOCAL_WORKAROUND_13_1_ENABLED ^^^ / vvv other NVCC/NVRTC versions vvv
      const bool __p = static_cast<bool>(::__isLocal(__ptr));
#    endif // ^^^ other NVCC/NVRTC versions ^^^
      ::cuda::device::__assume_address_space(__p);
      return __p;
#  endif // ^^^ NVCC/NVRTC >= 13.1 ^^^
    }
    case address_space::grid_constant: {
#  if _CCCL_CUDA_COMPILER(NVCC, >=, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, >=, 12, 3)
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_70,
        (bool __p = static_cast<bool>(::__isGridConstant(__ptr)); //
         ::cuda::device::__assume_address_space(__p); //
         return __p;),
        (return false;))
#  else // ^^^ has functional __isGridConstant() ^^^ / vvv no functional __isGridConstant() vvv
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_70,
        (unsigned __ret; //
         asm volatile("{\n\t"
                      "  .reg .pred p;\n\t"
                      "  isspacep.param p, %1;\n\t"
                      "  selp.u32 %0, 1, 0, p;\n\t"
                      "}\n\t" : "=r"(__ret) : "l"(__ptr));
         return static_cast<bool>(__ret);),
        (return false;))
#  endif // ^^^ no functional __isGridConstant() ^^^
    }
    case address_space::cluster_shared: {
#  if _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_90,
        (unsigned __ret; //
         asm volatile("{\n\t"
                      "  .reg .pred p;\n\t"
                      "  isspacep.shared::cluster p, %1;\n\t"
                      "  selp.u32 %0, 1, 0, p;\n\t"
                      "}\n\t" : "=r"(__ret) : "l"(__ptr));
         return static_cast<bool>(__ret);),
        ([[fallthrough]]; /* to `case shared:` */))
#  else // ^^^ _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^ /
        // vvv !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) vvv
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_90,
        (bool __p = static_cast<bool>(::__isClusterShared(__ptr)); //
         ::cuda::device::__assume_address_space(__p); //
         return __p;),
        ([[fallthrough]]; /* to `case shared:` */))
#  endif // ^^^ !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^
    }
    case address_space::shared: {
      // smem can start at address 0x0 before sm_90
#  if _CCCL_CUDA_COMPILER(NVCC, <, 12, 3) || _CCCL_CUDA_COMPILER(NVRTC, <, 12, 3)
      unsigned __ret;
      asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  isspacep.shared p, %1;\n\t"
        "  selp.u32 %0, 1, 0, p;\n\t"
        "}\n\t"
        : "=r"(__ret)
        : "l"(__ptr));
      return static_cast<bool>(__ret);
#  else // ^^^ NVCC/NVRTC < 12.3 ^^^ / vvv NVCC/NVRTC >= 12.3 vvv
#    if _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED
      bool __p = ::cuda::device::__is_shared_cuda_12_9_workaround(__ptr);
#    else // ^^^ _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED ^^^ / vvv other NVCC/NVRTC versions vvv
      const bool __p = static_cast<bool>(::__isShared(__ptr));
#    endif // ^^^ other NVCC/NVRTC versions ^^^
      ::cuda::device::__assume_address_space(__p);
      return __p;
#  endif // ^^^ !_CCCL_CUDA_COMPILER(NVCC, <, 12, 3) && !_CCCL_CUDA_COMPILER(NVRTC, <, 12, 3) ^^^
    }
    default:
      return false;
  }
}

//! @brief Checks if the given pointer is from the specified address state space.
//! @param __ptr The address to check.
//! @param __space The address state space to check against.
//! @return `true` if the pointer is from the specified address space, `false` otherwise.
[[nodiscard]] _CCCL_DEVICE_API inline bool is_address_from(const void* __ptr, address_space __space) noexcept
{
  // The debug assertions intentionally differ but compile out in release builds.
  // NOLINTBEGIN(bugprone-branch-clone)
  if (__space == address_space::shared)
  {
    _CCCL_ASSERT(::cuda::device::__is_smem_valid_ptr(__ptr), "invalid pointer");
  }
  else
  {
    _CCCL_ASSERT(__ptr != nullptr, "invalid pointer");
  }
  // NOLINTEND(bugprone-branch-clone)
  return ::cuda::device::__internal_is_address_from(__ptr, __space);
}

//! @brief Checks if the given pointer is from the specified address state space.
//! @param __ptr The address to check.
//! @param __space The address state space to check against.
//! @return `true` if the pointer is from the specified address space, `false` otherwise.
[[nodiscard]] _CCCL_DEVICE_API inline bool is_address_from(const volatile void* __ptr, address_space __space) noexcept
{
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return ::cuda::device::is_address_from(const_cast<const void*>(__ptr), __space);
}

//! @brief Checks if the given object is from the specified address state space.
//! @param __obj The object to check.
//! @param __space The address state space to check against.
//! @return `true` if the object is from the specified address space, `false` otherwise.
template <class _Tp>
[[nodiscard]] _CCCL_DEVICE_API inline bool is_object_from(_Tp& __obj, address_space __space) noexcept
{
  return ::cuda::device::is_address_from(::cuda::std::addressof(__obj), __space);
}

_CCCL_END_NAMESPACE_CUDA_DEVICE

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION()

#endif // _CUDA___MEMORY_ADDRESS_SPACE_H
