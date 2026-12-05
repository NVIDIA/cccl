//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA__FUNCTIONAL_FOR_EACH_CANCELED_H
#define _CUDA__FUNCTIONAL_FOR_EACH_CANCELED_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION()

#  include <cuda/__ptx/instructions/clusterlaunchcontrol.h>
#  include <cuda/__ptx/instructions/fence.h>
#  include <cuda/__ptx/instructions/mbarrier_arrive.h>
#  include <cuda/__ptx/instructions/mbarrier_init.h>
#  include <cuda/__ptx/ptx_dot_variants.h>
#  include <cuda/std/__functional/invoke.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

#  if __cccl_ptx_isa >= 870

#    if _CCCL_HAS_INT128()
using _QueryCancelResult = __uint128_t;
#    else // ^^^ _CCCL_HAS_INT128() ^^^ / vvv !_CCCL_HAS_INT128() vvv
struct alignas(16) _QueryCancelResult
{
  ::cuda::std::uint64_t __lo_;
  ::cuda::std::uint64_t __hi_;
};
#    endif // ^^^ !_CCCL_HAS_INT128() ^^^

template <int _Index>
[[nodiscard]] _CCCL_DEVICE_API int __cluster_get_dim(_QueryCancelResult __result) noexcept
{
  unsigned __r;

  asm volatile("{\n\t"
               ".reg .b128 query_result;");
#    if _CCCL_HAS_INT128()
  asm volatile("mov.b128 query_result, %0;" : : "q"(__result));
#    else // ^^^ _CCCL_HAS_INT128() ^^^ / vvv !_CCCL_HAS_INT128() vvv
  asm volatile("mov.b128 query_result, {%0, %1};" : : "l"(__result.__lo_), "l"(__result.__hi_));
#    endif // ^^^ !_CCCL_HAS_INT128() ^^^

  if constexpr (_Index == 0)
  {
    asm volatile("clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, query_result;"
                 : "=r"(__r)
                 :
                 : "memory");
  }
  else if constexpr (_Index == 1)
  {
    asm volatile("clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, query_result;"
                 : "=r"(__r)
                 :
                 : "memory");
  }
  else if constexpr (_Index == 2)
  {
    asm volatile("clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, query_result;"
                 : "=r"(__r)
                 :
                 : "memory");
  }
  else
  {
    _CCCL_UNREACHABLE();
  }
  asm volatile("}");
  return __r;
}

//! This API for implementing work-stealing, repeatedly attempts to cancel the launch of a thread block
//! from the current grid. On success, it invokes the unary function `__uf` before trying again.
//! On failure, it returns.
//!
//! This API does not provide any memory synchronization.
//! This API does not guarantee that any thread will invoke `__uf` with the next block index until all
//! invocations of `__uf` for the prior block index have returned.
//!
//! Preconditions:
//! - All thread block threads shall call this API exactly once.
//! - Exactly one thread block thread shall call this API with `__is_leader` equals `true`.
template <int _ThreadBlockRank = 3, typename _UnaryFunction = void>
_CCCL_DEVICE_API void __for_each_canceled_block_sm100(::dim3 __block_idx, bool __is_leader, _UnaryFunction& __uf)
{
  __shared__ ::cuda::std::uint64_t __barrier;
  __shared__ _QueryCancelResult __result;
  ::cuda::std::uint32_t __phase = 0;

  // Compute the shared memory addresses one time. The empty asm statement prevents the compiler from
  // computing them again at each use (nvbug 4907996).
  ::cuda::std::uint32_t __bar = static_cast<::cuda::std::uint32_t>(::__cvta_generic_to_shared(&__barrier));
  ::cuda::std::uint32_t __res = static_cast<::cuda::std::uint32_t>(::__cvta_generic_to_shared(&__result));
  asm("" : "+r"(__bar), "+r"(__res));
  ::cuda::std::uint64_t* const __barrier_ptr = static_cast<::cuda::std::uint64_t*>(::__cvta_shared_to_generic(__bar));
  _QueryCancelResult* const __result_ptr     = static_cast<_QueryCancelResult*>(::__cvta_shared_to_generic(__res));

  if (__is_leader)
  {
    ::cuda::ptx::mbarrier_init(__barrier_ptr, 1);
  }

  do
  {
    // First iteration: all threads see the initialized barrier.
    // Subsequent iterations: all threads have read `__result` and have returned from `__uf`.
    ::__syncthreads();
    if (__is_leader)
    {
      // Order the prior reads of `__result` before the next asynchronous write.
      ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
      // Try to cancel another thread block. The response arrives while `__uf` runs.
      ::cuda::ptx::clusterlaunchcontrol_try_cancel(__result_ptr, __barrier_ptr);
      (void) ::cuda::ptx::mbarrier_arrive_expect_tx(
        ::cuda::ptx::sem_relaxed, ::cuda::ptx::scope_cta, ::cuda::ptx::space_shared, __barrier_ptr, 16);
    }

    ::cuda::std::invoke(__uf, __block_idx);

    // All threads wait for the response.
    // Do not replace this inline assembly with a loop around `cuda::ptx::mbarrier_try_wait_parity`.
    // The loop must branch on the predicate of `mbarrier.try_wait` directly. If not, the compiler keeps
    // loop-invariant code of `__uf` inside the loop.
    asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "waitLoop:\n\t\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t\t"
      "@!p bra waitLoop;\n\t"
      "}"
      :
      : "r"(__bar), "r"(__phase)
      : "memory");
    __phase ^= 1;

    const _QueryCancelResult __r = *__result_ptr;
    {
      int __success = 0;
      asm volatile("{\n\t"
                   ".reg .pred p;\t\n"
                   ".reg .b128 query_result;");
#    if _CCCL_HAS_INT128()
      asm volatile("mov.b128 query_result, %0;" : : "q"(__r));
#    else // ^^^ _CCCL_HAS_INT128() ^^^ / vvv !_CCCL_HAS_INT128() vvv
      asm volatile("mov.b128 query_result, {%0, %1};" : : "l"(__r.__lo_), "l"(__r.__hi_));
#    endif // ^^^ !_CCCL_HAS_INT128() ^^^
      asm volatile("clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, query_result;\n\t"
                   "selp.b32 %0, 1, 0, p;\n\t"
                   "}\n\t"
                   : "=r"(__success));
      if (__success != 1)
      {
        // No request is in flight. Each thread block calls this API one time only.
        break;
      }
    }

    ::dim3 __b(::cuda::device::__cluster_get_dim<0>(__r), 1, 1);
    if constexpr (_ThreadBlockRank >= 2)
    {
      __b.y = ::cuda::device::__cluster_get_dim<1>(__r);
    }
    if constexpr (_ThreadBlockRank == 3)
    {
      __b.z = ::cuda::device::__cluster_get_dim<2>(__r);
    }
    __block_idx = __b;
  } while (true);

  // All threads have returned from the last invocation of `__uf`.
  ::__syncthreads();
}

#  else // ^^^ __cccl_ptx_isa >= 870 ^^^ / vvv __cccl_ptx_isa < 870 vvv
template <int _ThreadBlockRank = 3, typename _UnaryFunction = void>
_CCCL_DEVICE_API void __for_each_canceled_block_sm100(::dim3 __block_idx, bool __is_leader, _UnaryFunction& __uf)
{
  // We are compiling for SM100 but PTX 8.7 is not supported, so fall back to just calling the function
  ::cuda::std::invoke(__uf, __block_idx);
}
#  endif // ^^^ __cccl_ptx_isa < 870 ^^^

//! This API for implementing work-stealing, repeatedly attempts to cancel the launch of a thread block
//! from the current grid. On success, it invokes the unary function `__uf` before trying again.
//! On failure, it returns.
//!
//! This API does not provide any memory synchronization.
//! This API does not guarantee that any thread will invoke `__uf` with the next block index until all
//! invocations of `__uf` for the prior block index have returned.
//!
//! Preconditions:
//! - All thread block threads shall call this API exactly once.
//! - Exactly one thread block thread shall call this API with `__is_leader` equals `true`.
//! - `_UnaryFunction` shall be deduced from `__uf`.
template <int _ThreadBlockRank = 3, typename _UnaryFunction = void>
_CCCL_DEVICE_API void __for_each_canceled_block(bool __is_leader, _UnaryFunction&& __uf)
{
  static_assert(_ThreadBlockRank >= 1 && _ThreadBlockRank <= 3, "ThreadBlockRank out-of-range [1, 3].");
  static_assert(::cuda::std::is_invocable_r_v<void, _UnaryFunction&, ::dim3>,
                "__for_each_canceled_block first argument requires an UnaryFunction with signature: void(dim3).\n"
                "For example, call with lambda: __for_each_canceled_block([](dim3 block_idx) { ... });");
  ::dim3 __block_idx = ::dim3(blockIdx.x, 1, 1);
  if constexpr (_ThreadBlockRank >= 2)
  {
    __block_idx = ::dim3(blockIdx.x, blockIdx.y, 1);
  }
  if constexpr (_ThreadBlockRank >= 3)
  {
    __block_idx = ::dim3(blockIdx.x, blockIdx.y, blockIdx.z);
  }

  NV_DISPATCH_TARGET(
    NV_PROVIDES_SM_100,
    (::cuda::device::__for_each_canceled_block_sm100<_ThreadBlockRank>(__block_idx, __is_leader, __uf);),
    NV_ANY_TARGET,
    (::cuda::std::invoke(__uf, __block_idx);))
}

//! @brief This API used to implement work-stealing, repeatedly attempts to cancel the launch of a thread block
//!        from the current grid. On success, it invokes the unary function `__uf` before trying again.
//!        On failure, it returns.
//!
//!        This API does not provide any memory synchronization.
//!        This API does not guarantee that any thread will invoke `__uf` with the next block index until all
//!        invocations of `__uf` for the prior block index have returned.
//!
//! @pre All thread block threads shall call this API exactly once.
template <int _ThreadBlockRank = 3, typename _UnaryFunction = void>
_CCCL_DEVICE_API void for_each_canceled_block(_UnaryFunction __uf)
{
  static_assert(_ThreadBlockRank >= 1 && _ThreadBlockRank <= 3,
                "for_each_canceled_block<ThreadBlockRank>: ThreadBlockRank out-of-range [1, 3].");
  static_assert(::cuda::std::is_invocable_r_v<void, _UnaryFunction&, ::dim3>,
                "for_each_canceled_block first argument requires an UnaryFunction with signature: void(dim3).\n"
                "For example, call with lambda: for_each_canceled_block([](dim3 block_idx) { ... });");
  if constexpr (_ThreadBlockRank == 1)
  {
    ::cuda::device::__for_each_canceled_block<1>(threadIdx.x == 0, __uf);
  }
  else if constexpr (_ThreadBlockRank == 2)
  {
    ::cuda::device::__for_each_canceled_block<2>(threadIdx.x == 0 && threadIdx.y == 0, __uf);
  }
  else if constexpr (_ThreadBlockRank == 3)
  {
    ::cuda::device::__for_each_canceled_block<3>(threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0, __uf);
  }
}

_CCCL_END_NAMESPACE_CUDA_DEVICE

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief This API used to implement work-stealing, repeatedly attempts to cancel the launch of a thread block
//!        from the current grid. On success, it invokes the unary function `__uf` before trying again.
//!        On failure, it returns.
//!
//!        This API does not provide any memory synchronization.
//!        This API does not guarantee that any thread will invoke `__uf` with the next block index until all
//!        invocations of `__uf` for the prior block index have returned.
//!
//! @pre All thread block threads shall call this API exactly once.
//!
//! @deprecated This function was moved to cuda::device:: namespace.
template <int _ThreadBlockRank = 3, typename _UnaryFunction = void>
CCCL_DEPRECATED_BECAUSE("Use cuda::device::for_each_canceled_block instead.") _CCCL_DEVICE_API void
for_each_canceled_block(_UnaryFunction __uf)
{
  // Pass `__uf` by reference to prevent a second copy.
  ::cuda::device::for_each_canceled_block<_ThreadBlockRank, _UnaryFunction&>(__uf);
}

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION()

#endif // _CUDA__FUNCTIONAL_FOR_EACH_CANCELED_H
