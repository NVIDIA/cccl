//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___ATOMIC_COUNTER_ATOMIC_COUNTER_H
#define _CUDA___ATOMIC_COUNTER_ATOMIC_COUNTER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief The unsigned integer type of the size of `_Tp`, which the atomic load and store take.
template <class _Tp>
using __atomic_counter_bits_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<sizeof(_Tp) == 4, ::cuda::std::uint32_t, ::cuda::std::uint64_t>;

//! @brief The type that the atomic add and or intrinsics take for a counter of type `_Tp`.
template <class _Tp>
using __atomic_counter_word_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<::cuda::std::is_integral_v<_Tp>,
                             __atomic_counter_bits_t<_Tp>,
                             ::cuda::std::conditional_t<sizeof(_Tp) == 4, float, double>>;

//! @brief The type that the atomic minimum and maximum intrinsics take for an integer counter of type `_Tp`.
template <class _Tp>
using __atomic_counter_native_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<::cuda::std::is_signed_v<_Tp>,
                             ::cuda::std::conditional_t<sizeof(_Tp) == 4, ::cuda::std::int32_t, ::cuda::std::int64_t>,
                             __atomic_counter_bits_t<_Tp>>;

//! @brief The type that the atomic intrinsics declare for `_Word`. Their 64-bit integer overloads take `long long`,
//! which is a different type than `int64_t` where that is `long`.
template <class _Word>
using __atomic_counter_intrinsic_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<::cuda::std::is_integral_v<_Word> && sizeof(_Word) == 8,
                             ::cuda::std::conditional_t<::cuda::std::is_signed_v<_Word>, long long, unsigned long long>,
                             _Word>;

//! @brief Whether `_Tp` is a valid value type of an atomic counter.
template <class _Tp>
inline constexpr bool __is_atomic_counter_type_v =
  ::cuda::std::is_arithmetic_v<_Tp> && (sizeof(_Tp) == 4 || sizeof(_Tp) == 8);

// The atomic builtins take the memory order and the thread scope from CTK 13.5 on. Before SM100 they address the object
// generically, which generates worse code than the atomic intrinsics, so only the load and the store use them there.
#  if _CCCL_CTK_AT_LEAST(13, 5) && _CCCL_HAS_NV_ATOMIC_BUILTINS()
#    define _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE() 1
#  else // ^^^ atomic builtins ^^^ / vvv no atomic builtins vvv
#    define _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE() 0
#  endif // ^^^ no atomic builtins ^^^

#  if _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE() && _CCCL_PTX_ARCH() >= 1000
#    define _CCCL_ATOMIC_COUNTER_BUILTIN_FETCH() 1
#  else // ^^^ atomic builtins ^^^ / vvv atomic intrinsics vvv
#    define _CCCL_ATOMIC_COUNTER_BUILTIN_FETCH() 0
#  endif // ^^^ atomic intrinsics ^^^

#  if _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()

//! @brief The scope argument of the atomic builtins for `_Sco`. The builtins only accept it from a variable that is
//! initialized with the literal.
template <thread_scope _Sco>
inline constexpr int __atomic_counter_nv_scope = __NV_THREAD_SCOPE_SYSTEM;

template <>
inline constexpr int __atomic_counter_nv_scope<thread_scope_block> = __NV_THREAD_SCOPE_BLOCK;

#    if _CCCL_PTX_ARCH() >= 900
template <>
inline constexpr int __atomic_counter_nv_scope<thread_scope_cluster> = __NV_THREAD_SCOPE_CLUSTER;
#    else // ^^^ _CCCL_PTX_ARCH() >= 900 ^^^ / vvv _CCCL_PTX_ARCH() < 900 vvv
// there are no clusters before SM90, the device scope is stronger
template <>
inline constexpr int __atomic_counter_nv_scope<thread_scope_cluster> = __NV_THREAD_SCOPE_DEVICE;
#    endif // ^^^ _CCCL_PTX_ARCH() < 900 ^^^

template <>
inline constexpr int __atomic_counter_nv_scope<thread_scope_device> = __NV_THREAD_SCOPE_DEVICE;

#  endif // _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()

#  if !_CCCL_ATOMIC_COUNTER_BUILTIN_FETCH()

// Emits the memory fence with the PTX qualifier `_SEM` for the scope `_Sco`. Cluster scope uses the stronger device
// scope, as the atomic intrinsics do.
#    define _CCCL_ATOMIC_COUNTER_FENCE(_SEM)              \
      if constexpr (_Sco == thread_scope_block)           \
      {                                                   \
        asm volatile("fence." _SEM ".cta;" ::: "memory"); \
      }                                                   \
      else if constexpr (_Sco == thread_scope_system)     \
      {                                                   \
        asm volatile("fence." _SEM ".sys;" ::: "memory"); \
      }                                                   \
      else                                                \
      {                                                   \
        asm volatile("fence." _SEM ".gpu;" ::: "memory"); \
      }

//! @brief Emits the sequentially consistent memory fence of the scope.
template <thread_scope _Sco>
_CCCL_DEVICE_API void __atomic_counter_fence_seq_cst() noexcept
{
  if constexpr (_Sco == thread_scope_block)
  {
    ::__threadfence_block();
  }
  else if constexpr (_Sco == thread_scope_system)
  {
    ::__threadfence_system();
  }
  else
  {
    ::__threadfence();
  }
}

//! @brief Gives the relaxed atomic intrinsic that is called within its lifetime the order `__order`: a fence before
//! the intrinsic releases, a fence after it acquires. The fences that only release or only acquire need SM90, which
//! makes the intrinsic generate the instructions of the PTX instruction with that order. Before SM90 the
//! acquire-release fence takes their place, before SM70 the sequentially consistent one.
template <thread_scope _Sco>
struct __atomic_counter_order_guard
{
  memory_order __order_;

  _CCCL_DEVICE_API explicit __atomic_counter_order_guard(memory_order __order) noexcept
      : __order_(__order)
  {
    if (__order_ == memory_order_seq_cst)
    {
      ::cuda::__atomic_counter_fence_seq_cst<_Sco>();
    }
    else if (__order_ == memory_order_release || __order_ == memory_order_acq_rel)
    {
      NV_DISPATCH_TARGET(
        NV_PROVIDES_SM_90,
        (_CCCL_ATOMIC_COUNTER_FENCE("release")),
        NV_PROVIDES_SM_70,
        (_CCCL_ATOMIC_COUNTER_FENCE("acq_rel")),
        NV_ANY_TARGET,
        (::cuda::__atomic_counter_fence_seq_cst<_Sco>();))
    }
  }

  __atomic_counter_order_guard(const __atomic_counter_order_guard&)            = delete;
  __atomic_counter_order_guard& operator=(const __atomic_counter_order_guard&) = delete;

  _CCCL_DEVICE_API ~__atomic_counter_order_guard() noexcept
  {
    if (__order_ != memory_order_relaxed && __order_ != memory_order_release)
    {
      NV_DISPATCH_TARGET(
        NV_PROVIDES_SM_90,
        (_CCCL_ATOMIC_COUNTER_FENCE("acquire")),
        NV_PROVIDES_SM_70,
        (_CCCL_ATOMIC_COUNTER_FENCE("acq_rel")),
        NV_ANY_TARGET,
        (::cuda::__atomic_counter_fence_seq_cst<_Sco>();))
    }
  }
};

// Returns the result of the atomic intrinsic `_INTRINSIC` of the scope `_Sco` for `__ptr` and `__val`, with the order
// `__order`. The block and system scope intrinsics need SM60 and there is no cluster scope one, so those cases use
// the device scope one, which is stronger.
#    define _CCCL_ATOMIC_COUNTER_FETCH(_BUILTIN, _INTRINSIC)                                               \
      using __intrinsic_t _CCCL_NODEBUG = __atomic_counter_intrinsic_t<_Word>;                             \
      const auto __iptr                 = reinterpret_cast<__intrinsic_t*>(__ptr);                         \
      const auto __ival                 = static_cast<__intrinsic_t>(__val);                               \
      const __atomic_counter_order_guard<_Sco> __guard{__order};                                           \
      if constexpr (_Sco == thread_scope_block)                                                            \
      {                                                                                                    \
        NV_IF_TARGET(NV_PROVIDES_SM_60, (return static_cast<_Word>(_INTRINSIC##_block(__iptr, __ival));))  \
      }                                                                                                    \
      else if constexpr (_Sco == thread_scope_system)                                                      \
      {                                                                                                    \
        NV_IF_TARGET(NV_PROVIDES_SM_60, (return static_cast<_Word>(_INTRINSIC##_system(__iptr, __ival));)) \
      }                                                                                                    \
      return static_cast<_Word>(_INTRINSIC(__iptr, __ival));

#  else // ^^^ !_CCCL_ATOMIC_COUNTER_BUILTIN_FETCH() ^^^ / vvv _CCCL_ATOMIC_COUNTER_BUILTIN_FETCH() vvv

// Returns the result of the atomic builtin `_BUILTIN` for `__ptr`, `__val` and the scope `_Sco`, with the order
// `__order`, which the builtin only accepts as literal.
#    define _CCCL_ATOMIC_COUNTER_FETCH(_BUILTIN, _INTRINSIC)                                            \
      switch (__order)                                                                                  \
      {                                                                                                 \
        case memory_order_relaxed:                                                                      \
          return _BUILTIN(__ptr, __val, __NV_ATOMIC_RELAXED, +::cuda::__atomic_counter_nv_scope<_Sco>); \
        case memory_order_release:                                                                      \
          return _BUILTIN(__ptr, __val, __NV_ATOMIC_RELEASE, +::cuda::__atomic_counter_nv_scope<_Sco>); \
        case memory_order_acq_rel:                                                                      \
          return _BUILTIN(__ptr, __val, __NV_ATOMIC_ACQ_REL, +::cuda::__atomic_counter_nv_scope<_Sco>); \
        case memory_order_seq_cst:                                                                      \
          return _BUILTIN(__ptr, __val, __NV_ATOMIC_SEQ_CST, +::cuda::__atomic_counter_nv_scope<_Sco>); \
        default: /* acquire and consume */                                                              \
          return _BUILTIN(__ptr, __val, __NV_ATOMIC_ACQUIRE, +::cuda::__atomic_counter_nv_scope<_Sco>); \
      }

#  endif // ^^^ _CCCL_ATOMIC_COUNTER_BUILTIN_FETCH() ^^^

#  if !_CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()

// Emits the PTX instruction that has the scope qualifier of `_Sco` between `_HEAD` and `_TAIL`, with the operands
// that follow them. Cluster scope uses the stronger device scope, as the memory fences do.
#    define _CCCL_ATOMIC_COUNTER_ASM(_HEAD, _TAIL, ...) \
      if constexpr (_Sco == thread_scope_block)         \
      {                                                 \
        asm volatile(_HEAD ".cta" _TAIL __VA_ARGS__);   \
      }                                                 \
      else if constexpr (_Sco == thread_scope_system)   \
      {                                                 \
        asm volatile(_HEAD ".sys" _TAIL __VA_ARGS__);   \
      }                                                 \
      else                                              \
      {                                                 \
        asm volatile(_HEAD ".gpu" _TAIL __VA_ARGS__);   \
      }

//! @brief There is no load intrinsic, so this emits the load of the scope, which acquires if `__acquires` is set.
template <thread_scope _Sco>
_CCCL_DEVICE_API void
__atomic_counter_ld(const ::cuda::std::uint32_t* __ptr, ::cuda::std::uint32_t* __ret, bool __acquires) noexcept
{
  if (__acquires)
  {
    _CCCL_ATOMIC_COUNTER_ASM("ld.acquire", ".b32 %0,[%1];", : "=r"(*__ret) : "l"(__ptr) : "memory")
  }
  else
  {
    _CCCL_ATOMIC_COUNTER_ASM("ld.relaxed", ".b32 %0,[%1];", : "=r"(*__ret) : "l"(__ptr) : "memory")
  }
}

template <thread_scope _Sco>
_CCCL_DEVICE_API void
__atomic_counter_ld(const ::cuda::std::uint64_t* __ptr, ::cuda::std::uint64_t* __ret, bool __acquires) noexcept
{
  if (__acquires)
  {
    _CCCL_ATOMIC_COUNTER_ASM("ld.acquire", ".b64 %0,[%1];", : "=l"(*__ret) : "l"(__ptr) : "memory")
  }
  else
  {
    _CCCL_ATOMIC_COUNTER_ASM("ld.relaxed", ".b64 %0,[%1];", : "=l"(*__ret) : "l"(__ptr) : "memory")
  }
}

//! @brief There is no store intrinsic, so this emits the store of the scope, which releases if `__releases` is set.
template <thread_scope _Sco>
_CCCL_DEVICE_API void
__atomic_counter_st(::cuda::std::uint32_t* __ptr, const ::cuda::std::uint32_t* __val, bool __releases) noexcept
{
  if (__releases)
  {
    _CCCL_ATOMIC_COUNTER_ASM("st.release", ".b32 [%0],%1;", ::"l"(__ptr), "r"(*__val) : "memory")
  }
  else
  {
    _CCCL_ATOMIC_COUNTER_ASM("st.relaxed", ".b32 [%0],%1;", ::"l"(__ptr), "r"(*__val) : "memory")
  }
}

template <thread_scope _Sco>
_CCCL_DEVICE_API void
__atomic_counter_st(::cuda::std::uint64_t* __ptr, const ::cuda::std::uint64_t* __val, bool __releases) noexcept
{
  if (__releases)
  {
    _CCCL_ATOMIC_COUNTER_ASM("st.release", ".b64 [%0],%1;", ::"l"(__ptr), "l"(*__val) : "memory")
  }
  else
  {
    _CCCL_ATOMIC_COUNTER_ASM("st.relaxed", ".b64 [%0],%1;", ::"l"(__ptr), "l"(*__val) : "memory")
  }
}

#  endif // !_CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()

//! @brief Loads the object of `__ptr` into `__ret` with the order `__order`. Both are passed as pointers to the
//! unsigned integer of their size.
template <thread_scope _Sco, class _Word>
_CCCL_DEVICE_API void __atomic_counter_load_device(const _Word* __ptr, _Word* __ret, memory_order __order) noexcept
{
#  if _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()
  const auto __mptr = const_cast<_Word*>(__ptr);
  switch (__order)
  { // the builtin only accepts the order as literal
    case memory_order_relaxed:
      ::__nv_atomic_load(__mptr, __ret, __NV_ATOMIC_RELAXED, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
    case memory_order_seq_cst:
      ::__nv_atomic_load(__mptr, __ret, __NV_ATOMIC_SEQ_CST, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
    default: // acquire and consume
      ::__nv_atomic_load(__mptr, __ret, __NV_ATOMIC_ACQUIRE, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
  }
#  else // ^^^ atomic builtins ^^^ / vvv no atomic builtins vvv
  if (__order == memory_order_seq_cst)
  {
    ::cuda::__atomic_counter_fence_seq_cst<_Sco>();
  }
  const bool __acquires = __order != memory_order_relaxed;
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70,
                    (::cuda::__atomic_counter_ld<_Sco>(__ptr, __ret, __acquires);),
                    (*__ret = *static_cast<const volatile _Word*>(__ptr);))
  if (__acquires)
  { // before SM70 there is no load that acquires, a fence after the load takes its place
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (), (::cuda::__atomic_counter_fence_seq_cst<_Sco>();))
  }
#  endif // ^^^ no atomic builtins ^^^
}

//! @brief Stores the object of `__val` into `__ptr` with the order `__order`. Both are passed as pointers to the
//! unsigned integer of their size.
template <thread_scope _Sco, class _Word>
_CCCL_DEVICE_API void __atomic_counter_store_device(_Word* __ptr, const _Word* __val, memory_order __order) noexcept
{
#  if _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE()
  const auto __mval = const_cast<_Word*>(__val);
  switch (__order)
  { // the builtin only accepts the order as literal
    case memory_order_relaxed:
      ::__nv_atomic_store(__ptr, __mval, __NV_ATOMIC_RELAXED, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
    case memory_order_seq_cst:
      ::__nv_atomic_store(__ptr, __mval, __NV_ATOMIC_SEQ_CST, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
    default: // release
      ::__nv_atomic_store(__ptr, __mval, __NV_ATOMIC_RELEASE, +::cuda::__atomic_counter_nv_scope<_Sco>);
      break;
  }
#  else // ^^^ atomic builtins ^^^ / vvv no atomic builtins vvv
  if (__order == memory_order_seq_cst)
  {
    ::cuda::__atomic_counter_fence_seq_cst<_Sco>();
  }
  const bool __releases = __order != memory_order_relaxed && __order != memory_order_seq_cst;
  if (__releases)
  { // before SM70 there is no store that releases, a fence before the store takes its place
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (), (::cuda::__atomic_counter_fence_seq_cst<_Sco>();))
  }
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70,
                    (::cuda::__atomic_counter_st<_Sco>(__ptr, __val, __releases);),
                    (*static_cast<volatile _Word*>(__ptr) = *__val;))
#  endif // ^^^ no atomic builtins ^^^
}

//! @brief Adds `__val` to the object of `__ptr` with the order `__order` and returns its previous value.
template <thread_scope _Sco, class _Word>
[[nodiscard]] _CCCL_DEVICE_API _Word
__atomic_counter_fetch_add_device(_Word* __ptr, _Word __val, memory_order __order) noexcept
{
  _CCCL_ATOMIC_COUNTER_FETCH(::__nv_atomic_fetch_add, ::atomicAdd)
}

//! @brief Like `__atomic_counter_fetch_add_device`, for the bitwise or of the object and `__val`.
template <thread_scope _Sco, class _Word>
[[nodiscard]] _CCCL_DEVICE_API _Word
__atomic_counter_fetch_or_device(_Word* __ptr, _Word __val, memory_order __order) noexcept
{
  _CCCL_ATOMIC_COUNTER_FETCH(::__nv_atomic_fetch_or, ::atomicOr)
}

//! @brief Like `__atomic_counter_fetch_add_device`, for the minimum of the object and `__val`.
template <thread_scope _Sco, class _Word>
[[nodiscard]] _CCCL_DEVICE_API _Word
__atomic_counter_fetch_min_device(_Word* __ptr, _Word __val, memory_order __order) noexcept
{
  _CCCL_ATOMIC_COUNTER_FETCH(::__nv_atomic_fetch_min, ::atomicMin)
}

//! @brief Like `__atomic_counter_fetch_add_device`, for the maximum of the object and `__val`.
template <thread_scope _Sco, class _Word>
[[nodiscard]] _CCCL_DEVICE_API _Word
__atomic_counter_fetch_max_device(_Word* __ptr, _Word __val, memory_order __order) noexcept
{
  _CCCL_ATOMIC_COUNTER_FETCH(::__nv_atomic_fetch_max, ::atomicMax)
}

//! @brief A reference to a number that the threads of a thread scope update atomically, for device code only.
//!
//! The operations are relaxed, unless they are given another memory order. The referenced object must not have
//! automatic storage duration, unless `_Sco` is `thread_scope_thread`, which makes all accesses non-atomic.
//!
//! @tparam _Tp A 32-bit or 64-bit arithmetic type.
//! @tparam _Sco The threads that access the object concurrently.
template <class _Tp, thread_scope _Sco = thread_scope_device>
class atomic_counter_ref
{
  static_assert(__is_atomic_counter_type_v<_Tp>,
                "cuda::atomic_counter_ref requires a 32-bit or 64-bit arithmetic type");

  using __bits_t _CCCL_NODEBUG   = __atomic_counter_bits_t<_Tp>;
  using __word_t _CCCL_NODEBUG   = __atomic_counter_word_t<_Tp>;
  using __native_t _CCCL_NODEBUG = __atomic_counter_native_t<_Tp>;

  _Tp* __ptr_;

public:
  using value_type      = _Tp;
  using difference_type = _Tp;

  template <class _Dummy = void>
  _CCCL_DEVICE_API explicit atomic_counter_ref(_Tp& __ref) noexcept
      : __ptr_(&__ref)
  {}

  _CCCL_HIDE_FROM_ABI atomic_counter_ref(const atomic_counter_ref&) noexcept = default;
  atomic_counter_ref& operator=(const atomic_counter_ref&)                   = delete;

  //! @brief Returns the value. `__order` must not release.
  template <class _Dummy = void>
  [[nodiscard]] _CCCL_DEVICE_API _Tp load(memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      return *__ptr_;
    }
    else
    {
      _Tp __ret;
      ::cuda::__atomic_counter_load_device<_Sco>(
        reinterpret_cast<const __bits_t*>(__ptr_), reinterpret_cast<__bits_t*>(&__ret), __order);
      return __ret;
    }
  }

  //! @brief Replaces the value with `__val`. `__order` must not acquire.
  template <class _Dummy = void>
  _CCCL_DEVICE_API void store(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      *__ptr_ = __val;
    }
    else
    {
      ::cuda::__atomic_counter_store_device<_Sco>(
        reinterpret_cast<__bits_t*>(__ptr_), reinterpret_cast<const __bits_t*>(&__val), __order);
    }
  }

  //! @brief Adds `__val` to the value and returns the previous value. Integers wrap around.
  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp fetch_add(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      const _Tp __old = *__ptr_;
      *__ptr_         = static_cast<_Tp>(static_cast<__word_t>(__old) + static_cast<__word_t>(__val));
      return __old;
    }
    else
    {
      return static_cast<_Tp>(::cuda::__atomic_counter_fetch_add_device<_Sco>(
        reinterpret_cast<__word_t*>(__ptr_), static_cast<__word_t>(__val), __order));
    }
  }

  //! @brief Subtracts `__val` from the value and returns the previous value. Integers wrap around.
  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp fetch_sub(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (::cuda::std::is_integral_v<_Tp>)
    {
      return this->fetch_add(static_cast<_Tp>(__word_t{0} - static_cast<__word_t>(__val)), __order);
    }
    else
    {
      return this->fetch_add(-__val, __order);
    }
  }

  //! @brief Replaces the value with its bitwise or with `__val` and returns the previous value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_or(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      const _Tp __old = *__ptr_;
      *__ptr_         = static_cast<_Tp>(__old | __val);
      return __old;
    }
    else
    {
      return static_cast<_Tp>(::cuda::__atomic_counter_fetch_or_device<_Sco>(
        reinterpret_cast<__word_t*>(__ptr_), static_cast<__word_t>(__val), __order));
    }
  }

  //! @brief Replaces the value with `__val` if that is smaller and returns the previous value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_min(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      const _Tp __old = *__ptr_;
      if (__val < __old)
      {
        *__ptr_ = __val;
      }
      return __old;
    }
    else
    {
      return static_cast<_Tp>(::cuda::__atomic_counter_fetch_min_device<_Sco>(
        reinterpret_cast<__native_t*>(__ptr_), static_cast<__native_t>(__val), __order));
    }
  }

  //! @brief Replaces the value with `__val` if that is larger and returns the previous value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_max(_Tp __val, memory_order __order = memory_order_relaxed) const noexcept
  {
    if constexpr (_Sco == thread_scope_thread)
    {
      const _Tp __old = *__ptr_;
      if (__old < __val)
      {
        *__ptr_ = __val;
      }
      return __old;
    }
    else
    {
      return static_cast<_Tp>(::cuda::__atomic_counter_fetch_max_device<_Sco>(
        reinterpret_cast<__native_t*>(__ptr_), static_cast<__native_t>(__val), __order));
    }
  }

  //! @brief Adds one to the value and returns the new value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator++() const noexcept
  {
    return static_cast<_Tp>(static_cast<__word_t>(this->fetch_add(_Tp{1})) + __word_t{1});
  }

  //! @brief Adds one to the value and returns the previous value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator++(int) const noexcept
  {
    return this->fetch_add(_Tp{1});
  }

  //! @brief Subtracts one from the value and returns the new value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator--() const noexcept
  {
    return static_cast<_Tp>(static_cast<__word_t>(this->fetch_sub(_Tp{1})) - __word_t{1});
  }

  //! @brief Subtracts one from the value and returns the previous value. Integers only.
  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator--(int) const noexcept
  {
    return this->fetch_sub(_Tp{1});
  }

  //! @brief Adds `__val` to the value and returns the new value.
  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp operator+=(_Tp __val) const noexcept
  {
    return static_cast<_Tp>(static_cast<__word_t>(this->fetch_add(__val)) + static_cast<__word_t>(__val));
  }

  //! @brief Subtracts `__val` from the value and returns the new value.
  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp operator-=(_Tp __val) const noexcept
  {
    return static_cast<_Tp>(static_cast<__word_t>(this->fetch_sub(__val)) - static_cast<__word_t>(__val));
  }
};

template <class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES atomic_counter_ref(_Tp&) -> atomic_counter_ref<_Tp>;

//! @brief A number that the threads of a thread scope update atomically, for device code only.
//!
//! It has the size, alignment and representation of `_Tp` and the operations of `atomic_counter_ref`, which documents
//! them.
//!
//! @tparam _Tp A 32-bit or 64-bit arithmetic type.
//! @tparam _Sco The threads that access the object concurrently.
template <class _Tp, thread_scope _Sco = thread_scope_device>
class atomic_counter
{
  static_assert(__is_atomic_counter_type_v<_Tp>, "cuda::atomic_counter requires a 32-bit or 64-bit arithmetic type");

  _Tp __value_;

public:
  using value_type      = _Tp;
  using difference_type = _Tp;

  //! @brief Leaves the value uninitialized, as required for `__shared__` variables.
  _CCCL_HIDE_FROM_ABI atomic_counter() noexcept = default;

  //! @brief Initializes the value with `__val`. The initialization is not atomic.
  template <class _Dummy = void>
  _CCCL_API constexpr atomic_counter(_Tp __val) noexcept
      : __value_(__val)
  {}

  atomic_counter(const atomic_counter&)            = delete;
  atomic_counter& operator=(const atomic_counter&) = delete;

  //! @brief Returns a reference to the counter that can be copied into other threads.
  template <class _Dummy = void>
  [[nodiscard]] _CCCL_DEVICE_API atomic_counter_ref<_Tp, _Sco> ref() noexcept
  {
    return atomic_counter_ref<_Tp, _Sco>{__value_};
  }

  template <class _Dummy = void>
  [[nodiscard]] _CCCL_DEVICE_API _Tp load(memory_order __order = memory_order_relaxed) const noexcept
  {
    return atomic_counter_ref<_Tp, _Sco>{const_cast<_Tp&>(__value_)}.load(__order);
  }

  template <class _Dummy = void>
  _CCCL_DEVICE_API void store(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    this->ref().store(__val, __order);
  }

  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp fetch_add(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    return this->ref().fetch_add(__val, __order);
  }

  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp fetch_sub(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    return this->ref().fetch_sub(__val, __order);
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_or(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    return this->ref().fetch_or(__val, __order);
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_min(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    return this->ref().fetch_min(__val, __order);
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp fetch_max(_Tp __val, memory_order __order = memory_order_relaxed) noexcept
  {
    return this->ref().fetch_max(__val, __order);
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator++() noexcept
  {
    return ++this->ref();
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator++(int) noexcept
  {
    return this->ref()++;
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator--() noexcept
  {
    return --this->ref();
  }

  _CCCL_TEMPLATE(class _Up = _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Up>)
  _CCCL_DEVICE_API _Tp operator--(int) noexcept
  {
    return this->ref()--;
  }

  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp operator+=(_Tp __val) noexcept
  {
    return this->ref() += __val;
  }

  template <class _Dummy = void>
  _CCCL_DEVICE_API _Tp operator-=(_Tp __val) noexcept
  {
    return this->ref() -= __val;
  }
};

_CCCL_END_NAMESPACE_CUDA

#  undef _CCCL_ATOMIC_COUNTER_ASM
#  undef _CCCL_ATOMIC_COUNTER_FENCE
#  undef _CCCL_ATOMIC_COUNTER_FETCH
#  undef _CCCL_ATOMIC_COUNTER_BUILTIN_FETCH
#  undef _CCCL_ATOMIC_COUNTER_BUILTIN_LOAD_STORE

#endif // _CCCL_CUDA_COMPILATION()

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___ATOMIC_COUNTER_ATOMIC_COUNTER_H
