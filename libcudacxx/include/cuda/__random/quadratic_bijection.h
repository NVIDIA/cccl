//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___RANDOM_QUADRATIC_BIJECTION_H
#define _CUDA___RANDOM_QUADRATIC_BIJECTION_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__fwd/random.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__bit/bit_reverse.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__bit/rotr.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__random/uniform_int_distribution.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/remove_cvref.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint32_t __quadratic_bijection_bits(uint64_t __num_elements) noexcept
{
  return static_cast<uint32_t>(
    ::cuda::std::max(8, ::cuda::std::bit_width(::cuda::std::max(static_cast<uint64_t>(1), __num_elements) - 1)));
}

// Twice the rounds needed to pass fixed-key differential tests, and enough that any four outputs are within 2^-32
// total variation distance of uniform.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint32_t __quadratic_bijection_rounds(uint32_t __bits) noexcept
{
  return __bits <= 9 ? 12 : __bits <= 15 ? 10 : 8;
}

//! @brief A keyed bijection for operating on power of two sized problems. With `w` the number of bits, each round maps
//! `x` to `bit_reverse(u * (2 * u + k))` with `u = x + a`, all modulo `2^w`, for a round key `a` and an odd round key
//! `k`. `u * (2 * u + k)` is the quadratic permutation of RC6 with a keyed linear term.
class __quadratic_bijection
{
  static constexpr uint32_t __max_keys = 16;

  uint32_t __bits_{8};
  uint32_t __rounds_{};
  // Up to 32 bits each round uses one word, with `a` in the low half and `k` in the high half. Above that a round uses
  // two words.
  uint64_t __keys_[__max_keys] = {};

protected:
  //! @brief Leaves the keys for the caller to set with @c __init_keys.
  _CCCL_HOST_DEVICE_API constexpr explicit __quadratic_bijection(uint64_t __num_elements) noexcept
      : __bits_{::cuda::__quadratic_bijection_bits(__num_elements)}
      , __rounds_{::cuda::__quadratic_bijection_rounds(__bits_)}
  {}

  template <template <class> class _Dist, class _RNG>
  _CCCL_HOST_DEVICE_API void __init_keys(_RNG& __gen)
  {
    // NOLINTNEXTLINE(misc-const-correctness)
    _Dist<uint64_t> __dist{};
    const uint32_t __num_keys = __bits_ <= 32 ? __rounds_ : 2 * __rounds_;
    for (uint32_t __i = 0; __i < __num_keys; ++__i)
    {
      __keys_[__i] = __dist(__gen);
      if (__bits_ <= 32)
      {
        __keys_[__i] |= uint64_t{1} << 32;
      }
      else if (__i % 2 == 1)
      {
        __keys_[__i] |= 1;
      }
    }
  }

public:
  using index_type = uint64_t;

  _CCCL_HIDE_FROM_ABI constexpr __quadratic_bijection() noexcept = default;

  template <class _RNG>
  _CCCL_HOST_DEVICE_API __quadratic_bijection(uint64_t __num_elements, _RNG&& __gen)
      : __quadratic_bijection(__num_elements)
  {
    __init_keys<::cuda::std::uniform_int_distribution>(__gen);
  }

  //! @brief The size of the domain. Wraps to 0 for 2^64.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t size() const noexcept
  {
    return uint64_t{2} << (__bits_ - 1);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t operator()(const uint64_t __val) const noexcept
  {
    // Bits above the width never reach the low bits of the product, so only the bit reversal has to mask them.
    if (__bits_ <= 32)
    {
      const uint32_t __shift = 32 - __bits_;
      uint32_t __x           = static_cast<uint32_t>(__val);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (uint32_t __i = 0; __i < __max_keys; ++__i)
      {
        if (__i == __rounds_)
        {
          break;
        }
        const uint32_t __u = __x + static_cast<uint32_t>(__keys_[__i]);
        __x = ::cuda::std::bit_reverse(__u * (2 * __u + static_cast<uint32_t>(__keys_[__i] >> 32))) >> __shift;
      }
      return __x;
    }
    const uint32_t __shift = 64 - __bits_;
    uint64_t __x           = __val;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (uint32_t __i = 0; __i < __max_keys / 2; ++__i)
    {
      if (__i == __rounds_)
      {
        break;
      }
      const uint64_t __u = __x + __keys_[2 * __i];
      __x                = ::cuda::std::bit_reverse(__u * (2 * __u + __keys_[2 * __i + 1])) >> __shift;
    }
    return __x;
  }
};

//! @brief The rounds of @c __quadratic_bijection with keys derived from a single 64 bit seed on every call. Round keys
//! are rotated windows of the seed plus a Weyl sequence. The rotations make every seed bit reach some key at every
//! width.
class __quadratic_bijection_small
{
  static constexpr uint32_t __max_rounds = 12;

  uint32_t __bits_{8};
  uint32_t __rounds_{};
  uint64_t __seed_{};

public:
  using index_type = uint64_t;

  _CCCL_HIDE_FROM_ABI constexpr __quadratic_bijection_small() noexcept = default;

  _CCCL_HOST_DEVICE_API constexpr __quadratic_bijection_small(uint64_t __num_elements, uint64_t __seed) noexcept
      : __bits_{::cuda::__quadratic_bijection_bits(__num_elements)}
      , __rounds_{::cuda::__quadratic_bijection_rounds(__bits_)}
  {
    // splitmix64 step, a bijection, so sequential seeds give unrelated keys. The increment keeps seed 0 off state 0.
    __seed += 0x9E3779B97F4A7C15ull;
    __seed ^= __seed >> 30;
    __seed *= 0xBF58476D1CE4E5B9ull;
    __seed ^= __seed >> 27;
    __seed *= 0x94D049BB133111EBull;
    __seed_ = __seed ^ (__seed >> 31);
  }

  _CCCL_TEMPLATE(class _RNG)
  _CCCL_REQUIRES((!::cuda::std::is_integral_v<::cuda::std::remove_cvref_t<_RNG>>) )
  _CCCL_HOST_DEVICE_API __quadratic_bijection_small(uint64_t __num_elements, _RNG&& __gen)
      : __quadratic_bijection_small(__num_elements, ::cuda::std::uniform_int_distribution<uint64_t>{}(__gen))
  {}

  //! @brief The size of the domain. Wraps to 0 for 2^64.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t size() const noexcept
  {
    return uint64_t{2} << (__bits_ - 1);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t operator()(const uint64_t __val) const noexcept
  {
    if (__bits_ <= 32)
    {
      const uint32_t __shift = 32 - __bits_;
      uint32_t __x           = static_cast<uint32_t>(__val);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (uint32_t __i = 0; __i < __max_rounds; ++__i)
      {
        if (__i == __rounds_)
        {
          break;
        }
        const uint32_t __a =
          static_cast<uint32_t>(::cuda::std::rotr(__seed_, static_cast<int>(11 * __i))) + __i * 0x9E3779B9u;
        const uint32_t __k = 2 * static_cast<uint32_t>(::cuda::std::rotr(__seed_, static_cast<int>(11 * __i + 37)))
                           + (2 * __i + 1) * 0x6A09E667u;
        const uint32_t __u = __x + __a;
        __x                = ::cuda::std::bit_reverse(__u * (2 * __u + __k)) >> __shift;
      }
      return __x;
    }
    const uint32_t __shift = 64 - __bits_;
    uint64_t __x           = __val;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (uint32_t __i = 0; __i < __max_rounds; ++__i)
    {
      if (__i == __rounds_)
      {
        break;
      }
      const uint64_t __a = ::cuda::std::rotr(__seed_, static_cast<int>(11 * __i)) + __i * 0xBB67AE8584CAA73Bull;
      const uint64_t __k =
        2 * ::cuda::std::rotr(__seed_, static_cast<int>(11 * __i + 37)) + (2 * __i + 1) * 0x3C6EF372FE94F82Bull;
      const uint64_t __u = __x + __a;
      __x                = ::cuda::std::bit_reverse(__u * (2 * __u + __k)) >> __shift;
    }
    return __x;
  }
};

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___RANDOM_QUADRATIC_BIJECTION_H
