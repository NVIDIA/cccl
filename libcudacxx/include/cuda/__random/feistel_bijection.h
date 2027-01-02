//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___RANDOM_FEISTEL_BIJECTION_H
#define _CUDA___RANDOM_FEISTEL_BIJECTION_H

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
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__random/uniform_int_distribution.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief A Feistel cipher for operating on power of two sized problems
class __feistel_bijection
{
  static constexpr uint32_t __num_rounds = 24;

  uint64_t __R_bits_{};
  uint64_t __L_bits_{};
  uint64_t __R_mask_{};
  uint64_t __L_mask_{};
  uint32_t __keys_[__num_rounds] = {};
  uint32_t __gate_               = {};

  struct __from_total_bits_tag
  {};

  _CCCL_HOST_DEVICE_API constexpr __feistel_bijection(uint64_t __total_bits, __from_total_bits_tag) noexcept
      : __R_bits_{(__total_bits + 1) / 2}
      , __L_bits_{__total_bits / 2}
      , __R_mask_{(uint64_t{1} << __R_bits_) - 1}
      , __L_mask_{(uint64_t{1} << __L_bits_) - 1}
  {}

protected:
  //! @brief Leaves the keys for the caller to set with @c __init_keys.
  _CCCL_HOST_DEVICE_API constexpr explicit __feistel_bijection(uint64_t __num_elements) noexcept
      : __feistel_bijection(
          static_cast<uint64_t>(
            (::cuda::std::max) (8,
                                ::cuda::std::bit_width(
                                  (::cuda::std::max) (static_cast<uint64_t>(1), __num_elements) - 1))),
          __from_total_bits_tag{})
  {}

  template <template <class> class _Dist, class _RNG>
  _CCCL_HOST_DEVICE_API void __init_keys(_RNG& __gen)
  {
    // NOLINTNEXTLINE(misc-const-correctness)
    _Dist<uint32_t> __dist{0, static_cast<uint32_t>(__L_mask_)};
    _CCCL_PRAGMA_UNROLL_FULL()
    for (auto& __key : __keys_)
    {
      __key = __dist(__gen);
    }
    const typename _Dist<uint32_t>::param_type __gate_params{0, 1};
    __gate_ = __dist(__gen, __gate_params);
  }

public:
  using index_type = uint64_t;

  _CCCL_HIDE_FROM_ABI constexpr __feistel_bijection() noexcept = default;

  template <class _RNG>
  _CCCL_HOST_DEVICE_API __feistel_bijection(uint64_t __num_elements, _RNG&& __gen)
      : __feistel_bijection(__num_elements)
  {
    __init_keys<::cuda::std::uniform_int_distribution>(__gen);
  }

  //! @brief The size of the domain. Wraps to 0 for 2^64.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t size() const noexcept
  {
    // Zero denotes the full 64-bit domain, whose cardinality is not representable.
    return (uint64_t{1} << __L_bits_) << __R_bits_;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t operator()(const uint64_t __val) const noexcept
  {
    // Mitchell, Rory, et al. "Bandwidth-optimal random shuffling for GPUs." ACM Transactions on Parallel Computing 9.1
    // (2022): 1-20.

    // This gate flips the parity of the permutation, without this the round function only generates even permutations
    const uint64_t __gated_val = __val + __gate_;
    uint32_t __L               = static_cast<uint32_t>((__gated_val >> __R_bits_) & __L_mask_);
    uint32_t __R               = static_cast<uint32_t>(__gated_val & __R_mask_);
    for (const auto __key : __keys_)
    {
      constexpr uint64_t __m0  = 0xD2B74407B1CE6E93;
      const uint64_t __product = __m0 * __L;
      const uint32_t __F_k     = (__product >> 32) ^ __key;
      const uint32_t __B_k     = static_cast<uint32_t>(__product);
      const uint32_t __L_prime = __F_k ^ __R;

      const uint32_t __R_prime = (__B_k << (__R_bits_ - __L_bits_)) | (uint64_t{__R} >> __L_bits_);
      __L                      = __L_prime & __L_mask_;
      __R                      = __R_prime & __R_mask_;
    }
    // Combine the left and right sides together to get result
    return (static_cast<uint64_t>(__L) << __R_bits_) | static_cast<uint64_t>(__R);
  }
};

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___RANDOM_FEISTEL_BIJECTION_H
