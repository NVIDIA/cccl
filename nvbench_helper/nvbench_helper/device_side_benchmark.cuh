// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>
#include <cuda/cmath>
#include <cuda/ptx>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/cstring>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/type_traits>
#include <cuda/utility>

template <typename T>
_CCCL_DEVICE_API __forceinline__ T generate_random_data()
{
  constexpr auto size = static_cast<int>(cuda::ceil_div(sizeof(T), sizeof(uint32_t)));
  uint32_t data[size];
  for (int i = 0; i < size; i++)
  {
    data[i] = cuda::ptx::get_sreg_clock();
  }
  T ret;
  ::cuda::std::memcpy(&ret, data, sizeof(T));
  return ret;
}

// When benchmarking algorithms sensitive to data distribution, each thread should use a different seed to get different
// data.
template <typename T>
_CCCL_DEVICE_API __forceinline__ T generate_random_data(uint32_t& seed)
{
  constexpr auto size = static_cast<int>(cuda::ceil_div(sizeof(T), sizeof(uint32_t)));
  uint32_t data[size];
  for (int i = 0; i < size; i++)
  {
    // https://en.wikipedia.org/wiki/Linear_congruential_generator
    seed    = (1664525 * seed) + 1013904223;
    data[i] = seed;
  }
  T ret;
  cuda::std::memcpy(&ret, data, sizeof(T));
  return ret;
}

namespace detail
{
template <typename T>
inline constexpr bool is_complex_v = false;

template <typename T>
inline constexpr bool is_complex_v<::cuda::std::complex<T>> = true;
} // namespace detail

// A warp-uniform input lets the compiler fold collectives (a shuffle of a uniform value is the value itself), so give
// every thread a different value.
template <typename T>
[[nodiscard]] _CCCL_DEVICE_API __forceinline__ T generate_per_thread_data()
{
  if constexpr (::cuda::std::is_same_v<T, bool>)
  {
    return ((::cuda::ptx::get_sreg_clock() ^ threadIdx.x) & 1u) != 0;
  }
  else if constexpr (detail::is_complex_v<T>)
  {
    using value_t   = typename T::value_type;
    const auto real = generate_per_thread_data<value_t>();
    const auto imag = generate_per_thread_data<value_t>();
    return T{real, imag};
  }
  else
  {
    // Multiply by an odd golden-ratio constant to spread threadIdx.x across all 32 bits (including sign and exponent
    // bits) while remaining a bijection modulo 2^k, so warp lanes stay distinct and block sums do not accumulate
    // same-sign values into +/-Inf for narrow floating-point types like __half.
    const uint32_t tid_hash = threadIdx.x * 0x9e3779b9u;
    constexpr auto size     = static_cast<int>(::cuda::ceil_div(sizeof(T), sizeof(uint32_t)));
    uint32_t data[size];
#pragma unroll
    for (int i = 0; i < size; i++)
    {
      data[i] = ::cuda::ptx::get_sreg_clock() ^ tid_hash;
    }
    if constexpr (::cuda::is_floating_point_v<T>)
    {
      // Clamp the biased exponent to [bias - 1, bias] (magnitudes in [0.5, 2.0)) so seeds are never NaN/Inf and
      // thread-0-carried block sums do not overflow to +/-Inf, where bitwise CAS atomic additions collapse to zero
      // retries.
      constexpr int word_bits = sizeof(T) < sizeof(uint32_t) ? static_cast<int>(sizeof(T) * 8) : 32;
      constexpr int exp_bits  = static_cast<int>(sizeof(T) * 8) - ::cuda::std::numeric_limits<T>::digits;
      static_assert(::cuda::std::numeric_limits<T>::is_iec559 && exp_bits >= 2 && exp_bits < word_bits,
                    "generate_per_thread_data requires an IEEE-754 binary floating-point type");
      constexpr uint32_t clear_msb = ~(uint32_t{1} << (word_bits - 2));
      constexpr uint32_t set_low   = ((uint32_t{1} << (exp_bits - 2)) - 1u) << (word_bits - exp_bits);
      data[size - 1]               = (data[size - 1] & clear_msb) | set_low;
    }
    T ret;
    ::cuda::std::memcpy(&ret, data, sizeof(T));
    return ret;
  }
}

__device__ static int device_var[16];

template <typename T>
_CCCL_DEVICE_API __forceinline__ void sink(const T& value)
{
  // This also accepts arrays by reference, preserving every element without a numeric conversion or reduction.
  constexpr auto size = ::cuda::ceil_div(sizeof(T), sizeof(uint32_t));
  uint32_t words[size]{};
  ::cuda::std::memcpy(words, &value, sizeof(T));
  const auto smid = ::cuda::ptx::get_sreg_smid();
#pragma unroll
  for (const auto word : words)
  {
    // Consume each word before testing the guard, so CUDA C++ compilation cannot move its producer into a dead branch.
    // Volatile stores retain all words at the same destination; a valid SM never executes the stores.
    asm volatile(
      "{ .reg .pred p;\n\t"
      "setp.eq.u32 p, %2, 0xffffffff;\n\t"
      "@p st.volatile.global.u32 [%0], %1;\n\t"
      "}"
      :
      : "l"(device_var), "r"(word), "r"(smid)
      : "memory");
  }
}

// Allow benchmarks with custom input generation to reuse the same loop and sink.
template <int UnrollFactor, bool Unroll, typename ActionT, typename T>
_CCCL_DEVICE_API __forceinline__ void benchmark_loop(const ActionT& action, T data)
{
  if constexpr (Unroll)
  {
    cuda::static_for<UnrollFactor>([&]([[maybe_unused]] auto _) {
      data = action(data);
    });
  }
  else
  {
    for (int i = 0; i < UnrollFactor; ++i)
    {
      data = action(data);
    }
  }
  sink(data);
}

// NVCC copies the visibility attribute to the static host wrapper, which triggers -Wattributes.
// Affects CUDA 12.0, 12.1, 12.2, 12.3, and 12.5.
_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")

template <int ThreadsPerBlock, int UnrollFactor, typename ActionT, typename T, bool Unroll = true>
__launch_bounds__(ThreadsPerBlock) _CCCL_KERNEL_ATTRIBUTES void benchmark_kernel(const ActionT action)
{
  benchmark_loop<UnrollFactor, Unroll>(action, generate_random_data<T>());
}

// This variant uses pragma directive to prevent loop unrolling, which can cause high register pressure and skew
// benchmark results.
// For keys-only benchmarks, set ValueT to void.
template <int ItemsPerThread, typename KeyT, typename ValueT, typename ActionT, typename... Args>
_CCCL_KERNEL_ATTRIBUTES void benchmark_kernel(int num_iterations, const ActionT action, Args... args)
{
  constexpr int warp_threads = 32;
  constexpr bool has_values  = !cuda::std::is_void_v<ValueT>;
  KeyT keys[ItemsPerThread];
  // when ValueT=void, declare values as char array
  [[maybe_unused]] cuda::std::conditional_t<has_values, ValueT, char> values[ItemsPerThread];
  const auto tid = threadIdx.x;
  // Shift tid by 7 to reduce the likelihood of threads within a warp getting monotonically increasing data
  uint32_t seed = cuda::ptx::get_sreg_clock() + ((tid + 7) % warp_threads);

#pragma unroll 1
  for (int iter = 0; iter < num_iterations; ++iter)
  {
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      keys[i] = generate_random_data<KeyT>(seed);
      if constexpr (has_values)
      {
        values[i] = generate_random_data<ValueT>(seed);
      }
    }

    if constexpr (has_values)
    {
      action(keys, values, args...);
    }
    else
    {
      action(keys, args...);
    }

    sink(keys);
    if constexpr (has_values)
    {
      sink(values);
    }
  }
}

_CCCL_DIAG_POP
