//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

// Shared machinery of the fpemu benchmarks (bench/fp/fpemu/*.cu): one row per
// (Func, Type, Accuracy) in the CSV output, with
//
//   throughput : 2048 x 256 threads, each a chain of 1024 dependent evaluations;
//                ev/clk/SM from the mean GPU time and the mean SM clock
//   latency    : one thread, a chain of 4096 dependent evaluations; clk/ev
//   MaxULP     : maximum ULP error over 2^20 random inputs vs exact
//                IEEE-754 double (__d*_rn / __fma_rn / __dsqrt_rn)
//   Bits       : -log2 of the maximum relative error (capped at 53)
//   Check      : PASS / WARN / FAIL against the documented fp64emu tier contract
//   Regs       : registers per thread of the chain kernel (cudaFuncGetAttributes)
//   SASS       : instruction count of bare<Op, T> joined by fpemu_table.py

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/fpemu>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cmath>
#include <cstdio>
#include <vector>

#include <nvbench/nvbench.cuh>

namespace fpemu_bench
{
using cuda::std::int64_t;
using cuda::std::size_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;

// ---- type / accuracy axes ------------------------------------------------------------------
struct type_fp64emu
{};
struct type_fp64emu_unpacked
{};
struct type_fp64
{};

template <cuda::fpemu_accuracy A>
struct accuracy_tag
{
  static constexpr cuda::fpemu_accuracy value = A;
};
using acc_low  = accuracy_tag<cuda::fpemu_accuracy::low>;
using acc_mid  = accuracy_tag<cuda::fpemu_accuracy::mid>;
using acc_high = accuracy_tag<cuda::fpemu_accuracy::high>;

template <class Type, class Acc>
struct emu_type_of;

template <class Acc>
struct emu_type_of<type_fp64emu, Acc>
{
  using type _CCCL_NODEBUG = cuda::fpemu<double, Acc::value>;
};
template <class Acc>
struct emu_type_of<type_fp64emu_unpacked, Acc>
{
  using type _CCCL_NODEBUG = cuda::fpemu_unpacked<double, Acc::value>;
};
template <class Acc>
struct emu_type_of<type_fp64, Acc>
{
  using type _CCCL_NODEBUG = double;
};

template <class Type, class Acc>
using emu_t = typename emu_type_of<Type, Acc>::type;

template <class T>
inline constexpr bool is_packed_emu = false;
template <cuda::fpemu_accuracy A>
inline constexpr bool is_packed_emu<cuda::fpemu<double, A>> = true;

template <class T>
inline constexpr bool is_unpacked_emu = false;
template <cuda::fpemu_accuracy A>
inline constexpr bool is_unpacked_emu<cuda::fpemu_unpacked<double, A>> = true;

template <class T>
using raw_storage_t = cuda::std::conditional_t<is_unpacked_emu<T>, cuda::__fpbits64_unpacked, uint64_t>;

template <class T>
inline constexpr bool is_emu = is_packed_emu<T> || is_unpacked_emu<T>;

template <class T>
inline constexpr cuda::fpemu_accuracy accuracy_of = cuda::fpemu_accuracy::high;
template <cuda::fpemu_accuracy A>
inline constexpr cuda::fpemu_accuracy accuracy_of<cuda::fpemu<double, A>> = A;
template <cuda::fpemu_accuracy A>
inline constexpr cuda::fpemu_accuracy accuracy_of<cuda::fpemu_unpacked<double, A>> = A;

template <class T>
inline constexpr bool is_high_accuracy = (accuracy_of<T> == cuda::fpemu_accuracy::high);

template <class T>
inline constexpr bool is_mid_accuracy = (accuracy_of<T> == cuda::fpemu_accuracy::mid);

using fp_types  = nvbench::type_list<type_fp64emu, type_fp64emu_unpacked>;
using fp_accs   = nvbench::type_list<acc_low, acc_mid, acc_high>;
using ref_types = nvbench::type_list<type_fp64>;

template <class T>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE T from_double(double x) noexcept
{
  if constexpr (is_unpacked_emu<T>)
  {
    return static_cast<T>(x);
  }
  else
  {
    return T(x);
  }
}

template <class T>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double to_double(const T& x) noexcept
{
  return static_cast<double>(x);
}

// ---- deterministic RNG & input generation --------------------------------------------------
struct input_range
{
  int emin;
  int emax;
  bool with_sign;
};

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr input_range logr(int emin, int emax, bool with_sign = true) noexcept
{
  return {emin, emax, with_sign};
}

[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint64_t splitmix64(uint64_t& state) noexcept
{
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double rnd_double(uint64_t& state, const input_range& r) noexcept
{
  const uint64_t u    = splitmix64(state);
  const uint32_t span = static_cast<uint32_t>(r.emax - r.emin + 1);
  const int e         = r.emin + static_cast<int>(static_cast<uint32_t>(u >> 52) % span);
  const uint64_t sign = r.with_sign ? (u & (1ULL << 63)) : 0ULL;
  const uint64_t exp  = static_cast<uint64_t>(e + 1023) << 52;
  const uint64_t mant = u & ((1ULL << 52) - 1ULL);
  return cuda::std::bit_cast<double>(sign | exp | mant);
}

// Ordered IEEE-754 uint64 mapping for exact ULP distance between finite doubles.
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint64_t ordered_bits(double x) noexcept
{
  const uint64_t b = cuda::std::bit_cast<uint64_t>(x);
  return (b >> 63) ? ~b : (b | (1ULL << 63));
}

[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint64_t ulp_distance(double a, double b) noexcept
{
  const uint64_t oa = ordered_bits(a);
  const uint64_t ob = ordered_bits(b);
  return (oa >= ob) ? (oa - ob) : (ob - oa);
}

// ---- dependency chaining without hoisting or dead-code elimination -------------------------
// Direct mask-and-XOR from r into each operand (one LOP3 per 32-bit half, no shifts on the
// latency path). Touching bit 32 (packed) / bit 41 (unpacked) keeps even `fpemu_accuracy::low`
// (~23-bit mantissa) dependent, and touching bit 0 / bit 9 keeps the low word live for
// `mid` and `high`, without altering the sign, exponent, or unpacked implicit bit (bit 61).
template <class T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void chain_bits(const T& r, T& x) noexcept
{
  if constexpr (is_unpacked_emu<T>)
  {
    constexpr uint64_t mask = (1ULL << 41) | (1ULL << 9);
    const auto ru           = cuda::std::bit_cast<cuda::__fpbits64_unpacked>(r);
    auto u                  = cuda::std::bit_cast<cuda::__fpbits64_unpacked>(x);
    u.mantissa ^= ru.mantissa & mask;
    x = cuda::std::bit_cast<T>(u);
  }
  else if constexpr (is_packed_emu<T>)
  {
    constexpr uint64_t mask = (1ULL << 32) | 1ULL;
    const uint64_t rb       = cuda::std::bit_cast<uint64_t>(r);
    const uint64_t xb       = cuda::std::bit_cast<uint64_t>(x);
    x                       = cuda::std::bit_cast<T>(xb ^ (rb & mask));
  }
  else
  {
    const uint64_t rb = cuda::std::bit_cast<uint64_t>(r);
    const uint64_t xb = cuda::std::bit_cast<uint64_t>(x);
    x                 = cuda::std::bit_cast<T>(xb ^ (rb & 1ULL));
  }
}

template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE uint32_t fold_bits(const T& r) noexcept
{
  if constexpr (is_unpacked_emu<T>)
  {
    const auto u = cuda::std::bit_cast<cuda::__fpbits64_unpacked>(r);
    return static_cast<uint32_t>(u.mantissa ^ (u.mantissa >> 32)) ^ u.exponent ^ u.sign;
  }
  else
  {
    const uint64_t b = cuda::std::bit_cast<uint64_t>(r);
    return static_cast<uint32_t>(b ^ (b >> 32));
  }
}

// ---- operation dispatch --------------------------------------------------------------------
template <class Op>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE double eval_ref(double a, double b, double c) noexcept
{
  if constexpr (Op::arity == 1)
  {
    return Op::ref(a);
  }
  else if constexpr (Op::arity == 2)
  {
    return Op::ref(a, b);
  }
  else
  {
    return Op::ref(a, b, c);
  }
}

template <class Op, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T eval(const T& a, const T& b, const T& c) noexcept
{
  if constexpr (!is_emu<T>)
  {
    return eval_ref<Op>(a, b, c);
  }
  else if constexpr (Op::arity == 1)
  {
    return Op::apply(a);
  }
  else if constexpr (Op::arity == 2)
  {
    return Op::apply(a, b);
  }
  else
  {
    return Op::apply(a, b, c);
  }
}

// ---- kernels -------------------------------------------------------------------------------
// Wide-exponent per-thread inputs (different exponent, mantissa, and sign per thread across
// every warp) so alignment shifts, even/odd sqrt exponents, and signs vary dynamically.
template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void chain_kernel(int reps, unsigned char* sink, uint32_t never)
{
  const uint64_t tid = (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  uint64_t rng       = 0x243f6a8885a308d3ULL ^ (tid * 0x9e3779b97f4a7c15ULL);
  T a                = from_double<T>(rnd_double(rng, Op::in0()));
  T b                = from_double<T>(rnd_double(rng, Op::in1()));
  T c                = from_double<T>(rnd_double(rng, Op::in2()));
  T r                = a;

#pragma unroll 16
  for (int i = 0; i < reps; ++i)
  {
    r = eval<Op, T>(a, b, c);
    chain_bits(r, a);
    if constexpr (Op::arity >= 2)
    {
      chain_bits(r, b);
    }
    if constexpr (Op::arity >= 3)
    {
      chain_bits(r, c);
    }
  }

  if (never)
  {
    sink[tid] = static_cast<unsigned char>(fold_bits(r));
  }
}

// Single-thread latency chain averaged over multiple operand sets so branch- and
// exponent-dependent ops (div, fma, sqrt) do not reflect one seed. Mixing tid into
// the initial seed keeps the chain on the per-thread datapath rather than uniform regs.
template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void latency_kernel(int seeds, int reps_per_seed, unsigned char* sink, uint32_t never)
{
  const uint64_t tid = (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  uint64_t rng       = 0x243f6a8885a308d3ULL ^ (tid * 0x9e3779b97f4a7c15ULL);
  uint32_t acc       = 0u;
  for (int s = 0; s < seeds; ++s)
  {
    T a = from_double<T>(rnd_double(rng, Op::in0()));
    T b = from_double<T>(rnd_double(rng, Op::in1()));
    T c = from_double<T>(rnd_double(rng, Op::in2()));
    T r = a;

#pragma unroll 16
    for (int i = 0; i < reps_per_seed; ++i)
    {
      r = eval<Op, T>(a, b, c);
      chain_bits(r, a);
      if constexpr (Op::arity >= 2)
      {
        chain_bits(r, b);
      }
      if constexpr (Op::arity >= 3)
      {
        chain_bits(r, c);
      }
    }

    const uint32_t f = fold_bits(r);
    acc ^= f;
    // Feed the completed chain into the next seed so operand sets execute serially.
    rng ^= static_cast<uint64_t>(f);
  }

  if (never)
  {
    sink[tid] = static_cast<unsigned char>(acc);
  }
}

// One standalone evaluation for nvdisasm SASS counting (referenced, never launched).
template <class Op, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_NOINLINE T bare(const T& a, const T& b, const T& c) noexcept
{
  return eval<Op, T>(a, b, c);
}

template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void bare_kernel(const T* in, T* out)
{
  out[threadIdx.x] = bare<Op, T>(in[3 * threadIdx.x], in[(3 * threadIdx.x) + 1], in[(3 * threadIdx.x) + 2]);
}

// acc[0] = max relative error vs double (double bits), acc[1] = max ULP distance,
// acc[2] = non-finite mismatches, acc[3] = single-writer claim flag for worst[0..4],
// acc[4] = max relative error for Check (for low, min of double rel and 24-bit-input rel so
//          cancelling subtraction on truncated 24-bit operands does not false-fail).
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE double trunc24(double x) noexcept
{
  return cuda::std::bit_cast<double>(cuda::std::bit_cast<uint64_t>(x) & ~0x1FFF'FFFFULL);
}

template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void accuracy_kernel(unsigned long long* acc, int n, double* worst)
{
  const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (i >= n)
  {
    return;
  }
  uint64_t rng     = 0x13198a2e03707344ULL ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  const double da  = rnd_double(rng, Op::in0());
  const double db  = rnd_double(rng, Op::in1());
  const double dc  = rnd_double(rng, Op::in2());
  const double ref = eval_ref<Op>(da, db, dc);
  const T r        = eval<Op, T>(from_double<T>(da), from_double<T>(db), from_double<T>(dc));
  const double res = to_double(r);

  if (!isfinite(ref) || !isfinite(res))
  {
    const bool ok = (isnan(ref) && isnan(res)) || (isinf(ref) && isinf(res) && (res == ref));
    if (!ok && !worst)
    {
      atomicAdd(&acc[2], 1ULL);
    }
    return;
  }

  const uint64_t ulp     = ulp_distance(res, ref);
  const double rel       = (ref != 0.0) ? fabs((res - ref) / ref) : fabs(res - ref);
  const double rel_check = [&]() {
    if constexpr (accuracy_of<T> == cuda::fpemu_accuracy::low)
    {
      const double ref_lo = eval_ref<Op>(trunc24(da), trunc24(db), trunc24(dc));
      if (isfinite(ref_lo))
      {
        const double rel_lo = (ref_lo != 0.0) ? fabs((res - ref_lo) / ref_lo) : ((res == 0.0) ? 0.0 : rel);
        return fmin(rel, rel_lo);
      }
    }
    return rel;
  }();
  const auto rel_u64   = static_cast<unsigned long long>(cuda::std::bit_cast<uint64_t>(rel));
  const auto check_u64 = static_cast<unsigned long long>(cuda::std::bit_cast<uint64_t>(rel_check));

  if (!worst)
  {
    atomicMax(&acc[0], rel_u64);
    atomicMax(&acc[1], static_cast<unsigned long long>(ulp));
    atomicMax(&acc[4], check_u64);
  }
  else if (static_cast<unsigned long long>(ulp) == acc[1] && ulp > 0 && atomicCAS(&acc[3], 0ULL, 1ULL) == 0ULL)
  {
    worst[0] = da;
    worst[1] = db;
    worst[2] = dc;
    worst[3] = res;
    worst[4] = ref;
  }
}

// ---- summaries -----------------------------------------------------------------------------
template <class Kernel>
_CCCL_HOST_API void add_regs_summary(nvbench::state& state, Kernel* kernel)
{
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, kernel) == cudaSuccess)
  {
    auto& s = state.add_summary("fp/kernel/regs");
    s.set_string("name", "Regs");
    s.set_string("description", "Registers per thread of the timed kernel");
    s.set_int64("value", attr.numRegs);
  }
}

_CCCL_HOST_API inline void add_clock_summary(nvbench::state& state, size_t evals, bool per_sm)
{
  if (state.is_skipped() || !state.get_device().has_value())
  {
    return;
  }
  const auto& dev = *state.get_device();
  double t_gpu    = -1.0;
  double clk      = static_cast<double>(dev.get_sm_default_clock_rate());
  for (const auto& s : state.get_summaries())
  {
    if (s.get_tag() == "nv/cold/time/gpu/mean")
    {
      t_gpu = s.get_float64("value");
    }
    else if (s.get_tag() == "nv/cold/sm_clock_rate/mean" && s.get_float64("value") > 0.0)
    {
      clk = s.get_float64("value");
    }
  }
  if (t_gpu <= 0.0)
  {
    return;
  }
  const double sms = static_cast<double>(dev.get_number_of_sms());
  if (per_sm)
  {
    auto& s = state.add_summary("fp/throughput/ev_per_clk_sm");
    s.set_string("name", "ev/clk/SM");
    s.set_string("description",
                 "Evaluations per SM clock per SM, from the mean GPU time and the measured mean SM clock");
    s.set_float64("value", static_cast<double>(evals) / (t_gpu * clk * sms));
  }
  else
  {
    auto& s = state.add_summary("fp/latency/clk_per_ev");
    s.set_string("name", "clk/ev");
    s.set_string("description",
                 "SM clocks per evaluation of one dependent chain on one thread, at the measured mean SM clock");
    s.set_float64("value", t_gpu * clk / static_cast<double>(evals));
  }
}

template <class Op, class T>
_CCCL_HOST_API void add_accuracy_summary(nvbench::state& state)
{
  if (!state.get_device().has_value())
  {
    return;
  }
  const cuda::device_ref dev = cuda::devices[state.get_device()->get_id()];
  const cuda::stream stream{dev};
  auto pool = cuda::device_default_memory_pool(dev);

  constexpr int n = 1 << 20;
  auto d_acc      = cuda::make_buffer<unsigned long long>(stream, pool, 5, 0ULL);
  auto d_worst    = cuda::make_buffer<double>(stream, pool, 5, 0.0);
  auto cfg        = cuda::distribute<256>(n);
  cuda::launch(stream, cfg, accuracy_kernel<Op, T>, d_acc.data(), n, static_cast<double*>(nullptr));

  unsigned long long h_acc[5]{};
  cuda::copy_bytes(
    stream, cuda::std::span<const unsigned long long>{d_acc.data(), 5}, cuda::std::span<unsigned long long>{h_acc, 5});
  stream.sync();

  double h_worst[5]{};
  if (h_acc[1] > 0)
  {
    cuda::launch(stream, cfg, accuracy_kernel<Op, T>, d_acc.data(), n, d_worst.data());
    cuda::copy_bytes(stream, cuda::std::span<const double>{d_worst.data(), 5}, cuda::std::span<double>{h_worst, 5});
    stream.sync();
  }

  const double rel       = cuda::std::bit_cast<double>(static_cast<uint64_t>(h_acc[0]));
  const uint64_t ulp     = static_cast<uint64_t>(h_acc[1]);
  const uint64_t bad     = static_cast<uint64_t>(h_acc[2]);
  const double rel_check = cuda::std::bit_cast<double>(static_cast<uint64_t>(h_acc[4]));
  const int bits_val     = (rel > 0.0) ? static_cast<int>(std::floor(-std::log2(rel))) : 53;
  const int bits_cap     = (bits_val > 53) ? 53 : ((bits_val < 0) ? 0 : bits_val);
  const int check_bits   = (rel_check > 0.0) ? static_cast<int>(std::floor(-std::log2(rel_check))) : 53;

  {
    auto& s = state.add_summary("fp/accuracy/ulp");
    s.set_string("name", "MaxULP");
    s.set_string("description", "Maximum ULP error over 2^20 random inputs against IEEE-754 double");
    s.set_int64("value", static_cast<int64_t>(ulp));
  }
  {
    auto& s = state.add_summary("fp/accuracy/bits");
    s.set_string("name", "Bits");
    s.set_string("description", "-log2 of the maximum relative error (capped at 53)");
    s.set_int64("value", bits_cap);
  }
  {
    const char* verdict = "PASS";
    if (bad > 0)
    {
      verdict = "FAIL";
    }
    else if constexpr (accuracy_of<T> == cuda::fpemu_accuracy::high)
    {
      verdict = (ulp == 0) ? "PASS" : "FAIL";
    }
    else if constexpr (accuracy_of<T> == cuda::fpemu_accuracy::mid)
    {
      verdict = (ulp <= 2) ? "PASS" : ((ulp <= 8) ? "WARN" : "FAIL");
    }
    else
    {
      // fp64emu_low drops the low 32-bit mantissa word (~20-21 bits retained).
      verdict = (check_bits >= 18) ? "PASS" : "FAIL";
    }
    auto& s = state.add_summary("fp/accuracy/check");
    s.set_string("name", "Check");
    s.set_string("description", "PASS/WARN/FAIL against fp64emu accuracy tier contract");
    s.set_string("value", verdict);
  }
  {
    char buf[160]{};
    if (ulp > 0)
    {
      if constexpr (Op::arity == 1)
      {
        std::snprintf(buf, sizeof(buf), "%a", h_worst[0]);
      }
      else if constexpr (Op::arity == 2)
      {
        std::snprintf(buf, sizeof(buf), "%a;%a", h_worst[0], h_worst[1]);
      }
      else
      {
        std::snprintf(buf, sizeof(buf), "%a;%a;%a", h_worst[0], h_worst[1], h_worst[2]);
      }
    }
    auto& s = state.add_summary("fp/accuracy/worst");
    s.set_string("name", "Worst at");
    s.set_string("description", "C99 hexfloat inputs of the worst-ULP sample");
    s.set_string("value", ulp > 0 ? buf : "-");
  }
}

// ---- benchmark entrypoints -----------------------------------------------------------------
template <class Op, class T>
_CCCL_HOST_API void time_throughput(nvbench::state& state)
{
  if (!state.get_device().has_value())
  {
    state.skip("No CUDA device");
    return;
  }
  constexpr int blocks  = 2048;
  constexpr int threads = 256;
  constexpr int reps    = 1024;
  const size_t evals    = static_cast<size_t>(blocks) * threads * reps;

  add_regs_summary(state, chain_kernel<Op, T>);
  [[maybe_unused]] auto* const bare_fn = &bare_kernel<Op, T>;

  const cuda::device_ref dev = cuda::devices[state.get_device()->get_id()];
  const cuda::stream init_stream{dev};
  auto pool = cuda::device_default_memory_pool(dev);
  auto sink = cuda::make_buffer<unsigned char>(init_stream, pool, static_cast<size_t>(blocks) * threads, cuda::no_init);
  init_stream.sync();

  auto cfg = cuda::make_config(cuda::grid_dims(blocks), cuda::block_dims(threads));
  state.add_element_count(evals, "Evaluations");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    cuda::launch(cuda::stream_ref{launch.get_stream()}, cfg, chain_kernel<Op, T>, reps, sink.data(), 0u);
  });
  add_clock_summary(state, evals, true);
}

template <class Op, class T>
_CCCL_HOST_API void time_latency(nvbench::state& state)
{
  if (!state.get_device().has_value())
  {
    state.skip("No CUDA device");
    return;
  }
  constexpr int seeds         = 64;
  constexpr int reps_per_seed = 256;
  constexpr int evals         = seeds * reps_per_seed;
  const cuda::device_ref dev  = cuda::devices[state.get_device()->get_id()];
  const cuda::stream init_stream{dev};
  auto pool = cuda::device_default_memory_pool(dev);
  auto sink = cuda::make_buffer<unsigned char>(init_stream, pool, 1, cuda::no_init);
  init_stream.sync();

  auto cfg = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<1>());
  state.add_element_count(evals, "Evaluations");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    cuda::launch(
      cuda::stream_ref{launch.get_stream()}, cfg, latency_kernel<Op, T>, seeds, reps_per_seed, sink.data(), 0u);
  });
  add_clock_summary(state, evals, false);
}

template <class Op, class Type, class Acc>
_CCCL_HOST_API void throughput(nvbench::state& state)
{
  using T = emu_t<Type, Acc>;
  add_accuracy_summary<Op, T>(state);
  time_throughput<Op, T>(state);
}

template <class Op, class Type, class Acc>
_CCCL_HOST_API void latency(nvbench::state& state)
{
  time_latency<Op, emu_t<Type, Acc>>(state);
}

template <class Op, class Type>
_CCCL_HOST_API void ref_throughput(nvbench::state& state)
{
  time_throughput<Op, double>(state);
}

template <class Op, class Type>
_CCCL_HOST_API void ref_latency(nvbench::state& state)
{
  time_latency<Op, double>(state);
}
} // namespace fpemu_bench

NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::type_fp64emu, "fp64emu", "cuda::fp64emu (packed)");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::type_fp64emu_unpacked, "fp64emu_unpacked", "cuda::fp64emu_unpacked");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::type_fp64, "fp64", "native double reference");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::acc_low, "low", "fpemu_accuracy::low");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::acc_mid, "mid", "fpemu_accuracy::mid");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::acc_high, "high", "fpemu_accuracy::high (default)");

template <class Op, class Type, class Acc>
_CCCL_HOST_API void fpemu_throughput(nvbench::state& state, nvbench::type_list<Op, Type, Acc>)
{
  fpemu_bench::throughput<Op, Type, Acc>(state);
}
template <class Op, class Type, class Acc>
_CCCL_HOST_API void fpemu_latency(nvbench::state& state, nvbench::type_list<Op, Type, Acc>)
{
  fpemu_bench::latency<Op, Type, Acc>(state);
}
template <class Op, class Type>
_CCCL_HOST_API void fpemu_ref_throughput(nvbench::state& state, nvbench::type_list<Op, Type>)
{
  fpemu_bench::ref_throughput<Op, Type>(state);
}
template <class Op, class Type>
_CCCL_HOST_API void fpemu_ref_latency(nvbench::state& state, nvbench::type_list<Op, Type>)
{
  fpemu_bench::ref_latency<Op, Type>(state);
}

#define FPEMU_OP_COMMON(NAME, ARITY, IN0, IN1, IN2)                                            \
  static constexpr int arity = ARITY;                                                          \
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr fpemu_bench::input_range in0() noexcept \
  {                                                                                            \
    return IN0;                                                                                \
  }                                                                                            \
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr fpemu_bench::input_range in1() noexcept \
  {                                                                                            \
    return IN1;                                                                                \
  }                                                                                            \
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr fpemu_bench::input_range in2() noexcept \
  {                                                                                            \
    return IN2;                                                                                \
  }

#define FPEMU_OP1(NAME, EMU_EXPR, REF_EXPR, IN0)                                          \
  namespace fpemu_bench                                                                   \
  {                                                                                       \
  struct op_##NAME                                                                        \
  {                                                                                       \
    FPEMU_OP_COMMON(NAME, 1, IN0, (logr(-10, 10)), (logr(-10, 10)))                       \
    template <class T>                                                                    \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static T apply(const T& a) noexcept  \
    {                                                                                     \
      return EMU_EXPR;                                                                    \
    }                                                                                     \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static double ref(double a) noexcept \
    {                                                                                     \
      return REF_EXPR;                                                                    \
    }                                                                                     \
  };                                                                                      \
  }                                                                                       \
  NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::op_##NAME, #NAME, #NAME)

#define FPEMU_OP2(NAME, EMU_EXPR, REF_EXPR, IN0, IN1)                                                \
  namespace fpemu_bench                                                                              \
  {                                                                                                  \
  struct op_##NAME                                                                                   \
  {                                                                                                  \
    FPEMU_OP_COMMON(NAME, 2, IN0, IN1, (logr(-10, 10)))                                              \
    template <class T>                                                                               \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static T apply(const T& a, const T& b) noexcept \
    {                                                                                                \
      return EMU_EXPR;                                                                               \
    }                                                                                                \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static double ref(double a, double b) noexcept  \
    {                                                                                                \
      return REF_EXPR;                                                                               \
    }                                                                                                \
  };                                                                                                 \
  }                                                                                                  \
  NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::op_##NAME, #NAME, #NAME)

#define FPEMU_OP3(NAME, EMU_EXPR, REF_EXPR, IN0, IN1, IN2)                                                       \
  namespace fpemu_bench                                                                                          \
  {                                                                                                              \
  struct op_##NAME                                                                                               \
  {                                                                                                              \
    FPEMU_OP_COMMON(NAME, 3, IN0, IN1, IN2)                                                                      \
    template <class T>                                                                                           \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static T apply(const T& a, const T& b, const T& c) noexcept \
    {                                                                                                            \
      return EMU_EXPR;                                                                                           \
    }                                                                                                            \
    [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static double ref(double a, double b, double c) noexcept    \
    {                                                                                                            \
      return REF_EXPR;                                                                                           \
    }                                                                                                            \
  };                                                                                                             \
  }                                                                                                              \
  NVBENCH_DECLARE_TYPE_STRINGS(fpemu_bench::op_##NAME, #NAME, #NAME)

#define FPEMU_REGISTER(OPS)                                                                                  \
  NVBENCH_BENCH_TYPES(fpemu_throughput, NVBENCH_TYPE_AXES(OPS, fpemu_bench::fp_types, fpemu_bench::fp_accs)) \
    .set_name("throughput")                                                                                  \
    .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})                                           \
    .set_min_samples(10);                                                                                    \
  NVBENCH_BENCH_TYPES(fpemu_latency, NVBENCH_TYPE_AXES(OPS, fpemu_bench::fp_types, fpemu_bench::fp_accs))    \
    .set_name("latency")                                                                                     \
    .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})                                           \
    .set_min_samples(10);                                                                                    \
  NVBENCH_BENCH_TYPES(fpemu_ref_throughput, NVBENCH_TYPE_AXES(OPS, fpemu_bench::ref_types))                  \
    .set_name("ref_throughput")                                                                              \
    .set_type_axes_names({"Func{ct}", "Type{ct}"})                                                           \
    .set_min_samples(10);                                                                                    \
  NVBENCH_BENCH_TYPES(fpemu_ref_latency, NVBENCH_TYPE_AXES(OPS, fpemu_bench::ref_types))                     \
    .set_name("ref_latency")                                                                                 \
    .set_type_axes_names({"Func{ct}", "Type{ct}"})                                                           \
    .set_min_samples(10)
