//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Stress and realistic multi-op benchmarks for fp64emu fma, div, and sqrt:
//   - Regime benchmarks (fma_regime, div_regime, sqrt_regime) test wide dynamic
//     exponents, intra-warp branch divergence (sparse cold lanes), 100% cold
//     cancellation (TwoProd), near-tie / near-midpoint rounding boundaries, and
//     subnormal/overflow edges using pre-built shared-memory tables so every
//     iteration genuinely exercises the target regime without compiler hoisting.
//   - Multi-op workloads (horner_poly15, nbody_tile, quadratic_disc,
//     orient2d_twoprod) stress register pressure, mixed pipes, and accuracy.

#include <cuda/algorithm>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/fpemu>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda/type_traits>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "fpemu_bench.cuh"
#include <nvbench/nvbench.cuh>

namespace fpemu_stress
{
using namespace fpemu_bench;

// ---- regime tags ---------------------------------------------------------------------------
struct regime_fma_wide
{};
struct regime_fma_cancel_sparse
{}; // 1/16 lanes (2 per warp) do TwoProd cancellation
struct regime_fma_cancel_dense
{}; // 100% lanes do TwoProd cancellation (worst-case cold path)
struct regime_fma_near_tie
{}; // 1/8 lanes hit near-halfway rounding boundary
struct regime_fma_subnormal_edge
{}; // 1/8 lanes near underflow/overflow edge

struct regime_div_wide
{};
struct regime_div_near_midpoint
{}; // divisors/dividends with quotients near 0.5 ULP
struct regime_div_subnormal_edge
{}; // 1/8 lanes produce subnormals or overflow

struct regime_sqrt_wide
{};
struct regime_sqrt_subnormal_edge
{}; // 1/8 lanes have subnormal radicands

struct regime_sub_cancel
{}; // matching sign/exponent with 4..48 leading mantissa bits cancelling

// ---- workload tags -------------------------------------------------------------------------
struct work_horner_poly15
{};
struct work_nbody_tile
{};
struct work_quadratic_disc
{};
struct work_orient2d_twoprod
{};

// ---- adversarial sample builders (device) --------------------------------------------------
struct triple_d
{
  double a;
  double b;
  double c;
};

[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE double rnd_subnormal(uint64_t& rng, bool with_sign) noexcept
{
  const uint64_t u    = splitmix64(rng);
  const uint64_t sign = with_sign ? (u & (1ULL << 63)) : 0ULL;
  const uint64_t mant = (u & ((1ULL << 52) - 1ULL)) | 1ULL;
  return cuda::std::bit_cast<double>(sign | mant);
}

template <class Regime>
[[nodiscard]] _CCCL_DEVICE_API triple_d make_regime_sample(uint64_t& rng, bool cold_lane) noexcept
{
  if constexpr (cuda::std::is_same_v<Regime, regime_fma_wide>)
  {
    const double a = rnd_double(rng, logr(-100, 100, true));
    const double b = rnd_double(rng, logr(-100, 100, true));
    // Keep c within +-40 binades of a*b so alignment shifts vary across [0, 40].
    const int ea   = static_cast<int>((cuda::std::bit_cast<uint64_t>(a) >> 52) & 0x7FFULL) - 1023;
    const int eb   = static_cast<int>((cuda::std::bit_cast<uint64_t>(b) >> 52) & 0x7FFULL) - 1023;
    const int ep   = ea + eb;
    const double c = rnd_double(rng, logr(ep - 40, ep + 10, true));
    return {a, b, c};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_fma_cancel_sparse>
                     || cuda::std::is_same_v<Regime, regime_fma_cancel_dense>)
  {
    const double a       = rnd_double(rng, logr(-100, 100, true));
    const double b       = rnd_double(rng, logr(-100, 100, true));
    const bool do_cancel = cuda::std::is_same_v<Regime, regime_fma_cancel_dense> || cold_lane;
    if (do_cancel)
    {
      // Exact TwoProd cancellation: c = -fl(a*b), result is the 53..105-bit low product tail.
      return {a, b, -__dmul_rn(a, b)};
    }
    const int ea   = static_cast<int>((cuda::std::bit_cast<uint64_t>(a) >> 52) & 0x7FFULL) - 1023;
    const int eb   = static_cast<int>((cuda::std::bit_cast<uint64_t>(b) >> 52) & 0x7FFULL) - 1023;
    const double c = rnd_double(rng, logr(ea + eb - 30, ea + eb + 8, true));
    return {a, b, c};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_fma_near_tie>)
  {
    const double a = rnd_double(rng, logr(-50, 50, true));
    const double b = rnd_double(rng, logr(-50, 50, true));
    if (cold_lane)
    {
      // Construct c so (a*b + c) lands right at a half-ULP boundary of c (53-bit shift + half ULP).
      const double p   = __dmul_rn(a, b);
      const uint64_t u = splitmix64(rng);
      const double c   = ldexp(1.0 + (static_cast<double>(u & 0xFFFFFULL) * 0x1p-20), ilogb(p) + 53);
      // Scale a*b to land near 0.5 ULP of c.
      const double half_ulp = ldexp(0.5, ilogb(c) - 52);
      const double a_t      = 1.0 + (static_cast<double>((u >> 20) & 0xFFFFULL) * 0x1p-40);
      const double b_t      = half_ulp;
      return {a_t, b_t, c};
    }
    const double c = rnd_double(rng, logr(-50, 50, true));
    return {a, b, c};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_fma_subnormal_edge>)
  {
    if (cold_lane)
    {
      if (splitmix64(rng) & 1ULL)
      {
        // Overflow / overflow-recovery edge: a*b in [2^1020, 2^1040] with c near DBL_MAX.
        const double a = rnd_double(rng, logr(510, 520, true));
        const double b = rnd_double(rng, logr(510, 520, true));
        const double c = rnd_double(rng, logr(1015, 1023, true));
        return {a, b, c};
      }
      const double a = rnd_double(rng, logr(-520, -505, true));
      const double b = rnd_double(rng, logr(-520, -505, true));
      const double c = rnd_subnormal(rng, true);
      return {a, b, c};
    }
    return {rnd_double(rng, logr(-100, 100, true)),
            rnd_double(rng, logr(-100, 100, true)),
            rnd_double(rng, logr(-100, 100, true))};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_div_wide>)
  {
    return {rnd_double(rng, logr(-150, 150, true)), rnd_double(rng, logr(-150, 150, true)), 0.0};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_div_near_midpoint>)
  {
    // Construct exact 53-bit (a, b) whose quotient lands within r/(2*B) < 2^-45 ULP of a
    // binary64 midpoint: for odd B in (2^52, 2^53) and odd r in [1, 255], solve
    // q_odd * B == +-r (mod 2^54) with q_odd in (2^53, 2^54), so A = (q_odd * B -+ r) >> 54
    // lies in [2^51, 2^53) and 2*A/B = q_odd/2^53 -+ r/(2^53 * B).
    const uint64_t u = splitmix64(rng);
    const uint64_t B = (1ULL << 52) | (u & ((1ULL << 52) - 1ULL)) | 1ULL;
    uint64_t inv     = B; // B*B == 1 (mod 8); 5 Newton steps reach 64 bits
    inv *= 2ULL - (B * inv);
    inv *= 2ULL - (B * inv);
    inv *= 2ULL - (B * inv);
    inv *= 2ULL - (B * inv);
    inv *= 2ULL - (B * inv);
    const uint64_t r     = (((u >> 52) & 0x7FULL) << 1) | 1ULL;
    constexpr uint64_t m = (1ULL << 54) - 1ULL;
    const uint64_t t     = (r * inv) & m;
    const bool below     = (t >> 53) != 0ULL;
    const uint64_t q_odd = below ? t : ((1ULL << 54) - t);
    const uint64_t lo    = q_odd * B;
    const uint64_t hi    = cuda::mul_hi(q_odd, B);
    uint64_t A           = 0ULL;
    if (below)
    {
      A = (hi << 10) | ((lo - r) >> 54);
    }
    else
    {
      const uint64_t lo_adj = lo + r;
      const uint64_t hi_adj = hi + (lo_adj < lo ? 1ULL : 0ULL);
      A                     = (hi_adj << 10) | (lo_adj >> 54);
    }
    const uint64_t u2 = splitmix64(rng);
    const int eb      = -100 + static_cast<int>(u2 % 201ULL);
    const int eq      = -100 + static_cast<int>((u2 >> 16) % 201ULL);
    const int ea      = eb + eq + 1;
    const double sa   = ((u2 >> 62) & 1ULL) ? -1.0 : 1.0;
    const double sb   = ((u2 >> 63) & 1ULL) ? -1.0 : 1.0;
    return {sa * ldexp(static_cast<double>(A), ea), sb * ldexp(static_cast<double>(B), eb), 0.0};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_div_subnormal_edge>)
  {
    if (cold_lane)
    {
      if (splitmix64(rng) & 1ULL)
      {
        // Overflow edge: a/b in [2^1010, 2^1100] covering near-DBL_MAX and Inf saturation.
        const double a = rnd_double(rng, logr(510, 560, true));
        const double b = rnd_double(rng, logr(-540, -500, true));
        return {a, b, 0.0};
      }
      const double a = rnd_double(rng, logr(-600, -520, true));
      const double b = rnd_double(rng, logr(500, 540, true));
      return {a, b, 0.0};
    }
    return {rnd_double(rng, logr(-150, 150, true)), rnd_double(rng, logr(-150, 150, true)), 0.0};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_sqrt_wide>)
  {
    return {rnd_double(rng, logr(-300, 300, false)), 0.0, 0.0};
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_sub_cancel>)
  {
    // Matching sign and top k in [4, 48] mantissa bits so a - b cancels 4..48+ binades.
    const double a    = rnd_double(rng, logr(-100, 100, true));
    const uint64_t u  = splitmix64(rng);
    const uint32_t k  = 4u + (static_cast<uint32_t>(u) % 45u);
    const uint64_t ba = cuda::std::bit_cast<uint64_t>(a);
    const uint64_t lo = (1ULL << (52u - k)) - 1ULL;
    const uint64_t bb = (ba & ~lo) | (splitmix64(rng) & lo);
    return {a, cuda::std::bit_cast<double>(bb), 0.0};
  }
  else // regime_sqrt_subnormal_edge
  {
    if (cold_lane)
    {
      return {rnd_subnormal(rng, false), 0.0, 0.0};
    }
    return {rnd_double(rng, logr(-300, 300, false)), 0.0, 0.0};
  }
}

template <class Regime>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool is_cold_lane(uint32_t lane) noexcept
{
  if constexpr (cuda::std::is_same_v<Regime, regime_fma_cancel_sparse>)
  {
    return (lane & 15u) == 0u; // 2 lanes per warp
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_fma_cancel_dense>)
  {
    return true;
  }
  else if constexpr (cuda::std::is_same_v<Regime, regime_fma_near_tie>
                     || cuda::std::is_same_v<Regime, regime_fma_subnormal_edge>
                     || cuda::std::is_same_v<Regime, regime_div_subnormal_edge>
                     || cuda::std::is_same_v<Regime, regime_sqrt_subnormal_edge>)
  {
    return (lane & 7u) == 0u; // 4 lanes per warp
  }
  else
  {
    return false;
  }
}

template <class Op, class Regime, class T>
_CCCL_KERNEL_ATTRIBUTES void regime_kernel(int reps, unsigned char* sink, uint32_t never)
{
  constexpr int table_size = 32;
  using raw_t              = raw_storage_t<T>;
  static_assert(sizeof(raw_t) == sizeof(T));
  static_assert(cuda::std::is_trivially_default_constructible_v<raw_t>);
  static_assert(::cuda::is_trivially_copyable_v<raw_t>);
  // Separate hot (0..31) and cold (32..63) tables in shared memory: 64 * 3 * sizeof(raw_t) <= 3 KiB.
  // Use trivial raw storage because fpemu/fpemu_unpacked have non-trivial default constructors.
  __shared__ raw_t tab_a[2 * table_size];
  __shared__ raw_t tab_b[2 * table_size];
  __shared__ raw_t tab_c[2 * table_size];

  if (threadIdx.x < 2 * table_size)
  {
    const bool cold    = threadIdx.x >= table_size;
    uint64_t rng       = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(threadIdx.x) * 0xbf58476d1ce4e5b9ULL);
    const triple_d s   = make_regime_sample<Regime>(rng, cold);
    tab_a[threadIdx.x] = cuda::std::bit_cast<raw_t>(from_double<T>(s.a));
    tab_b[threadIdx.x] = cuda::std::bit_cast<raw_t>(from_double<T>(s.b));
    tab_c[threadIdx.x] = cuda::std::bit_cast<raw_t>(from_double<T>(s.c));
  }
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const int base      = is_cold_lane<Regime>(lane) ? table_size : 0;
  uint32_t acc        = static_cast<uint32_t>((blockIdx.x * blockDim.x) + threadIdx.x);
  T last              = cuda::std::bit_cast<T>(tab_a[base + (acc & (table_size - 1))]);

#pragma unroll 4
  for (int i = 0; i < reps; ++i)
  {
    const int idx = base + ((i + static_cast<int>(acc)) & (table_size - 1));
    const T a     = cuda::std::bit_cast<T>(tab_a[idx]);
    const T b     = cuda::std::bit_cast<T>(tab_b[idx]);
    const T c     = cuda::std::bit_cast<T>(tab_c[idx]);
    last          = eval<Op, T>(a, b, c);
    acc ^= fold_bits(last);
  }

  if (never)
  {
    sink[(blockIdx.x * blockDim.x) + threadIdx.x] = static_cast<unsigned char>(acc);
  }
}

template <class Op, class Regime, class T>
_CCCL_KERNEL_ATTRIBUTES void regime_accuracy_kernel(unsigned long long* stats, int n)
{
  const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (i >= n)
  {
    return;
  }
  uint64_t rng     = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  const bool cold  = is_cold_lane<Regime>(static_cast<uint32_t>(i & 31));
  const triple_d s = make_regime_sample<Regime>(rng, cold);
  const double ref = eval_ref<Op>(s.a, s.b, s.c);
  const double res = to_double(eval<Op, T>(from_double<T>(s.a), from_double<T>(s.b), from_double<T>(s.c)));

  if (!isfinite(ref) || !isfinite(res))
  {
    const bool ok = (isnan(ref) && isnan(res)) || (isinf(ref) && isinf(res) && (res == ref));
    if (!ok)
    {
      cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>{stats[1]}.fetch_add(
        1ULL, cuda::std::memory_order_relaxed);
    }
    return;
  }
  cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>{stats[0]}.fetch_max(
    static_cast<unsigned long long>(ulp_distance(res, ref)), cuda::std::memory_order_relaxed);
}

template <class Op, class Regime, class T>
_CCCL_HOST_API void run_regime_bench(nvbench::state& state)
{
  if (!state.get_device().has_value())
  {
    state.skip("No CUDA device");
    return;
  }
  const cuda::device_ref dev = cuda::devices[state.get_device()->get_id()];
  const cuda::stream stream{dev};
  auto pool = cuda::device_default_memory_pool(dev);

  // Accuracy check over 2^18 samples in this exact regime (skipped for fp64 reference).
  if constexpr (is_emu<T>)
  {
    constexpr int n = 1 << 18;
    auto d_stats    = cuda::make_buffer<unsigned long long>(stream, pool, 2, 0ULL);
    cuda::launch(stream, cuda::distribute<256>(n), regime_accuracy_kernel<Op, Regime, T>, d_stats.data(), n);
    unsigned long long h_stats[2]{};
    cuda::copy_bytes(stream,
                     cuda::std::span<const unsigned long long>{d_stats.data(), 2},
                     cuda::std::span<unsigned long long>{h_stats, 2});
    stream.sync();

    const uint64_t ulp  = static_cast<uint64_t>(h_stats[0]);
    const uint64_t bad  = static_cast<uint64_t>(h_stats[1]);
    const char* verdict = "PASS";
    if constexpr (is_high_accuracy<T>)
    {
      verdict = (bad == 0 && ulp == 0) ? "PASS" : "FAIL";
    }
    else if constexpr (is_mid_accuracy<T>)
    {
      // Packed mid/low are documented normal-range-only; allow subnormal-edge mismatch there.
      const bool subnormal_regime =
        cuda::std::is_same_v<Regime, regime_fma_subnormal_edge>
        || cuda::std::is_same_v<Regime, regime_div_subnormal_edge>
        || cuda::std::is_same_v<Regime, regime_sqrt_subnormal_edge>;
      if (subnormal_regime && is_packed_emu<T>)
      {
        verdict = "N/A";
      }
      else
      {
        verdict = (bad == 0 && ulp <= 2) ? "PASS" : ((bad == 0 && ulp <= 8) ? "WARN" : "FAIL");
      }
    }
    else
    {
      verdict = "N/A";
    }
    {
      auto& s = state.add_summary("fp/accuracy/ulp");
      s.set_string("name", "MaxULP");
      s.set_int64("value", static_cast<int64_t>(ulp));
    }
    {
      auto& s = state.add_summary("fp/accuracy/check");
      s.set_string("name", "Check");
      s.set_string("value", verdict);
    }
  }

  constexpr int blocks  = 1024;
  constexpr int threads = 256;
  constexpr int reps    = 512;
  const size_t evals    = static_cast<size_t>(blocks) * threads * reps;

  add_regs_summary(state, regime_kernel<Op, Regime, T>);
  auto sink = cuda::make_buffer<unsigned char>(stream, pool, static_cast<size_t>(blocks) * threads, cuda::no_init);
  stream.sync();

  auto cfg = cuda::make_config(cuda::grid_dims(blocks), cuda::block_dims(threads));
  state.add_element_count(evals, "Evaluations");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    cuda::launch(cuda::stream_ref{launch.get_stream()}, cfg, regime_kernel<Op, Regime, T>, reps, sink.data(), 0u);
  });
  add_clock_summary(state, evals, true);
}

// ---- multi-op realistic register-pressured workloads ---------------------------------------
template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T eval_fma(const T& a, const T& b, const T& c) noexcept
{
  if constexpr (is_emu<T>)
  {
    return cuda::fma(a, b, c);
  }
  else
  {
    return __fma_rn(a, b, c);
  }
}

template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T eval_div(const T& a, const T& b) noexcept
{
  if constexpr (is_emu<T>)
  {
    return a / b;
  }
  else
  {
    return __ddiv_rn(a, b);
  }
}

template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T eval_sqrt(const T& a) noexcept
{
  if constexpr (is_emu<T>)
  {
    return cuda::sqrt(a);
  }
  else
  {
    return __dsqrt_rn(a);
  }
}

// 1. horner_poly15: 4 independent degree-15 Horner chains per thread (60 FMAs / iter, high ILP + regs).
template <class T>
_CCCL_KERNEL_ATTRIBUTES void horner_poly15_kernel(const double* x_in, double* out, int n, int iters)
{
  const int tid = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (tid >= n)
  {
    return;
  }
  const T x0 = from_double<T>(x_in[tid]);
  const T x1 = from_double<T>(x_in[(tid + 1) % n]);
  const T x2 = from_double<T>(x_in[(tid + 2) % n]);
  const T x3 = from_double<T>(x_in[(tid + 3) % n]);

  // Pre-unpacked coefficients in registers (alternating signs, realistic Chebyshev-like magnitudes).
  const T c[16] = {
    from_double<T>(0x1.0000000000000p+0),
    from_double<T>(-0x1.5555555555555p-2),
    from_double<T>(0x1.1111111111111p-4),
    from_double<T>(-0x1.a01a01a01a01ap-7),
    from_double<T>(0x1.71de3a556c734p-10),
    from_double<T>(-0x1.ae64567f544e4p-13),
    from_double<T>(0x1.6124613a86d09p-16),
    from_double<T>(-0x1.ae7f3e733b81fp-19),
    from_double<T>(0x1.952c77030ad4ap-22),
    from_double<T>(-0x1.2f49b46814157p-25),
    from_double<T>(0x1.71b8ef6dcf572p-29),
    from_double<T>(-0x1.883c1c5deffbep-33),
    from_double<T>(0x1.5d9d1c2e6a709p-37),
    from_double<T>(-0x1.1489b3720d912p-41),
    from_double<T>(0x1.8c3b4c5e6f7a8p-46),
    from_double<T>(-0x1.0e2d3c4b5a697p-50),
  };

  T a0 = x0;
  T a1 = x1;
  T a2 = x2;
  T a3 = x3;
  for (int it = 0; it < iters; ++it)
  {
    T p0 = c[15];
    T p1 = c[15];
    T p2 = c[15];
    T p3 = c[15];
#pragma unroll
    for (int k = 14; k >= 0; --k)
    {
      p0 = eval_fma(p0, a0, c[k]);
      p1 = eval_fma(p1, a1, c[k]);
      p2 = eval_fma(p2, a2, c[k]);
      p3 = eval_fma(p3, a3, c[k]);
    }
    a0 = p0;
    a1 = p1;
    a2 = p2;
    a3 = p3;
  }
  out[tid] = to_double((a0 + a1) + (a2 + a3));
}

// 2. nbody_tile: tiled gravitational force loop combining fma + div + sqrt under real register pressure.
template <class T>
_CCCL_KERNEL_ATTRIBUTES void nbody_tile_kernel(const double* pos_m, double* out, int n, int n_bodies)
{
  constexpr int tile_size = 64;
  __shared__ double sh_x[tile_size];
  __shared__ double sh_y[tile_size];
  __shared__ double sh_z[tile_size];
  __shared__ double sh_m[tile_size];

  const int tid    = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const bool valid = tid < n;
  const int idx    = valid ? tid : 0;

  const T xi   = from_double<T>(pos_m[(4 * idx) + 0]);
  const T yi   = from_double<T>(pos_m[(4 * idx) + 1]);
  const T zi   = from_double<T>(pos_m[(4 * idx) + 2]);
  const T eps2 = from_double<T>(1e-4);
  const T one  = from_double<T>(1.0);
  T ax         = from_double<T>(0.0);
  T ay         = from_double<T>(0.0);
  T az         = from_double<T>(0.0);

  for (int base = 0; base < n_bodies; base += tile_size)
  {
    if (threadIdx.x < tile_size)
    {
      const int j       = (base + static_cast<int>(threadIdx.x)) % n;
      sh_x[threadIdx.x] = pos_m[(4 * j) + 0];
      sh_y[threadIdx.x] = pos_m[(4 * j) + 1];
      sh_z[threadIdx.x] = pos_m[(4 * j) + 2];
      sh_m[threadIdx.x] = pos_m[(4 * j) + 3];
    }
    __syncthreads();

    for (int j = 0; j < tile_size; ++j)
    {
      const T dx     = from_double<T>(sh_x[j]) - xi;
      const T dy     = from_double<T>(sh_y[j]) - yi;
      const T dz     = from_double<T>(sh_z[j]) - zi;
      const T r2     = eval_fma(dx, dx, eval_fma(dy, dy, eval_fma(dz, dz, eps2)));
      const T r      = eval_sqrt(r2);
      const T inv_r  = eval_div(one, r);
      const T inv_r3 = inv_r * inv_r * inv_r;
      const T s      = from_double<T>(sh_m[j]) * inv_r3;
      ax             = eval_fma(dx, s, ax);
      ay             = eval_fma(dy, s, ay);
      az             = eval_fma(dz, s, az);
    }
    __syncthreads();
  }

  if (valid)
  {
    out[tid] = to_double(ax + ay + az);
  }
}

// 3. quadratic_disc: Kahan-style FMA discriminant + sqrt + div with near-cancellation cases.
template <class T>
_CCCL_KERNEL_ATTRIBUTES void quadratic_disc_kernel(const double* coeffs, double* out, int n, int iters)
{
  const int tid = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (tid >= n)
  {
    return;
  }
  const T a     = from_double<T>(coeffs[(3 * tid) + 0]);
  const T b     = from_double<T>(coeffs[(3 * tid) + 1]);
  const T c     = from_double<T>(coeffs[(3 * tid) + 2]);
  const T two   = from_double<T>(2.0);
  const T mfour = from_double<T>(-4.0);
  const T tiny  = from_double<T>(1e-12);
  T acc         = from_double<T>(0.0);
  T cur_c       = c;

  for (int it = 0; it < iters; ++it)
  {
    // Exact-discriminant pattern: w = 4*a*c, err = fma(-4*a, c, w), disc = fma(b, b, -w) + err
    const T four_a = mfour * a; // -4a
    const T w      = four_a * cur_c;
    const T err    = eval_fma(four_a, cur_c, -w);
    const T disc   = eval_fma(b, b, w) + err;
    const T root   = eval_sqrt(disc);
    const T r1     = eval_div(root - b, two * a);
    acc            = acc + r1;
    cur_c          = eval_fma(tiny, r1, cur_c);
  }
  out[tid] = to_double(acc);
}

// 4. orient2d_twoprod: Shewchuk TwoProd cancellation stress on near-collinear points.
template <class T>
_CCCL_KERNEL_ATTRIBUTES void orient2d_twoprod_kernel(const double* pts, double* out, int n, int iters)
{
  const int tid = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (tid >= n)
  {
    return;
  }
  const T ax = from_double<T>(pts[(4 * tid) + 0]);
  const T ay = from_double<T>(pts[(4 * tid) + 1]);
  const T bx = from_double<T>(pts[(4 * tid) + 2]);
  const T by = from_double<T>(pts[(4 * tid) + 3]);

  T acc        = from_double<T>(0.0);
  T cx         = ax;
  T cy         = ay;
  const T bump = from_double<T>(0x1p-45);
  for (int it = 0; it < iters; ++it)
  {
    // TwoProd(cx, by) - TwoProd(cy, bx): fma(x, y, -p) cancels 53+ bits every iteration!
    const T p1  = cx * by;
    const T e1  = eval_fma(cx, by, -p1);
    const T p2  = cy * bx;
    const T e2  = eval_fma(cy, bx, -p2);
    const T det = (p1 - p2) + (e1 - e2);
    acc         = acc + det;
    cx          = cx + bump;
  }
  out[tid] = to_double(acc);
}

template <class Work, class Type, class Acc>
_CCCL_HOST_API void run_workload_bench(nvbench::state& state)
{
  if (!state.get_device().has_value())
  {
    state.skip("No CUDA device");
    return;
  }
  using T                    = emu_t<Type, Acc>;
  const cuda::device_ref dev = cuda::devices[state.get_device()->get_id()];
  const cuda::stream stream{dev};
  auto pool = cuda::device_default_memory_pool(dev);

  constexpr int n = 1 << 16; // 65,536 threads
  uint64_t rng    = 0x0123456789abcdefULL;

  auto run_once = [&](auto& d_in, auto& d_out, cuda::stream_ref s) {
    auto cfg = cuda::distribute<256>(n);
    if constexpr (cuda::std::is_same_v<Work, work_horner_poly15>)
    {
      cuda::launch(s, cfg, horner_poly15_kernel<T>, d_in.data(), d_out.data(), n, 32);
    }
    else if constexpr (cuda::std::is_same_v<Work, work_nbody_tile>)
    {
      cuda::launch(s, cfg, nbody_tile_kernel<T>, d_in.data(), d_out.data(), n, 256);
    }
    else if constexpr (cuda::std::is_same_v<Work, work_quadratic_disc>)
    {
      cuda::launch(s, cfg, quadratic_disc_kernel<T>, d_in.data(), d_out.data(), n, 64);
    }
    else
    {
      cuda::launch(s, cfg, orient2d_twoprod_kernel<T>, d_in.data(), d_out.data(), n, 128);
    }
  };

  auto run_ref = [&](auto& d_in, auto& d_out, cuda::stream_ref s) {
    auto cfg = cuda::distribute<256>(n);
    if constexpr (cuda::std::is_same_v<Work, work_horner_poly15>)
    {
      cuda::launch(s, cfg, horner_poly15_kernel<double>, d_in.data(), d_out.data(), n, 32);
    }
    else if constexpr (cuda::std::is_same_v<Work, work_nbody_tile>)
    {
      cuda::launch(s, cfg, nbody_tile_kernel<double>, d_in.data(), d_out.data(), n, 256);
    }
    else if constexpr (cuda::std::is_same_v<Work, work_quadratic_disc>)
    {
      cuda::launch(s, cfg, quadratic_disc_kernel<double>, d_in.data(), d_out.data(), n, 64);
    }
    else
    {
      cuda::launch(s, cfg, orient2d_twoprod_kernel<double>, d_in.data(), d_out.data(), n, 128);
    }
  };

  std::vector<double> h_in;
  size_t work_items = 0;
  if constexpr (cuda::std::is_same_v<Work, work_horner_poly15>)
  {
    h_in.resize(n);
    for (int i = 0; i < n; ++i)
    {
      h_in[i] = rnd_double(rng, logr(-4, -1, true));
    }
    work_items = static_cast<size_t>(n) * 32 * 60; // 60 FMAs per iter
    add_regs_summary(state, horner_poly15_kernel<T>);
  }
  else if constexpr (cuda::std::is_same_v<Work, work_nbody_tile>)
  {
    h_in.resize(4 * n);
    for (int i = 0; i < n; ++i)
    {
      h_in[(4 * i) + 0] = rnd_double(rng, logr(-2, 4, true));
      h_in[(4 * i) + 1] = rnd_double(rng, logr(-2, 4, true));
      h_in[(4 * i) + 2] = rnd_double(rng, logr(-2, 4, true));
      h_in[(4 * i) + 3] = rnd_double(rng, logr(-4, 0, false));
    }
    work_items = static_cast<size_t>(n) * 256; // body-body interactions
    add_regs_summary(state, nbody_tile_kernel<T>);
  }
  else if constexpr (cuda::std::is_same_v<Work, work_quadratic_disc>)
  {
    h_in.resize(3 * n);
    for (int i = 0; i < n; ++i)
    {
      const double a = rnd_double(rng, logr(-2, 2, false));
      const double b = rnd_double(rng, logr(2, 6, false));
      // Keep 4ac close to b^2 (discriminant cancellation!) while staying strictly positive.
      const double c    = (b * b) / (4.0 * a) * (1.0 - rnd_double(rng, logr(-24, -8, false)));
      h_in[(3 * i) + 0] = a;
      h_in[(3 * i) + 1] = b;
      h_in[(3 * i) + 2] = c;
    }
    work_items = static_cast<size_t>(n) * 64; // quadratic solves
    add_regs_summary(state, quadratic_disc_kernel<T>);
  }
  else // orient2d_twoprod
  {
    h_in.resize(4 * n);
    for (int i = 0; i < n; ++i)
    {
      // Near-collinear vectors: bx = t*ax + eps, by = t*ay + eps2 so ax*by ~= ay*bx!
      const double ax   = rnd_double(rng, logr(-2, 4, true));
      const double ay   = rnd_double(rng, logr(-2, 4, true));
      const double t    = rnd_double(rng, logr(-1, 2, true));
      const double bx   = (ax * t) + rnd_double(rng, logr(-40, -25, true));
      const double by   = (ay * t) + rnd_double(rng, logr(-40, -25, true));
      h_in[(4 * i) + 0] = ax;
      h_in[(4 * i) + 1] = ay;
      h_in[(4 * i) + 2] = bx;
      h_in[(4 * i) + 3] = by;
    }
    work_items = static_cast<size_t>(n) * 128; // predicates
    add_regs_summary(state, orient2d_twoprod_kernel<T>);
  }

  auto d_in  = cuda::make_buffer<double>(stream, pool, h_in.size(), cuda::no_init);
  auto d_out = cuda::make_buffer<double>(stream, pool, n, cuda::no_init);
  cuda::copy_bytes(
    stream, cuda::std::span<const double>{h_in.data(), h_in.size()}, cuda::std::span<double>{d_in.data(), h_in.size()});

  if constexpr (is_emu<T>)
  {
    auto d_ref = cuda::make_buffer<double>(stream, pool, n, cuda::no_init);
    run_once(d_in, d_out, stream);
    run_ref(d_in, d_ref, stream);
    std::vector<double> h_out(n);
    std::vector<double> h_ref(n);
    cuda::copy_bytes(stream, cuda::std::span<const double>{d_out.data(), n}, cuda::std::span<double>{h_out.data(), n});
    cuda::copy_bytes(stream, cuda::std::span<const double>{d_ref.data(), n}, cuda::std::span<double>{h_ref.data(), n});
    stream.sync();

    uint64_t bad_nonfinite = 0;
    uint64_t sign_bad      = 0;
    uint64_t max_ulp       = 0;
    double max_rel         = 0.0;
    for (int i = 0; i < n; ++i)
    {
      if (!std::isfinite(h_out[i]) || !std::isfinite(h_ref[i]))
      {
        ++bad_nonfinite;
        continue;
      }
      if ((h_ref[i] > 0.0 && h_out[i] <= 0.0) || (h_ref[i] < 0.0 && h_out[i] >= 0.0))
      {
        ++sign_bad;
      }
      const uint64_t u = ulp_distance(h_out[i], h_ref[i]);
      max_ulp          = std::max(u, max_ulp);
      const double rel = (h_ref[i] != 0.0) ? std::fabs((h_out[i] - h_ref[i]) / h_ref[i]) : std::fabs(h_out[i]);
      max_rel          = std::max(rel, max_rel);
    }

    // Relative-error bounds for multi-op chains with cancellation: unpacked high carries 62-bit
    // intermediates (9 extra guard bits) and can legitimately differ from 53-bit double by ~1e-11
    // on cancelling chains; mid allows 1-2 ULP per op.
    constexpr double workload_rel_high = 1e-9;
    constexpr double workload_rel_mid  = 1e-8;

    const char* verdict = "PASS";
    if (bad_nonfinite > 0)
    {
      verdict = "FAIL";
    }
    else if constexpr (is_packed_emu<T> && is_high_accuracy<T>)
    {
      verdict = (sign_bad == 0 && max_ulp == 0) ? "PASS" : "FAIL";
    }
    else if constexpr (is_unpacked_emu<T> && is_high_accuracy<T>)
    {
      verdict = (sign_bad == 0 && max_rel <= workload_rel_high) ? "PASS" : "FAIL";
    }
    else
    {
      verdict = (sign_bad == 0 && max_rel <= workload_rel_mid) ? "PASS" : "WARN";
    }
    {
      auto& s = state.add_summary("fp/accuracy/ulp");
      s.set_string("name", "MaxULP");
      s.set_int64("value", static_cast<int64_t>(max_ulp));
    }
    {
      auto& s = state.add_summary("fp/accuracy/check");
      s.set_string("name", "Check");
      s.set_string("value", verdict);
    }
  }
  else
  {
    stream.sync();
  }

  state.add_element_count(work_items, "WorkItems");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    run_once(d_in, d_out, cuda::stream_ref{launch.get_stream()});
  });
  add_clock_summary(state, work_items, true);
}

using fma_regimes =
  nvbench::type_list<regime_fma_wide,
                     regime_fma_cancel_sparse,
                     regime_fma_cancel_dense,
                     regime_fma_near_tie,
                     regime_fma_subnormal_edge>;
using div_regimes  = nvbench::type_list<regime_div_wide, regime_div_near_midpoint, regime_div_subnormal_edge>;
using sqrt_regimes = nvbench::type_list<regime_sqrt_wide, regime_sqrt_subnormal_edge>;
using sub_regimes  = nvbench::type_list<regime_sub_cancel>;
using workloads   = nvbench::type_list<work_horner_poly15, work_nbody_tile, work_quadratic_disc, work_orient2d_twoprod>;
using stress_accs = nvbench::type_list<acc_high, acc_mid>;
} // namespace fpemu_stress

FPEMU_OP3(stress_fma,
          (cuda::fma(a, b, c)),
          (__fma_rn(a, b, c)),
          (fpemu_bench::logr(-100, 100, true)),
          (fpemu_bench::logr(-100, 100, true)),
          (fpemu_bench::logr(-100, 100, true)))
FPEMU_OP2(stress_div, a / b, __ddiv_rn(a, b), (fpemu_bench::logr(-150, 150, true)), (fpemu_bench::logr(-150, 150, true)))
FPEMU_OP1(stress_sqrt, cuda::sqrt(a), __dsqrt_rn(a), (fpemu_bench::logr(-300, 300, false)))
FPEMU_OP2(stress_sub, a - b, __dsub_rn(a, b), (fpemu_bench::logr(-100, 100, true)), (fpemu_bench::logr(-100, 100, true)))

NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_fma_wide, "fma_wide", "FMA wide exponents");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_fma_cancel_sparse, "fma_cancel_1in16", "FMA 1/16 warp cancellation");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_fma_cancel_dense, "fma_cancel_dense", "FMA 100% TwoProd cancellation");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_fma_near_tie, "fma_near_tie_1in8", "FMA 1/8 near-tie boundary");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_fma_subnormal_edge, "fma_subnormal_1in8", "FMA 1/8 subnormal edge");

NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_div_wide, "div_wide", "Div wide exponents");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_div_near_midpoint, "div_near_mid", "Div near 0.5 ULP");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_div_subnormal_edge, "div_subnormal_1in8", "Div 1/8 subnormal edge");

NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_sqrt_wide, "sqrt_wide", "Sqrt wide exponents");
NVBENCH_DECLARE_TYPE_STRINGS(
  fpemu_stress::regime_sqrt_subnormal_edge, "sqrt_subnormal_1in8", "Sqrt 1/8 subnormal input");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::regime_sub_cancel, "sub_cancel", "Sub 4..48-bit cancellation");

NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::work_horner_poly15, "horner_poly15", "4x degree-15 Horner FMA");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::work_nbody_tile, "nbody_tile", "Tiled N-body (fma+div+sqrt)");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::work_quadratic_disc, "quadratic_disc", "Quadratic solver (fma+sqrt+div)");
NVBENCH_DECLARE_TYPE_STRINGS(fpemu_stress::work_orient2d_twoprod, "orient2d_twoprod", "Near-collinear TwoProd orient2d");

template <class Regime, class Type, class Acc>
_CCCL_HOST_API void bench_fma_regime(nvbench::state& state, nvbench::type_list<Regime, Type, Acc>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_fma, Regime, fpemu_bench::emu_t<Type, Acc>>(state);
}
template <class Regime, class Type>
_CCCL_HOST_API void bench_fma_regime_ref(nvbench::state& state, nvbench::type_list<Regime, Type>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_fma, Regime, double>(state);
}

template <class Regime, class Type, class Acc>
_CCCL_HOST_API void bench_div_regime(nvbench::state& state, nvbench::type_list<Regime, Type, Acc>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_div, Regime, fpemu_bench::emu_t<Type, Acc>>(state);
}
template <class Regime, class Type>
_CCCL_HOST_API void bench_div_regime_ref(nvbench::state& state, nvbench::type_list<Regime, Type>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_div, Regime, double>(state);
}

template <class Regime, class Type, class Acc>
_CCCL_HOST_API void bench_sqrt_regime(nvbench::state& state, nvbench::type_list<Regime, Type, Acc>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_sqrt, Regime, fpemu_bench::emu_t<Type, Acc>>(state);
}
template <class Regime, class Type>
_CCCL_HOST_API void bench_sqrt_regime_ref(nvbench::state& state, nvbench::type_list<Regime, Type>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_sqrt, Regime, double>(state);
}

template <class Regime, class Type, class Acc>
_CCCL_HOST_API void bench_sub_regime(nvbench::state& state, nvbench::type_list<Regime, Type, Acc>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_sub, Regime, fpemu_bench::emu_t<Type, Acc>>(state);
}
template <class Regime, class Type>
_CCCL_HOST_API void bench_sub_regime_ref(nvbench::state& state, nvbench::type_list<Regime, Type>)
{
  fpemu_stress::run_regime_bench<fpemu_bench::op_stress_sub, Regime, double>(state);
}

template <class Work, class Type, class Acc>
_CCCL_HOST_API void bench_workload(nvbench::state& state, nvbench::type_list<Work, Type, Acc>)
{
  fpemu_stress::run_workload_bench<Work, Type, Acc>(state);
}
template <class Work, class Type>
_CCCL_HOST_API void bench_workload_ref(nvbench::state& state, nvbench::type_list<Work, Type>)
{
  fpemu_stress::run_workload_bench<Work, fpemu_bench::type_fp64, fpemu_bench::acc_high>(state);
}

NVBENCH_BENCH_TYPES(bench_fma_regime,
                    NVBENCH_TYPE_AXES(fpemu_stress::fma_regimes, fpemu_bench::fp_types, fpemu_stress::stress_accs))
  .set_name("fma_regime")
  .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})
  .set_min_samples(10);
NVBENCH_BENCH_TYPES(bench_fma_regime_ref, NVBENCH_TYPE_AXES(fpemu_stress::fma_regimes, fpemu_bench::ref_types))
  .set_name("fma_regime_ref")
  .set_type_axes_names({"Func{ct}", "Type{ct}"})
  .set_min_samples(10);

NVBENCH_BENCH_TYPES(bench_div_regime,
                    NVBENCH_TYPE_AXES(fpemu_stress::div_regimes, fpemu_bench::fp_types, fpemu_stress::stress_accs))
  .set_name("div_regime")
  .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})
  .set_min_samples(10);
NVBENCH_BENCH_TYPES(bench_div_regime_ref, NVBENCH_TYPE_AXES(fpemu_stress::div_regimes, fpemu_bench::ref_types))
  .set_name("div_regime_ref")
  .set_type_axes_names({"Func{ct}", "Type{ct}"})
  .set_min_samples(10);

NVBENCH_BENCH_TYPES(bench_sqrt_regime,
                    NVBENCH_TYPE_AXES(fpemu_stress::sqrt_regimes, fpemu_bench::fp_types, fpemu_stress::stress_accs))
  .set_name("sqrt_regime")
  .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})
  .set_min_samples(10);
NVBENCH_BENCH_TYPES(bench_sqrt_regime_ref, NVBENCH_TYPE_AXES(fpemu_stress::sqrt_regimes, fpemu_bench::ref_types))
  .set_name("sqrt_regime_ref")
  .set_type_axes_names({"Func{ct}", "Type{ct}"})
  .set_min_samples(10);

NVBENCH_BENCH_TYPES(bench_sub_regime,
                    NVBENCH_TYPE_AXES(fpemu_stress::sub_regimes, fpemu_bench::fp_types, fpemu_stress::stress_accs))
  .set_name("sub_regime")
  .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})
  .set_min_samples(10);
NVBENCH_BENCH_TYPES(bench_sub_regime_ref, NVBENCH_TYPE_AXES(fpemu_stress::sub_regimes, fpemu_bench::ref_types))
  .set_name("sub_regime_ref")
  .set_type_axes_names({"Func{ct}", "Type{ct}"})
  .set_min_samples(10);

NVBENCH_BENCH_TYPES(bench_workload,
                    NVBENCH_TYPE_AXES(fpemu_stress::workloads, fpemu_bench::fp_types, fpemu_stress::stress_accs))
  .set_name("workload")
  .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"})
  .set_min_samples(10);
NVBENCH_BENCH_TYPES(bench_workload_ref, NVBENCH_TYPE_AXES(fpemu_stress::workloads, fpemu_bench::ref_types))
  .set_name("workload_ref")
  .set_type_axes_names({"Func{ct}", "Type{ct}"})
  .set_min_samples(10);
