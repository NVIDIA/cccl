// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/cstring>
#include <cuda/std/type_traits>
#include <cuda/type_traits>

#include <array>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif
#if _CCCL_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

namespace
{
using per_thread_types = nvbench::type_list<
  bool,
  int8_t,
  int16_t,
  int32_t,
  int64_t,
#if _CCCL_HAS_INT128()
  int128_t,
#endif
#if _CCCL_HAS_NVFP16()
  __half,
#endif
#if _CCCL_HAS_NVBF16()
  __nv_bfloat16,
#endif
  float,
  double,
  complex32,
  complex64>;

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes") // __visibility__ attribute ignored on internal-linkage kernel
_CCCL_DIAG_SUPPRESS_CLANG("-Wattributes")
template <typename T>
_CCCL_KERNEL_ATTRIBUTES void sample_per_thread_data_kernel(T* out)
{
  out[threadIdx.x] = generate_per_thread_data<T>();
}
_CCCL_DIAG_POP

template <typename V>
double fp_to_double(V v)
{
#if _CCCL_HAS_NVFP16()
  if constexpr (cuda::std::is_same_v<V, __half>)
  {
    return static_cast<double>(::__half2float(v));
  }
  else
#endif
#if _CCCL_HAS_NVBF16()
    if constexpr (cuda::std::is_same_v<V, __nv_bfloat16>)
  {
    return static_cast<double>(::__bfloat162float(v));
  }
  else
#endif
  {
    return static_cast<double>(v);
  }
}

template <typename V>
void check_fp_warp_values(const V* warp_vals, int warp_size)
{
  bool has_pos = false;
  bool has_neg = false;
  for (int lane = 0; lane < warp_size; ++lane)
  {
    const double val = fp_to_double(warp_vals[lane]);
    REQUIRE(cuda::std::isfinite(val));
    const double mag = cuda::std::fabs(val);
    REQUIRE(mag >= 0.5);
    REQUIRE(mag < 2.0);
    has_pos = has_pos || (val > 0.0);
    has_neg = has_neg || (val < 0.0);
  }
  REQUIRE(has_pos);
  REQUIRE(has_neg);
}
} // namespace

TEMPLATE_LIST_TEST_CASE(
  "generate_per_thread_data produces non-uniform bounded per-lane seeds", "[gen]", per_thread_types)
{
  constexpr int warp_size  = 32;
  constexpr int num_warps  = 8;
  constexpr int block_size = warp_size * num_warps;

  TestType* d_out = nullptr;
  REQUIRE(cudaMalloc(&d_out, block_size * sizeof(TestType)) == cudaSuccess);

  sample_per_thread_data_kernel<TestType><<<1, block_size>>>(d_out);
  REQUIRE(cudaGetLastError() == cudaSuccess);

  std::array<TestType, block_size> h_out{};
  REQUIRE(cudaMemcpy(h_out.data(), d_out, block_size * sizeof(TestType), cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(cudaFree(d_out) == cudaSuccess);

  for (int warp = 0; warp < num_warps; ++warp)
  {
    const TestType* warp_vals = h_out.data() + (warp * warp_size);

    if constexpr (cuda::std::is_same_v<TestType, bool>)
    {
      int true_count = 0;
      for (int lane = 0; lane < warp_size; ++lane)
      {
        true_count += warp_vals[lane] ? 1 : 0;
      }
      REQUIRE(true_count == warp_size / 2);
    }
    else
    {
      for (int i = 0; i < warp_size; ++i)
      {
        for (int j = i + 1; j < warp_size; ++j)
        {
          REQUIRE(cuda::std::memcmp(&warp_vals[i], &warp_vals[j], sizeof(TestType)) != 0);
        }
      }
    }

    if constexpr (cuda::is_floating_point_v<TestType>)
    {
      check_fp_warp_values(warp_vals, warp_size);
    }
    else if constexpr (detail::is_complex_v<TestType>)
    {
      using value_t = typename TestType::value_type;
      std::array<value_t, warp_size> reals{};
      std::array<value_t, warp_size> imags{};
      for (int lane = 0; lane < warp_size; ++lane)
      {
        reals[lane] = warp_vals[lane].real();
        imags[lane] = warp_vals[lane].imag();
      }
      check_fp_warp_values(reals.data(), warp_size);
      check_fp_warp_values(imags.data(), warp_size);
    }
  }
}
