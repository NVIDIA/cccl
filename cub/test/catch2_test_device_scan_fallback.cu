// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/dispatch/kernels/kernel_scan_fallback.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cuda/devices>
#include <cuda/execution.tune.h>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// 2x2 matrices under multiplication: associative, but not commutative
struct matrix_t
{
  cuda::std::uint32_t a, b, c, d;

  _CCCL_HOST_DEVICE_API friend constexpr bool operator==(const matrix_t& lhs, const matrix_t& rhs)
  {
    return lhs.a == rhs.a && lhs.b == rhs.b && lhs.c == rhs.c && lhs.d == rhs.d;
  }
};

struct large_t
{
  cuda::std::uint64_t key;
  char padding[504];

  _CCCL_HOST_DEVICE_API friend constexpr bool operator==(const large_t& lhs, const large_t& rhs)
  {
    return lhs.key == rhs.key;
  }
};

struct scan_op_t
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::std::int64_t lhs, cuda::std::int64_t rhs) const
    -> cuda::std::int64_t
  {
    return lhs + rhs;
  }

  _CCCL_HOST_DEVICE_API constexpr auto operator()(const matrix_t& lhs, const matrix_t& rhs) const -> matrix_t
  {
    return {(lhs.a * rhs.a) + (lhs.b * rhs.c),
            (lhs.a * rhs.b) + (lhs.b * rhs.d),
            (lhs.c * rhs.a) + (lhs.d * rhs.c),
            (lhs.c * rhs.b) + (lhs.d * rhs.d)};
  }

  _CCCL_HOST_DEVICE_API constexpr auto operator()(const large_t& lhs, const large_t& rhs) const -> large_t
  {
    return {lhs.key + rhs.key, {}};
  }
};

constexpr auto make_value(cuda::std::int64_t i, cuda::std::int64_t*) -> cuda::std::int64_t
{
  return (i * 7) - 3;
}

constexpr auto make_value(cuda::std::int64_t i, matrix_t*) -> matrix_t
{
  const auto v = static_cast<cuda::std::uint32_t>(i);
  return {v + 1, (v * 3) + 2, (v * 5) + 3, (v * 7) + 4};
}

constexpr auto make_value(cuda::std::int64_t i, large_t*) -> large_t
{
  return {static_cast<cuda::std::uint64_t>(i) + 1, {}};
}

// Selects the lookahead scan, wherever it is available, with a single pipeline stage that needs more shared memory
// than any GPU provides, so the scan has to fall back.
template <typename T>
struct oversized_lookahead_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::ScanPolicy
  {
    // whether lookahead is available depends on the compiler and the architecture, so see what CUB would do for int
    using int_selector_t =
      cub::detail::scan::policy_selector_from_types<int*, int*, int, cuda::std::uint32_t, cuda::std::plus<>>;
    if (int_selector_t{}(cc).algorithm != cub::ScanAlgorithm::lookahead)
    {
      using selector_t = cub::detail::scan::policy_selector_from_types<T*, T*, T, cuda::std::uint32_t, scan_op_t>;
      auto policy      = selector_t{}(cc);
      policy.algorithm = cub::ScanAlgorithm::lookback;
      return policy;
    }

    constexpr int reduce_and_scan_warps = 12;
    constexpr int min_tile_bytes        = 256 * 1024;
    const int items_per_thread =
      (min_tile_bytes / (reduce_and_scan_warps * cub::detail::warp_threads * int{sizeof(T)})) + 1;
    return {cub::ScanAlgorithm::lookahead,
            cub::ScanLookbackPolicy{},
            cub::ScanLookaheadPolicy{reduce_and_scan_warps, items_per_thread, 4}};
  }
};

template <typename T>
bool expect_fallback()
{
  const auto device = cuda::devices[0];
  const auto policy = oversized_lookahead_selector<T>{}(device.attribute(cuda::device_attributes::compute_capability));
  if (policy.algorithm != cub::ScanAlgorithm::lookahead)
  {
    return false;
  }
  const int smem_size_1_stage = cub::detail::scan::smem_for_stages(
    policy.lookahead, 1, int{sizeof(T)}, int{alignof(T)}, int{alignof(T)}, int{sizeof(T)}, int{alignof(T)});
  int max_smem_size = 0;
  REQUIRE(cudaSuccess == cudaDeviceGetAttribute(&max_smem_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  REQUIRE(smem_size_1_stage > max_smem_size);
  return true;
}

template <typename T>
auto make_input(int num_items) -> c2h::host_vector<T>
{
  c2h::host_vector<T> input(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    input[i] = make_value(i, static_cast<T*>(nullptr));
  }
  return input;
}

enum class scan_kind
{
  inclusive,
  inclusive_init,
  exclusive
};

template <typename T>
auto reference_scan(const c2h::host_vector<T>& input, scan_kind kind, const T& init) -> c2h::host_vector<T>
{
  c2h::host_vector<T> output(input.size());
  T accum         = init;
  bool has_prefix = kind != scan_kind::inclusive;
  for (std::size_t i = 0; i < input.size(); ++i)
  {
    const T inclusive = has_prefix ? scan_op_t{}(accum, input[i]) : input[i];
    output[i]         = kind == scan_kind::exclusive ? accum : inclusive;
    accum             = inclusive;
    has_prefix        = true;
  }
  return output;
}

using value_types = c2h::type_list<cuda::std::int64_t, matrix_t, large_t>;

CUB_TEST("Device scan falls back if the lookahead scan lacks shared memory", "[scan][device]", CUB_SMALL, value_types)
{
  using T = c2h::get<0, TestType>;

  // few items, so some or most threads get no or just one item, and many items, so several thread blocks are used
  constexpr int block_threads = cub::detail::scan::fallback_scan_block_threads;
  constexpr int max_num_items = sizeof(T) > 64 ? 300'000 : 3'000'000; // limits the memory consumption
  const int num_items         = GENERATE_COPY(
    0,
    1,
    2,
    3,
    block_threads - 1,
    block_threads,
    block_threads + 1,
    (3 * block_threads) - 1,
    77'777,
    max_num_items,
    take(3, random(1, max_num_items)));
  const scan_kind kind = GENERATE(scan_kind::inclusive, scan_kind::inclusive_init, scan_kind::exclusive);
  const bool in_place  = GENERATE(false, true);
  CAPTURE(c2h::type_name<T>(), num_items, static_cast<int>(kind), in_place, expect_fallback<T>());

  const T init                     = make_value(42, static_cast<T*>(nullptr));
  const c2h::host_vector<T> h_in   = make_input<T>(num_items);
  const c2h::host_vector<T> h_refe = reference_scan(h_in, kind, init);

  c2h::device_vector<T> d_in  = h_in;
  c2h::device_vector<T> d_out = in_place ? c2h::device_vector<T>{} : c2h::device_vector<T>(num_items);
  T* const d_in_ptr           = thrust::raw_pointer_cast(d_in.data());
  T* const d_out_ptr          = in_place ? d_in_ptr : thrust::raw_pointer_cast(d_out.data());

  const auto env = cuda::execution::tune(oversized_lookahead_selector<T>{});
  switch (kind)
  {
    case scan_kind::inclusive:
      REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveScan(d_in_ptr, d_out_ptr, scan_op_t{}, num_items, env));
      break;
    case scan_kind::inclusive_init:
      REQUIRE(
        cudaSuccess == cub::DeviceScan::InclusiveScanInit(d_in_ptr, d_out_ptr, scan_op_t{}, init, num_items, env));
      break;
    case scan_kind::exclusive:
      REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveScan(d_in_ptr, d_out_ptr, scan_op_t{}, init, num_items, env));
      break;
  }

  const c2h::host_vector<T> h_out = in_place ? d_in : d_out;
  REQUIRE(h_refe == h_out);
}
