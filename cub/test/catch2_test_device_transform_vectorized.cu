// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_transform.cuh>
#include <cub/device/dispatch/tuning/tuning_transform.cuh> // IWYU pragma: keep

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/execution> // IWYU pragma: keep
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstdint>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::Transform, transform_many);

// Generic counts, deliberately including non-multiples of the 16-byte vectorized store width, to exercise the scalar
// tail of the ublkcp vectorized store path on aligned CUDA buffers.
#define GENERIC_COUNTS 0, 1, 15, 16, 17, 127, 129, 4095, 4097, 100'000

template <typename Out>
struct cast_to
{
  template <typename T>
  __host__ __device__ Out operator()(T v) const
  {
    return static_cast<Out>(v);
  }
};

// Narrowing widths (e.g. uint32 -> uint8) drive the multi-int4-load gather; widening (uint8 -> uint32) drives the
// sub-16-byte load. Same-width is already covered by catch2_test_device_transform.cu's BabelStream add.
CUB_TEST("DeviceTransform::Transform vectorized store narrowing to uint8",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<std::uint16_t, std::uint32_t, std::uint64_t>)
{
  const auto stream = c2h::make_current_device_stream();

  using in_t               = c2h::get<0, TestType>;
  using out_t              = std::uint8_t;
  using offset_t           = cuda::std::int64_t;
  const offset_t num_items = GENERATE(GENERIC_COUNTS);
  CAPTURE(c2h::type_name<in_t>(), num_items);

  const auto in = c2h::gen_buffers<in_t>(stream, C2H_SEED(1), num_items);

  auto result = c2h::make_device_buffer<out_t>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(in.d_items.data()), result.data(), num_items, cast_to<out_t>{}, stream);

  auto reference_h = c2h::make_host_buffer<out_t>(stream, num_items, cuda::no_init);
  std::transform(in.h_items.begin(), in.h_items.end(), reference_h.begin(), cast_to<out_t>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

CUB_TEST("DeviceTransform::Transform vectorized store widening from uint8",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<std::uint16_t, std::uint32_t, std::uint64_t>)
{
  const auto stream = c2h::make_current_device_stream();

  using in_t               = std::uint8_t;
  using out_t              = c2h::get<0, TestType>;
  using offset_t           = cuda::std::int64_t;
  const offset_t num_items = GENERATE(GENERIC_COUNTS);
  CAPTURE(c2h::type_name<out_t>(), num_items);

  const auto in = c2h::gen_buffers<in_t>(stream, C2H_SEED(1), num_items);

  auto result = c2h::make_device_buffer<out_t>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(in.d_items.data()), result.data(), num_items, cast_to<out_t>{}, stream);

  auto reference_h = c2h::make_host_buffer<out_t>(stream, num_items, cuda::no_init);
  std::transform(in.h_items.begin(), in.h_items.end(), reference_h.begin(), cast_to<out_t>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

#if TEST_LAUNCH == 0
struct ublkcp_store_vec_size_2_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> cub::TransformPolicy
  {
    auto async              = cub::TransformAsyncCopyPolicy{};
    async.threads_per_block = 256;
    async.store_vec_size    = 2;
    const auto algorithm =
      (cc < ::cuda::compute_capability{9, 0}) ? cub::TransformAlgorithm::prefetch : cub::TransformAlgorithm::ublkcp;
    return {64 * 1024, algorithm, cub::TransformPrefetchPolicy{256}, {}, async};
  }
};

CUB_TEST("DeviceTransform::Transform tunable narrower store_vec_size", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using in_t                         = std::uint32_t;
  using out_t                        = std::uint8_t;
  const cuda::std::int64_t num_items = GENERATE(GENERIC_COUNTS);
  CAPTURE(num_items);

  const auto in = c2h::gen_buffers<in_t>(stream, C2H_SEED(1), num_items);

  auto result = c2h::make_device_buffer<out_t>(stream, num_items, cuda::no_init);
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(ublkcp_store_vec_size_2_selector{})};
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(
            cuda::std::make_tuple(in.d_items.data()), result.data(), num_items, cast_to<out_t>{}, env));

  auto reference_h = c2h::make_host_buffer<out_t>(stream, num_items, cuda::no_init);
  std::transform(in.h_items.begin(), in.h_items.end(), reference_h.begin(), cast_to<out_t>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}
#endif // TEST_LAUNCH == 0
