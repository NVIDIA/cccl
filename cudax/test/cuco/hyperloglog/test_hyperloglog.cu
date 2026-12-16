//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cuda/__driver/driver_api.h>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/atomic>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/hyperloglog.cuh>
#include <cuda/experimental/__cuco/hyperloglog_ref.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include <cooperative_groups.h>
#include <testing.cuh>

#include <c2h/catch2_test_helper.h>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

namespace cudax = cuda::experimental;

template <typename Ref, typename InputIt, typename OutputIt>
__global__ void estimate_kernel(typename Ref::sketch_size_kb sketch_size_kb, InputIt in, size_t n, OutputIt out)
{
  extern __shared__ cuda::std::byte local_sketch[];

  const auto block = cooperative_groups::this_thread_block();

  // only a single block computes the estimate
  if (block.group_index().x == 0)
  {
    Ref estimator(cuda::std::span(local_sketch, Ref::sketch_bytes(sketch_size_kb)));

    estimator.clear(block);
    block.sync();

    for (int i = static_cast<int>(block.thread_rank()); i < n; i += static_cast<int>(block.num_threads()))
    {
      estimator.add(*(in + i));
    }
    block.sync();
    static_assert(cuda::std::is_same_v<decltype(estimator.estimate(block)), double>);
    const auto estimate = estimator.estimate(block);
    if (block.thread_rank() == 0)
    {
      *out = estimate;
    }
  }
}

template <typename Ref>
__global__ void merge_kernel(Ref destination, const Ref source)
{
  const auto block = cooperative_groups::this_thread_block();
  destination.merge(block, source);
}

using test_types = c2h::type_list<int32_t, int64_t>;

// Maps index i to i / repeats, yielding `repeats` duplicates of each value
struct scaled_index
{
  std::size_t repeats;

  __device__ int operator()(std::size_t i) const noexcept
  {
    return static_cast<int>(i / repeats);
  }
};

C2H_TEST("HyperLogLog device ref", "[hyperloglog]", test_types)
{
  using T              = c2h::get<0, TestType>;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  // Test parameters
  const std::size_t num_items_pow2 = GENERATE(25, 26, 28);
  const int hll_precision          = GENERATE(8, 10, 12, 13);
  const typename estimator_type::sketch_size_kb sketch_size_kb(4.0 * (1ull << hll_precision) / 1024.0);
  const std::size_t num_items = 1ull << num_items_pow2;

  CAPTURE(num_items, hll_precision, sketch_size_kb);

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  // Generate `num_items` distinct items
  auto items = ::cuda::make_buffer<T>(stream, mr, num_items, ::cuda::no_init);
  thrust::sequence(thrust::cuda::par_nosync.on(stream.get()), items.begin(), items.end(), T{0});

  // Initialize the estimator
  estimator_type estimator{stream, mr, sketch_size_kb};
  STATIC_REQUIRE(cuda::std::is_same_v<decltype(estimator.estimate(stream)), double>);
  STATIC_REQUIRE(cuda::std::is_same_v<decltype(estimator.ref().estimate(stream)), double>);

  // Add all items to the estimator
  estimator.add(stream, items.begin(), items.end());

  const auto host_estimate = estimator.estimate(stream);

  auto device_estimate = cuda::make_buffer<double>(stream, mr, 1, cuda::no_init);
  cuda::launch(
    stream,
    cuda::make_config(cuda::grid_dims<1>(),
                      cuda::block_dims<512>(),
                      cuda::dynamic_shared_memory<cuda::std::byte[]>(estimator.sketch_bytes())),
    estimate_kernel<typename estimator_type::template ref_type<cuda::thread_scope_block>,
                    decltype(items.begin()),
                    decltype(device_estimate.begin())>,
    sketch_size_kb,
    items.begin(),
    num_items,
    device_estimate.begin());

  double device_estimate_value{};
  REQUIRE_CUDART(cudaMemcpyAsync(
    &device_estimate_value, device_estimate.data(), sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  REQUIRE_THAT(device_estimate_value, Catch::Matchers::WithinRel(host_estimate, 1e-10));
}

C2H_TEST("HyperLogLog merge", "[hyperloglog]")
{
  using T              = int32_t;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  constexpr std::size_t num_items = 1 << 20;
  const estimator_type::precision precision{8};

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  estimator_type source{stream, mr, precision};
  const auto first = ::cuda::counting_iterator<T>{0};
  source.add(stream, first, first + num_items);
  const auto source_estimate = source.estimate(stream);

  estimator_type destination{stream, mr, precision};

  SECTION("device reference")
  {
    cuda::launch(stream,
                 cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<128>()),
                 merge_kernel<decltype(destination.ref())>,
                 destination.ref(),
                 source.ref());
  }

  SECTION("host estimator")
  {
    destination.merge(stream, source);
  }

  SECTION("host estimator asynchronous")
  {
    destination.merge_async(stream, source);
  }

  SECTION("host estimator from reference")
  {
    destination.merge(stream, source.ref());
  }

  SECTION("host estimator from reference asynchronous")
  {
    destination.merge_async(stream, source.ref());
  }

  SECTION("host reference")
  {
    destination.ref().merge(stream, source.ref());
  }

  SECTION("host reference asynchronous")
  {
    destination.ref().merge_async(stream, source.ref());
  }

  REQUIRE(destination.estimate(stream) == source_estimate);
  REQUIRE(source.estimate(stream) == source_estimate);
}

C2H_TEST("HyperLogLog unique sequence", "[hyperloglog]", test_types)
{
  using T              = c2h::get<0, TestType>;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  const std::size_t num_items_pow2 = GENERATE(25, 26, 28);
  const int hll_precision          = GENERATE(8, 10, 12, 13, 18);
  const typename estimator_type::sketch_size_kb sketch_size_kb(4.0 * (1ull << hll_precision) / 1024.0);
  const std::size_t num_items = 1ull << num_items_pow2;

  CAPTURE(num_items, hll_precision, sketch_size_kb);

  // This factor determines the error threshold for passing the test
  constexpr double tolerance_factor = 2.5;
  // RSD for a given precision is given by the following formula
  const double relative_standard_deviation = 1.04 / std::sqrt(static_cast<double>(1ull << hll_precision));

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  // Generate `num_items` distinct items
  auto items = ::cuda::make_buffer<T>(stream, mr, num_items, ::cuda::no_init);
  thrust::sequence(thrust::cuda::par_nosync.on(stream.get()), items.begin(), items.end(), T{0});

  // Initialize the estimator
  estimator_type estimator{stream, mr, sketch_size_kb};

  REQUIRE(estimator.estimate(stream) == 0);

  // Add all items to the estimator
  estimator.add(stream, items.begin(), items.end());

  const auto estimate = estimator.estimate(stream);

  // Adding the same items again should not affect the result
  estimator.add(stream, items.begin(), items.begin() + num_items / 2);
  REQUIRE(estimator.estimate(stream) == estimate);

  // Adding the same items again (might use shared memory code path) should not affect the result
  auto* ptr = items.data();
  estimator.add(stream, ptr, ptr + num_items / 2);
  REQUIRE(estimator.estimate(stream) == estimate);

  // Clearing the estimator should reset the estimate
  estimator.clear(stream);
  REQUIRE(estimator.estimate(stream) == 0);

  const double relative_error = std::abs((static_cast<double>(estimate) / static_cast<double>(num_items)) - 1.0);

  // Check if the error is acceptable
  REQUIRE(relative_error < tolerance_factor * relative_standard_deviation);
}

//! @brief The following unit tests mimic Spark's unit tests which can be found here:
//! https://github.com/apache/spark/blob/d10dbaa31a44878df5c7e144f111e18261346531/sql/catalyst/src/test/scala/org/apache/spark/sql/catalyst/expressions/aggregate/HyperLogLogPlusPlusSuite.scala
//!

C2H_TEST("HyperLogLog Spark parity deterministic", "[hyperloglog]")
{
  using T              = int;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  constexpr std::size_t repeats = 10;
  // This factor determines the error threshold for passing the test
  constexpr double tolerance_factor = 3.0;
  const auto num_items              = GENERATE(100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000);
  const auto standard_deviation     = GENERATE(0.1, 0.05, 0.025, 0.01, 0.005, 0.0025);

  const auto expected_hll_precision =
    std::max(static_cast<int32_t>(4),
             static_cast<int32_t>(std::ceil(2.0 * std::log(1.106 / standard_deviation) / std::log(2.0))));
  const auto expected_sketch_bytes = 4 * (1ull << expected_hll_precision);

  CAPTURE(num_items, standard_deviation, expected_hll_precision, expected_sketch_bytes);

  const estimator_type::standard_deviation sd(standard_deviation);
  const estimator_type::sketch_size_kb sb(expected_sketch_bytes / 1024.0);

  // Validate sketch size calculation
  REQUIRE(estimator_type::sketch_bytes(sd) >= 64);
  REQUIRE(estimator_type::sketch_bytes(sd) == expected_sketch_bytes);
  REQUIRE(estimator_type::sketch_bytes(sd) == estimator_type::sketch_bytes(sb));

  const auto items_begin = cuda::transform_iterator(cuda::counting_iterator<std::size_t>{0}, scaled_index{repeats});

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  estimator_type estimator{stream, mr, sd};

  REQUIRE(estimator.estimate(stream) == 0);

  // Add all items to the estimator
  estimator.add(stream, items_begin, items_begin + num_items);

  // Spark rounds the floating-point estimate to the nearest integer with Math.round.
  const auto estimate = cuda::std::round(estimator.estimate(stream));

  const double expected_count = static_cast<double>(num_items) / static_cast<double>(repeats);
  const double relative_error = std::abs((static_cast<double>(estimate) / expected_count) - 1.0);
  // RSD for a given precision is given by the following formula
  const double expected_standard_deviation = 1.04 / std::sqrt(static_cast<double>(1ull << expected_hll_precision));

  // Check if the error is acceptable
  REQUIRE(relative_error < expected_standard_deviation * tolerance_factor);
}

C2H_TEST("HyperLogLog precision constructor", "[hyperloglog]")
{
  using T              = int;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  const auto precision_value = GENERATE(4, 6, 8, 12, 16, 18);

  const estimator_type::precision precision(precision_value);
  const auto expected_sketch_bytes = 4 * (1ull << precision_value);

  CAPTURE(precision_value, expected_sketch_bytes);

  REQUIRE(estimator_type::sketch_bytes(precision) == expected_sketch_bytes);

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  const estimator_type estimator{stream, mr, precision};

  REQUIRE(estimator.sketch_bytes() == expected_sketch_bytes);
  REQUIRE(estimator.estimate(stream) == 0);
}

C2H_TEST("HyperLogLog estimate preserves fractional cardinality", "[hyperloglog]")
{
  using estimator_type = cudax::cuco::hyperloglog<int32_t>;

  const cuda::stream stream{cuda::device_ref{0}};
  auto mr = cuda::device_default_memory_pool(cuda::device_ref{0});

  estimator_type estimator{stream, mr, estimator_type::precision{8}};
  const auto item = cuda::counting_iterator<int32_t>{0};
  estimator.add(stream, item, item + 1);

  const auto estimate = estimator.estimate(stream);
  REQUIRE(estimate > 1.0);
  REQUIRE(estimate < 2.0);
}

C2H_CCCLRT_TEST("HyperLogLog add preserves the caller context", "[hyperloglog]")
{
  using T              = int32_t;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  constexpr std::size_t num_items = 1024;
  // Exercise both shared-memory accumulation and the global-memory fallback.
  const auto precision_value = GENERATE(8, 18);
  CAPTURE(precision_value);

  const cuda::stream stream{cuda::device_ref{0}};
  auto mr = cuda::device_default_memory_pool(cuda::device_ref{0});
  estimator_type estimator{stream, mr, estimator_type::precision{precision_value}};

  SECTION("contiguous input")
  {
    auto items = cuda::make_buffer<T>(stream, mr, num_items, T{42});
    REQUIRE(cuda::__driver::__ctxGetCurrent() == nullptr);

    estimator.add_async(stream, items.data(), items.data() + num_items);
    CHECK(cuda::__driver::__ctxGetCurrent() == nullptr);
    stream.sync();
  }

  SECTION("noncontiguous input")
  {
    const auto first = cuda::constant_iterator<T>{42};
    REQUIRE(cuda::__driver::__ctxGetCurrent() == nullptr);

    estimator.add_async(stream, first, first + num_items);
    CHECK(cuda::__driver::__ctxGetCurrent() == nullptr);
  }

  const auto estimate = estimator.estimate(stream);
  REQUIRE(estimate >= 1.0);
  REQUIRE(estimate < 2.0);
}

C2H_TEST("HyperLogLog ref validates sketch storage size", "[hyperloglog]")
{
  using ref_type = cudax::cuco::hyperloglog_ref<int32_t>;

  alignas(ref_type::sketch_alignment()) cuda::std::byte undersized_storage[32]{};
  REQUIRE_THROWS_WITH(ref_type{cuda::std::span<cuda::std::byte>{undersized_storage}},
                      "Minimum required sketch size is 0.0625KB or 64B");

  alignas(ref_type::sketch_alignment()) cuda::std::byte rounded_storage[96]{};
  const ref_type ref{cuda::std::span<cuda::std::byte>{rounded_storage}};
  REQUIRE(ref.sketch_bytes() == 64);
}

#if _CCCL_CTK_AT_LEAST(12, 9) // Pinned memory resource is only supported with CTK 12.9 and later
C2H_TEST("Hyperloglog estimate works with pinned memory pool", "[hyperloglog]")
{
  using T              = int32_t;
  using estimator_type = cudax::cuco::hyperloglog<T>;

  const std::size_t num_items = 1 << 20;
  const int hll_precision     = 12;
  const typename estimator_type::sketch_size_kb sketch_size_kb(4.0 * (1ull << hll_precision) / 1024.0);

  CAPTURE(num_items, hll_precision, sketch_size_kb);

  constexpr double tolerance_factor        = 2.5;
  const double relative_standard_deviation = 1.04 / std::sqrt(static_cast<double>(1ull << hll_precision));

  const ::cuda::stream stream{::cuda::device_ref{0}};
  auto mr = ::cuda::device_default_memory_pool(::cuda::device_ref{0});

  auto items = ::cuda::make_buffer<T>(stream, mr, num_items, ::cuda::no_init);
  thrust::sequence(thrust::cuda::par_nosync.on(stream.get()), items.begin(), items.end(), T{0});

  estimator_type estimator{stream, mr, sketch_size_kb};
  estimator.add(stream, items.begin(), items.end());

  const auto host_mr  = ::cuda::pinned_default_memory_pool();
  const auto estimate = estimator.estimate(stream, host_mr);

  const double relative_error = std::abs((static_cast<double>(estimate) / static_cast<double>(num_items)) - 1.0);

  REQUIRE(relative_error < tolerance_factor * relative_standard_deviation);
}
#endif // _CCCL_CTK_AT_LEAST(12, 9)
