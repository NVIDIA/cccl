// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_memcpy.cuh>
#include <cub/device/dispatch/tuning/tuning_batch_memcpy.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceMemcpy::Batched, device_memcpy_batched);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

template <typename T>
struct index_to_ptr
{
  T* base;
  const int* offsets;
  __host__ __device__ __forceinline__ T* operator()(int index) const
  {
    return base + offsets[index];
  }
};

struct get_size
{
  const int* offsets;
  __host__ __device__ __forceinline__ int operator()(int index) const
  {
    return (offsets[index + 1] - offsets[index]) * static_cast<int>(sizeof(int));
  }
};

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceMemcpy::Batched works with default environment", "[memcpy][device]", CUB_SMALL)
{
  // 3 buffers: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_buffers = 3;

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = cuda::transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  REQUIRE(cudaSuccess == cub::DeviceMemcpy::Batched(input_it, output_it, sizes, num_buffers));

  REQUIRE(d_dst == d_src);
}

#endif

CUB_TEST("DeviceMemcpy::Batched uses environment", "[memcpy][device]", CUB_SMALL)
{
  // 3 buffers: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_buffers = 3;

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = cuda::transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceMemcpy::Batched(nullptr, expected_bytes_allocated, input_it, output_it, sizes, num_buffers));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_memcpy_batched(input_it, output_it, sizes, num_buffers, env);

  REQUIRE(d_dst == d_src);
}

CUB_TEST_CASE("DeviceMemcpy::Batched uses custom stream", "[memcpy][device]", CUB_SMALL)
{
  // 3 buffers: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_buffers = 3;

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = cuda::transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceMemcpy::Batched(nullptr, expected_bytes_allocated, input_it, output_it, sizes, num_buffers));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_memcpy_batched(input_it, output_it, sizes, num_buffers, env);

  custom_stream.sync();
  REQUIRE(d_dst == d_src);
}

template <int BlockThreads>
struct batch_memcpy_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability /*cc*/) const -> cub::BatchedCopyPolicy
  {
    return {
      cub::BatchedCopyAlgorithm::lookback,
      {
        {BlockThreads, 4, 8, false, 256 * 32, 128, 8 * 1024, {}, {}},
        {256, 32},
      },
    };
  }
};

template <int BlockThreads>
struct batch_memcpy_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability /*cc*/, cub::BatchedCopyPolicy policy) const
    -> cub::BatchedCopyPolicy
  {
    policy.lookback.small_buffer.threads_per_block = BlockThreads;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH != 1

CUB_TEST("DeviceMemcpy::Batched can be tuned", "[memcpy][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  // 3 buffers of 2 ints each (8 bytes)
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 4, 6};

  const int num_buffers          = 3;
  constexpr int bytes_per_buffer = 2 * static_cast<int>(sizeof(int));

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator sizes(bytes_per_buffer, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(batch_memcpy_tuning<target_block_size>{});

  device_memcpy_batched(input_it, output_it, sizes, num_buffers, env);

  REQUIRE(d_dst == d_src);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceMemcpy::Batched tuning can be modified", "[memcpy][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  // 3 buffers of 2 ints each (8 bytes)
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 4, 6};

  const int num_buffers          = 3;
  constexpr int bytes_per_buffer = 2 * static_cast<int>(sizeof(int));

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator sizes(bytes_per_buffer, thrust::raw_pointer_cast(d_block_size.data()));

  // the default tuning must not already use the target block size, otherwise the test passes vacuously
  {
    device_memcpy_batched(input_it, output_it, sizes, num_buffers, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(batch_memcpy_tuning_transform<target_block_size>{});

  device_memcpy_batched(input_it, output_it, sizes, num_buffers, env);

  REQUIRE(d_dst == d_src);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

// The two-phase overload takes the same environment as the single-phase one but never allocates, so it does not go
// through the launch wrappers and would run identically in every TEST_LAUNCH variant. Test it with host launch only.

CUB_TEST_CASE("DeviceMemcpy::Batched works with user provided memory and environment", "[memcpy][device]", CUB_SMALL)
{
  // 3 buffers: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_buffers = 3;

  const cuda::counting_iterator<int> iota(0);
  auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  auto sizes = cuda::transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  size_t expected_bytes{};
  REQUIRE(cudaSuccess == cub::DeviceMemcpy::Batched(nullptr, expected_bytes, input_it, output_it, sizes, num_buffers));
  auto temp          = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(temp.data());

  const auto test_memcpy_batched = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(
      cudaSuccess == cub::DeviceMemcpy::Batched(nullptr, num_bytes, input_it, output_it, sizes, num_buffers, env));
    REQUIRE(num_bytes == expected_bytes);

    REQUIRE(
      cudaSuccess == cub::DeviceMemcpy::Batched(temp_storage, num_bytes, input_it, output_it, sizes, num_buffers, env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    REQUIRE(d_dst == d_src);
  };

  test_with_custom_streams(test_memcpy_batched);
}

// Before the environment parameter, the two-phase overload took `cudaStream_t stream = nullptr`, so callers passing
// nullptr or a literal 0 for the stream exist. Both must keep compiling and keep running on the default stream.
CUB_TEST_CASE("DeviceMemcpy::Batched two-phase overload accepts legacy null stream arguments",
              "[memcpy][device]",
              CUB_SMALL)
{
  // 3 buffers: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_buffers = 3;

  const cuda::counting_iterator<int> iota(0);
  auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  auto sizes = cuda::transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  const auto memcpy_batched_on = [&](const auto& stream) {
    size_t temp_storage_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceMemcpy::Batched(nullptr, temp_storage_bytes, input_it, output_it, sizes, num_buffers, stream));

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    const stream_scope scope{cudaStream_t{}};
    REQUIRE(
      cudaSuccess
      == cub::DeviceMemcpy::Batched(
        thrust::raw_pointer_cast(temp_storage.data()),
        temp_storage_bytes,
        input_it,
        output_it,
        sizes,
        num_buffers,
        stream));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  };

  SECTION("nullptr")
  {
    memcpy_batched_on(nullptr);
  }

  SECTION("literal 0")
  {
    memcpy_batched_on(0);
  }

  REQUIRE(d_dst == d_src);
}

CUB_TEST("DeviceMemcpy::Batched can be tuned with user provided memory", "[memcpy][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  // 3 buffers of 2 ints each (8 bytes)
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 4, 6};

  const int num_buffers          = 3;
  constexpr int bytes_per_buffer = 2 * static_cast<int>(sizeof(int));

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = cuda::transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator sizes(bytes_per_buffer, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(batch_memcpy_tuning<target_block_size>{});

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceMemcpy::Batched(nullptr, temp_storage_bytes, input_it, output_it, sizes, num_buffers, env));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceMemcpy::Batched(
      thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes, input_it, output_it, sizes, num_buffers, env));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  REQUIRE(d_dst == d_src);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH == 0

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test BatchedCopyPolicy properties", "[memcpy][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::BatchedCopyPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::BatchedCopyPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::BatchedCopySmallBufferPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::BatchedCopySmallBufferPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::BatchedCopyLargeBufferPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::BatchedCopyLargeBufferPolicy>);

  // aggregate init
  constexpr auto p1_small = cub::BatchedCopySmallBufferPolicy{
    128,
    4,
    8,
    false,
    256 * 32,
    128,
    8 * 1024,
    cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450},
    cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}};
  constexpr auto p1_large = cub::BatchedCopyLargeBufferPolicy{256, 32};
  constexpr auto p1 =
    cub::BatchedCopyPolicy{cub::BatchedCopyAlgorithm::lookback, cub::BatchedCopyLookbackPolicy{p1_small, p1_large}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_small = cub::BatchedCopySmallBufferPolicy{
    .threads_per_block     = 128,
    .buffers_per_thread    = 4,
    .bytes_per_thread      = 8,
    .prefer_pow2_bits      = false,
    .block_level_tile_size = 256 * 32,
    .warp_level_threshold  = 128,
    .block_level_threshold = 8 * 1024,
    .buffer_lookback_delay =
      cub::LookbackDelayPolicy{.kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450},
    .block_lookback_delay = cub::LookbackDelayPolicy{
      .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450}};
  constexpr auto p2_large = cub::BatchedCopyLargeBufferPolicy{.threads_per_block = 256, .bytes_per_thread = 32};
  constexpr auto p2       = cub::BatchedCopyPolicy{
    .algorithm = cub::BatchedCopyAlgorithm::lookback,
    .lookback  = cub::BatchedCopyLookbackPolicy{.small_buffer = p2_small, .large_buffer = p2_large}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_small = p1_small;
  constexpr auto p2_large = p1_large;
  constexpr auto p2       = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_small == p2_small);
  STATIC_REQUIRE_FALSE(p1_small != p2_small);

  STATIC_REQUIRE(p1_large == p2_large);
  STATIC_REQUIRE_FALSE(p1_large != p2_large);

  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(
    to_string(p1_small)
    == "BatchedCopySmallBufferPolicy { .threads_per_block = 128, .buffers_per_thread = 4"
       ", .bytes_per_thread = 8, .prefer_pow2_bits = 0, .block_level_tile_size = 8192"
       ", .warp_level_threshold = 128, .block_level_threshold = 8192"
       ", .buffer_lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 350, .l2_write_latency = 450 }"
       ", .block_lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 350, .l2_write_latency = 450 } }");
  REQUIRE(to_string(p1_large) == "BatchedCopyLargeBufferPolicy { .threads_per_block = 256, .bytes_per_thread = 32 }");
  REQUIRE(
    to_string(p1)
    == "BatchedCopyPolicy { .algorithm = BatchedCopyAlgorithm::lookback"
       ", .lookback = BatchedCopyLookbackPolicy { .small_buffer = BatchedCopySmallBufferPolicy { .threads_per_block = "
       "128"
       ", .buffers_per_thread = 4, .bytes_per_thread = 8, .prefer_pow2_bits = 0"
       ", .block_level_tile_size = 8192, .warp_level_threshold = 128, .block_level_threshold = 8192"
       ", .buffer_lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 350, .l2_write_latency = 450 }"
       ", .block_lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 350, .l2_write_latency = 450 } }"
       ", .large_buffer = BatchedCopyLargeBufferPolicy { .threads_per_block = 256"
       ", .bytes_per_thread = 32 } } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
