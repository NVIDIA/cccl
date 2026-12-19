// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_transform.cuh>
#include <cub/device/dispatch/tuning/tuning_transform.cuh>

#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/functional.h>

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <array>
#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "catch2_test_custom_streams.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>
#include <c2h/vector.h>

using namespace thrust::placeholders;

template <typename F>
void check_graph_nodes_with_different_streams(const cuda::stream& stream, F call_cub_api)
{
  REQUIRE(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) == cudaSuccess);

  // test various streams
  test_with_custom_streams(call_cub_api, stream);

  // end capture and check that we captured 1 node
  cudaGraph_t graph{};
  REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
  size_t num_nodes = 0;
  REQUIRE(cudaGraphGetNodes(graph, nullptr, &num_nodes) == cudaSuccess);
  CHECK(num_nodes == 1);

  // run the graph so we can check the results later
  cudaGraphExec_t exec{};
  REQUIRE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
  REQUIRE(cudaGraphLaunch(exec, stream.get()) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);

  // tear down
  REQUIRE(cudaGraphExecDestroy(exec) == cudaSuccess);
  REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
}

template <typename F>
void check_graph_nodes_with_different_streams(F call_cub_api)
{
  const auto stream = c2h::make_current_device_stream();
  check_graph_nodes_with_different_streams(stream, call_cub_api);
}

CUB_TEST("DeviceTransform::Transform custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::constant_iterator<type> a{13};
  const cuda::counting_iterator<type> b{42};
  const auto stream = c2h::make_current_device_stream();
  auto result       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  check_graph_nodes_with_different_streams(stream, [&](const auto& streamish) {
    REQUIRE(
      cudaSuccess
      == cub::DeviceTransform::Transform(cuda::std::make_tuple(a, b), result.data(), num_items, _1 + _2, streamish));
  });

  CHECK(thrust::equal(c2h::device_policy.on(stream.get()),
                      result.data(),
                      result.data() + num_items,
                      cuda::counting_iterator<type>{42 + 13}));
}

CUB_TEST("DeviceTransform::Transform (single argument) custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::counting_iterator<type> a{42};
  const auto stream = c2h::make_current_device_stream();
  auto result       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  check_graph_nodes_with_different_streams(stream, [&](const auto& streamish) {
    REQUIRE(cudaSuccess == cub::DeviceTransform::Transform(a, result.data(), num_items, _1 + 13, streamish));
  });

  CHECK(thrust::equal(c2h::device_policy.on(stream.get()),
                      result.data(),
                      result.data() + num_items,
                      cuda::counting_iterator<type>{42 + 13}));
}

CUB_TEST("DeviceTransform::Generate custom stream", "[device][transform]", CUB_SMALL)
{
  using type           = int;
  const int num_items  = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto generator = cub::detail::__return_constant<type>{1337};
  c2h::device_vector<type> result(num_items, thrust::no_init);

  cudaStream_t stream;
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

  check_graph_nodes_with_different_streams([&](const auto& streamish) {
    cub::DeviceTransform::Generate(result.begin(), num_items, generator, streamish);
  });

  CHECK(thrust::equal(result.begin(), result.end(), cuda::constant_iterator<type>{1337}));
}

CUB_TEST("DeviceTransform::Fill custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  c2h::device_vector<type> result(num_items, thrust::no_init);

  check_graph_nodes_with_different_streams([&](const auto& streamish) {
    cub::DeviceTransform::Fill(result.begin(), num_items, 0xBAD, streamish);
  });

  CHECK(thrust::equal(result.begin(), result.end(), cuda::constant_iterator<type>{0xBAD}));
}

struct reference_func
{
  _CCCL_HOST_DEVICE int operator()(int i) const
  {
    const auto sum = i + 13;
    return sum > 1000 ? sum : 1337;
  }
};

CUB_TEST("DeviceTransform::TransformIf custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::constant_iterator<type> a{13};
  const cuda::counting_iterator<type> b{42};
  c2h::device_vector<type> result(num_items, 1337);

  check_graph_nodes_with_different_streams([&](const auto& streamish) {
    cub::DeviceTransform::TransformIf(
      cuda::std::make_tuple(a, b), result.begin(), num_items, (_1 + _2) > 1000, _1 + _2, streamish);
  });

  const auto reference_it = cuda::transform_iterator{cuda::counting_iterator{42}, reference_func{}};
  CHECK(thrust::equal(result.begin(), result.end(), reference_it));
}

CUB_TEST("DeviceTransform::TransformIf (single argument) custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::counting_iterator<type> a{42};
  c2h::device_vector<type> result(num_items, 1337);

  check_graph_nodes_with_different_streams([&](const auto& streamish) {
    cub::DeviceTransform::TransformIf(a, result.begin(), num_items, (_1 + 13) > 1000, _1 + 13, streamish);
  });

  const auto reference_it = cuda::transform_iterator{cuda::counting_iterator{42}, reference_func{}};
  CHECK(thrust::equal(result.begin(), result.end(), reference_it));
}

CUB_TEST("DeviceTransform::TransformStableArgumentAddresses custom stream", "[device][transform]", CUB_SMALL)
{
  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::constant_iterator<type> a{13};
  const cuda::counting_iterator<type> b{42};
  c2h::device_vector<type> result(num_items, thrust::no_init);

  check_graph_nodes_with_different_streams([&](const auto& streamish) {
    cub::DeviceTransform::TransformStableArgumentAddresses(
      cuda::std::make_tuple(a, b), result.begin(), num_items, _1 + _2, streamish);
  });

  CHECK(thrust::equal(result.begin(), result.end(), cuda::counting_iterator<type>{42 + 13}));
}

// use a policy selector that prescribes to run with exactly 8 threads per block and 3 items per thread
struct my_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::TransformPolicy
  {
    constexpr int min_bytes_in_flight = 64 * 1024;
    constexpr auto algorithm          = cub::TransformAlgorithm::prefetch;
    constexpr auto policy             = cub::TransformPrefetchPolicy{8, 3, 3, 3};
    return {min_bytes_in_flight, algorithm, policy, {}, {}};
  }
};

struct get_thread_id
{
  _CCCL_DEVICE auto operator()() const -> unsigned
  {
    return threadIdx.x;
  }
};

CUB_TEST("DeviceTransform::Transform can be tuned", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();
  auto result       = c2h::make_device_buffer<unsigned>(stream, device, 3 * 8, cuda::no_init);

  const auto env = cuda::execution::tune(my_policy_selector{});
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(cuda::std::tuple{}, result.data(), result.size(), get_thread_id{}, env));

  const std::array<unsigned, 24> expected{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  REQUIRE_THAT(result, c2h::Equals(stream, expected));
}

// only change the block size and keep all other defaults
struct my_policy_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::TransformPolicy policy) const
    -> cub::TransformPolicy
  {
    policy.algorithm                  = cub::TransformAlgorithm::prefetch;
    policy.prefetch.threads_per_block = 8; // must be different from any value we use in production
    return policy;
  }
};

CUB_TEST("DeviceTransform::Transform tuning can be modified", "[transform][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();
  const std::array<unsigned, 24> expected{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

  // the default tuning must not already produce the thread id pattern of the transformed policy (blocks of 8 threads),
  // otherwise the test passes vacuously
  {
    auto default_result = c2h::make_device_buffer<unsigned>(stream, device, expected.size(), cuda::no_init);
    REQUIRE(cudaSuccess
            == cub::DeviceTransform::Transform(
              cuda::std::tuple{}, default_result.data(), default_result.size(), get_thread_id{}));
    std::array<unsigned, 24> actual{};
    c2h::copy_to_host(stream, default_result, actual);
    REQUIRE(actual != expected);
  }

  auto result    = c2h::make_device_buffer<unsigned>(stream, device, expected.size(), cuda::no_init);
  const auto env = cuda::execution::tune(my_policy_transformer{});
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(cuda::std::tuple{}, result.data(), result.size(), get_thread_id{}, env));

  REQUIRE_THAT(result, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceTransform::Transform can be tuned with custom stream", "[reduce][device]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();
  auto result               = c2h::make_device_buffer<unsigned>(stream, 3 * 8, cuda::no_init);
  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(my_policy_selector{})};
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(cuda::std::tuple{}, result.data(), result.size(), get_thread_id{}, env));

  const std::array<unsigned, 24> expected{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  REQUIRE_THAT(result, c2h::Equals(stream, expected));
}

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test TransformPolicy properties", "[transform][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::TransformPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::TransformPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::TransformPrefetchPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::TransformPrefetchPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::TransformVectorizedPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::TransformVectorizedPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::TransformAsyncCopyPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::TransformAsyncCopyPolicy>);

  // aggregate init
  constexpr auto p1_prefetch   = cub::TransformPrefetchPolicy{256, 2, 1, 32, 128, 0};
  constexpr auto p1_vectorized = cub::TransformVectorizedPolicy{256, 8, 4};
  constexpr auto p1_async_copy = cub::TransformAsyncCopyPolicy{256, 1, 32, 1};
  constexpr auto p1 =
    cub::TransformPolicy{64 * 1024, cub::TransformAlgorithm::prefetch, p1_prefetch, p1_vectorized, p1_async_copy};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_prefetch = cub::TransformPrefetchPolicy{
    .threads_per_block         = 256,
    .items_per_thread_no_input = 2,
    .min_items_per_thread      = 1,
    .max_items_per_thread      = 32,
    .prefetch_byte_stride      = 128,
    .unroll_factor             = 0};
  constexpr auto p2_vectorized =
    cub::TransformVectorizedPolicy{.threads_per_block = 256, .items_per_thread = 8, .vec_size = 4};
  constexpr auto p2_async_copy = cub::TransformAsyncCopyPolicy{
    .threads_per_block = 256, .min_items_per_thread = 1, .max_items_per_thread = 32, .unroll_factor = 1};
  constexpr auto p2 = cub::TransformPolicy{
    .min_bytes_in_flight = 64 * 1024,
    .algorithm           = cub::TransformAlgorithm::prefetch,
    .prefetch            = p2_prefetch,
    .vectorized          = p2_vectorized,
    .async_copy          = p2_async_copy};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_prefetch   = p1_prefetch;
  constexpr auto p2_vectorized = p1_vectorized;
  constexpr auto p2_async_copy = p1_async_copy;
  constexpr auto p2            = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_prefetch == p2_prefetch);
  STATIC_REQUIRE_FALSE(p1_prefetch != p2_prefetch);

  STATIC_REQUIRE(p1_vectorized == p2_vectorized);
  STATIC_REQUIRE_FALSE(p1_vectorized != p2_vectorized);

  STATIC_REQUIRE(p1_async_copy == p2_async_copy);
  STATIC_REQUIRE_FALSE(p1_async_copy != p2_async_copy);

  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  const auto to_string = [](const auto& p) {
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
  REQUIRE(to_string(p1_prefetch)
          == "TransformPrefetchPolicy { .threads_per_block = 256, .items_per_thread_no_input = 2"
             ", .min_items_per_thread = 1, .max_items_per_thread = 32"
             ", .prefetch_byte_stride = 128, .unroll_factor = 0 }");
  REQUIRE(to_string(p1_vectorized)
          == "TransformVectorizedPolicy { .threads_per_block = 256, .items_per_thread = 8, .vec_size = 4 }");
  REQUIRE(to_string(p1_async_copy)
          == "TransformAsyncCopyPolicy { .threads_per_block = 256, .min_items_per_thread = 1"
             ", .max_items_per_thread = 32, .unroll_factor = 1, .store_vec_size = 0 }");
  REQUIRE(
    to_string(p1)
    == "TransformPolicy { .min_bytes_in_flight = 65536"
       ", .algorithm = TransformAlgorithm::prefetch"
       ", .prefetch = TransformPrefetchPolicy { .threads_per_block = 256"
       ", .items_per_thread_no_input = 2, .min_items_per_thread = 1, .max_items_per_thread = 32"
       ", .prefetch_byte_stride = 128, .unroll_factor = 0 }"
       ", .vectorized = TransformVectorizedPolicy { .threads_per_block = 256"
       ", .items_per_thread = 8, .vec_size = 4 }"
       ", .async_copy = TransformAsyncCopyPolicy { .threads_per_block = 256"
       ", .min_items_per_thread = 1, .max_items_per_thread = 32, .unroll_factor = 1, .store_vec_size = 0 } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
