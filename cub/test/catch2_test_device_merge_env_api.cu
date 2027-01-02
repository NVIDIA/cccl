// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_merge.cuh>

#include <thrust/device_vector.h>

#include <cuda/devices>
#include <cuda/execution.shared_memory_carveout.h>
#include <cuda/std/functional>
#include <cuda/stream>

#include <iostream>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/tuning_merge.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

CUB_TEST("cub::DeviceMerge::MergeKeys accepts env with stream", "[merge][env]", CUB_SMALL)
{
  // example-begin merge-keys-env
  auto keys1  = thrust::device_vector<int>{0, 2, 5};
  auto keys2  = thrust::device_vector<int>{0, 3, 3, 4};
  auto result = thrust::device_vector<int>(7);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceMerge::MergeKeys(
    keys1.begin(),
    static_cast<int>(keys1.size()),
    keys2.begin(),
    static_cast<int>(keys2.size()),
    result.begin(),
    cuda::std::less<>{},
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMerge::MergeKeys failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 0, 2, 3, 3, 4, 5};
  // example-end merge-keys-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(result == expected);
}

CUB_TEST("cub::DeviceMerge::MergePairs accepts env with stream", "[merge][env]", CUB_SMALL)
{
  // example-begin merge-pairs-env
  auto keys1   = thrust::device_vector<int>{0, 2, 5};
  auto values1 = thrust::device_vector<char>{'a', 'b', 'c'};
  auto keys2   = thrust::device_vector<int>{0, 3, 3, 4};
  auto values2 = thrust::device_vector<char>{'A', 'B', 'C', 'D'};

  auto result_keys   = thrust::device_vector<int>(7);
  auto result_values = thrust::device_vector<char>(7);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceMerge::MergePairs(
    keys1.begin(),
    values1.begin(),
    static_cast<int>(keys1.size()),
    keys2.begin(),
    values2.begin(),
    static_cast<int>(keys2.size()),
    result_keys.begin(),
    result_values.begin(),
    cuda::std::less<>{},
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMerge::MergePairs failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 0, 2, 3, 3, 4, 5};
  const thrust::device_vector<char> expected_values{'a', 'A', 'b', 'B', 'C', 'D', 'c'};
  // example-end merge-pairs-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);
}

#if _CCCL_STD_VER >= 2020

// example-begin merge-keys-policy-selector
struct MergePolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::MergePolicy
  {
    return {.threads_per_block        = 512,
            .items_per_thread         = cc > cuda::compute_capability{9, 0} ? 15 : 11,
            .load_modifier            = cub::LOAD_DEFAULT,
            .store_algorithm          = cub::BLOCK_STORE_WARP_TRANSPOSE,
            .use_bulk_copy_for_keys   = true,
            .use_bulk_copy_for_values = false};
  }
};
// example-end merge-keys-policy-selector

CUB_TEST("cub::DeviceMerge::MergeKeys accepts a custom policy selector", "[merge][env]", CUB_SMALL)
{
  // example-begin merge-keys-tuning
  auto keys1  = thrust::device_vector<int>{0, 2, 5};
  auto keys2  = thrust::device_vector<int>{0, 3, 3, 4};
  auto result = thrust::device_vector<int>(7, thrust::no_init);

  const auto error = cub::DeviceMerge::MergeKeys(
    keys1.begin(),
    static_cast<int>(keys1.size()),
    keys2.begin(),
    static_cast<int>(keys2.size()),
    result.begin(),
    cuda::std::less{},
    cuda::execution::tune(MergePolicySelector{}));

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMerge::MergeKeys failed with status: " << error << '\n';
  }

  thrust::device_vector<int> expected{0, 0, 2, 3, 3, 4, 5};
  // example-end merge-keys-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(result == expected);
}

#endif // _CCCL_STD_VER >= 2020

#if _CCCL_CTK_AT_LEAST(12, 5)
CUB_TEST("DeviceMerge supports shared memory carveout", "[merge][env]", CUB_SMALL)
{
  const int carveout          = GENERATE(-1, 0, 50, 100);
  const bool explicit_storage = GENERATE(false, true);
  const bool pairs            = GENERATE(false, true);

  CAPTURE(carveout, explicit_storage, pairs);

  const thrust::device_vector<int> keys1{0, 2, 4, 6};
  const thrust::device_vector<int> keys2{1, 3, 5, 7};
  const thrust::device_vector<int> values1{10, 12, 14, 16};
  const thrust::device_vector<int> values2{11, 13, 15, 17};

  thrust::device_vector<int> result_keys(8, -1);
  thrust::device_vector<int> result_values(8, -1);

  const thrust::device_vector<int> expected_keys{0, 1, 2, 3, 4, 5, 6, 7};
  const thrust::device_vector<int> expected_values{10, 11, 12, 13, 14, 15, 16, 17};

  const cuda::stream stream{cuda::devices[0]};
  const auto stream_prop =
    cuda::std::execution::prop<cuda::get_stream_t, cuda::stream_ref>{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto carveout_prop = cuda::execution::shared_memory_carveout(carveout);

  const cuda::std::execution::env<decltype(stream_prop), decltype(carveout_prop)> env{stream_prop, carveout_prop};

  const auto compare = cuda::std::less<>{};

  if (explicit_storage)
  {
    size_t bytes = 0;

    auto merge = [&](void* storage) {
      if (pairs)
      {
        return cub::DeviceMerge::MergePairs(
          storage,
          bytes,
          keys1.begin(),
          values1.begin(),
          4,
          keys2.begin(),
          values2.begin(),
          4,
          result_keys.begin(),
          result_values.begin(),
          compare,
          env);
      }

      return cub::DeviceMerge::MergeKeys(
        storage, bytes, keys1.begin(), 4, keys2.begin(), 4, result_keys.begin(), compare, env);
    };

    REQUIRE(merge(nullptr) == cudaSuccess);
    REQUIRE(bytes > 0);

    thrust::device_vector<unsigned char> storage(bytes);

    REQUIRE(merge(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
    stream.sync();
  }
  else
  {
    if (pairs)
    {
      REQUIRE(
        cub::DeviceMerge::MergePairs(
          keys1.begin(),
          values1.begin(),
          4,
          keys2.begin(),
          values2.begin(),
          4,
          result_keys.begin(),
          result_values.begin(),
          compare,
          env)
        == cudaSuccess);
    }
    else
    {
      REQUIRE(cub::DeviceMerge::MergeKeys(keys1.begin(), 4, keys2.begin(), 4, result_keys.begin(), compare, env)
              == cudaSuccess);
    }

    stream.sync();
  }

  REQUIRE(result_keys == expected_keys);

  if (pairs)
  {
    REQUIRE(result_values == expected_values);
  }
}
#endif // _CCCL_CTK_AT_LEAST(12, 5)

#if _CCCL_CTK_AT_LEAST(12, 5)
CUB_TEST("DeviceMerge rejects invalid shared memory carveout", "[merge][env][carveout]", CUB_SMALL)
{
  const int carveout          = GENERATE(-2, 101);
  const bool pairs            = GENERATE(false, true);
  const bool explicit_storage = GENERATE(false, true);

  CAPTURE(carveout, pairs, explicit_storage);

  const thrust::device_vector<int> keys1{0, 2, 4, 6};
  const thrust::device_vector<int> keys2{1, 3, 5, 7};

  thrust::device_vector<int> result_keys(8);
  thrust::device_vector<int> result_values(8);

  const cuda::stream stream{cuda::devices[0]};

  const auto stream_prop =
    cuda::std::execution::prop<cuda::get_stream_t, cuda::stream_ref>{cuda::get_stream_t{}, cuda::stream_ref{stream}};

  const auto carveout_prop = cuda::execution::shared_memory_carveout(carveout);

  const cuda::std::execution::env<decltype(stream_prop), decltype(carveout_prop)> env{stream_prop, carveout_prop};

  const auto compare = cuda::std::less<>{};

  cudaError_t error = cudaSuccess;

  if (explicit_storage)
  {
    size_t bytes = 0;

    auto merge = [&](void* storage) {
      if (pairs)
      {
        return cub::DeviceMerge::MergePairs(
          storage,
          bytes,
          keys1.begin(),
          keys1.begin(),
          4,
          keys2.begin(),
          keys2.begin(),
          4,
          result_keys.begin(),
          result_values.begin(),
          compare,
          env);
      }

      return cub::DeviceMerge::MergeKeys(
        storage, bytes, keys1.begin(), 4, keys2.begin(), 4, result_keys.begin(), compare, env);
    };

    REQUIRE(merge(nullptr) == cudaSuccess);
    REQUIRE(bytes > 0);

    thrust::device_vector<unsigned char> storage(bytes);

    error = merge(thrust::raw_pointer_cast(storage.data()));

    static_cast<void>(cudaGetLastError());
    stream.sync();
  }
  else
  {
    if (pairs)
    {
      error = cub::DeviceMerge::MergePairs(
        keys1.begin(),
        keys1.begin(),
        4,
        keys2.begin(),
        keys2.begin(),
        4,
        result_keys.begin(),
        result_values.begin(),
        compare,
        env);
    }
    else
    {
      error = cub::DeviceMerge::MergeKeys(keys1.begin(), 4, keys2.begin(), 4, result_keys.begin(), compare, env);
    }

    static_cast<void>(cudaGetLastError());
    stream.sync();
  }

  REQUIRE(error == cudaErrorInvalidValue);
}

#  if _CCCL_CTK_AT_LEAST(13, 2)
CUB_TEST("DeviceMerge propagates shared memory carveout to graph nodes", "[merge][env][carveout]", CUB_SMALL)
{
  const int carveout = GENERATE(50, 100);
  const bool pairs   = GENERATE(false, true);

  CAPTURE(carveout, pairs);

  const thrust::device_vector<int> keys1{0, 2, 4, 6};
  const thrust::device_vector<int> keys2{1, 3, 5, 7};

  thrust::device_vector<int> result_keys(8);
  thrust::device_vector<int> result_values(8);

  const thrust::device_vector<int> expected{0, 1, 2, 3, 4, 5, 6, 7};

  cudaStream_t stream{};
  REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

  const auto stream_prop =
    cuda::std::execution::prop<cuda::get_stream_t, cuda::stream_ref>{cuda::get_stream_t{}, cuda::stream_ref{stream}};

  const auto carveout_prop = cuda::execution::shared_memory_carveout(carveout);

  const cuda::std::execution::env<decltype(stream_prop), decltype(carveout_prop)> env{stream_prop, carveout_prop};

  const auto compare = cuda::std::less<>{};

  size_t bytes = 0;

  auto merge = [&](void* storage) {
    if (pairs)
    {
      return cub::DeviceMerge::MergePairs(
        storage,
        bytes,
        keys1.begin(),
        keys1.begin(),
        4,
        keys2.begin(),
        keys2.begin(),
        4,
        result_keys.begin(),
        result_values.begin(),
        compare,
        env);
    }

    return cub::DeviceMerge::MergeKeys(
      storage, bytes, keys1.begin(), 4, keys2.begin(), 4, result_keys.begin(), compare, env);
  };

  REQUIRE(merge(nullptr) == cudaSuccess);
  REQUIRE(bytes > 0);

  thrust::device_vector<unsigned char> storage(bytes);

  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

  REQUIRE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);

  const auto merge_error = merge(thrust::raw_pointer_cast(storage.data()));

  cudaGraph_t graph{};
  const auto capture_error = cudaStreamEndCapture(stream, &graph);

  REQUIRE(merge_error == cudaSuccess);
  REQUIRE(capture_error == cudaSuccess);

  size_t node_count = 0;
  REQUIRE(cudaGraphGetNodes(graph, nullptr, &node_count) == cudaSuccess);

  std::vector<cudaGraphNode_t> nodes(node_count);

  REQUIRE(cudaGraphGetNodes(graph, nodes.data(), &node_count) == cudaSuccess);

  size_t kernel_count   = 0;
  bool attributes_match = true;

  for (auto node : nodes)
  {
    cudaGraphNodeType type{};
    REQUIRE(cudaGraphNodeGetType(node, &type) == cudaSuccess);

    if (type == cudaGraphNodeTypeKernel)
    {
      ++kernel_count;

      cudaKernelNodeAttrValue value{};

      REQUIRE(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributePreferredSharedMemoryCarveout, &value)
              == cudaSuccess);

      CAPTURE(value.sharedMemCarveout);

      attributes_match = attributes_match && value.sharedMemCarveout == static_cast<unsigned int>(carveout);
    }
  }

  cudaGraphExec_t executable{};

  REQUIRE(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess);
  REQUIRE(cudaGraphLaunch(executable, stream) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

  REQUIRE(cudaGraphExecDestroy(executable) == cudaSuccess);
  REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);

  REQUIRE(kernel_count > 0);
  REQUIRE(attributes_match);
  REQUIRE(result_keys == expected);

  if (pairs)
  {
    REQUIRE(result_values == expected);
  }
}
#  endif // _CCCL_CTK_AT_LEAST(13, 2)
#endif // _CCCL_CTK_AT_LEAST(12, 5)
