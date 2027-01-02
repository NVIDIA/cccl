// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_merge_sort.cuh>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include <cuda/devices>
#include <cuda/execution.shared_memory_carveout.h>
#include <cuda/std/functional>
#include <cuda/stream>

#include <iostream>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/block/block_load.cuh>
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/tuning_merge_sort.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

CUB_TEST("cub::DeviceMergeSort::SortPairs env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin sort-pairs-env
  auto d_keys   = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto d_values = thrust::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  auto error = cub::DeviceMergeSort::SortPairs(
    d_keys.data().get(), d_values.data().get(), static_cast<int>(d_keys.size()), cuda::std::less<int>{});
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortPairs failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const thrust::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};
  // example-end sort-pairs-env

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
  REQUIRE(d_values == expected_values);
}

CUB_TEST("cub::DeviceMergeSort::SortKeys env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin sort-keys-env
  auto d_keys = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};

  auto error =
    cub::DeviceMergeSort::SortKeys(d_keys.data().get(), static_cast<int>(d_keys.size()), cuda::std::less<int>{});
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortKeys failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  // example-end sort-keys-env

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
}

CUB_TEST("cub::DeviceMergeSort::StableSortPairs env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin stable-sort-pairs-env
  auto d_keys   = thrust::device_vector<int>{8, 6, 6, 5, 3, 0, 9};
  auto d_values = thrust::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  auto error = cub::DeviceMergeSort::StableSortPairs(
    d_keys.data().get(), d_values.data().get(), static_cast<int>(d_keys.size()), cuda::std::less<int>{});
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::StableSortPairs failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 6, 6, 8, 9};
  const thrust::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};
  // example-end stable-sort-pairs-env

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
  REQUIRE(d_values == expected_values);
}

CUB_TEST("cub::DeviceMergeSort::StableSortKeys env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin stable-sort-keys-env
  auto d_keys = thrust::device_vector<int>{8, 6, 7, 5, 5, 3, 0, 9};

  auto error =
    cub::DeviceMergeSort::StableSortKeys(d_keys.data().get(), static_cast<int>(d_keys.size()), cuda::std::less<int>{});
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::StableSortKeys failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 5, 6, 7, 8, 9};
  // example-end stable-sort-keys-env

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
}

CUB_TEST("cub::DeviceMergeSort::SortPairsCopy env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin sort-pairs-copy-env
  auto d_keys_in    = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto d_values_in  = thrust::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto d_keys_out   = thrust::device_vector<int>(7);
  auto d_values_out = thrust::device_vector<int>(7);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceMergeSort::SortPairsCopy(
    d_keys_in.data().get(),
    d_values_in.data().get(),
    d_keys_out.data().get(),
    d_values_out.data().get(),
    static_cast<int>(d_keys_in.size()),
    cuda::std::less<int>{},
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortPairsCopy failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const thrust::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};
  // example-end sort-pairs-copy-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys_out == expected_keys);
  REQUIRE(d_values_out == expected_values);
}

CUB_TEST("cub::DeviceMergeSort::SortKeysCopy env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin sort-keys-copy-env
  auto d_keys_in  = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto d_keys_out = thrust::device_vector<int>(7);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceMergeSort::SortKeysCopy(
    d_keys_in.data().get(),
    d_keys_out.data().get(),
    static_cast<int>(d_keys_in.size()),
    cuda::std::less<int>{},
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortKeysCopy failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  // example-end sort-keys-copy-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys_out == expected_keys);
}

CUB_TEST("cub::DeviceMergeSort::StableSortKeysCopy env-based API", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin stable-sort-keys-copy-env
  auto d_keys_in  = thrust::device_vector<int>{8, 6, 7, 5, 5, 3, 0, 9};
  auto d_keys_out = thrust::device_vector<int>(8);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceMergeSort::StableSortKeysCopy(
    d_keys_in.data().get(),
    d_keys_out.data().get(),
    static_cast<int>(d_keys_in.size()),
    cuda::std::less<int>{},
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::StableSortKeysCopy failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{0, 3, 5, 5, 6, 7, 8, 9};
  // example-end stable-sort-keys-copy-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys_out == expected_keys);
}

CUB_TEST("cub::DeviceMergeSort::SortPairs env-based API with greater comparator", "[merge_sort][env]", CUB_SMALL)
{
  auto d_keys   = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto d_values = thrust::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  auto error = cub::DeviceMergeSort::SortPairs(
    d_keys.data().get(), d_values.data().get(), static_cast<int>(d_keys.size()), cuda::std::greater<int>{});
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortPairs (greater) failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const thrust::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
  REQUIRE(d_values == expected_values);
}

#if _CCCL_STD_VER >= 2020

// example-begin sort-pairs-policy-selector
struct MergeSortPolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::MergeSortPolicy
  {
    return {.threads_per_block = 256,
            .items_per_thread  = cc > cuda::compute_capability{9, 0} ? 17 : 14,
            .load_algorithm    = cub::BLOCK_LOAD_DIRECT,
            .load_modifier     = cub::LOAD_DEFAULT,
            .store_algorithm   = cub::BLOCK_STORE_DIRECT};
  }
};
// example-end sort-pairs-policy-selector

CUB_TEST("cub::DeviceMergeSort::SortPairs accepts a custom policy selector", "[merge_sort][env]", CUB_SMALL)
{
  // example-begin sort-pairs-tuning
  auto d_keys   = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto d_values = thrust::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  const auto error = cub::DeviceMergeSort::SortPairs(
    d_keys.data(), d_values.data(), d_keys.size(), cuda::std::less{}, cuda::execution::tune(MergeSortPolicySelector{}));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceMergeSort::SortPairs failed with status: " << error << '\n';
  }

  thrust::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  thrust::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};
  // example-end sort-pairs-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_keys == expected_keys);
  REQUIRE(d_values == expected_values);
}

#endif // _CCCL_STD_VER >= 2020

#if _CCCL_CTK_AT_LEAST(12, 5)

CUB_TEST("DeviceMergeSort shared memory carveout regression", "[merge_sort][env][carveout]", CUB_SMALL)
{
  constexpr int n = 8192;

  std::vector<int> ascending(n);
  std::vector<int> descending(n);

  for (int i = 0; i < n; ++i)
  {
    ascending[i]  = i;
    descending[i] = n - i - 1;
  }

  const thrust::device_vector<int> expected_keys(ascending.begin(), ascending.end());

  const thrust::device_vector<int> expected_values(descending.begin(), descending.end());

  const auto initial_keys   = expected_values;
  const auto initial_values = expected_keys;

  thrust::device_vector<int> keys(n);
  thrust::device_vector<int> values(n);
  thrust::device_vector<int> keys_out(n);
  thrust::device_vector<int> values_out(n);

  auto* k  = keys.data().get();
  auto* v  = values.data().get();
  auto* ko = keys_out.data().get();
  auto* vo = values_out.data().get();

  const cuda::std::less<int> comp{};

  cudaFuncCache initial_config{};
  REQUIRE(cudaSuccess == cudaDeviceGetCacheConfig(&initial_config));

  for (int carveout : {-1, 0, 50, 100})
  {
    CAPTURE(carveout);

    auto property = cuda::execution::shared_memory_carveout(carveout);

    using env_t = cuda::std::execution::env<decltype(property)>;

    const env_t env{property};

    auto check = [&](auto operation, bool copy, bool pairs) {
      for (bool explicit_storage : {false, true})
      {
        CAPTURE(explicit_storage, copy, pairs);

        thrust::copy(initial_keys.begin(), initial_keys.end(), keys.begin());
        thrust::copy(initial_values.begin(), initial_values.end(), values.begin());

        thrust::fill(keys_out.begin(), keys_out.end(), -1);
        thrust::fill(values_out.begin(), values_out.end(), -1);

        if (explicit_storage)
        {
          size_t bytes = 0;

          REQUIRE(cudaSuccess == operation(nullptr, bytes));

          thrust::device_vector<unsigned char> storage(bytes);

          REQUIRE(cudaSuccess == operation(storage.data().get(), bytes));

          REQUIRE(cudaSuccess == cudaDeviceSynchronize());
        }
        else
        {
          REQUIRE(cudaSuccess == operation());
          REQUIRE(cudaSuccess == cudaDeviceSynchronize());
        }

        REQUIRE((copy ? keys_out : keys) == expected_keys);

        if (pairs)
        {
          REQUIRE((copy ? values_out : values) == expected_values);
        }

        if (copy)
        {
          REQUIRE(keys == initial_keys);
          REQUIRE(values == initial_values);
        }
      }
    };

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::SortKeys(storage..., k, n, comp, env);
      },
      false,
      false);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::SortPairs(storage..., k, v, n, comp, env);
      },
      false,
      true);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::StableSortKeys(storage..., k, n, comp, env);
      },
      false,
      false);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::StableSortPairs(storage..., k, v, n, comp, env);
      },
      false,
      true);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::SortKeysCopy(storage..., k, ko, n, comp, env);
      },
      true,
      false);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::SortPairsCopy(storage..., k, v, ko, vo, n, comp, env);
      },
      true,
      true);

    check(
      [&](auto&&... storage) {
        return cub::DeviceMergeSort::StableSortKeysCopy(storage..., k, ko, n, comp, env);
      },
      true,
      false);
  }

  cudaFuncCache final_config{};

  REQUIRE(cudaSuccess == cudaDeviceGetCacheConfig(&final_config));
  REQUIRE(initial_config == final_config);
}

CUB_TEST("DeviceMergeSort rejects invalid shared memory carveout", "[merge_sort][env][carveout]", CUB_SMALL)
{
  thrust::device_vector<int> keys{8, 6, 7, 5, 3, 0, 9};

  for (int carveout : {-2, 101})
  {
    CAPTURE(carveout);

    auto property = cuda::execution::shared_memory_carveout(carveout);

    using env_t = cuda::std::execution::env<decltype(property)>;

    const env_t env{property};

    REQUIRE(
      cudaErrorInvalidValue
      == cub::DeviceMergeSort::SortKeys(keys.data().get(), static_cast<int>(keys.size()), cuda::std::less<int>{}, env));
  }
}

CUB_TEST("DeviceMergeSort preserves stability with shared memory carveout", "[merge_sort][env][carveout]", CUB_SMALL)
{
  constexpr int n      = 8192;
  constexpr int groups = 4;

  std::vector<int> input_keys(n);
  std::vector<int> input_values(n);
  std::vector<int> sorted_keys(n);
  std::vector<int> sorted_values(n);

  for (int i = 0; i < n; ++i)
  {
    input_keys[i]   = i % groups;
    input_values[i] = i;

    sorted_keys[i]   = i / (n / groups);
    sorted_values[i] = (i % (n / groups)) * groups + sorted_keys[i];
  }

  const thrust::device_vector<int> initial_keys(input_keys.begin(), input_keys.end());

  const thrust::device_vector<int> initial_values(input_values.begin(), input_values.end());

  const thrust::device_vector<int> expected_keys(sorted_keys.begin(), sorted_keys.end());

  const thrust::device_vector<int> expected_values(sorted_values.begin(), sorted_values.end());

  const cuda::stream stream{cuda::devices[0]};

  for (int carveout : {0, 100})
  {
    CAPTURE(carveout);

    auto keys   = initial_keys;
    auto values = initial_values;

    using stream_prop_t = cuda::std::execution::prop<cuda::get_stream_t, cuda::stream_ref>;

    auto stream_prop = stream_prop_t{cuda::get_stream_t{}, cuda::stream_ref{stream}};

    auto carveout_prop = cuda::execution::shared_memory_carveout(carveout);

    using env_t = cuda::std::execution::env<decltype(stream_prop), decltype(carveout_prop)>;

    const env_t env{stream_prop, carveout_prop};

    REQUIRE(
      cudaSuccess
      == cub::DeviceMergeSort::StableSortPairs(keys.data().get(), values.data().get(), n, cuda::std::less<int>{}, env));

    stream.sync();

    REQUIRE(keys == expected_keys);
    REQUIRE(values == expected_values);
  }
}

#  if _CCCL_CTK_AT_LEAST(13, 2)

CUB_TEST("DeviceMergeSort propagates shared memory carveout to graph nodes", "[merge_sort][env][carveout]", CUB_SMALL)
{
  constexpr int n = 65536;

  thrust::device_vector<int> keys(n);

  cudaStream_t stream{};
  REQUIRE(cudaSuccess == cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  for (int carveout : {50, 100})
  {
    CAPTURE(carveout);

    using stream_prop_t = cuda::std::execution::prop<cuda::get_stream_t, cuda::stream_ref>;

    auto stream_prop = stream_prop_t{cuda::get_stream_t{}, cuda::stream_ref{stream}};

    auto carveout_prop = cuda::execution::shared_memory_carveout(carveout);

    using env_t = cuda::std::execution::env<decltype(stream_prop), decltype(carveout_prop)>;

    const env_t env{stream_prop, carveout_prop};

    size_t bytes = 0;

    REQUIRE(
      cudaSuccess == cub::DeviceMergeSort::SortKeys(nullptr, bytes, keys.data().get(), n, cuda::std::less<int>{}, env));

    thrust::device_vector<unsigned char> storage(bytes);

    REQUIRE(cudaSuccess == cudaStreamSynchronize(stream));

    cudaGraph_t graph{};

    REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    REQUIRE(cudaSuccess
            == cub::DeviceMergeSort::SortKeys(
              storage.data().get(), bytes, keys.data().get(), n, cuda::std::less<int>{}, env));

    REQUIRE(cudaSuccess == cudaStreamEndCapture(stream, &graph));

    size_t count = 0;

    REQUIRE(cudaSuccess == cudaGraphGetNodes(graph, nullptr, &count));

    std::vector<cudaGraphNode_t> nodes(count);

    REQUIRE(cudaSuccess == cudaGraphGetNodes(graph, nodes.data(), &count));

    int kernel_count = 0;

    for (auto node : nodes)
    {
      cudaGraphNodeType type{};

      REQUIRE(cudaSuccess == cudaGraphNodeGetType(node, &type));

      if (type != cudaGraphNodeTypeKernel)
      {
        continue;
      }

      ++kernel_count;

      cudaKernelNodeAttrValue value{};

      REQUIRE(cudaSuccess
              == cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributePreferredSharedMemoryCarveout, &value));

      REQUIRE(value.sharedMemCarveout == static_cast<unsigned int>(carveout));
    }

    REQUIRE(kernel_count > 0);

    REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
  }

  REQUIRE(cudaSuccess == cudaStreamDestroy(stream));
}

#  endif // _CCCL_CTK_AT_LEAST(13, 2)

#endif // _CCCL_CTK_AT_LEAST(12, 5)
