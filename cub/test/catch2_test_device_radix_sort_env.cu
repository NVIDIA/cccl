// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/double_buffer.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/detail/null_type.cuh> // IWYU pragma: keep
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h>
#include <thrust/memory.h> // IWYU pragma: keep

#include <cuda/devices>
#include <cuda/execution>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda/std/utility>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef>
#include <ostream>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h> // IWYU pragma: keep

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRadixSort::SortPairs, device_radix_sort_pairs);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRadixSort::SortPairsDescending, device_radix_sort_pairs_descending);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRadixSort::SortKeys, device_radix_sort_keys);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRadixSort::SortKeysDescending, device_radix_sort_keys_descending);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

struct custom_key_t
{
  int key;

  __host__ __device__ friend bool operator==(const custom_key_t& a, const custom_key_t& b)
  {
    return a.key == b.key;
  }

  __host__ __device__ friend bool operator!=(const custom_key_t& a, const custom_key_t& b)
  {
    return a.key != b.key;
  }

  friend std::ostream& operator<<(std::ostream& os, const custom_key_t& ck)
  {
    return os << "{" << ck.key << "}";
  }
};

struct custom_pair_key_t
{
  int key;
  int payload;

  __host__ __device__ friend bool operator==(const custom_pair_key_t& a, const custom_pair_key_t& b)
  {
    return a.key == b.key && a.payload == b.payload;
  }

  __host__ __device__ friend bool operator!=(const custom_pair_key_t& a, const custom_pair_key_t& b)
  {
    return !(a == b);
  }

  friend std::ostream& operator<<(std::ostream& os, const custom_pair_key_t& cpk)
  {
    return os << "{" << cpk.key << ", " << cpk.payload << "}";
  }
};

struct keys_decomposer_t
{
  __host__ __device__ auto operator()(custom_key_t& k) const -> ::cuda::std::tuple<int&>
  {
    return {k.key};
  }
};

struct pairs_decomposer_t
{
  __host__ __device__ auto operator()(custom_pair_key_t& k) const -> ::cuda::std::tuple<int&>
  {
    return {k.key};
  }
};

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device radix sort pairs works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            keys_in.data().get(),
            keys_out.data().get(),
            values_in.data().get(),
            values_out.data().get(),
            static_cast<int>(keys_in.size())));

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            keys_in.data().get(),
            keys_out.data().get(),
            values_in.data().get(),
            values_out.data().get(),
            static_cast<int>(keys_in.size())));

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort keys works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            keys_in.data().get(),
            keys_out.data().get(),
            static_cast<int>(keys_in.size()),
            0,
            static_cast<int>(static_cast<int>(sizeof(int) * 8))));

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};

  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("Device radix sort keys descending works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size())));

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};

  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("Device radix sort keys decomposer+bits works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys decomposer works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys DB decomposer works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(
    cudaSuccess == cub::DeviceRadixSort::SortKeys(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort keys DB decomposer+bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort pairs decomposer works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{}));

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs decomposer with bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{},
      0,
      sizeof(int) * 8));

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort keys descending decomposer+bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys descending decomposer works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys descending DB decomposer works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort keys descending DB decomposer+bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort pairs descending decomposer+bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending decomposer works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB decomposer works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const auto& keys   = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(keys == expected_keys);
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB decomposer+bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      d_keys, d_values, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8)));

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const auto& keys   = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(keys == expected_keys);
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB decomposer works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(d_keys, d_values, static_cast<int>(keys_buf0.size()), pairs_decomposer_t{}));

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB decomposer with bits works with default environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), pairs_decomposer_t{}, 0, sizeof(int) * 8));

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(cudaSuccess == cub::DeviceRadixSort::SortPairs(d_keys, d_values, static_cast<int>(keys_buf0.size())));

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  REQUIRE(
    cudaSuccess == cub::DeviceRadixSort::SortPairsDescending(d_keys, d_values, static_cast<int>(keys_buf0.size())));

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort keys DB works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(cudaSuccess == cub::DeviceRadixSort::SortKeys(d_keys, static_cast<int>(keys_buf0.size())));

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
}

CUB_TEST_CASE("Device radix sort keys descending DB works with default environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  REQUIRE(cudaSuccess == cub::DeviceRadixSort::SortKeysDescending(d_keys, static_cast<int>(keys_buf0.size())));

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
}

#endif // TEST_LAUNCH == 0

CUB_TEST("Device radix sort pairs uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  // calculate expected_bytes_allocated - call CUB API directly, not through wrapper
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort pairs descending uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort keys uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      nullptr, expected_bytes_allocated, keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};

  REQUIRE(keys_out == expected_keys);
}

CUB_TEST("Device radix sort keys descending uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      0,
      static_cast<int>(static_cast<int>(sizeof(int) * 8))));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};

  REQUIRE(keys_out == expected_keys);
}

// The env launch wrappers take their arguments by value, so the selector of a DoubleBuffer is not propagated back to
// the host. Find the buffer holding the sorted keys by its content instead.
template <typename KeyT>
int sorted_selector(const c2h::device_vector<KeyT>& keys_buf0, const c2h::device_vector<KeyT>& expected_keys)
{
  return keys_buf0 == expected_keys ? 0 : 1;
}

CUB_TEST("Device radix sort keys decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    keys_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST("Device radix sort keys decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(
    keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}, env);

  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST("Device radix sort keys DB decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            nullptr, expected_bytes_allocated, d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env);

  const c2h::device_vector<custom_key_t> expected_keys{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

CUB_TEST("Device radix sort keys DB decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      static_cast<int>(keys_buf0.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(
    d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<custom_key_t> expected_keys{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

CUB_TEST("Device radix sort pairs decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    pairs_decomposer_t{},
    env);

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort pairs decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    pairs_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort keys descending decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    keys_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST("Device radix sort keys descending decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}, env);

  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST("Device radix sort keys descending DB decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            nullptr, expected_bytes_allocated, d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

CUB_TEST("Device radix sort keys descending DB decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      static_cast<int>(keys_buf0.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

CUB_TEST("Device radix sort pairs descending decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    keys_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort pairs descending decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    keys_decomposer_t{},
    env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("Device radix sort pairs descending DB decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr, expected_bytes_allocated, d_keys, d_values, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(d_keys, d_values, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort pairs descending DB decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      d_values,
      static_cast<int>(keys_buf0.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    d_keys,
    d_values,
    static_cast<int>(keys_buf0.size()),
    keys_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort pairs DB decomposer uses environment", "[radix_sort][device]", CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr, expected_bytes_allocated, d_keys, d_values, static_cast<int>(keys_buf0.size()), pairs_decomposer_t{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(d_keys, d_values, static_cast<int>(keys_buf0.size()), pairs_decomposer_t{}, env);

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  const c2h::device_vector<int> expected_values{1, 2, 0};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort pairs DB decomposer+bits uses environment", "[radix_sort][device]", CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      d_values,
      static_cast<int>(keys_buf0.size()),
      pairs_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8)));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    d_keys,
    d_values,
    static_cast<int>(keys_buf0.size()),
    pairs_decomposer_t{},
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  const c2h::device_vector<int> expected_values{1, 2, 0};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort pairs DB uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            nullptr, expected_bytes_allocated, d_keys, d_values, static_cast<int>(keys_buf0.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    d_keys, d_values, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort pairs descending DB uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            nullptr, expected_bytes_allocated, d_keys, d_values, static_cast<int>(keys_buf0.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    d_keys, d_values, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
  REQUIRE((selector == 0 ? values_buf0 : values_buf1) == expected_values);
}

CUB_TEST("Device radix sort keys DB uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(nullptr, expected_bytes_allocated, d_keys, static_cast<int>(keys_buf0.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(d_keys, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

CUB_TEST("Device radix sort keys descending DB uses environment", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            nullptr, expected_bytes_allocated, d_keys, static_cast<int>(keys_buf0.size())));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    d_keys, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), env);

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const int selector = sorted_selector(keys_buf0, expected_keys);
  REQUIRE((selector == 0 ? keys_buf0 : keys_buf1) == expected_keys);
}

#if TEST_LAUNCH != 1

CUB_TEST_CASE("Device radix sort pairs uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size())));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto env = stdexec::env{stream_ref, expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  custom_stream.sync();

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size())));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto env = stdexec::env{stream_ref, expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_pairs_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    values_in.data().get(),
    values_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  custom_stream.sync();

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort keys uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      nullptr, expected_bytes_allocated, keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size())));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto env = stdexec::env{stream_ref, expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  custom_stream.sync();
  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("Device radix sort keys descending uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      nullptr, expected_bytes_allocated, keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size())));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto env = stdexec::env{stream_ref, expected_allocation_size(expected_bytes_allocated)};

  device_radix_sort_keys_descending(
    keys_in.data().get(),
    keys_out.data().get(),
    static_cast<int>(keys_in.size()),
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  custom_stream.sync();
  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("Device radix sort pairs decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{},
      stream_ref));

  stream.sync();

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), pairs_decomposer_t{}, stream_ref));

  stream.sync();

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort keys decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}, env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys DB decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort keys DB decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeys(
      d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8), env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{0}, {3}, {5}, {6}, {7}, {8}, {9}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort keys descending decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys descending decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out = c2h::device_vector<custom_key_t>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            keys_in.data().get(), keys_out.data().get(), static_cast<int>(keys_in.size()), keys_decomposer_t{}, env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  REQUIRE(keys_out == expected);
}

CUB_TEST_CASE("Device radix sort keys descending DB decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort keys descending DB decomposer+bits uses custom stream",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1 = c2h::device_vector<custom_key_t>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortKeysDescending(
      d_keys, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, 0, static_cast<int>(sizeof(int) * 8), env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected);
}

CUB_TEST_CASE("Device radix sort pairs descending decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_out   = c2h::device_vector<custom_key_t>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      keys_decomposer_t{},
      env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB decomposer uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), keys_decomposer_t{}, env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const auto& keys   = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(keys == expected_keys);
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB decomposer+bits uses custom stream",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
  auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};
  const auto env = stdexec::env{stream_ref};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairsDescending(
      d_keys,
      d_values,
      static_cast<int>(keys_buf0.size()),
      keys_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      env));

  stream.sync();
  const c2h::device_vector<custom_key_t> expected_keys{{9}, {8}, {7}, {6}, {5}, {3}, {0}};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};
  const auto& keys   = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(keys == expected_keys);
  REQUIRE(values == expected_values);
}
CUB_TEST_CASE("Device radix sort pairs decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
  auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
  auto values_in  = c2h::device_vector<int>{0, 1, 2};
  auto values_out = c2h::device_vector<int>(3);

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      keys_in.data().get(),
      keys_out.data().get(),
      values_in.data().get(),
      values_out.data().get(),
      static_cast<int>(keys_in.size()),
      pairs_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      stream_ref));

  stream.sync();

  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys_out == expected_keys);
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB decomposer+bits uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  c2h::device_vector<custom_pair_key_t> keys_buf0{{3, 100}, {1, 200}, {2, 300}};
  c2h::device_vector<custom_pair_key_t> keys_buf1(3);
  c2h::device_vector<int> values_buf0{0, 1, 2};
  c2h::device_vector<int> values_buf1(3);

  cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(
    cudaSuccess
    == cub::DeviceRadixSort::SortPairs(
      d_keys,
      d_values,
      static_cast<int>(keys_buf0.size()),
      pairs_decomposer_t{},
      0,
      static_cast<int>(sizeof(int) * 8),
      stream_ref));

  stream.sync();

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  const c2h::device_vector<custom_pair_key_t> expected_keys{{1, 200}, {2, 300}, {3, 100}};
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  const c2h::device_vector<int> expected_values{1, 2, 0};
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs DB uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairs(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), stream_ref));

  stream.sync();

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const c2h::device_vector<int> expected_values{5, 4, 3, 1, 2, 0, 6};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort pairs descending DB uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1   = c2h::device_vector<int>(7);
  auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
  cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortPairsDescending(
            d_keys, d_values, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), stream_ref));

  stream.sync();

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const c2h::device_vector<int> expected_values{6, 0, 2, 1, 3, 4, 5};

  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
  const auto& values = d_values.selector == 0 ? values_buf0 : values_buf1;
  REQUIRE(values == expected_values);
}

CUB_TEST_CASE("Device radix sort keys DB uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeys(
            d_keys, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), stream_ref));

  stream.sync();

  const c2h::device_vector<int> expected_keys{0, 3, 5, 6, 7, 8, 9};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
}

CUB_TEST_CASE("Device radix sort keys descending DB uses custom stream", "[radix_sort][device]", CUB_SMALL)
{
  auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_buf1 = c2h::device_vector<int>(7);

  cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());

  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref stream_ref{stream};

  REQUIRE(cudaSuccess
          == cub::DeviceRadixSort::SortKeysDescending(
            d_keys, static_cast<int>(keys_buf0.size()), 0, static_cast<int>(sizeof(int) * 8), stream_ref));

  stream.sync();

  const c2h::device_vector<int> expected_keys{9, 8, 7, 6, 5, 3, 0};
  const auto& keys = d_keys.selector == 0 ? keys_buf0 : keys_buf1;
  REQUIRE(keys == expected_keys);
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

// Radix sort does not accept user-provided functors or iterators, so we cannot use the block_size_extracting_op or
// block_size_extracting_constant_iterator approach. Instead, we verify tuning by measuring allocation sizes: different
// block sizes produce different temporary storage requirements, which is an observable side effect of the tuning being
// applied.
template <typename KeyT, typename ValueT, int BlockThreads>
struct tiny_onesweep_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::RadixSortPolicy
  {
    using default_selector_t               = cub::detail::radix_sort::policy_selector_from_types<KeyT, ValueT, int>;
    auto policy                            = default_selector_t{}(cc);
    policy.algorithm                       = cub::RadixSortAlgorithm::onesweep;
    policy.onesweep.threads_per_block      = BlockThreads;
    policy.onesweep.items_per_thread       = 1;
    policy.single_tile.threads_per_block   = BlockThreads;
    policy.single_tile.items_per_thread    = 1;
    policy.downsweep.threads_per_block     = BlockThreads;
    policy.downsweep.items_per_thread      = 1;
    policy.alt_downsweep.threads_per_block = BlockThreads;
    policy.alt_downsweep.items_per_thread  = 1;
    policy.histogram.private_partitions    = 1;
    return policy;
  }
};

template <typename CallableT, typename PolicySelector>
std::size_t measure_allocated_bytes(CallableT&& run, PolicySelector policy_selector)
{
  const cuda::stream_ref stream{cudaStream_t{}};
  size_t bytes_allocated   = 0;
  size_t bytes_deallocated = 0;
  const auto env           = stdexec::env{
    device_memory_resource{stream.get(), &bytes_allocated, &bytes_deallocated},
    stream,
    cuda::execution::tune(policy_selector),
  };
  REQUIRE(cudaSuccess == cuda::std::forward<CallableT>(run)(env));
  stream.sync();
  CHECK(bytes_allocated > 0);
  CHECK(bytes_allocated == bytes_deallocated);
  return bytes_allocated;
}

CUB_TEST_CASE("DeviceRadixSort::SortPairs can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    return cub::DeviceRadixSort::SortPairs(
      data.data().get(),
      data.data().get(),
      data.data().get(),
      data.data().get(),
      static_cast<int>(data.size()),
      0,
      32,
      env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairs DoubleBuffer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    cub::DoubleBuffer<int> double_buf(data.data().get(), data.data().get());
    return cub::DeviceRadixSort::SortPairs(double_buf, double_buf, static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    return cub::DeviceRadixSort::SortPairsDescending(
      data.data().get(),
      data.data().get(),
      data.data().get(),
      data.data().get(),
      static_cast<int>(data.size()),
      0,
      32,
      env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending DoubleBuffer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    cub::DoubleBuffer<int> double_buf(data.data().get(), data.data().get());
    return cub::DeviceRadixSort::SortPairsDescending(double_buf, double_buf, static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeys can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    return cub::DeviceRadixSort::SortKeys(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeys DoubleBuffer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    cub::DoubleBuffer<int> double_buf(data.data().get(), data.data().get());
    return cub::DeviceRadixSort::SortKeys(double_buf, static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    return cub::DeviceRadixSort::SortKeysDescending(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending DoubleBuffer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<int>(10'000); // must be larger than the single tile path
    cub::DoubleBuffer<int> double_buf(data.data().get(), data.data().get());
    return cub::DeviceRadixSort::SortKeysDescending(double_buf, static_cast<int>(data.size()), 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

// decomposer variants: keys

CUB_TEST_CASE("DeviceRadixSort::SortKeys decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<custom_key_t>(10'000);
    return cub::DeviceRadixSort::SortKeys(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), keys_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeys decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<custom_key_t>(10'000);
    return cub::DeviceRadixSort::SortKeys(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), keys_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeys DB decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto buf0 = c2h::device_vector<custom_key_t>(10'000);
    auto buf1 = c2h::device_vector<custom_key_t>(10'000);
    cub::DoubleBuffer<custom_key_t> d_keys(buf0.data().get(), buf1.data().get());
    return cub::DeviceRadixSort::SortKeys(d_keys, static_cast<int>(buf0.size()), keys_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeys DB decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto buf0 = c2h::device_vector<custom_key_t>(10'000);
    auto buf1 = c2h::device_vector<custom_key_t>(10'000);
    cub::DoubleBuffer<custom_key_t> d_keys(buf0.data().get(), buf1.data().get());
    return cub::DeviceRadixSort::SortKeys(d_keys, static_cast<int>(buf0.size()), keys_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

// decomposer variants: keys descending

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<custom_key_t>(10'000);
    return cub::DeviceRadixSort::SortKeysDescending(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), keys_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto data = c2h::device_vector<custom_key_t>(10'000);
    return cub::DeviceRadixSort::SortKeysDescending(
      data.data().get(), data.data().get(), static_cast<int>(data.size()), keys_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending DB decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto buf0 = c2h::device_vector<custom_key_t>(10'000);
    auto buf1 = c2h::device_vector<custom_key_t>(10'000);
    cub::DoubleBuffer<custom_key_t> d_keys(buf0.data().get(), buf1.data().get());
    return cub::DeviceRadixSort::SortKeysDescending(d_keys, static_cast<int>(buf0.size()), keys_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortKeysDescending DB decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto buf0 = c2h::device_vector<custom_key_t>(10'000);
    auto buf1 = c2h::device_vector<custom_key_t>(10'000);
    cub::DoubleBuffer<custom_key_t> d_keys(buf0.data().get(), buf1.data().get());
    return cub::DeviceRadixSort::SortKeysDescending(
      d_keys, static_cast<int>(buf0.size()), keys_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, cub::NullType, 128>{});
  CHECK(bytes32 != bytes128);
}

// decomposer variants: pairs

CUB_TEST_CASE("DeviceRadixSort::SortPairs decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto kbuf0 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto kbuf1 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vbuf0 = c2h::device_vector<int>(10'000);
    auto vbuf1 = c2h::device_vector<int>(10'000);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(kbuf0.data().get(), kbuf1.data().get());
    cub::DoubleBuffer<int> d_values(vbuf0.data().get(), vbuf1.data().get());
    return cub::DeviceRadixSort::SortPairs(
      d_keys, d_values, static_cast<int>(kbuf0.size()), pairs_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairs decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto keys = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vals = c2h::device_vector<int>(10'000);
    return cub::DeviceRadixSort::SortPairs(
      keys.data().get(),
      keys.data().get(),
      vals.data().get(),
      vals.data().get(),
      static_cast<int>(keys.size()),
      pairs_decomposer_t{},
      env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairs DB decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto kbuf0 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto kbuf1 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vbuf0 = c2h::device_vector<int>(10'000);
    auto vbuf1 = c2h::device_vector<int>(10'000);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(kbuf0.data().get(), kbuf1.data().get());
    cub::DoubleBuffer<int> d_values(vbuf0.data().get(), vbuf1.data().get());
    return cub::DeviceRadixSort::SortPairs(d_keys, d_values, static_cast<int>(kbuf0.size()), pairs_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairs DB decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto kbuf0 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto kbuf1 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vbuf0 = c2h::device_vector<int>(10'000);
    auto vbuf1 = c2h::device_vector<int>(10'000);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(kbuf0.data().get(), kbuf1.data().get());
    cub::DoubleBuffer<int> d_values(vbuf0.data().get(), vbuf1.data().get());
    return cub::DeviceRadixSort::SortPairs(
      d_keys, d_values, static_cast<int>(kbuf0.size()), pairs_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

// decomposer variants: pairs descending

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto keys = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vals = c2h::device_vector<int>(10'000);
    return cub::DeviceRadixSort::SortPairsDescending(
      keys.data().get(),
      keys.data().get(),
      vals.data().get(),
      vals.data().get(),
      static_cast<int>(keys.size()),
      pairs_decomposer_t{},
      0,
      32,
      env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto keys = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vals = c2h::device_vector<int>(10'000);
    return cub::DeviceRadixSort::SortPairsDescending(
      keys.data().get(),
      keys.data().get(),
      vals.data().get(),
      vals.data().get(),
      static_cast<int>(keys.size()),
      pairs_decomposer_t{},
      env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending DB decomposer can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto kbuf0 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto kbuf1 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vbuf0 = c2h::device_vector<int>(10'000);
    auto vbuf1 = c2h::device_vector<int>(10'000);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(kbuf0.data().get(), kbuf1.data().get());
    cub::DoubleBuffer<int> d_values(vbuf0.data().get(), vbuf1.data().get());
    return cub::DeviceRadixSort::SortPairsDescending(
      d_keys, d_values, static_cast<int>(kbuf0.size()), pairs_decomposer_t{}, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("DeviceRadixSort::SortPairsDescending DB decomposer+bits can be tuned", "[radix_sort][device]", CUB_SMALL)
{
  const auto l = [&](auto env) {
    auto kbuf0 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto kbuf1 = c2h::device_vector<custom_pair_key_t>(10'000);
    auto vbuf0 = c2h::device_vector<int>(10'000);
    auto vbuf1 = c2h::device_vector<int>(10'000);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(kbuf0.data().get(), kbuf1.data().get());
    cub::DoubleBuffer<int> d_values(vbuf0.data().get(), vbuf1.data().get());
    return cub::DeviceRadixSort::SortPairsDescending(
      d_keys, d_values, static_cast<int>(kbuf0.size()), pairs_decomposer_t{}, 0, 32, env);
  };

  const auto bytes32  = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 32>{});
  const auto bytes128 = measure_allocated_bytes(l, tiny_onesweep_policy_selector<int, int, 128>{});
  CHECK(bytes32 != bytes128);
}

// The two-phase overloads take the same environment as the single-phase ones but never allocate, so they do not go
// through the launch wrappers and would run identically in every TEST_LAUNCH variant. Test them with host launch only.

template <class TwoPhaseFn>
void test_two_phase_env_kinds(TwoPhaseFn two_phase)
{
  const cuda::stream stream = c2h::make_current_device_stream();
  const cuda::stream_ref default_stream{cudaStream_t{}};

  size_t expected_temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, expected_temp_storage_bytes, stdexec::env<>{}));

  const auto run = [&](const auto& env, cuda::stream_ref expected_stream) {
    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes, env));
    REQUIRE(temp_storage_bytes == expected_temp_storage_bytes);

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    {
      // fails if a kernel is launched on another stream
      const stream_scope scope{expected_stream.get()};
      REQUIRE(cudaSuccess == two_phase(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes, env));
    }
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    expected_stream.sync();
  };

  SECTION("default environment")
  {
    run(stdexec::env<>{}, default_stream);
  }

  SECTION("cudaStream_t")
  {
    run(stream.get(), cuda::stream_ref{stream});
  }

  SECTION("cuda::stream")
  {
    run(stream, cuda::stream_ref{stream});
  }

  SECTION("cuda::stream_ref")
  {
    run(cuda::stream_ref{stream}, cuda::stream_ref{stream});
  }

  SECTION("environment with stream")
  {
    run(stdexec::env{cuda::stream_ref{stream}}, cuda::stream_ref{stream});
  }

  SECTION("cuda::execution::gpu")
  {
    run(cuda::execution::gpu, default_stream);
  }

  SECTION("cuda::execution::gpu with stream")
  {
    run(cuda::execution::gpu.with(cuda::get_stream, cuda::stream_ref{stream}), cuda::stream_ref{stream});
  }
}

CUB_TEST_CASE("Device radix sort keys works with user provided memory and environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  constexpr int end_bit = static_cast<int>(sizeof(int) * 8);

  SECTION("pointer")
  {
    auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        d_temp_storage, temp_storage_bytes, keys_in.data().get(), keys_out.data().get(), 7, 0, end_bit, env);
    });
    REQUIRE(keys_out == c2h::device_vector<int>{0, 3, 5, 6, 7, 8, 9});
  }

  SECTION("DoubleBuffer")
  {
    auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_keys, 7, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1) == c2h::device_vector<int>{0, 3, 5, 6, 7, 8, 9});
  }

  SECTION("decomposer")
  {
    auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out = c2h::device_vector<custom_key_t>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        d_temp_storage, temp_storage_bytes, keys_in.data().get(), keys_out.data().get(), 7, keys_decomposer_t{}, env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{0}, {3}, {5}, {6}, {7}, {8}, {9}});
  }

  SECTION("decomposer+bits")
  {
    auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out = c2h::device_vector<custom_key_t>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        7,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{0}, {3}, {5}, {6}, {7}, {8}, {9}});
  }

  SECTION("DoubleBuffer decomposer")
  {
    auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1 = c2h::device_vector<custom_key_t>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_keys, 7, keys_decomposer_t{}, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{0}, {3}, {5}, {6}, {7}, {8}, {9}});
  }

  SECTION("DoubleBuffer decomposer+bits")
  {
    auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1 = c2h::device_vector<custom_key_t>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        d_temp_storage, temp_storage_bytes, d_keys, 7, keys_decomposer_t{}, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{0}, {3}, {5}, {6}, {7}, {8}, {9}});
  }
}

CUB_TEST_CASE("Device radix sort keys descending works with user provided memory and environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  constexpr int end_bit = static_cast<int>(sizeof(int) * 8);

  SECTION("pointer")
  {
    auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        d_temp_storage, temp_storage_bytes, keys_in.data().get(), keys_out.data().get(), 7, 0, end_bit, env);
    });
    REQUIRE(keys_out == c2h::device_vector<int>{9, 8, 7, 6, 5, 3, 0});
  }

  SECTION("DoubleBuffer")
  {
    auto keys_buf0 = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(d_temp_storage, temp_storage_bytes, d_keys, 7, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1) == c2h::device_vector<int>{9, 8, 7, 6, 5, 3, 0});
  }

  SECTION("decomposer")
  {
    auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out = c2h::device_vector<custom_key_t>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        d_temp_storage, temp_storage_bytes, keys_in.data().get(), keys_out.data().get(), 7, keys_decomposer_t{}, env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
  }

  SECTION("decomposer+bits")
  {
    auto keys_in  = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out = c2h::device_vector<custom_key_t>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        7,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
  }

  SECTION("DoubleBuffer decomposer")
  {
    auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1 = c2h::device_vector<custom_key_t>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        d_temp_storage, temp_storage_bytes, d_keys, 7, keys_decomposer_t{}, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
  }

  SECTION("DoubleBuffer decomposer+bits")
  {
    auto keys_buf0 = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1 = c2h::device_vector<custom_key_t>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        d_temp_storage, temp_storage_bytes, d_keys, 7, keys_decomposer_t{}, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
  }
}

CUB_TEST_CASE("Device radix sort pairs works with user provided memory and environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  constexpr int end_bit = static_cast<int>(sizeof(int) * 8);

  SECTION("pointer")
  {
    auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_out   = c2h::device_vector<int>(7);
    auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        7,
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<int>{0, 3, 5, 6, 7, 8, 9});
    REQUIRE(values_out == c2h::device_vector<int>{5, 4, 3, 1, 2, 0, 6});
  }

  SECTION("DoubleBuffer")
  {
    auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_buf1   = c2h::device_vector<int>(7);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, d_keys, d_values, 7, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1) == c2h::device_vector<int>{0, 3, 5, 6, 7, 8, 9});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{5, 4, 3, 1, 2, 0, 6});
  }

  SECTION("decomposer")
  {
    auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
    auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
    auto values_in  = c2h::device_vector<int>{0, 1, 2};
    auto values_out = c2h::device_vector<int>(3);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        3,
        pairs_decomposer_t{},
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_pair_key_t>{{1, 200}, {2, 300}, {3, 100}});
    REQUIRE(values_out == c2h::device_vector<int>{1, 2, 0});
  }

  SECTION("decomposer+bits")
  {
    auto keys_in    = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
    auto keys_out   = c2h::device_vector<custom_pair_key_t>(3);
    auto values_in  = c2h::device_vector<int>{0, 1, 2};
    auto values_out = c2h::device_vector<int>(3);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        3,
        pairs_decomposer_t{},
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_pair_key_t>{{1, 200}, {2, 300}, {3, 100}});
    REQUIRE(values_out == c2h::device_vector<int>{1, 2, 0});
  }

  SECTION("DoubleBuffer decomposer")
  {
    auto keys_buf0   = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
    auto keys_buf1   = c2h::device_vector<custom_pair_key_t>(3);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2};
    auto values_buf1 = c2h::device_vector<int>(3);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        d_temp_storage, temp_storage_bytes, d_keys, d_values, 3, pairs_decomposer_t{}, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_pair_key_t>{{1, 200}, {2, 300}, {3, 100}});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{1, 2, 0});
  }

  SECTION("DoubleBuffer decomposer+bits")
  {
    auto keys_buf0   = c2h::device_vector<custom_pair_key_t>{{3, 100}, {1, 200}, {2, 300}};
    auto keys_buf1   = c2h::device_vector<custom_pair_key_t>(3);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2};
    auto values_buf1 = c2h::device_vector<int>(3);
    cub::DoubleBuffer<custom_pair_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        d_temp_storage, temp_storage_bytes, d_keys, d_values, 3, pairs_decomposer_t{}, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_pair_key_t>{{1, 200}, {2, 300}, {3, 100}});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{1, 2, 0});
  }
}

CUB_TEST_CASE("Device radix sort pairs descending works with user provided memory and environment",
              "[radix_sort][device]",
              CUB_SMALL)
{
  constexpr int end_bit = static_cast<int>(sizeof(int) * 8);

  SECTION("pointer")
  {
    auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_out   = c2h::device_vector<int>(7);
    auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        7,
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<int>{9, 8, 7, 6, 5, 3, 0});
    REQUIRE(values_out == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }

  SECTION("DoubleBuffer")
  {
    auto keys_buf0   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
    auto keys_buf1   = c2h::device_vector<int>(7);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<int> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage, temp_storage_bytes, d_keys, d_values, 7, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1) == c2h::device_vector<int>{9, 8, 7, 6, 5, 3, 0});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }

  SECTION("decomposer")
  {
    auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out   = c2h::device_vector<custom_key_t>(7);
    auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        7,
        keys_decomposer_t{},
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
    REQUIRE(values_out == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }

  SECTION("decomposer+bits")
  {
    auto keys_in    = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_out   = c2h::device_vector<custom_key_t>(7);
    auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_out = c2h::device_vector<int>(7);
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage,
        temp_storage_bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        7,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
    REQUIRE(keys_out == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
    REQUIRE(values_out == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }

  SECTION("DoubleBuffer decomposer")
  {
    auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage, temp_storage_bytes, d_keys, d_values, 7, keys_decomposer_t{}, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }

  SECTION("DoubleBuffer decomposer+bits")
  {
    auto keys_buf0   = c2h::device_vector<custom_key_t>{{8}, {6}, {7}, {5}, {3}, {0}, {9}};
    auto keys_buf1   = c2h::device_vector<custom_key_t>(7);
    auto values_buf0 = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
    auto values_buf1 = c2h::device_vector<int>(7);
    cub::DoubleBuffer<custom_key_t> d_keys(keys_buf0.data().get(), keys_buf1.data().get());
    cub::DoubleBuffer<int> d_values(values_buf0.data().get(), values_buf1.data().get());
    test_two_phase_env_kinds([&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        d_temp_storage, temp_storage_bytes, d_keys, d_values, 7, keys_decomposer_t{}, 0, end_bit, env);
    });
    REQUIRE((d_keys.selector == 0 ? keys_buf0 : keys_buf1)
            == c2h::device_vector<custom_key_t>{{9}, {8}, {7}, {6}, {5}, {3}, {0}});
    REQUIRE((d_values.selector == 0 ? values_buf0 : values_buf1) == c2h::device_vector<int>{6, 0, 2, 1, 3, 4, 5});
  }
}

// callers of the former `cudaStream_t stream = nullptr` parameter may pass nullptr or 0 explicitly
CUB_TEST_CASE("Device radix sort keys two-phase overload accepts null stream arguments",
              "[radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);

  const auto sort_keys_on = [&](const auto& stream) {
    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess
            == cub::DeviceRadixSort::SortKeys(
              nullptr, temp_storage_bytes, keys_in.data().get(), keys_out.data().get(), 7, 0, 32, stream));

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    {
      const stream_scope scope{cudaStream_t{}};
      REQUIRE(
        cudaSuccess
        == cub::DeviceRadixSort::SortKeys(
          thrust::raw_pointer_cast(temp_storage.data()),
          temp_storage_bytes,
          keys_in.data().get(),
          keys_out.data().get(),
          7,
          0,
          32,
          stream));
    }
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  };

  SECTION("nullptr")
  {
    sort_keys_on(nullptr);
  }

  SECTION("literal 0")
  {
    sort_keys_on(0);
  }

  REQUIRE(keys_out == c2h::device_vector<int>{0, 3, 5, 6, 7, 8, 9});
}

// The two-phase overloads take the tuning from the same environment as the single-phase ones. Since radix sort cannot
// observe the block size on the device (see above), check that two tunings lead to different temporary storage
// requirements, and that each sort runs with exactly the storage requested for its tuning.
template <class ValueT, class TwoPhaseFn>
void test_two_phase_tuning(TwoPhaseFn two_phase)
{
  const auto run = [&](auto policy_selector) {
    const auto env            = cuda::execution::tune(policy_selector);
    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes, env));

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    REQUIRE(cudaSuccess == two_phase(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes, env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    return temp_storage_bytes;
  };

  const auto bytes32  = run(tiny_onesweep_policy_selector<int, ValueT, 32>{});
  const auto bytes128 = run(tiny_onesweep_policy_selector<int, ValueT, 128>{});
  CHECK(bytes32 != bytes128);
}

CUB_TEST_CASE("Device radix sort can be tuned with user provided memory", "[radix_sort][device]", CUB_SMALL)
{
  constexpr int num_items = 10'000; // must be larger than the single tile path
  constexpr int end_bit   = static_cast<int>(sizeof(int) * 8);

  auto keys_in    = c2h::device_vector<int>(num_items);
  auto keys_out   = c2h::device_vector<int>(num_items);
  auto values_in  = c2h::device_vector<int>(num_items);
  auto values_out = c2h::device_vector<int>(num_items);
  cub::DoubleBuffer<int> d_keys(keys_in.data().get(), keys_out.data().get());
  cub::DoubleBuffer<int> d_values(values_in.data().get(), values_out.data().get());

  auto custom_keys_in  = c2h::device_vector<custom_key_t>(num_items);
  auto custom_keys_out = c2h::device_vector<custom_key_t>(num_items);
  cub::DoubleBuffer<custom_key_t> d_custom_keys(custom_keys_in.data().get(), custom_keys_out.data().get());

  SECTION("SortKeys")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        tmp, bytes, keys_in.data().get(), keys_out.data().get(), num_items, 0, end_bit, env);
    });
  }
  SECTION("SortKeys DoubleBuffer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(tmp, bytes, d_keys, num_items, 0, end_bit, env);
    });
  }
  SECTION("SortKeys decomposer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        tmp, bytes, custom_keys_in.data().get(), custom_keys_out.data().get(), num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortKeys decomposer+bits")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        num_items,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortKeys DoubleBuffer decomposer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(tmp, bytes, d_custom_keys, num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortKeys DoubleBuffer decomposer+bits")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeys(tmp, bytes, d_custom_keys, num_items, keys_decomposer_t{}, 0, end_bit, env);
    });
  }
  SECTION("SortKeysDescending")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        tmp, bytes, keys_in.data().get(), keys_out.data().get(), num_items, 0, end_bit, env);
    });
  }
  SECTION("SortKeysDescending DoubleBuffer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(tmp, bytes, d_keys, num_items, 0, end_bit, env);
    });
  }
  SECTION("SortKeysDescending decomposer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        tmp, bytes, custom_keys_in.data().get(), custom_keys_out.data().get(), num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortKeysDescending decomposer+bits")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        num_items,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortKeysDescending DoubleBuffer decomposer")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(tmp, bytes, d_custom_keys, num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortKeysDescending DoubleBuffer decomposer+bits")
  {
    test_two_phase_tuning<cub::NullType>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortKeysDescending(
        tmp, bytes, d_custom_keys, num_items, keys_decomposer_t{}, 0, end_bit, env);
    });
  }
  SECTION("SortPairs")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        tmp,
        bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortPairs DoubleBuffer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(tmp, bytes, d_keys, d_values, num_items, 0, end_bit, env);
    });
  }
  SECTION("SortPairs decomposer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        keys_decomposer_t{},
        env);
    });
  }
  SECTION("SortPairs decomposer+bits")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortPairs DoubleBuffer decomposer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(tmp, bytes, d_custom_keys, d_values, num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortPairs DoubleBuffer decomposer+bits")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairs(
        tmp, bytes, d_custom_keys, d_values, num_items, keys_decomposer_t{}, 0, end_bit, env);
    });
  }
  SECTION("SortPairsDescending")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        tmp,
        bytes,
        keys_in.data().get(),
        keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortPairsDescending DoubleBuffer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(tmp, bytes, d_keys, d_values, num_items, 0, end_bit, env);
    });
  }
  SECTION("SortPairsDescending decomposer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        keys_decomposer_t{},
        env);
    });
  }
  SECTION("SortPairsDescending decomposer+bits")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        tmp,
        bytes,
        custom_keys_in.data().get(),
        custom_keys_out.data().get(),
        values_in.data().get(),
        values_out.data().get(),
        num_items,
        keys_decomposer_t{},
        0,
        end_bit,
        env);
    });
  }
  SECTION("SortPairsDescending DoubleBuffer decomposer")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        tmp, bytes, d_custom_keys, d_values, num_items, keys_decomposer_t{}, env);
    });
  }
  SECTION("SortPairsDescending DoubleBuffer decomposer+bits")
  {
    test_two_phase_tuning<int>([&](void* tmp, size_t& bytes, const auto& env) {
      return cub::DeviceRadixSort::SortPairsDescending(
        tmp, bytes, d_custom_keys, d_values, num_items, keys_decomposer_t{}, 0, end_bit, env);
    });
  }
}

#endif // TEST_LAUNCH == 0

#if TEST_LAUNCH != 1

// the radix sort has no user-provided operator that could be used to observe the block size, except for a decomposer
using block_size_extracting_decomposer_t = block_size_extracting_op<keys_decomposer_t>;

template <int BlockThreads>
struct block_size_policy_transformer
{
  _CCCL_API constexpr auto operator()(cuda::compute_capability, cub::RadixSortPolicy policy) const
    -> cub::RadixSortPolicy
  {
    policy.algorithm                       = cub::RadixSortAlgorithm::onesweep;
    policy.histogram.threads_per_block     = BlockThreads;
    policy.histogram.private_partitions    = 1;
    policy.exclusive_sum.threads_per_block = BlockThreads;
    policy.onesweep.threads_per_block      = BlockThreads;
    policy.onesweep.items_per_thread       = 1;
    policy.single_tile.threads_per_block   = BlockThreads;
    policy.single_tile.items_per_thread    = 1;
    policy.downsweep.threads_per_block     = BlockThreads;
    policy.downsweep.items_per_thread      = 1;
    policy.alt_downsweep.threads_per_block = BlockThreads;
    policy.alt_downsweep.items_per_thread  = 1;
    return policy;
  }
};

CUB_TEST_CASE("DeviceRadixSort::SortKeys tuning can be modified", "[radix_sort][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  constexpr int num_items                  = 10'000; // must be larger than the single tile path

  auto keys_in      = c2h::device_vector<custom_key_t>(num_items);
  auto keys_out     = c2h::device_vector<custom_key_t>(num_items, thrust::no_init);
  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);

  const block_size_extracting_decomposer_t decomposer{thrust::raw_pointer_cast(d_block_size.data())};

  {
    device_radix_sort_keys(
      keys_in.data().get(),
      keys_out.data().get(),
      num_items,
      decomposer,
      0,
      static_cast<int>(sizeof(int) * 8),
      stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(block_size_policy_transformer<target_block_size>{});

  device_radix_sort_keys(
    keys_in.data().get(), keys_out.data().get(), num_items, decomposer, 0, static_cast<int>(sizeof(int) * 8), env);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test RadixSortPolicy properties", "[radix_sort][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortHistogramPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortHistogramPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortExclusiveSumPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortExclusiveSumPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortOnesweepPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortOnesweepPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortDownsweepPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortDownsweepPolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::RadixSortUpsweepPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RadixSortUpsweepPolicy>);

  // aggregate init
  constexpr auto p1_histogram     = cub::RadixSortHistogramPolicy{256, 8, 1, 8};
  constexpr auto p1_exclusive_sum = cub::RadixSortExclusiveSumPolicy{256, 8};
  constexpr auto p1_onesweep      = cub::RadixSortOnesweepPolicy{
    256, 21, cub::RADIX_SORT_STORE_DIRECT, cub::RADIX_RANK_MATCH_EARLY_COUNTS_ANY, cub::BLOCK_SCAN_WARP_SCANS, 1, 8};
  constexpr auto p1_scan = cub::ScanPolicy{
    cub::ScanAlgorithm::lookback,
    cub::ScanLookbackPolicy{
      512,
      23,
      cub::BLOCK_LOAD_WARP_TRANSPOSE,
      cub::LOAD_DEFAULT,
      cub::BLOCK_STORE_WARP_TRANSPOSE,
      cub::BLOCK_SCAN_RAKING_MEMOIZE,
      cub::LookbackDelayPolicy{}},
    {}};
  constexpr auto p1_downsweep = cub::RadixSortDownsweepPolicy{
    256, 25, cub::BLOCK_LOAD_TRANSPOSE, cub::LOAD_DEFAULT, cub::RADIX_RANK_MATCH, cub::BLOCK_SCAN_WARP_SCANS, 7};
  constexpr auto p1_alt_downsweep = cub::RadixSortDownsweepPolicy{
    192, 39, cub::BLOCK_LOAD_TRANSPOSE, cub::LOAD_DEFAULT, cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 6};
  constexpr auto p1_upsweep     = cub::RadixSortUpsweepPolicy{256, 25, cub::LOAD_DEFAULT, 7};
  constexpr auto p1_alt_upsweep = cub::RadixSortUpsweepPolicy{192, 39, cub::LOAD_DEFAULT, 6};
  constexpr auto p1_single_tile = cub::RadixSortDownsweepPolicy{
    256, 19, cub::BLOCK_LOAD_DIRECT, cub::LOAD_LDG, cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 6};
  constexpr auto p1 = cub::RadixSortPolicy{
    cub::RadixSortAlgorithm::onesweep,
    p1_histogram,
    p1_exclusive_sum,
    p1_onesweep,
    p1_scan,
    p1_downsweep,
    p1_alt_downsweep,
    p1_upsweep,
    p1_alt_upsweep,
    p1_single_tile};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_histogram = cub::RadixSortHistogramPolicy{
    .threads_per_block = 256, .items_per_thread = 8, .private_partitions = 1, .radix_bits = 8};
  constexpr auto p2_exclusive_sum = cub::RadixSortExclusiveSumPolicy{.threads_per_block = 256, .radix_bits = 8};
  constexpr auto p2_onesweep      = cub::RadixSortOnesweepPolicy{
    .threads_per_block       = 256,
    .items_per_thread        = 21,
    .store_algorithm         = cub::RADIX_SORT_STORE_DIRECT,
    .rank_algorithm          = cub::RADIX_RANK_MATCH_EARLY_COUNTS_ANY,
    .scan_algorithm          = cub::BLOCK_SCAN_WARP_SCANS,
    .rank_private_partitions = 1,
    .radix_bits              = 8};
  constexpr auto p2_scan = cub::ScanPolicy{
    .algorithm = cub::ScanAlgorithm::lookback,
    .lookback =
      cub::ScanLookbackPolicy{
        .threads_per_block = 512,
        .items_per_thread  = 23,
        .load_algorithm    = cub::BLOCK_LOAD_WARP_TRANSPOSE,
        .load_modifier     = cub::LOAD_DEFAULT,
        .store_algorithm   = cub::BLOCK_STORE_WARP_TRANSPOSE,
        .scan_algorithm    = cub::BLOCK_SCAN_RAKING_MEMOIZE,
        .lookback_delay    = cub::LookbackDelayPolicy{}},
    .lookahead = cub::ScanLookaheadPolicy{}};
  constexpr auto p2_downsweep = cub::RadixSortDownsweepPolicy{
    .threads_per_block = 256,
    .items_per_thread  = 25,
    .load_algorithm    = cub::BLOCK_LOAD_TRANSPOSE,
    .load_modifier     = cub::LOAD_DEFAULT,
    .rank_algorithm    = cub::RADIX_RANK_MATCH,
    .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
    .radix_bits        = 7};
  constexpr auto p2_alt_downsweep = cub::RadixSortDownsweepPolicy{
    .threads_per_block = 192,
    .items_per_thread  = 39,
    .load_algorithm    = cub::BLOCK_LOAD_TRANSPOSE,
    .load_modifier     = cub::LOAD_DEFAULT,
    .rank_algorithm    = cub::RADIX_RANK_MEMOIZE,
    .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
    .radix_bits        = 6};
  constexpr auto p2_upsweep = cub::RadixSortUpsweepPolicy{
    .threads_per_block = 256, .items_per_thread = 25, .load_modifier = cub::LOAD_DEFAULT, .radix_bits = 7};
  constexpr auto p2_alt_upsweep = cub::RadixSortUpsweepPolicy{
    .threads_per_block = 192, .items_per_thread = 39, .load_modifier = cub::LOAD_DEFAULT, .radix_bits = 6};
  constexpr auto p2_single_tile = cub::RadixSortDownsweepPolicy{
    .threads_per_block = 256,
    .items_per_thread  = 19,
    .load_algorithm    = cub::BLOCK_LOAD_DIRECT,
    .load_modifier     = cub::LOAD_LDG,
    .rank_algorithm    = cub::RADIX_RANK_MEMOIZE,
    .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
    .radix_bits        = 6};
  constexpr auto p2 = cub::RadixSortPolicy{
    .algorithm     = cub::RadixSortAlgorithm::onesweep,
    .histogram     = p2_histogram,
    .exclusive_sum = p2_exclusive_sum,
    .onesweep      = p2_onesweep,
    .scan          = p2_scan,
    .downsweep     = p2_downsweep,
    .alt_downsweep = p2_alt_downsweep,
    .upsweep       = p2_upsweep,
    .alt_upsweep   = p2_alt_upsweep,
    .single_tile   = p2_single_tile};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_histogram     = p1_histogram;
  constexpr auto p2_exclusive_sum = p1_exclusive_sum;
  constexpr auto p2_onesweep      = p1_onesweep;
  constexpr auto p2_scan          = p1_scan;
  constexpr auto p2_downsweep     = p1_downsweep;
  constexpr auto p2_alt_downsweep = p1_alt_downsweep;
  constexpr auto p2_upsweep       = p1_upsweep;
  constexpr auto p2_alt_upsweep   = p1_alt_upsweep;
  constexpr auto p2_single_tile   = p1_single_tile;
  constexpr auto p2               = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_histogram == p2_histogram);
  STATIC_REQUIRE_FALSE(p1_histogram != p2_histogram);

  STATIC_REQUIRE(p1_exclusive_sum == p2_exclusive_sum);
  STATIC_REQUIRE_FALSE(p1_exclusive_sum != p2_exclusive_sum);

  STATIC_REQUIRE(p1_onesweep == p2_onesweep);
  STATIC_REQUIRE_FALSE(p1_onesweep != p2_onesweep);

  STATIC_REQUIRE(p1_scan == p2_scan);
  STATIC_REQUIRE_FALSE(p1_scan != p2_scan);

  STATIC_REQUIRE(p1_downsweep == p2_downsweep);
  STATIC_REQUIRE_FALSE(p1_downsweep != p2_downsweep);

  STATIC_REQUIRE(p1_alt_downsweep == p2_alt_downsweep);
  STATIC_REQUIRE_FALSE(p1_alt_downsweep != p2_alt_downsweep);

  STATIC_REQUIRE(p1_upsweep == p2_upsweep);
  STATIC_REQUIRE_FALSE(p1_upsweep != p2_upsweep);

  STATIC_REQUIRE(p1_alt_upsweep == p2_alt_upsweep);
  STATIC_REQUIRE_FALSE(p1_alt_upsweep != p2_alt_upsweep);

  STATIC_REQUIRE(p1_single_tile == p2_single_tile);
  STATIC_REQUIRE_FALSE(p1_single_tile != p2_single_tile);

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
  REQUIRE(to_string(p1_histogram)
          == "RadixSortHistogramPolicy { .threads_per_block = 256, .items_per_thread = 8"
             ", .private_partitions = 1, .radix_bits = 8 }");
  REQUIRE(to_string(p1_exclusive_sum) == "RadixSortExclusiveSumPolicy { .threads_per_block = 256, .radix_bits = 8 }");
  REQUIRE(to_string(p1_onesweep)
          == "RadixSortOnesweepPolicy { .threads_per_block = 256, .items_per_thread = 21"
             ", .store_algorithm = RADIX_SORT_STORE_DIRECT"
             ", .rank_algorithm = RADIX_RANK_MATCH_EARLY_COUNTS_ANY"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS, .rank_private_partitions = 1, .radix_bits = 8 }");
  REQUIRE(to_string(p1_downsweep)
          == "RadixSortDownsweepPolicy { .threads_per_block = 256, .items_per_thread = 25"
             ", .load_algorithm = BLOCK_LOAD_TRANSPOSE, .load_modifier = LOAD_DEFAULT"
             ", .rank_algorithm = RADIX_RANK_MATCH, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .radix_bits = 7 }");
  REQUIRE(to_string(p1_alt_downsweep)
          == "RadixSortDownsweepPolicy { .threads_per_block = 192, .items_per_thread = 39"
             ", .load_algorithm = BLOCK_LOAD_TRANSPOSE, .load_modifier = LOAD_DEFAULT"
             ", .rank_algorithm = RADIX_RANK_MEMOIZE, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .radix_bits = 6 }");
  REQUIRE(to_string(p1_upsweep)
          == "RadixSortUpsweepPolicy { .threads_per_block = 256, .items_per_thread = 25"
             ", .load_modifier = LOAD_DEFAULT, .radix_bits = 7 }");
  REQUIRE(to_string(p1_alt_upsweep)
          == "RadixSortUpsweepPolicy { .threads_per_block = 192, .items_per_thread = 39"
             ", .load_modifier = LOAD_DEFAULT, .radix_bits = 6 }");
  REQUIRE(to_string(p1_single_tile)
          == "RadixSortDownsweepPolicy { .threads_per_block = 256, .items_per_thread = 19"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_LDG"
             ", .rank_algorithm = RADIX_RANK_MEMOIZE, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .radix_bits = 6 }");
  REQUIRE(
    to_string(p1)
    == "RadixSortPolicy { .algorithm = RadixSortAlgorithm::onesweep"
       ", .histogram = RadixSortHistogramPolicy { .threads_per_block = 256, .items_per_thread = 8, .private_partitions "
       "= 1, .radix_bits = 8 }"
       ", .exclusive_sum = RadixSortExclusiveSumPolicy { .threads_per_block = 256, .radix_bits = 8 }"
       ", .onesweep = RadixSortOnesweepPolicy { .threads_per_block = 256, .items_per_thread = 21, .store_algorithm = "
       "RADIX_SORT_STORE_DIRECT, .rank_algorithm = RADIX_RANK_MATCH_EARLY_COUNTS_ANY, .scan_algorithm = "
       "BLOCK_SCAN_WARP_SCANS, .rank_private_partitions = 1, .radix_bits = 8 }"
       ", .scan = ScanPolicy { .algorithm = ScanAlgorithm::lookback"
       ", .lookback = ScanLookbackPolicy { .threads_per_block = 512, .items_per_thread = 23, .load_algorithm = "
       "BLOCK_LOAD_WARP_TRANSPOSE, .load_modifier = LOAD_DEFAULT, .store_algorithm = BLOCK_STORE_WARP_TRANSPOSE, "
       ".scan_algorithm = BLOCK_SCAN_RAKING_MEMOIZE, .lookback_delay = LookbackDelayPolicy { .kind = "
       "LookbackDelayAlgorithm::no_delay, .delay = 0, .l2_write_latency = 0 }, .tiles_per_batch = 65536 }"
       ", .lookahead = ScanLookaheadPolicy { .reduce_and_scan_warps = 0, .items_per_thread = 0, "
       ".lookahead_items_per_thread = 0, .lookahead_stages = 2, .block_idx_stages = -1, .__smem_load = "
       "__smem_access::items, .tiles_per_batch = 65536, .num_buffers = 2, .completed_tiles_per_flush = 8 } }"
       ", .downsweep = RadixSortDownsweepPolicy { .threads_per_block = 256, .items_per_thread = 25, .load_algorithm = "
       "BLOCK_LOAD_TRANSPOSE, .load_modifier = LOAD_DEFAULT, .rank_algorithm = RADIX_RANK_MATCH, .scan_algorithm = "
       "BLOCK_SCAN_WARP_SCANS, .radix_bits = 7 }"
       ", .alt_downsweep = RadixSortDownsweepPolicy { .threads_per_block = 192, .items_per_thread = 39, "
       ".load_algorithm = BLOCK_LOAD_TRANSPOSE, .load_modifier = LOAD_DEFAULT, .rank_algorithm = RADIX_RANK_MEMOIZE, "
       ".scan_algorithm = BLOCK_SCAN_WARP_SCANS, .radix_bits = 6 }"
       ", .upsweep = RadixSortUpsweepPolicy { .threads_per_block = 256, .items_per_thread = 25, .load_modifier = "
       "LOAD_DEFAULT, .radix_bits = 7 }"
       ", .alt_upsweep = RadixSortUpsweepPolicy { .threads_per_block = 192, .items_per_thread = 39, .load_modifier = "
       "LOAD_DEFAULT, .radix_bits = 6 }"
       ", .single_tile = RadixSortDownsweepPolicy { .threads_per_block = 256, .items_per_thread = 19, .load_algorithm "
       "= BLOCK_LOAD_DIRECT, .load_modifier = LOAD_LDG, .rank_algorithm = RADIX_RANK_MEMOIZE, .scan_algorithm = "
       "BLOCK_SCAN_WARP_SCANS, .radix_bits = 6 } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
