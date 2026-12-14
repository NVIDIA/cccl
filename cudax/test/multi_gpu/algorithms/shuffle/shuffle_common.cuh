// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CUDAX_TEST_MULTI_GPU_ALGORITHMS_SHUFFLE_SHUFFLE_COMMON_CUH
#define CUDAX_TEST_MULTI_GPU_ALGORITHMS_SHUFFLE_SHUFFLE_COMMON_CUH

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <cuda/experimental/mgmn/shuffle>

#include <algorithm>
#include <utility>
#include <vector>

#include <algorithm_common.h>
#include <nccl_test_common.h>

#include <c2h/catch2_test_helper.h>

namespace shuffle_test
{
struct payload
{
  cuda::std::uint64_t occurrence;
  cuda::std::uint64_t value;
};

using types = c2h::type_list<cuda::std::int64_t, double, payload>;

inline constexpr cuda::std::uint64_t guard_value = 999999999;

template <class T>
[[nodiscard]] T make_value(cuda::std::uint64_t id)
{
  if constexpr (cuda::std::is_same_v<T, payload>)
  {
    return {id, id % 7};
  }
  else
  {
    return static_cast<T>(id);
  }
}

template <class T>
[[nodiscard]] cuda::std::uint64_t identity(T value)
{
  if constexpr (cuda::std::is_same_v<T, payload>)
  {
    REQUIRE(value.value == value.occurrence % 7);
    return value.occurrence;
  }
  else
  {
    return static_cast<cuda::std::uint64_t>(value);
  }
}

template <class T>
[[nodiscard]] std::vector<T> read(const cuda::device_buffer<T>& input)
{
  std::vector<T> result(input.size());

  cuda::copy_bytes(
    input.stream(),
    input,
    cuda::std::span<T>{result},
    cuda::copy_configuration{input.stream().device(), cuda::host_memory_location, cuda::source_access_order::stream});
  input.stream().sync();
  return result;
}

template <class T>
struct guarded_host_data
{
  std::vector<std::vector<T>> per_rank;
  std::vector<cuda::std::uint64_t> expected;
};

template <class T>
[[nodiscard]] guarded_host_data<T> make_unique_inputs(const std::vector<cuda::std::size_t>& sizes)
{
  guarded_host_data<T> data;
  cuda::std::uint64_t first = 0;

  for (const auto n : sizes)
  {
    auto& host = data.per_rank.emplace_back(n + 2, make_value<T>(guard_value));

    for (cuda::std::size_t j = 0; j < n; ++j)
    {
      const auto id = first + j;

      host[j + 1] = make_value<T>(id);
      data.expected.push_back(id);
    }
    first += n;
  }
  return data;
}

template <class T>
[[nodiscard]] guarded_host_data<T> make_duplicate_inputs(const std::vector<cuda::std::size_t>& sizes)
{
  guarded_host_data<T> data;
  cuda::std::uint64_t first = 0;

  for (const auto n : sizes)
  {
    auto& host = data.per_rank.emplace_back(n + 2, make_value<T>(guard_value));

    for (cuda::std::size_t j = 0; j < n; ++j)
    {
      const auto id = (first + j) % 7;

      host[j + 1] = make_value<T>(id);
      data.expected.push_back(id);
    }
    first += n;
  }
  return data;
}

template <class T>
[[nodiscard]] std::vector<cuda::device_buffer<T>> make_device_inputs(
  cuda::std::span<cudax::mgmn::nccl_communicator_ref> comms,
  const std::vector<cuda::stream_ref>& streams,
  const std::vector<std::vector<T>>& host_inputs)
{
  std::vector<cuda::device_buffer<T>> buffers;

  buffers.reserve(comms.size());
  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto device = comms[i].logical_device().underlying_device();

    buffers.emplace_back(cuda::make_device_buffer<T>(streams[i], device, host_inputs[i]));
  }
  return buffers;
}

template <class T>
[[nodiscard]] std::vector<cuda::device_buffer<T>> make_device_outputs(
  cuda::std::span<cudax::mgmn::nccl_communicator_ref> comms,
  const std::vector<cuda::stream_ref>& streams,
  const std::vector<cuda::std::size_t>& sizes)
{
  std::vector<cuda::device_buffer<T>> buffers;

  buffers.reserve(comms.size());
  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto device = comms[i].logical_device().underlying_device();

    buffers.emplace_back(
      cuda::make_device_buffer<T>(streams[i], device, std::vector<T>(sizes[i] + 2, make_value<T>(guard_value))));
  }
  return buffers;
}

template <class T>
[[nodiscard]] std::vector<T*> guarded_data_ptrs(std::vector<cuda::device_buffer<T>>& buffers)
{
  std::vector<T*> ptrs;

  ptrs.reserve(buffers.size());
  for (auto& buf : buffers)
  {
    ptrs.push_back(buf.data() + 1);
  }
  return ptrs;
}

template <class T>
void verify_permutation(
  const std::vector<cuda::device_buffer<T>>& buffers,
  const std::vector<cuda::std::size_t>& sizes,
  std::vector<cuda::std::uint64_t> expected,
  bool check_movement)
{
  std::vector<cuda::std::uint64_t> actual;

  for (cuda::std::size_t i = 0; i < buffers.size(); ++i)
  {
    const auto output = read(buffers[i]);

    REQUIRE(output.size() == sizes[i] + 2);
    REQUIRE(identity(output.front()) == guard_value);
    REQUIRE(identity(output.back()) == guard_value);
    for (cuda::std::size_t j = 0; j < sizes[i]; ++j)
    {
      actual.push_back(identity(output[j + 1]));
    }
  }
  if (check_movement && actual.size() > 100)
  {
    // Movement is a smoke check, not evidence of uniform random sampling.
    REQUIRE(actual != expected);
  }
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  REQUIRE(actual == expected);
}

template <class T>
void verify_inputs_unchanged(
  const std::vector<cuda::device_buffer<T>>& inputs, const std::vector<std::vector<T>>& originals)
{
  for (cuda::std::size_t i = 0; i < inputs.size(); ++i)
  {
    const auto actual = read(inputs[i]);

    REQUIRE(actual.size() == originals[i].size());
    for (cuda::std::size_t j = 0; j < actual.size(); ++j)
    {
      REQUIRE(identity(actual[j]) == identity(originals[i][j]));
    }
  }
}

[[nodiscard]] inline std::vector<std::pair<const char*, std::vector<cuda::std::size_t>>>
size_cases(cuda::std::size_t num_ranks)
{
  std::vector<cuda::std::size_t> rank0_single(num_ranks, 0);
  if (num_ranks > 0)
  {
    rank0_single.front() = 1;
  }

  std::vector<cuda::std::size_t> last_rank_large(num_ranks, 0);
  if (num_ranks > 0)
  {
    last_rank_large.back() = 65539;
  }

  std::vector<cuda::std::size_t> small_skewed(num_ranks);
  std::vector<cuda::std::size_t> medium_all_ranks(num_ranks);
  for (cuda::std::size_t i = 0; i < num_ranks; ++i)
  {
    small_skewed[i]     = (i * 7) + 37;
    medium_all_ranks[i] = 16387 + i;
  }

  return {
    {"all_empty", std::vector<cuda::std::size_t>(num_ranks, 0)},
    {"rank0_single", std::move(rank0_single)},
    {"one_per_rank", std::vector<cuda::std::size_t>(num_ranks, 1)},
    {"small_skewed", std::move(small_skewed)},
    {"last_rank_large", std::move(last_rank_large)},
    {"medium_all_ranks", std::move(medium_all_ranks)},
  };
}
} // namespace shuffle_test

#endif // CUDAX_TEST_MULTI_GPU_ALGORITHMS_SHUFFLE_SHUFFLE_COMMON_CUH
