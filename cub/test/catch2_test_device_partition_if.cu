// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_partition.cuh>

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#endif
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>

#include <cuda_runtime_api.h>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DevicePartition::If, partition_if);

// %PARAM% TEST_LAUNCH lid 0:1:2

using all_types =
  c2h::type_list<std::uint8_t,
                 std::uint16_t,
                 std::uint32_t,
                 std::uint64_t,
                 ulonglong2,
// WAR bug in vec type handling in NVCC 12.0 + GCC 11.4 + C++20
#if !(_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0) && _CCCL_COMPILER(GCC, ==, 11, 4) && _CCCL_STD_VER == 2020)
#  if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
#endif // !(NVCC 12.0 and GCC 11.4 and C++20)
                 int,
                 long2,
                 c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>>;

using types =
  c2h::type_list<std::uint8_t,
                 std::uint32_t,
// WAR bug in vec type handling in NVCC 12.0 + GCC 11.4 + C++20
#if !(_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0) && _CCCL_COMPILER(GCC, ==, 11, 4) && _CCCL_STD_VER == 2020)
#  if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
#endif // !(NVCC 12.0 and GCC 11.4 and C++20)
                 c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>>;

// List of offset types to be used for testing large number of items
using offset_types = c2h::type_list<std::int32_t, std::uint32_t, std::uint64_t>;

CUB_TEST("DevicePartition::If can run with empty input", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto stream       = c2h::make_current_device_stream();
  auto in                 = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 42);

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DevicePartition::If handles all matched", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DevicePartition::If handles no matched", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, cuda::always_false{}, stream);

  // The false partition is in reverse order
  std::reverse(input.h_items.begin(), input.h_items.end());

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DevicePartition::If does not change input", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  const auto& reference = input.h_items;

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, le, stream);

  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, reference));
}

CUB_TEST("DevicePartition::If is stable", "[device][partition_if]", CUB_SMALL)
{
  using type = c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  // Ensure that we create the same output as std
  auto& reference = input.h_items;
  // The main difference between stable_partition and DevicePartition::If is that the false partition is in reverse
  // order
  const auto boundary = std::stable_partition(reference.begin(), reference.end(), le);
  std::reverse(boundary, reference.end());

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == cuda::std::distance(reference.begin(), boundary));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

#if TEST_LAUNCH == 0
CUB_TEST(
  "DevicePartition::If works with user provided memory and environment", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // just pick one of the input elements as boundary
  less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  // Ensure that we create the same output as std
  auto& reference = input.h_items;
  // The main difference between stable_partition and DevicePartition::If is that the false partition is in reverse
  // order
  const auto boundary = std::stable_partition(reference.begin(), reference.end(), le);
  std::reverse(boundary, reference.end());

  size_t expected_allocation_size = 0;
  auto error                      = cub::DevicePartition::If(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.begin(),
    out.begin(),
    num_selected_out.data(),
    num_items,
    le);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_partition_if = [&](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DevicePartition::If(
      static_cast<void*>(nullptr), num_bytes, in.begin(), out.begin(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(expected_allocation_size == num_bytes);

    cuda::fill_bytes(launch_stream, out, 0x5a);
    error = cub::DevicePartition::If(
      temp_storage.data(), num_bytes, in.begin(), out.begin(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(c2h::read_single(launch_stream, num_selected_out) == cuda::std::distance(reference.begin(), boundary));
    REQUIRE_THAT_QUIET(out, c2h::Equals(launch_stream, reference));
  };

  test_with_custom_streams(test_partition_if);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DevicePartition::If works with iterators", "[device][partition_if]", CUB_SMALL, all_types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  // Ensure that we create the same output as std
  auto& reference = input.h_items;
  // The main difference between stable_partition and DevicePartition::If is that the false partition is in reverse
  // order
  const auto boundary = std::stable_partition(reference.begin(), reference.end(), le);
  std::reverse(boundary, reference.end());

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == cuda::std::distance(reference.begin(), boundary));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

CUB_TEST("DevicePartition::If works with pointers", "[device][partition_if]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  // Ensure that we create the same output as std
  auto& reference = input.h_items;
  // The main difference between stable_partition and DevicePartition::If is that the false partition is in reverse
  // order
  const auto boundary = std::stable_partition(reference.begin(), reference.end(), le);
  std::reverse(boundary, reference.end());

  partition_if(in.data(), out.data(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == cuda::std::distance(reference.begin(), boundary));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

template <class T>
struct convertible_from_T
{
  T val_;

  convertible_from_T() = default;
  __host__ __device__ convertible_from_T(const T& val) noexcept
      : val_(val)
  {}
  __host__ __device__ convertible_from_T& operator=(const T& val) noexcept
  {
    val_ = val;
    return *this;
  }
  // Converting back to T helps satisfy all the machinery that T supports
  __host__ __device__ operator T() const noexcept
  {
    return val_;
  }
};

CUB_TEST("DevicePartition::If works with a different output type", "[device][partition_if]", CUB_SMALL)
{
  using type = c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  // Ensure that we create the same output as std
  auto& reference = input.h_items;
  // The main difference between stable_partition and DevicePartition::If is that the false partition is in reverse
  // order
  const auto boundary = std::stable_partition(reference.begin(), reference.end(), le);
  std::reverse(boundary, reference.end());

  partition_if(in.begin(), out.begin(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == cuda::std::distance(reference.begin(), boundary));
  auto actual = c2h::make_host_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, out, actual);
  REQUIRE(std::equal(reference.begin(), reference.end(), actual.begin(), [](const type& expected, const auto& value) {
    return expected == static_cast<type>(value);
  }));
}

CUB_TEST("DevicePartition::If works for very large number of items",
         "[device][partition_if][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_SMALL,
         offset_types)
try
{
  using type     = std::int64_t;
  using offset_t = typename c2h::get<0, TestType>;

  const offset_t num_items_max = detail::make_large_offset<offset_t>();
  const offset_t num_items_min = num_items_max > 10000 ? num_items_max - 10000ULL : offset_t{0};
  const offset_t num_items     = GENERATE_COPY(
    values(
      {num_items_max, static_cast<offset_t>(num_items_max - 1), static_cast<offset_t>(1), static_cast<offset_t>(3)}),
    take(2, random(num_items_min, num_items_max)));

  auto in = cuda::counting_iterator(offset_t{0});

  // We select the first <cut_off_index> items and reject the rest
  const offset_t cut_off_index = num_items / 4;

  // Prepare expected data
  auto expected_selected_it = cuda::counting_iterator(offset_t{0});
  auto expected_rejected_it = cuda::std::make_reverse_iterator(cuda::counting_iterator<offset_t>(num_items));
  auto expected_result_op =
    make_index_to_expected_partition_op(expected_selected_it, expected_rejected_it, cut_off_index);
  auto expected_result_it = cuda::transform_iterator(cuda::counting_iterator(offset_t{0}), expected_result_op);

  const auto stream = c2h::make_current_device_stream();

  // Prepare helper to check results
  auto check_result_helper = detail::large_problem_test_helper(stream, num_items);
  auto check_result_it     = check_result_helper.get_flagging_output_iterator(expected_result_it);

  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, cuda::no_init);

  // Run test
  partition_if(
    in,
    check_result_it,
    num_selected_out.data(),
    num_items,
    less_than_t<type>{static_cast<type>(cut_off_index)},
    stream);

  // Ensure that we created the correct output
  REQUIRE(c2h::read_single(stream, num_selected_out) == cut_off_index);
  check_result_helper.check_all_results_correct();
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}
