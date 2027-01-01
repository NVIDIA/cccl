// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_partition.cuh>

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#endif
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/utility>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <ostream>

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

template <class T, class FlagT>
auto get_reference(cuda::stream_ref stream, const cuda::host_buffer<T>& in, const cuda::host_buffer<FlagT>& flags)
{
  auto reference = c2h::make_host_buffer<T>(stream, in.size(), cuda::no_init);
  auto* selected = reference.data();
  auto* rejected = reference.data() + reference.size();
  for (std::size_t i = 0; i < in.size(); ++i)
  {
    if (static_cast<bool>(flags[i]))
    {
      *selected++ = in[i];
    }
    else
    {
      *--rejected = in[i];
    }
  }
  const int num_selected = static_cast<int>(selected - reference.data());
  return cuda::std::make_pair(cuda::std::move(reference), num_selected);
}

DECLARE_LAUNCH_WRAPPER(cub::DevicePartition::Flagged, partition_flagged);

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
                 c2h::custom_type_t<c2h::equal_comparable_t>>;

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
                 c2h::custom_type_t<c2h::equal_comparable_t>>;

// List of offset types to be used for testing large number of items
using offset_types = c2h::type_list<std::int32_t, std::uint32_t, std::uint64_t>;

CUB_TEST("DevicePartition::Flagged can run with empty input", "[device][partition_flagged]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto stream       = c2h::make_current_device_stream();
  auto in                 = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto flags              = c2h::make_device_buffer<char>(stream, num_items, cuda::no_init);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 42);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DevicePartition::Flagged handles all matched", "[device][partition_flagged]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flags = c2h::make_device_buffer<char>(stream, num_items, char{1});

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DevicePartition::Flagged handles no matched", "[device][partition_flagged]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flags = c2h::make_device_buffer<char>(stream, num_items, char{0});

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  // The false partition is in reverse order
  std::reverse(input.h_items.begin(), input.h_items.end());

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DevicePartition::Flagged does not change input", "[device][partition_flagged]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto num_selected = std::count(flag_data.h_items.begin(), flag_data.h_items.end(), 1);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  const auto& reference = input.h_items;

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, reference));
}

CUB_TEST("DevicePartition::Flagged is stable", "[device][partition_flagged]", CUB_SMALL)
{
  using type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, input.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, expected.first));
}

#if TEST_LAUNCH == 0
CUB_TEST("DevicePartition::Flagged works with user provided memory and environment",
         "[device][partition_flagged]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, input.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DevicePartition::Flagged(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.begin(),
    flags.begin(),
    out.begin(),
    num_selected_out.data(),
    num_items);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_partition_flagged = [&](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DevicePartition::Flagged(
      static_cast<void*>(nullptr),
      num_bytes,
      in.begin(),
      flags.begin(),
      out.begin(),
      num_selected_out.data(),
      num_items,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(expected_allocation_size == num_bytes);

    cuda::fill_bytes(launch_stream, out, 0x5a);
    error = cub::DevicePartition::Flagged(
      temp_storage.data(), num_bytes, in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected.second == c2h::read_single(launch_stream, num_selected_out));
    REQUIRE_THAT_QUIET(out, c2h::Equals(launch_stream, expected.first));
  };

  test_with_custom_streams(test_partition_flagged);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DevicePartition::Flagged works with iterators", "[device][partition_flagged]", CUB_SMALL, all_types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, input.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, expected.first));
}

CUB_TEST("DevicePartition::Flagged works with pointers", "[device][partition_flagged]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, input.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, expected.first));
}

struct convertible_to_bool
{
  int val_;

  convertible_to_bool() = default;
  __host__ __device__ convertible_to_bool(const int val) noexcept
      : val_(val)
  {}

  __host__ __device__ operator bool() const noexcept
  {
    return static_cast<bool>(val_);
  }
};

CUB_TEST("DevicePartition::Flagged works with flags that are convertible to bool",
         "[device][partition_flagged]",
         CUB_SMALL)
{
  using type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  const auto flag_data = c2h::gen_host_buffer<int>(stream, C2H_SEED(1), num_items, 0, 1);
  auto h_flags         = c2h::make_host_buffer<convertible_to_bool>(stream, num_items, cuda::no_init);
  std::copy(flag_data.begin(), flag_data.end(), h_flags.begin());
  const auto flags    = c2h::make_device_buffer<convertible_to_bool>(stream, h_flags);
  const auto expected = get_reference(stream, input.h_items, h_flags);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, expected.first));
}

CUB_TEST("DevicePartition::Flagged works with flags that alias input", "[device][partition_flagged]", CUB_SMALL)
{
  using type = int;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, flag_data.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(flags.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, expected.first));
}

template <class T>
struct convertible_from_T
{
  T val_;

  convertible_from_T() = default;

  __host__ __device__ convertible_from_T(const T& val) noexcept
      : val_(val)
  {}

  __host__ __device__ friend bool operator==(const convertible_from_T& a, const T& b)
  {
    return a.val_ == b;
  }

  __host__ __device__ friend bool operator==(const T& a, const convertible_from_T& b)
  {
    return a == b.val_;
  }

  __host__ __device__ friend auto operator<<(std::ostream& os, const convertible_from_T& value) -> std::ostream&
  {
    return os << value.val_;
  }
};

CUB_TEST("DevicePartition::Flagged works with different output type", "[device][partition_flagged]", CUB_SMALL)
{
  using type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  cuda::fill_bytes(stream, out, 0x5a);

  auto flag_data    = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags = flag_data.d_items;

  const auto expected = get_reference(stream, input.h_items, flag_data.h_items);

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  partition_flagged(in.begin(), flags.begin(), out.begin(), num_selected_out.data(), num_items, stream);

  REQUIRE(expected.second == c2h::read_single(stream, num_selected_out));
  auto actual = c2h::make_host_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  c2h::copy_to_host(stream, out, actual);
  REQUIRE(std::equal(actual.begin(), actual.end(), expected.first.begin()));
}

CUB_TEST("DevicePartition::Flagged works for very large number of items",
         "[device][partition_flagged][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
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

  // We select the first <cut_off_index> items and reject the rest
  const offset_t cut_off_index = num_items / 4;

  auto in = cuda::counting_iterator(offset_t{0});
  auto in_flags =
    cuda::transform_iterator(cuda::counting_iterator(offset_t{0}), less_than_t<type>{static_cast<type>(cut_off_index)});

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
  partition_flagged(in, in_flags, check_result_it, num_selected_out.data(), num_items, stream);

  // Ensure that we created the correct output
  REQUIRE(c2h::read_single(stream, num_selected_out) == cut_off_index);
  check_result_helper.check_all_results_correct();
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}
