// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_select.cuh>

#include <thrust/device_ptr.h>
#include <thrust/equal.h>
#include <thrust/functional.h>
#include <thrust/iterator/offset_iterator.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/limits>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <numeric>

#include <vector_types.h>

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
#include <c2h/device_policy.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <typename T, typename Predicate>
cuda::host_buffer<T> get_reference(cuda::stream_ref stream, const cuda::host_buffer<T>& input, Predicate predicate)
{
  const auto num_selected = static_cast<std::size_t>(std::count_if(input.begin(), input.end(), predicate));
  auto reference          = c2h::make_host_buffer<T>(stream, num_selected, cuda::no_init);
  std::copy_if(input.begin(), input.end(), reference.begin(), predicate);
  return reference;
}

template <typename T, typename U>
void require_select_if_output(
  cuda::stream_ref stream,
  const cuda::device_buffer<T>& output,
  const cuda::host_buffer<U>& reference,
  bool check_tail = false)
{
  // Custom environments may select the default stream, which does not identify its device.
  const auto size = check_tail ? output.size() : reference.size();
  auto actual     = c2h::make_host_buffer<T>(stream, c2h::current_device(), size, cuda::no_init);
  c2h::copy_to_host(stream, output.first(size), actual);
  REQUIRE_THAT_QUIET(actual.first(reference.size()), Catch::Matchers::RangeEquals(reference));
  if (check_tail)
  {
    REQUIRE(std::all_of(actual.begin() + reference.size(), actual.end(), cuda::equal_to_value{U{}}));
  }
}

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::If, select_if);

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

CUB_TEST("DeviceSelect::If can run with empty input", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto in           = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 42);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::If handles all matched", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DeviceSelect::If handles no matched", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, 0, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, cuda::always_false{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::If does not change input", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, le, stream);

  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DeviceSelect::If is stable", "[device][select_if]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, type{});
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_select_if_output(stream, out, reference, true);
}

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#  include <cuda/std/execution>

#  include <cuda_device_runtime_api.h>
#  include <cuda_runtime_api.h>
#  include <driver_types.h>

CUB_TEST("DeviceSelect::If works with user provided memory and environment", "[device][select_if]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, type{});
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::If(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.data(),
    out.data(),
    num_selected_out.data(),
    num_items,
    le);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  // Capture the reference count by value to avoid a GCC 7 ICE in this generic lambda.
  auto test_select_if = [&, num_selected](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::If(
      static_cast<void*>(nullptr), num_bytes, in.data(), out.data(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::If(
      temp_storage.data(), num_bytes, in.data(), out.data(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected == c2h::read_single(launch_stream, num_selected_out));
    require_select_if_output(launch_stream, out, reference, true);
  };

  // Complete setup before the helper creates an independent stream.
  stream.sync();
  test_with_custom_streams(test_select_if);
}

CUB_TEST("DeviceSelect::If works in place with user provided memory and environment",
         "[device][select_if]",
         CUB_SMALL,
         all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::If(
    static_cast<void*>(nullptr), expected_allocation_size, in_out.data(), num_selected_out.data(), num_items, le);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  // Capture the reference count by value to avoid a GCC 7 ICE in this generic lambda.
  auto test_select_if = [&, num_selected](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::If(
      static_cast<void*>(nullptr), num_bytes, in_out.data(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error =
      cub::DeviceSelect::If(temp_storage.data(), num_bytes, in_out.data(), num_selected_out.data(), num_items, le, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected == c2h::read_single(launch_stream, num_selected_out));
    require_select_if_output(launch_stream, in_out, reference);
  };

  // Complete setup before the helper creates an independent stream.
  stream.sync();
  test_with_custom_streams(test_select_if);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceSelect::If works with iterators", "[device][select_if]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, type{});
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Preserve coverage of Thrust device-reference proxies.
  select_if(thrust::device_pointer_cast(in.data()),
            thrust::device_pointer_cast(out.data()),
            num_selected_out.data(),
            num_items,
            le,
            stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_select_if_output(stream, out, reference, true);
}

CUB_TEST("DeviceSelect::If works with pointers", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, type{});
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in.data(), out.data(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_select_if_output(stream, out, reference, true);
}

CUB_TEST("DeviceSelect::If works in place", "[device][select_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_if(in_out.data(), num_selected_out.data(), num_items, le, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_select_if_output(stream, in_out, reference);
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

CUB_TEST("DeviceSelect::If works with a different output type", "[device][select_if]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = c2h::custom_type_t<c2h::less_comparable_t, c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out         = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, convertible_from_T<type>{});
  const auto input = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in   = input.d_items;

  // just pick one of the input elements as boundary
  const less_than_t<type> le{input.h_items[num_items / 2]};
  const auto reference   = get_reference(stream, input.h_items, le);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Preserve coverage of Thrust device-reference proxies.
  select_if(thrust::device_pointer_cast(in.data()),
            thrust::device_pointer_cast(out.data()),
            num_selected_out.data(),
            num_items,
            le,
            stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_select_if_output(stream, out, reference, true);
}

CUB_TEST("DeviceSelect::If works for very large number of items",
         "[device][select_if][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_SMALL)
try
{
  const auto stream = c2h::make_current_device_stream();

  using type     = std::int64_t;
  using offset_t = std::int64_t;

  // The partition size (the maximum number of items processed by a single kernel invocation) is an important boundary
  constexpr auto max_partition_size = static_cast<offset_t>(cuda::std::numeric_limits<std::int32_t>::max());

  const offset_t num_items = GENERATE_COPY(
    values({
      (offset_t{2} * max_partition_size) + offset_t{20000000}, // 3 partitions
      offset_t{2} * max_partition_size, // 2 partitions
      max_partition_size + offset_t{1}, // 2 partitions
      max_partition_size, // 1 partitions
      max_partition_size - offset_t{1} // 1 partitions
    }),
    take(2, random(max_partition_size - offset_t{1000000}, max_partition_size + offset_t{1000000})));

  // Input
  const auto in = cuda::counting_iterator(static_cast<type>(0));

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);

  // Run test
  constexpr offset_t match_every_nth = 1000000;
  const offset_t expected_num_copied = (num_items + match_every_nth - offset_t{1}) / match_every_nth;
  auto out                           = c2h::make_device_buffer<type>(stream, expected_num_copied, cuda::no_init);
  select_if(
    in, out.data(), num_selected_out.data(), num_items, mod_n<offset_t>{static_cast<offset_t>(match_every_nth)}, stream);

  // Ensure that we created the correct output
  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_copied);
  const auto expected_out_it =
    cuda::transform_iterator(in, multiply_n<offset_t>{static_cast<offset_t>(match_every_nth)});
  const auto actual = c2h::make_host_buffer<type>(stream, out.first(out.size()));
  stream.sync();
  const bool all_results_correct = std::equal(actual.begin(), actual.end(), expected_out_it);
  REQUIRE(all_results_correct == true);
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

CUB_TEST("DeviceSelect::If works for very large number of output items",
         "[device][select_if][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_LARGE)
try
{
  const auto stream = c2h::make_current_device_stream();

  using type     = std::uint8_t;
  using offset_t = std::int64_t;

  // The partition size (the maximum number of items processed by a single kernel invocation) is an important boundary
  constexpr auto max_partition_size = static_cast<offset_t>(cuda::std::numeric_limits<std::int32_t>::max());

  const offset_t num_items = GENERATE_COPY(
    values({
      (offset_t{2} * max_partition_size) + offset_t{20000000}, // 3 partitions
      offset_t{2} * max_partition_size, // 2 partitions
      max_partition_size + offset_t{1}, // 2 partitions
      max_partition_size, // 1 or 2 partitions
      max_partition_size - offset_t{745}, // 1 or 2 partitions
      max_partition_size - offset_t{10745} // 1 partition
    }),
    take(2, random(max_partition_size - offset_t{100000}, max_partition_size + offset_t{100000})));

  CAPTURE(num_items);

  // Prepare input iterator: it[i] = (i%mod)+(i/div)
  static constexpr offset_t mod = 200;
  static constexpr offset_t div = 1000000000;
  const auto in =
    cuda::transform_iterator(cuda::counting_iterator(offset_t{0}), modx_and_add_divy<offset_t, type>{mod, div});

  // Prepare output
  auto out = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);

  // Run test
  select_if(in, out.data(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  // Ensure that we created the correct output
  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  const bool all_results_correct =
    thrust::equal(c2h::device_policy.on(stream.get()), out.data(), out.data() + out.size(), in);
  REQUIRE(all_results_correct == true);
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

CUB_TEST("DeviceSelect::If works with iterators", "[device][select_if]", CUB_SMALL)
{
  const auto stream       = c2h::make_current_device_stream();
  using type              = int;
  constexpr int num_items = 10'000;
  auto host_input         = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::iota(host_input.begin(), host_input.end(), 0);
  const auto in = c2h::make_device_buffer<type>(stream, host_input);
  auto out      = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  using thrust::placeholders::_1;

  // Select twice, appending the second selection without reading the first count on the host.
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 2, 0);
  const auto in_it      = thrust::device_pointer_cast(in.data());
  const auto out_it     = thrust::device_pointer_cast(out.data());
  const auto count_it   = thrust::device_pointer_cast(num_selected_out.data());
  select_if(in_it, out_it, count_it, num_items, _1 < 1000, stream); // [0;999]
  const auto output_end = thrust::offset_iterator{out_it, count_it};
  select_if(in_it, output_end, count_it + 1, num_items, _1 >= 9000, stream); // [9000;9999]

  auto expected = c2h::make_host_buffer<type>(stream, 2000, cuda::no_init);
  std::iota(expected.begin(), expected.begin() + 1000, 0);
  std::iota(expected.begin() + 1000, expected.end(), 9000);
  constexpr cuda::std::array<int, 2> expected_counts{1000, 1000};
  REQUIRE_THAT_QUIET(num_selected_out, c2h::Equals(stream, expected_counts));
  require_select_if_output(stream, out, expected);
}
