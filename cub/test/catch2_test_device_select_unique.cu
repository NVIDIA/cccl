// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_select.cuh>

#include <thrust/device_ptr.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <ostream>

#include <vector_types.h>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/test_util_vec.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <typename T, typename U>
void require_unique_prefix(cuda::stream_ref stream,
                           const cuda::device_buffer<T>& output,
                           const cuda::host_buffer<U>& reference,
                           std::size_t num_selected)
{
  // The environment may select the default stream, which does not identify its device.
  auto actual = c2h::make_host_buffer<T>(stream, c2h::current_device(), num_selected, cuda::no_init);
  c2h::copy_to_host(stream, output.first(num_selected), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(reference.first(num_selected)));
}

struct fake_equal_to
{
  template <class T, class U>
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr bool operator()(const T& lhs, const U& rhs) const noexcept
  {
    return lhs == rhs;
  }
};

template <class T>
inline T to_bound(const unsigned long long bound)
{
  return static_cast<T>(bound);
}

template <>
inline ulonglong2 to_bound(const unsigned long long bound)
{
  return {bound, bound};
}

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
template <>
inline ulonglong4 to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
_CCCL_SUPPRESS_DEPRECATED_POP

#if _CCCL_CTK_AT_LEAST(13, 0)
template <>
inline ulonglong4_16a to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
#endif // _CCCL_CTK_AT_LEAST(13, 0)

template <>
inline long2 to_bound(const unsigned long long bound)
{
  return {static_cast<long>(bound), static_cast<long>(bound)};
}

template <>
inline c2h::custom_type_t<c2h::equal_comparable_t> to_bound(const unsigned long long bound)
{
  c2h::custom_type_t<c2h::equal_comparable_t> val;
  val.key = bound;
  val.val = bound;
  return val;
}

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::Unique, select_unique);

// %PARAM% TEST_LAUNCH lid 0:1:2

using all_types =
  c2h::type_list<std::uint8_t,
                 std::uint16_t,
                 std::uint32_t,
                 std::uint64_t,
                 ulonglong2,
#if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#endif // _CCCL_CTK_AT_LEAST(13, 0)
                 int,
                 long2,
                 c2h::custom_type_t<c2h::equal_comparable_t>>;

using types = c2h::type_list<std::uint8_t, std::uint32_t>;

CUB_TEST("DeviceSelect::Unique can run with empty input", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto in           = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 42);

  // test overload without predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, stream);
  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);

  // test overload with predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);
  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::Unique handles none equal", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // test overload without predicate
  select_unique(cuda::counting_iterator<type>(0), cuda::discard_iterator(), num_selected_out.data(), num_items, stream);
  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);

  // test overload with predicate
  select_unique(
    cuda::counting_iterator<type>(0),
    cuda::discard_iterator(),
    num_selected_out.data(),
    num_items,
    fake_equal_to{},
    stream);
  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);

  // test against predicate that gives a different result
  select_unique(
    cuda::counting_iterator<type>(0),
    cuda::discard_iterator(),
    num_selected_out.data(),
    num_items,
    cuda::std::not_equal_to<>{},
    stream);
  REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
}

CUB_TEST("DeviceSelect::Unique handles all equal", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto in       = c2h::make_device_buffer<type>(stream, num_items, static_cast<type>(1));
  auto out            = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // test overload without predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, stream);

  // At least one item is selected
  REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
  REQUIRE(c2h::read_single(stream, out) == static_cast<type>(1));

  // test overload with predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);

  // At least one item is selected
  REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
  REQUIRE(c2h::read_single(stream, out) == static_cast<type>(1));
}

CUB_TEST("DeviceSelect::Unique does not change input", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Keep the generated host input as a reference.
  const auto& reference = input.h_items;

  // test overload without predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, stream);
  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, reference));

  // test overload with predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);
  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, reference));
}

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>

#  include <cuda_device_runtime_api.h>
#  include <cuda_runtime_api.h>
#  include <driver_types.h>

CUB_TEST(
  "DeviceSelect::Unique works with user provided memory and environments", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Ensure that we create the same output as std
  auto& reference             = input.h_items;
  const auto boundary         = std::unique(reference.begin(), reference.end());
  const auto num_selected_std = cuda::std::distance(reference.begin(), boundary);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::Unique(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.data(),
    out.data(),
    num_selected_out.data(),
    num_items,
    stream);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_unique = [&](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    { // test overload without predicate
      size_t num_bytes = 0;
      error            = cub::DeviceSelect::Unique(
        static_cast<void*>(nullptr), num_bytes, in.data(), out.data(), num_selected_out.data(), num_items, env);
      REQUIRE(error == cudaSuccess);
      REQUIRE(cudaSuccess == cudaPeekAtLastError());

      REQUIRE(expected_allocation_size == num_bytes);

      error = cub::DeviceSelect::Unique(
        temp_storage.data(), num_bytes, in.data(), out.data(), num_selected_out.data(), num_items, env);
      REQUIRE(error == cudaSuccess);
      REQUIRE(cudaSuccess == cudaPeekAtLastError());

      REQUIRE(num_selected_std == c2h::read_single(launch_stream, num_selected_out));

      require_unique_prefix(launch_stream, out, reference, static_cast<std::size_t>(num_selected_std));
    }

    { // test overload with predicate
      size_t num_bytes = 0;
      error            = cub::DeviceSelect::Unique(
        static_cast<void*>(nullptr),
        num_bytes,
        in.data(),
        out.data(),
        num_selected_out.data(),
        num_items,
        fake_equal_to{},
        env);
      REQUIRE(error == cudaSuccess);
      REQUIRE(cudaSuccess == cudaPeekAtLastError());

      REQUIRE(expected_allocation_size == num_bytes);

      error = cub::DeviceSelect::Unique(
        temp_storage.data(), num_bytes, in.data(), out.data(), num_selected_out.data(), num_items, fake_equal_to{}, env);
      REQUIRE(error == cudaSuccess);
      REQUIRE(cudaSuccess == cudaPeekAtLastError());

      REQUIRE(num_selected_std == c2h::read_single(launch_stream, num_selected_out));

      require_unique_prefix(launch_stream, out, reference, static_cast<std::size_t>(num_selected_std));
    }
  };

  stream.sync();
  test_with_custom_streams(test_unique);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceSelect::Unique works with iterators", "[device][select_unique]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Ensure that we create the same output as std
  auto& reference             = input.h_items;
  const auto boundary         = std::unique(reference.begin(), reference.end());
  const auto num_selected_std = cuda::std::distance(reference.begin(), boundary);

  // Preserve the proxy-reference iterator coverage while storing allocations in checked buffers.
  // test overload without predicate
  select_unique(thrust::device_pointer_cast(in.data()),
                thrust::device_pointer_cast(out.data()),
                num_selected_out.data(),
                num_items,
                stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));

  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));

  // test overload with predicate
  select_unique(
    thrust::device_pointer_cast(in.data()),
    thrust::device_pointer_cast(out.data()),
    num_selected_out.data(),
    num_items,
    fake_equal_to{},
    stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));
  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));
}

CUB_TEST("DeviceSelect::Unique works with pointers", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Ensure that we create the same output as std
  auto& reference             = input.h_items;
  const auto boundary         = std::unique(reference.begin(), reference.end());
  const auto num_selected_std = cuda::std::distance(reference.begin(), boundary);

  // test overload without predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));

  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));

  // test overload with predicate
  select_unique(in.data(), out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));
  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));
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

  friend std::ostream& operator<<(std::ostream& os, const convertible_from_T& value)
  {
    return os << CoutCast(value.val_);
  }
};

CUB_TEST("DeviceSelect::Unique works with a different output type", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Ensure that we create the same output as std
  auto& reference             = input.h_items;
  const auto boundary         = std::unique(reference.begin(), reference.end());
  const auto num_selected_std = cuda::std::distance(reference.begin(), boundary);

  // test overload without predicate
  select_unique(thrust::device_pointer_cast(in.data()),
                thrust::device_pointer_cast(out.data()),
                num_selected_out.data(),
                num_items,
                stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));

  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));

  // test overload with predicate
  select_unique(
    thrust::device_pointer_cast(in.data()),
    thrust::device_pointer_cast(out.data()),
    num_selected_out.data(),
    num_items,
    fake_equal_to{},
    stream);
  REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));
  require_unique_prefix(stream, out, reference, static_cast<std::size_t>(num_selected_std));
}

CUB_TEST("DeviceSelect::Unique in-place empty and uniform data", "[device][select_unique]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type         = typename c2h::get<0, TestType>;
  constexpr auto val = static_cast<type>(1);

  const int num_items = GENERATE(0, take(4, random(1, 1000000)));
  auto in_out         = c2h::make_device_buffer<type>(stream, num_items, val);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  SECTION("without predicate")
  {
    select_unique(in_out.data(), num_selected_out.data(), num_items, stream);
    if (num_items > 0)
    {
      REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
      REQUIRE(c2h::read_single(stream, in_out.first(1)) == val);
    }
    else
    {
      REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
    }
  }

  SECTION("with predicate")
  {
    select_unique(in_out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);
    if (num_items > 0)
    {
      REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
      REQUIRE(c2h::read_single(stream, in_out.first(1)) == val);
    }
    else
    {
      REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
    }
  }
}

CUB_TEST("DeviceSelect::Unique in-place random data", "[device][select_unique]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE(take(4, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  auto& in_out        = input.d_items;

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Ensure that we create the same output as std
  auto& reference             = input.h_items;
  const auto new_end          = std::unique(reference.begin(), reference.end());
  const auto num_selected_std = cuda::std::distance(reference.begin(), new_end);

  SECTION("without predicate")
  {
    select_unique(in_out.data(), num_selected_out.data(), num_items, stream);
    REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));

    require_unique_prefix(stream, in_out, reference, static_cast<std::size_t>(num_selected_std));
  }

  SECTION("with predicate")
  {
    select_unique(in_out.data(), num_selected_out.data(), num_items, fake_equal_to{}, stream);
    REQUIRE(num_selected_std == c2h::read_single(stream, num_selected_out));

    require_unique_prefix(stream, in_out, reference, static_cast<std::size_t>(num_selected_std));
  }
}

CUB_TEST("DeviceSelect::Unique works for very large number of items",
         "[device][select_unique][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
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

  // All unique
  SECTION("AllUnique")
  {
    const auto in = cuda::counting_iterator(offset_t{0});

    // Prepare expected data
    auto expected_result_it = in;

    // Prepare helper to check results
    auto check_result_helper = detail::large_problem_test_helper(stream, num_items);
    auto check_result_it     = check_result_helper.get_flagging_output_iterator(expected_result_it);

    // Needs to be device accessible
    auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);

    // test overload without predicate
    select_unique(in, check_result_it, num_selected_out.data(), num_items, stream);

    // Ensure that we created the correct output
    REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
    check_result_helper.check_all_results_correct();

    // test overload with predicate, with a fresh helper, since a helper checks the output of a single run
    check_result_helper = detail::large_problem_test_helper(stream, num_items);
    check_result_it     = check_result_helper.get_flagging_output_iterator(expected_result_it);
    select_unique(in, check_result_it, num_selected_out.data(), num_items, fake_equal_to{}, stream);

    // Ensure that we created the correct output
    REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
    check_result_helper.check_all_results_correct();
  }

  // All the same -> single unique
  SECTION("AllSame")
  {
    const auto in = cuda::constant_iterator(offset_t{0});
    constexpr offset_t expected_num_unique{1};

    // Prepare expected data
    auto expected_result_it = in;

    // Prepare helper to check results
    auto check_result_helper = detail::large_problem_test_helper(stream, expected_num_unique);
    auto check_result_it     = check_result_helper.get_flagging_output_iterator(expected_result_it);

    // Needs to be device accessible
    auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);

    // test overload without predicate
    select_unique(in, check_result_it, num_selected_out.data(), num_items, stream);

    // Ensure that we created the correct output
    REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_unique);
    check_result_helper.check_all_results_correct();

    // test overload with predicate, with a fresh helper, since a helper checks the output of a single run
    check_result_helper = detail::large_problem_test_helper(stream, expected_num_unique);
    check_result_it     = check_result_helper.get_flagging_output_iterator(expected_result_it);
    select_unique(in, check_result_it, num_selected_out.data(), num_items, fake_equal_to{}, stream);

    // Ensure that we created the correct output
    REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_unique);
    check_result_helper.check_all_results_correct();
  }
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}
