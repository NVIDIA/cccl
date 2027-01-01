// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/prefetch.cuh> // IWYU pragma: keep
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/dispatch_common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_select_if.cuh> // IWYU pragma: keep

#include <thrust/device_ptr.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/limits>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>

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
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <class T, class FlagT>
static cuda::host_buffer<T>
get_reference(cuda::stream_ref stream, const cuda::host_buffer<T>& in, const cuda::host_buffer<FlagT>& flags)
{
  struct selector
  {
    const T* ref_begin;
    const FlagT* flag_begin;

    bool operator()(const T& val) const
    {
      return static_cast<bool>(flag_begin[&val - ref_begin]);
    }
  };

  const auto num_selected = std::count_if(flags.begin(), flags.end(), [](const FlagT& flag) {
    return static_cast<bool>(flag);
  });
  auto reference          = c2h::make_host_buffer<T>(stream, static_cast<std::size_t>(num_selected), cuda::no_init);
  std::copy_if(in.begin(), in.end(), reference.begin(), selector{in.data(), flags.data()});
  return reference;
}

template <typename T, typename U>
void require_flagged_output(
  cuda::stream_ref stream, const cuda::device_buffer<T>& output, const cuda::host_buffer<U>& reference)
{
  // Custom environments may select the default stream, which does not identify its device.
  auto actual = c2h::make_host_buffer<T>(stream, c2h::current_device(), reference.size(), cuda::no_init);
  c2h::copy_to_host(stream, output.first(reference.size()), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(reference));
}

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::Flagged, select_flagged);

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

CUB_TEST("DeviceSelect::Flagged can run with empty input", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto in           = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto flags        = c2h::make_device_buffer<int>(stream, num_items, 0);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 42);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::Flagged handles all matched", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flags = c2h::make_device_buffer<int>(stream, num_items, 1);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DeviceSelect::Flagged handles no matched", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, 0, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flags = c2h::make_device_buffer<int>(stream, num_items, 0);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::Flagged does not change input", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags     = flag_input.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  const int num_selected = static_cast<int>(std::count(flag_input.h_items.begin(), flag_input.h_items.end(), 1));

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DeviceSelect::Flagged is stable",
         "[device][select_flagged]",
         CUB_SMALL,
         c2h::type_list<c2h::custom_type_t<c2h::equal_comparable_t>>)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input  = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
}

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#  include <cuda/devices>
#  include <cuda/execution.tune.h>
#  include <cuda/std/execution>

#  include <cuda_device_runtime_api.h>
#  include <cuda_runtime_api.h>
#  include <driver_types.h>

CUB_TEST("DeviceSelect::Flagged works with user provided memory and environment",
         "[device][select_flagged]",
         CUB_SMALL,
         all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input  = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::Flagged(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.data(),
    flags.data(),
    out.data(),
    num_selected_out.data(),
    num_items);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  // Capture the reference count by value to avoid a GCC 7 ICE in this generic lambda.
  auto test_flagged = [&, num_selected](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::Flagged(
      static_cast<void*>(nullptr),
      num_bytes,
      in.data(),
      flags.data(),
      out.data(),
      num_selected_out.data(),
      num_items,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::Flagged(
      temp_storage.data(), num_bytes, in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected == c2h::read_single(launch_stream, num_selected_out));
    require_flagged_output(launch_stream, out, reference);
  };

  // Complete setup before the helper creates an independent stream.
  stream.sync();
  test_with_custom_streams(test_flagged);
}
#endif // TEST_LAUNCH == 0

#if TEST_LAUNCH == 0
template <cub::detail::LoadPrefetch Prefetch, cub::SelectImpl SelectionOpt>
struct flagged_prefetch_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::SelectPolicy
  {
    auto policy = cub::detail::select::policy_selector_from_types<int*, int*, int*, int, SelectionOpt>{}(cc);
    policy.lookback._load_prefetch = Prefetch;
    return policy;
  }
};

using prefetch_policies =
  c2h::enum_type_list<cub::detail::LoadPrefetch, cub::detail::LoadPrefetch::l2, cub::detail::LoadPrefetch::bulk_l2>;

using selection_policies =
  c2h::enum_type_list<cub::SelectImpl, cub::SelectImpl::Select, cub::SelectImpl::SelectPotentiallyInPlace>;

CUB_TEST("DeviceSelect::Flagged works with explicit prefetch policies",
         "[device][select_flagged][prefetch]",
         CUB_SMALL,
         prefetch_policies,
         selection_policies)
{
  const auto stream           = c2h::make_current_device_stream();
  constexpr auto prefetch     = c2h::get<0, TestType>::value;
  constexpr auto selection_op = c2h::get<1, TestType>::value;
  constexpr int num_items     = 100003;

  auto input                 = c2h::gen_buffers<int>(stream, C2H_SEED(2), num_items);
  const auto flag_input      = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags          = flag_input.d_items;
  const auto reference       = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected     = static_cast<int>(reference.size());
  auto num_selected_out      = c2h::make_device_buffer<int>(stream, 1, 0);
  const auto tuned_execution = cuda::execution::tune(flagged_prefetch_policy_selector<prefetch, selection_op>{});
  const auto env             = cuda::std::execution::env{cuda::stream_ref{stream}, tuned_execution};

  if constexpr (selection_op == cub::SelectImpl::SelectPotentiallyInPlace)
  {
    auto& in_out = input.d_items;
    REQUIRE(
      cudaSuccess == cub::DeviceSelect::Flagged(in_out.data(), flags.data(), num_selected_out.data(), num_items, env));
    REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
    require_flagged_output(stream, in_out, reference);
  }
  else
  {
    const auto& in = input.d_items;
    auto out       = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
    REQUIRE(
      cudaSuccess
      == cub::DeviceSelect::Flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, env));
    REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
    require_flagged_output(stream, out, reference);
  }
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceSelect::Flagged works with iterators", "[device][select_flagged]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input  = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Preserve coverage of Thrust device-reference proxies.
  select_flagged(
    thrust::device_pointer_cast(in.data()),
    thrust::device_pointer_cast(flags.data()),
    thrust::device_pointer_cast(out.data()),
    num_selected_out.data(),
    num_items,
    stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
}

CUB_TEST("DeviceSelect::Flagged works with pointers", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags     = flag_input.d_items;

  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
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
  __host__ __device__ friend bool operator==(const convertible_to_bool& lhs, const int& rhs) noexcept
  {
    return lhs.val_ == rhs;
  }
  __host__ __device__ friend bool operator==(const int& lhs, const convertible_to_bool& rhs) noexcept
  {
    return lhs == rhs.val_;
  }
};

CUB_TEST("DeviceSelect::Flagged works with flags that are convertible to bool", "[device][select_flagged]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  auto host_flags       = c2h::make_host_buffer<convertible_to_bool>(stream, num_items, cuda::no_init);
  std::transform(flag_input.h_items.begin(), flag_input.h_items.end(), host_flags.data(), [](int flag) {
    return convertible_to_bool{flag};
  });
  const auto flags       = c2h::make_device_buffer<convertible_to_bool>(stream, host_flags);
  const auto reference   = get_reference(stream, input.h_items, host_flags);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
}

CUB_TEST("DeviceSelect::Flagged works with flags that alias input", "[device][select_flagged]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = int;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const auto flag_input  = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, flag_input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(flags.data(), flags.data(), out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
}

CUB_TEST("DeviceSelect::Flagged works in place", "[device][select_flagged]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags     = flag_input.d_items;

  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in_out.data(), flags.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, in_out, reference);
}

CUB_TEST("DeviceSelect::Flagged works in place with flags that alias input", "[device][select_flagged]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = int;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  auto& in_out    = flag_input.d_items;

  const auto reference   = get_reference(stream, flag_input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged(in_out.data(), in_out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, in_out, reference);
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

CUB_TEST("DeviceSelect::Flagged works with a different output type", "[device][select_flagged]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items, 0, 1);
  const auto& flags     = flag_input.d_items;

  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Preserve coverage of Thrust device-reference proxies.
  select_flagged(
    thrust::device_pointer_cast(in.data()),
    thrust::device_pointer_cast(flags.data()),
    thrust::device_pointer_cast(out.data()),
    num_selected_out.data(),
    num_items,
    stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_output(stream, out, reference);
}

CUB_TEST("DeviceSelect::Flagged works for very large number of items",
         "[device][select_flagged][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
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
  constexpr offset_t match_every_nth = 1000000;
  const auto in                      = cuda::counting_iterator(static_cast<type>(0));
  const auto flags_in = cuda::transform_iterator(in, mod_n<offset_t>{static_cast<offset_t>(match_every_nth)});

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);

  // Run test
  const offset_t expected_num_copied = (num_items + match_every_nth - offset_t{1}) / match_every_nth;
  auto out                           = c2h::make_device_buffer<type>(stream, expected_num_copied, cuda::no_init);
  select_flagged(in, flags_in, out.data(), num_selected_out.data(), num_items, stream);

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
