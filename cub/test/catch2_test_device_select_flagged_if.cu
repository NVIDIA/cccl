// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/prefetch.cuh> // IWYU pragma: keep
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/dispatch_common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_select_if.cuh> // IWYU pragma: keep

#include <thrust/device_ptr.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <cuda/stream>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>

#include <vector_types.h>

#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <typename PredOpT>
struct predicate_op_wrapper_t
{
  PredOpT if_pred;
  template <typename FlagT, typename ItemT>
  __host__ __device__ bool operator()(cuda::std::tuple<FlagT, ItemT> tuple) const
  {
    const auto flag = cuda::std::get<0>(tuple);
    return static_cast<bool>(if_pred(flag));
  }
};

template <class T, class FlagT, class Pred>
static cuda::host_buffer<T> get_reference(
  cuda::stream_ref stream, const cuda::host_buffer<T>& in, const cuda::host_buffer<FlagT>& flags, Pred if_predicate)
{
  const auto num_selected  = static_cast<std::size_t>(std::count_if(flags.begin(), flags.end(), if_predicate));
  auto reference           = c2h::make_host_buffer<T>(stream, num_selected, cuda::no_init);
  const auto zipped_in_it  = cuda::make_zip_iterator(flags.begin(), in.begin());
  const auto zipped_out_it = cuda::make_zip_iterator(cuda::discard_iterator(), reference.begin());
  std::copy_if(zipped_in_it, zipped_in_it + in.size(), zipped_out_it, predicate_op_wrapper_t<Pred>{if_predicate});
  return reference;
}

template <typename T>
void require_flagged_if_output(
  cuda::stream_ref stream, const cuda::device_buffer<T>& output, const cuda::host_buffer<T>& reference)
{
  // Custom environments may select the default stream, which does not identify its device.
  auto actual = c2h::make_host_buffer<T>(stream, c2h::current_device(), reference.size(), cuda::no_init);
  c2h::copy_to_host(stream, output.first(reference.size()), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(reference));
}

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::FlaggedIf, select_flagged_if);

// %PARAM% TEST_LAUNCH lid 0:1:2

using custom_t = c2h::custom_type_t<c2h::equal_comparable_t>;

struct is_even_t : cuda::__is_even
{
  using __is_even::operator();

  template <template <typename> class... Policies>
  __host__ __device__ bool operator()(c2h::custom_type_t<Policies...> elem) const
  {
    return cuda::__is_even{}(elem.key);
  }
};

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
                 custom_t>;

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
                 custom_t>;

using flag_types = c2h::type_list<std::uint8_t, std::uint64_t, custom_t>;

CUB_TEST("DeviceSelect::FlaggedIf can run with empty input", "[device][select_flagged_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto in           = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto flags        = c2h::make_device_buffer<int>(stream, num_items, 0);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged_if(
    in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::FlaggedIf handles all matched", "[device][select_flagged_if]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  const auto flags    = c2h::make_device_buffer<int>(stream, num_items, 0);
  const auto input    = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged_if(
    in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, cuda::always_true{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, input.h_items));
}

CUB_TEST("DeviceSelect::FlaggedIf handles no matched", "[device][select_flagged_if]", CUB_SMALL, types)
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

  select_flagged_if(
    in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, cuda::always_false{}, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::FlaggedIf does not change input and is stable",
         "[device][select_flagged_if]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t, std::uint64_t>,
         flag_types)
{
  const auto stream = c2h::make_current_device_stream();

  using input_type = typename c2h::get<0, TestType>;
  using flag_type  = typename c2h::get<1, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<input_type>(stream, num_items, input_type{});
  const auto input    = c2h::gen_buffers<input_type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const is_even_t is_even{};

  const auto flag_input    = c2h::gen_buffers<flag_type>(stream, C2H_SEED(1), num_items);
  const auto& flags        = flag_input.d_items;
  const auto reference_out = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected   = static_cast<int>(reference_out.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged_if(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, is_even, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  REQUIRE_THAT_QUIET(in, c2h::Equals(stream, input.h_items));

  // Check both the selected prefix and the untouched, zero-initialized tail.
  const auto actual = c2h::make_host_buffer<input_type>(stream, out.first(out.size()));
  stream.sync();
  REQUIRE(std::all_of(actual.begin() + num_selected, actual.end(), cuda::equal_to_value{input_type{}}));
  REQUIRE_THAT_QUIET(actual.first(reference_out.size()), Catch::Matchers::RangeEquals(reference_out));
}

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#  include <cuda/devices>
#  include <cuda/execution.tune.h>
#  include <cuda/std/execution>

#  include <cuda_device_runtime_api.h>
#  include <cuda_runtime_api.h>
#  include <driver_types.h>

CUB_TEST("DeviceSelect::FlaggedIf works with user provided memory and environment",
         "[device][select_if]",
         CUB_SMALL,
         all_types,
         flag_types)
{
  const auto stream = c2h::make_current_device_stream();

  using input_type = typename c2h::get<0, TestType>;
  using flag_type  = typename c2h::get<1, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<input_type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<input_type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  is_even_t is_even{};

  const auto flag_input  = c2h::gen_buffers<flag_type>(stream, C2H_SEED(1), num_items);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::FlaggedIf(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in.data(),
    flags.data(),
    out.data(),
    num_selected_out.data(),
    num_items,
    is_even);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_flagged_if = [&, num_selected](const auto& env) { // Avoid GCC-7 ICE when taking num_selected by reference
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::FlaggedIf(
      static_cast<void*>(nullptr),
      num_bytes,
      in.data(),
      flags.data(),
      out.data(),
      num_selected_out.data(),
      num_items,
      is_even,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::FlaggedIf(
      temp_storage.data(),
      num_bytes,
      in.data(),
      flags.data(),
      out.data(),
      num_selected_out.data(),
      num_items,
      is_even,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected == c2h::read_single(launch_stream, num_selected_out));
    require_flagged_if_output(launch_stream, out, reference);
  };

  // Complete setup before the helper creates an independent stream.
  stream.sync();
  test_with_custom_streams(test_flagged_if);
}

CUB_TEST("DeviceSelect::FlaggedIf works in place with user provided memory and environment",
         "[device][select_if]",
         CUB_SMALL,
         all_types,
         flag_types)
{
  const auto stream = c2h::make_current_device_stream();

  using input_type = typename c2h::get<0, TestType>;
  using flag_type  = typename c2h::get<1, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<input_type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  is_even_t is_even{};

  const auto flag_input  = c2h::gen_buffers<flag_type>(stream, C2H_SEED(1), num_items);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::FlaggedIf(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    in_out.data(),
    flags.data(),
    num_selected_out.data(),
    num_items,
    is_even);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_flagged_if = [&, num_selected](const auto& env) { // Avoid GCC-7 ICE when taking num_selected by reference
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::FlaggedIf(
      static_cast<void*>(nullptr),
      num_bytes,
      in_out.data(),
      flags.data(),
      num_selected_out.data(),
      num_items,
      is_even,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::FlaggedIf(
      temp_storage.data(), num_bytes, in_out.data(), flags.data(), num_selected_out.data(), num_items, is_even, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected == c2h::read_single(launch_stream, num_selected_out));
    require_flagged_if_output(launch_stream, in_out, reference);
  };

  // Complete setup before the helper creates an independent stream.
  stream.sync();
  test_with_custom_streams(test_flagged_if);
}

template <cub::detail::LoadPrefetch Prefetch, cub::SelectImpl SelectionOpt>
struct flagged_if_prefetch_policy_selector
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

CUB_TEST("DeviceSelect::FlaggedIf works with explicit prefetch policies",
         "[device][select_flagged_if][prefetch]",
         CUB_SMALL,
         prefetch_policies,
         selection_policies)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr auto prefetch     = c2h::get<0, TestType>::value;
  constexpr auto selection_op = c2h::get<1, TestType>::value;
  constexpr int num_items     = 100003;

  auto input            = c2h::gen_buffers<int>(stream, C2H_SEED(2), num_items);
  const auto flag_input = c2h::gen_buffers<int>(stream, C2H_SEED(1), num_items);
  const auto& flags     = flag_input.d_items;
  const is_even_t is_even{};
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected = static_cast<int>(reference.size());
  auto num_selected_out  = c2h::make_device_buffer<int>(stream, 1, 0);

  const auto tuned_execution = cuda::execution::tune(flagged_if_prefetch_policy_selector<prefetch, selection_op>{});
  const auto env             = cuda::std::execution::env{cuda::stream_ref{stream}, tuned_execution};

  if constexpr (selection_op == cub::SelectImpl::SelectPotentiallyInPlace)
  {
    auto& in_out = input.d_items;
    REQUIRE(
      cudaSuccess
      == cub::DeviceSelect::FlaggedIf(in_out.data(), flags.data(), num_selected_out.data(), num_items, is_even, env));
    REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
    require_flagged_if_output(stream, in_out, reference);
  }
  else
  {
    const auto& in = input.d_items;
    auto out       = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
    REQUIRE(cudaSuccess
            == cub::DeviceSelect::FlaggedIf(
              in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, is_even, env));
    REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
    require_flagged_if_output(stream, out, reference);
  }
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceSelect::FlaggedIf works with iterators", "[device][select_if]", CUB_SMALL, all_types, flag_types)
{
  const auto stream = c2h::make_current_device_stream();

  using input_type = typename c2h::get<0, TestType>;
  using flag_type  = typename c2h::get<1, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<input_type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<input_type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const is_even_t is_even{};

  const auto flag_input  = c2h::gen_buffers<flag_type>(stream, C2H_SEED(1), num_items);
  const auto& flags      = flag_input.d_items;
  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Preserve coverage of Thrust device-reference proxies.
  select_flagged_if(
    thrust::device_pointer_cast(in.data()),
    thrust::device_pointer_cast(flags.data()),
    thrust::device_pointer_cast(out.data()),
    num_selected_out.data(),
    num_items,
    is_even,
    stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_if_output(stream, out, reference);
}

CUB_TEST("DeviceSelect::FlaggedIf works with pointers", "[device][select_flagged]", CUB_SMALL, types, flag_types)
{
  const auto stream = c2h::make_current_device_stream();

  using input_type = typename c2h::get<0, TestType>;
  using flag_type  = typename c2h::get<1, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto out            = c2h::make_device_buffer<input_type>(stream, num_items, cuda::no_init);
  const auto input    = c2h::gen_buffers<input_type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;

  const is_even_t is_even{};

  const auto flag_input = c2h::gen_buffers<flag_type>(stream, C2H_SEED(1), num_items);
  const auto& flags     = flag_input.d_items;

  const auto reference   = get_reference(stream, input.h_items, flag_input.h_items, is_even);
  const int num_selected = static_cast<int>(reference.size());

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_flagged_if(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, is_even, stream);

  REQUIRE(num_selected == c2h::read_single(stream, num_selected_out));
  require_flagged_if_output(stream, out, reference);
}
