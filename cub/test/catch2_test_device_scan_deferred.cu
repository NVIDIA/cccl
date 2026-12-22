// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/single_pass_scan_operators.cuh> // IWYU pragma: keep
#include <cub/detail/deferred_parameter.cuh>
#include <cub/detail/delay_constructor.cuh> // IWYU pragma: keep
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/input_value.cuh> // IWYU pragma: keep
#include <cub/detail/launcher/cuda_runtime.cuh> // IWYU pragma: keep
#include <cub/detail/null_type.cuh> // IWYU pragma: keep
#include <cub/detail/ptx_version.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/dispatch_common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/dispatch_scan.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/kernels/kernel_scan.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>

#include <thrust/tabulate.h>

#if TEST_LAUNCH == 2
#  include <cuda/algorithm>
#endif // TEST_LAUNCH == 2
#include <cuda/argument>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.determinism.h> // IWYU pragma: keep
#include <cuda/execution.require.h> // IWYU pragma: keep
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <nv/target>

#include <cstddef>
#include <cstdint>
#include <ostream>

#include <cuda_runtime_api.h>

#include "catch2_test_launch_helper.h"
#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveSum, device_exclusive_sum);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveSum, device_inclusive_sum);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveScan, device_exclusive_scan);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScan, device_inclusive_scan);

using deferred_count_t = decltype(cuda::args::deferred{static_cast<int32_t*>(nullptr)});
static_assert(cuda::args::__is_deferred_v<deferred_count_t>);
static_assert(!cuda::args::__is_deferred_v<int32_t>);
static_assert(cub::detail::is_num_items_v<deferred_count_t>);
static_assert(cub::detail::is_num_items_v<int32_t>);
static_assert(cub::detail::is_num_items_v<cuda::args::immediate<int32_t>>);
static_assert(cub::detail::is_num_items_v<cuda::args::immediate<int64_t, cuda::args::static_bounds<0, 1000>>>);
static_assert(cub::detail::is_num_items_v<cuda::args::immediate<float>>);
static_assert(cub::detail::is_num_items_v<cuda::args::immediate<int32_t*>>);
static_assert(cub::detail::is_num_items_v<cuda::args::constant<42>>);
static_assert(!cub::detail::is_num_items_v<cuda::args::deferred_sequence<int*>>);
static_assert(!cub::detail::is_num_items_v<cuda::std::execution::env<>>);
static_assert(cuda::std::is_same_v<cub::detail::num_items_offset_t<deferred_count_t>, uint32_t>);
static_assert(cuda::std::is_same_v<cub::detail::num_items_offset_t<int32_t>, uint32_t>);
static_assert(cuda::std::is_same_v<cub::detail::num_items_offset_t<cuda::args::immediate<int32_t>>, uint32_t>);
static_assert(cuda::std::is_same_v<cub::detail::num_items_offset_t<cuda::args::immediate<int64_t>>, unsigned long long>);

using scan_value_t = int32_t;
using count_t      = int32_t;

template <typename T>
struct modulo_seven_t
{
  _CCCL_HOST_DEVICE_API T operator()(size_t index) const
  {
    return static_cast<T>(index % 7);
  }
};

template <typename InputT,
          typename OutputT,
          typename AccumT,
          typename ScanOpT,
          int TilesPerBatch = cub::detail::scan::lookback_default_tiles_per_batch>
struct small_batch_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::ScanPolicy
  {
    using selector_t =
      cub::detail::scan::policy_selector_from_types<const InputT*, OutputT*, AccumT, uint64_t, ScanOpT>;
    auto policy                       = selector_t{}(cc);
    policy.algorithm                  = cub::ScanAlgorithm::lookback;
    policy.lookback.threads_per_block = 128;
    policy.lookback.items_per_thread  = 1;
    policy.lookback.tiles_per_batch   = TilesPerBatch;
    return policy;
  }
};

template <typename InputT,
          typename OutputT,
          typename AccumT,
          typename ScanOpT,
          int TilesPerBatch          = cub::detail::scan::lookahead_default_tiles_per_batch,
          int NumBuffers             = 2,
          int CompletedTilesPerFlush = 8>
struct lookahead_preferred_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::ScanPolicy
  {
    auto policy = small_batch_policy_selector<InputT, OutputT, AccumT, ScanOpT>{}(cc);
    using selector_t =
      cub::detail::scan::policy_selector_from_types<const InputT*, OutputT*, AccumT, uint64_t, ScanOpT, false, true>;
    if (selector_t{}(cc).algorithm == cub::ScanAlgorithm::lookahead)
    {
      policy.algorithm                           = cub::ScanAlgorithm::lookahead;
      policy.lookahead                           = cub::ScanLookaheadPolicy{1, 4, 1};
      policy.lookahead.tiles_per_batch           = TilesPerBatch;
      policy.lookahead.num_buffers               = NumBuffers;
      policy.lookahead.completed_tiles_per_flush = CompletedTilesPerFlush;
    }
    return policy;
  }
};

using lookahead_preferred_int_policy =
  lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>;
using default_deferred_int_policy = cub::detail::scan::
  policy_selector_from_types<const scan_value_t*, scan_value_t*, scan_value_t, uint32_t, cuda::std::plus<>, false, true>;
using default_immediate_int_policy = cub::detail::scan::
  policy_selector_from_types<const scan_value_t*, scan_value_t*, scan_value_t, uint32_t, cuda::std::plus<>>;
using default_batch_int_policy = cub::detail::scan::batch_policy_selector<default_deferred_int_policy>;
static_assert(default_batch_int_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay.kind
              == cub::LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold);
static_assert(default_deferred_int_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay
              == default_immediate_int_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay);
static_assert(default_immediate_int_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay.kind
              == cub::LookbackDelayAlgorithm::fixed_delay);

using default_stable_deferred_float_policy =
  cub::detail::scan::policy_selector_from_types<const float*, float*, float, uint32_t, cuda::std::plus<>, true, true>;
using default_stable_immediate_float_policy =
  cub::detail::scan::policy_selector_from_types<const float*, float*, float, uint32_t, cuda::std::plus<>, true>;

// SM90 deferred counts use the SM100 lookahead policy whenever lookahead is available, while SM90 immediate counts stay
// on look-back.
static_assert(default_deferred_int_policy{}(cuda::compute_capability{9, 0}).algorithm
              == default_immediate_int_policy{}(cuda::compute_capability{10, 0}).algorithm);
static_assert(default_deferred_int_policy{}(cuda::compute_capability{10, 0}).algorithm
              == default_immediate_int_policy{}(cuda::compute_capability{10, 0}).algorithm);
static_assert(default_immediate_int_policy{}(cuda::compute_capability{9, 0}).algorithm == cub::ScanAlgorithm::lookback);
static_assert(default_deferred_int_policy{}(cuda::compute_capability{8, 9}).algorithm == cub::ScanAlgorithm::lookback);
static_assert(default_deferred_int_policy{}(cuda::compute_capability{10, 0}).lookback.tiles_per_batch == 65536);
static_assert(default_immediate_int_policy{}(cuda::compute_capability{10, 0}).lookback.tiles_per_batch == 65536);
static_assert(default_stable_deferred_float_policy{}(cuda::compute_capability{9, 0}).algorithm
              == default_stable_immediate_float_policy{}(cuda::compute_capability{9, 0}).algorithm);
static_assert(default_stable_deferred_float_policy{}(cuda::compute_capability{10, 0}).algorithm
              == default_stable_immediate_float_policy{}(cuda::compute_capability{10, 0}).algorithm);

// DeviceScan runs the policy that PolicySelector returns for the PTX version this device executes, so on pre-SM90
// devices or toolchains without lookahead it silently runs look-back. Lookahead tests call this to skip visibly
// instead, and size their inputs from the returned policy.
template <typename PolicySelector = lookahead_preferred_int_policy>
static cub::ScanLookaheadPolicy lookahead_policy_or_skip()
{
  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));
  const cub::ScanPolicy policy = PolicySelector{}(cc);
  if (policy.algorithm != cub::ScanAlgorithm::lookahead)
  {
    SKIP("DeviceScan selects look-back instead of lookahead for SM"
         << cc.get() << " with this toolchain, see policy_selector::can_use_lookahead");
  }
  return policy.lookahead;
}

struct is_even_t
{
  _CCCL_DEVICE_API bool operator()(scan_value_t value) const
  {
    return value % 2 == 0;
  }
};

struct less_than_t
{
  scan_value_t bound;

  _CCCL_HOST_DEVICE_API bool operator()(scan_value_t value) const
  {
    return value < bound;
  }
};

template <typename WordT>
struct affine_t
{
  WordT scale;
  WordT shift;

  friend std::ostream& operator<<(std::ostream& os, affine_t value)
  {
    return os << "{ " << value.scale << ", " << value.shift << " }";
  }

  friend bool operator==(affine_t lhs, affine_t rhs)
  {
    return lhs.scale == rhs.scale && lhs.shift == rhs.shift;
  }
};

using affine_value_t = affine_t<uint32_t>;

struct compose_affine_t
{
  template <typename WordT>
  _CCCL_HOST_DEVICE_API affine_t<WordT> operator()(affine_t<WordT> lhs, affine_t<WordT> rhs) const
  {
    return {rhs.scale * lhs.scale, (rhs.scale * lhs.shift) + rhs.shift};
  }
};

struct select_then_scan_t
{
  template <typename InputIteratorT,
            typename SelectedOutputIteratorT,
            typename NumSelectedIteratorT,
            typename ScanOutputIteratorT,
            typename NumItemsT,
            typename SelectOpT>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(
    uint8_t* d_temp_storage,
    size_t& temp_storage_bytes,
    InputIteratorT d_in,
    SelectedOutputIteratorT d_selected_out,
    NumSelectedIteratorT d_num_selected_out,
    ScanOutputIteratorT d_scan_out,
    NumItemsT num_items,
    SelectOpT select_op,
    cudaStream_t stream = nullptr) const
  {
    size_t select_temp_storage_bytes{};
    if (const cudaError_t error = cub::DeviceSelect::If(
          nullptr, select_temp_storage_bytes, d_in, d_selected_out, d_num_selected_out, num_items, select_op, stream);
        error != cudaSuccess)
    {
      return error;
    }

    const auto deferred_num_items = cuda::args::deferred{d_num_selected_out};
    size_t scan_temp_storage_bytes{};
    if (const cudaError_t error = cub::DeviceScan::ExclusiveSum(
          nullptr, scan_temp_storage_bytes, d_selected_out, d_scan_out, deferred_num_items, stream);
        error != cudaSuccess)
    {
      return error;
    }

    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, scan_temp_storage_bytes);
      return cudaSuccess;
    }

    if (const cudaError_t error = cub::DeviceSelect::If(
          d_temp_storage,
          select_temp_storage_bytes,
          d_in,
          d_selected_out,
          d_num_selected_out,
          num_items,
          select_op,
          stream);
        error != cudaSuccess)
    {
      return error;
    }

    return cub::DeviceScan::ExclusiveSum(
      d_temp_storage, scan_temp_storage_bytes, d_selected_out, d_scan_out, deferred_num_items, stream);
  }
};

CUB_TEST("DeviceScan::ExclusiveSum consumes a count produced by DeviceSelect::If", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t num_items = 100'000;

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<scan_value_t>(stream, num_items, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), input.subspan(0), scan_value_t{0}, scan_value_t{9});

  auto selected_items      = c2h::make_device_buffer<scan_value_t>(stream, num_items, scan_value_t{-1});
  auto device_num_selected = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});

  auto output = c2h::make_device_buffer<scan_value_t>(stream, num_items, scan_value_t{-1});

  launch(select_then_scan_t{},
         input.data(),
         selected_items.data(),
         device_num_selected.data(),
         output.data(),
         num_items,
         is_even_t{},
         stream);

  const count_t selected_count = c2h::read_single(stream, device_num_selected);
  REQUIRE(selected_count >= count_t{0});
  REQUIRE(selected_count <= num_items);

  auto host_selected = c2h::make_host_buffer<scan_value_t>(stream, selected_items);
  auto expected      = c2h::make_host_buffer<scan_value_t>(stream, num_items, scan_value_t{-1});
  stream.sync();
  compute_exclusive_scan_reference(
    host_selected.begin(),
    host_selected.begin() + selected_count,
    expected.begin(),
    scan_value_t{0},
    cuda::std::plus<>{});
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceScan entry points accept deferred num_items", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 10'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{2}, count_t{1'000}, capacity);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{2});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};

  const auto check = [&](auto expected_at) {
    const auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
    stream.sync();
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host_output[i] == expected_at(i));
    }
    if (num_items < capacity)
    {
      REQUIRE(host_output[num_items] == scan_value_t{-1});
    }
  };

  device_exclusive_sum(input.begin(), output.begin(), count, stream);
  check([](count_t i) {
    return scan_value_t{2} * i;
  });

  c2h::fill(stream, output, scan_value_t{-1});
  device_inclusive_sum(input.begin(), output.begin(), count, stream);
  check([](count_t i) {
    return scan_value_t{2} * (i + 1);
  });

  c2h::fill(stream, output, scan_value_t{-1});
  device_exclusive_scan(input.begin(), output.begin(), cuda::std::plus<>{}, scan_value_t{7}, count, stream);
  check([](count_t i) {
    return scan_value_t{7} + (scan_value_t{2} * i);
  });

  c2h::fill(stream, output, scan_value_t{-1});
  device_inclusive_scan(input.begin(), output.begin(), cuda::std::plus<>{}, count, stream);
  check([](count_t i) {
    return scan_value_t{2} * (i + 1);
  });
}

// The in-place entry points take num_items where the out-of-place ones take an output iterator, so they are
// separated by a constraint on the trailing environment parameter. A deferred count has to land on the in-place
// overload here and on the out-of-place one when an output iterator is present.
CUB_TEST("DeviceScan in-place entry points accept deferred num_items", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 10'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, capacity);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  const auto count            = cuda::args::deferred{device_num_items.data()};

  // Items past num_items must be left untouched, which also proves the deferred count reached the kernel.
  const auto check = [&](const cuda::device_buffer<scan_value_t>& result, auto expected_at) {
    const auto host = c2h::make_host_buffer<scan_value_t>(stream, result);
    stream.sync();
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host[i] == expected_at(i));
    }
    if (num_items < capacity)
    {
      REQUIRE(host[num_items] == scan_value_t{2});
    }
  };

  auto data = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(data.begin(), count, stream));
  check(data, [](count_t i) {
    return scan_value_t{2} * i;
  });

  c2h::fill(stream, data, scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(data.begin(), count, stream));
  check(data, [](count_t i) {
    return scan_value_t{2} * (i + 1);
  });

  c2h::fill(stream, data, scan_value_t{2});
  REQUIRE(
    cudaSuccess == cub::DeviceScan::ExclusiveScan(data.begin(), cuda::std::plus<>{}, scan_value_t{7}, count, stream));
  check(data, [](count_t i) {
    return scan_value_t{7} + (scan_value_t{2} * i);
  });

  c2h::fill(stream, data, scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveScan(data.begin(), cuda::std::plus<>{}, count, stream));
  check(data, [](count_t i) {
    return scan_value_t{2} * (i + 1);
  });
}

// InclusiveScanInit accepts a deferred count both with an immediate initial value and with a deferred one, i.e. with
// the problem size and the seed each read from device memory.
CUB_TEST("DeviceScan::InclusiveScanInit accepts a deferred num_items", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 10'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, capacity);
  CAPTURE(num_items);

  constexpr scan_value_t init = 7;
  const auto stream           = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{2});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  const auto device_init      = c2h::make_device_buffer<scan_value_t>(stream, 1, init);
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};

  const auto check = [&] {
    const auto host = c2h::make_host_buffer<scan_value_t>(stream, output);
    stream.sync();
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host[i] == init + (scan_value_t{2} * (i + 1)));
    }
    if (num_items < capacity)
    {
      REQUIRE(host[num_items] == scan_value_t{-1});
    }
  };

  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), cuda::std::plus<>{}, init, count, stream));
  check();

  c2h::fill(stream, output, scan_value_t{-1});
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScanInit(
      input.begin(), output.begin(), cuda::std::plus<>{}, cuda::args::deferred{device_init.data()}, count, stream));
  check();
}

CUB_TEST("DeviceScan with a deferred size accepts a custom lookback policy", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity  = 10'000;
  constexpr count_t num_items = 1'000;

  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};
  const auto env   = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::tune(small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));
  const auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
  stream.sync();
  for (count_t i = 0; i < num_items; ++i)
  {
    REQUIRE(host_output[i] == i);
  }
}

using lookahead_batch_configs = c2h::type_list<
  lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, 1, 2, 8>,
  lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, 17, 3, 1>,
  lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, 2049, 3, 8>,
  lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, 33, 4, 128>>;

struct tuned_exclusive_scan_t
{
  template <typename InputIteratorT, typename OutputIteratorT, typename NumItemsT, typename PolicySelector>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(
    uint8_t* storage,
    size_t& storage_bytes,
    InputIteratorT input,
    OutputIteratorT output,
    NumItemsT num_items,
    PolicySelector policy_selector,
    cudaStream_t stream = nullptr) const
  {
    return cub::detail::scan::dispatch(
      storage,
      storage_bytes,
      input,
      output,
      cuda::std::plus<>{},
      cub::detail::InputValue<scan_value_t>{7},
      num_items,
      stream,
      policy_selector);
  }
};

CUB_TEST("DeviceScan honors lookahead batch tuning across buffer reuse",
         "[device][scan][deferred][lookahead_tuning]",
         CUB_SMALL,
         lookahead_batch_configs)
{
  using policy_selector_t         = c2h::get<0, TestType>;
  using large_count_t             = int64_t;
  const auto policy               = lookahead_policy_or_skip<policy_selector_t>();
  const large_count_t batch_items = large_count_t{policy.tiles_per_batch} * policy.tile_size();
  const large_count_t ring_items  = policy.num_buffers * batch_items;
  const large_count_t max_items   = (2 * policy.num_buffers + 1) * batch_items + 17;
  // Exact boundaries of the first batch and of the first ring wrap, then a count that wraps the ring more than twice.
  const large_count_t num_items = GENERATE_COPY(
    large_count_t{0},
    large_count_t{1},
    batch_items - 1,
    batch_items,
    batch_items + 1,
    ring_items - 1,
    ring_items,
    ring_items + 1,
    max_items);
  CAPTURE(num_items, policy.tiles_per_batch, policy.num_buffers, policy.completed_tiles_per_flush);

  // Tile aggregates of a modulo-7 input repeat every 7 tiles, and no slot-reuse distance of these configs is a multiple
  // of 7, so a stale tile state from a recycled ring slot changes the output.
  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<scan_value_t>(stream, num_items + 1, cuda::no_init);
  thrust::tabulate(c2h::device_policy.on(stream.get()), input.begin(), input.end(), modulo_seven_t<scan_value_t>{});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, num_items + 1, scan_value_t{-1});
  const auto host_input       = c2h::make_host_buffer<scan_value_t>(stream, input);
  stream.sync();
  auto expected = c2h::make_host_buffer<scan_value_t>(stream, num_items + 1, scan_value_t{-1});
  compute_exclusive_scan_reference(
    host_input.begin(), host_input.begin() + num_items, expected.begin(), scan_value_t{7}, cuda::std::plus<>{});

  const auto count_ptr = device_num_items.data();
  const auto count     = cuda::args::deferred{count_ptr};
  launch(tuned_exclusive_scan_t{}, input.begin(), output.begin(), count, policy_selector_t{}, stream);
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));

  const auto bounded_count = cuda::args::deferred{count_ptr, cuda::args::bounds(large_count_t{0}, max_items)};
  c2h::fill(stream, output, scan_value_t{-1});
  launch(tuned_exclusive_scan_t{}, input.begin(), output.begin(), bounded_count, policy_selector_t{}, stream);
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

// The tests below drive cub::DeviceScan directly rather than through the launch helper, either because they
// need explicit streams, graph capture or repeated invocations. Running them once, under the direct-launch
// variant, avoids rebuilding identical work for every TEST_LAUNCH value.
#if TEST_LAUNCH == 0
CUB_TEST("DeviceScan batch kernel getters use the batch policy selector", "[device][scan][deferred][batch]", CUB_SMALL)
{
  using tile_state_t    = cub::ScanTileState<scan_value_t>;
  using kernel_source_t = cub::detail::scan::DeviceScanKernelSource<
    default_deferred_int_policy,
    const scan_value_t*,
    scan_value_t*,
    cuda::std::plus<>,
    cub::NullType,
    uint32_t,
    count_t*,
    scan_value_t,
    cub::ForceInclusive::Yes,
    false,
    true>;
  const auto expected_init =
    &cub::detail::scan::DeviceScanBatchInitKernel<default_batch_int_policy, tile_state_t, scan_value_t>;
  const auto expected_scan = &cub::detail::scan::DeviceScanBatchKernel<
    default_batch_int_policy,
    const scan_value_t*,
    scan_value_t*,
    tile_state_t,
    cuda::std::plus<>,
    cub::NullType,
    uint32_t,
    count_t*,
    scan_value_t,
    true>;

  REQUIRE(kernel_source_t::BatchInitKernel() == expected_init);
  REQUIRE(kernel_source_t::BatchScanKernel() == expected_scan);
}

CUB_TEST("DeviceScan with a deferred size preserves a lookahead policy", "[device][scan][deferred]", CUB_SMALL)
{
  lookahead_policy_or_skip();
  constexpr count_t capacity  = 10'000;
  constexpr count_t num_items = 1'000;

  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(lookahead_preferred_int_policy{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));
  const auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
  stream.sync();
  for (count_t i = 0; i < num_items; ++i)
  {
    REQUIRE(host_output[i] == i);
  }
}

static __global__ void publish_scan_count_pdl(count_t* count, count_t value)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
  // Give the dependent scan time to launch before its count is written.
  NV_IF_TARGET(NV_PROVIDES_SM_70, __nanosleep(100'000););
  *count = value;
}

// The scan's init kernel waits for the producer before the scan kernel launches, so this covers the ordering of the
// whole dispatch after a PDL producer, but cannot detect a missing wait in the scan kernel itself.
CUB_TEST("DeviceScan lookahead reads deferred counts after PDL producers complete",
         "[device][scan][deferred][lookahead_pdl]",
         CUB_SMALL)
{
  const cub::detail::TripleChevronFactory launcher{};
  using policy_selector_t =
    lookahead_preferred_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, 17>;
  // Lookahead only runs on SM90+, which PDL needs as well.
  const auto policy         = lookahead_policy_or_skip<policy_selector_t>();
  const count_t batch_items = policy.tiles_per_batch * policy.tile_size();
  const count_t capacity    = (5 * batch_items) + 17;
  const bool batched        = GENERATE(false, true);
  const count_t upper_bound = batched ? capacity : batch_items;
  const count_t num_items   = GENERATE_COPY(count_t{0}, count_t{1}, upper_bound);
  CAPTURE(batched, num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input     = c2h::make_device_buffer<scan_value_t>(stream, capacity + 1, scan_value_t{1});
  auto output          = c2h::make_device_buffer<scan_value_t>(stream, capacity + 1, scan_value_t{-1});
  auto device_count    = c2h::make_device_buffer<count_t>(stream, 1, count_t{0});
  const auto count_ptr = device_count.data();
  const auto count     = cuda::args::deferred{count_ptr, cuda::args::bounds(count_t{0}, upper_bound)};

  size_t storage_bytes = 0;
  REQUIRE(cudaSuccess
          == tuned_exclusive_scan_t{}(
            nullptr, storage_bytes, input.begin(), output.begin(), count, policy_selector_t{}, stream.get()));
  auto storage = c2h::make_device_buffer<uint8_t>(stream, storage_bytes, cuda::no_init);
  REQUIRE(cudaSuccess == launcher(1, 1, 0, stream.get(), true).doit(publish_scan_count_pdl, count_ptr, num_items));
  REQUIRE(cudaSuccess
          == tuned_exclusive_scan_t{}(
            storage.data(), storage_bytes, input.begin(), output.begin(), count, policy_selector_t{}, stream.get()));

  auto expected = c2h::make_host_buffer<scan_value_t>(stream, capacity + 1, scan_value_t{-1});
  for (count_t index = 0; index < num_items; ++index)
  {
    expected[index] = scan_value_t{7} + index;
  }
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceScan bounded lookahead skips initial and stolen tiles beyond the actual count",
         "[device][scan][deferred][lookahead_bounded]",
         CUB_SMALL)
{
  using large_count_t              = int64_t;
  const auto policy                = lookahead_policy_or_skip();
  const large_count_t tile_items   = policy.tile_size();
  constexpr large_count_t capacity = 1 << 20;
  const large_count_t upper_bound  = policy.tiles_per_batch * tile_items;
  const large_count_t num_items    = GENERATE_COPY(
    large_count_t{0}, large_count_t{1}, tile_items - 1, tile_items, tile_items + 1, (1024 * tile_items) + 17, capacity);
  CAPTURE(num_items);

  // Only the actual input range must be accessible, even when the declared upper bound is much larger.
  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity + 1, scan_value_t{-1});
  const auto count = cuda::args::deferred{device_num_items.data(), cuda::args::bounds(large_count_t{0}, upper_bound)};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(lookahead_preferred_int_policy{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));

  auto expected = c2h::make_host_buffer<scan_value_t>(stream, capacity + 1, scan_value_t{-1});
  for (large_count_t index = 0; index < num_items; ++index)
  {
    expected[index] = static_cast<scan_value_t>(index);
  }
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

// The ring tests use batches of 1 and 47 tiles of 128 items, so 64 batches take at most about 385k items and still wrap
// the two-slot ring 32 times. One-tile batches run the tiles_per_batch == 1 paths. 47-tile batches, which are not a
// multiple of 32, run both the full and the partial 32-tile lookahead windows on top of an incoming batch prefix.
using lookahead_ring_tiles_per_batch = c2h::enum_type_list<int, 1, 47>;
// 64-bit words make the tile state larger than 16 bytes, so lookahead publishes it without a single atomic store.
using affine_words = c2h::type_list<uint32_t, uint64_t>;

CUB_TEST("DeviceScan lookahead ring buffers preserve noncommutative order",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch,
         affine_words)
{
  using large_count_t = int64_t;
  using word_t        = c2h::get<1, TestType>;
  using value_t       = affine_t<word_t>;
  using policy_selector_t =
    lookahead_preferred_policy_selector<value_t, value_t, value_t, compose_affine_t, c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_selector_t>();
  const large_count_t num_items = 64 * large_count_t{policy.tiles_per_batch} * policy.tile_size() + 17;

  // Odd scales are invertible modulo 2^n, so a wrong batch prefix changes every later output, not just the first few.
  const auto stream = c2h::make_current_device_stream();

  auto host_input = c2h::make_host_buffer<value_t>(stream, num_items, cuda::no_init);
  for (large_count_t index = 0; index < num_items; ++index)
  {
    host_input[index] = value_t{static_cast<word_t>((2 * (index % 3)) + 1), static_cast<word_t>(index % 5)};
  }
  const auto input            = c2h::make_device_buffer<value_t>(stream, host_input);
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto expected               = c2h::make_host_buffer<value_t>(stream, num_items, cuda::no_init);
  const auto count            = cuda::args::deferred{device_num_items.data()};
  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(policy_selector_t{})};

  compute_inclusive_scan_reference(
    host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, value_t{1, 0});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveScan(input.begin(), output.begin(), compose_affine_t{}, count, env));
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));

  // The even initial scale makes every output differ from the scan above, so stale outputs cannot pass.
  const value_t init{2, 3};
  compute_inclusive_scan_reference(host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, init);
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), compose_affine_t{}, init, count, env));
  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceScan lookahead ring buffers make progress on concurrent streams",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch)
{
  using large_count_t = int64_t;
  using policy_selector_t =
    lookahead_preferred_policy_selector<scan_value_t,
                                        scan_value_t,
                                        scan_value_t,
                                        cuda::std::plus<>,
                                        c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_selector_t>();
  const large_count_t num_items = 64 * large_count_t{policy.tiles_per_batch} * policy.tile_size() + 17;

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<scan_value_t>(stream, num_items, cuda::no_init);
  thrust::tabulate(c2h::device_policy.on(stream.get()), input.begin(), input.end(), modulo_seven_t<scan_value_t>{});
  auto expected = c2h::make_host_buffer<scan_value_t>(stream, input);
  stream.sync();
  compute_exclusive_scan_reference(
    expected.begin(), expected.end(), expected.begin(), scan_value_t{0}, cuda::std::plus<>{});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto first                  = c2h::make_device_buffer<scan_value_t>(stream, num_items, scan_value_t{-1});
  auto second                 = c2h::make_device_buffer<scan_value_t>(stream, num_items, scan_value_t{-1});
  const auto count            = cuda::args::deferred{device_num_items.data()};

  const auto first_stream  = c2h::make_current_device_stream();
  const auto second_stream = c2h::make_current_device_stream();

  const auto tuning = cuda::execution::tune(policy_selector_t{});
  first_stream.wait(stream);
  second_stream.wait(stream);

  const auto first_env  = cuda::std::execution::env{cuda::stream_ref{first_stream}, tuning};
  const auto second_env = cuda::std::execution::env{cuda::stream_ref{second_stream}, tuning};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, first_env));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count, second_env));
  first_stream.sync();
  second_stream.sync();

  REQUIRE_THAT_QUIET(first, c2h::Equals(stream, expected));
  REQUIRE_THAT_QUIET(second, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceScan lookahead ring buffers are bitwise reproducible under run_to_run",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch)
{
  using large_count_t = int64_t;
  using policy_selector_t =
    lookahead_preferred_policy_selector<float, float, float, cuda::std::plus<>, c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_selector_t>();
  const large_count_t num_items = 64 * large_count_t{policy.tiles_per_batch} * policy.tile_size() + 17;

  const auto stream = c2h::make_current_device_stream();

  auto input                  = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), cuda::no_init);
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto first                  = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), cuda::no_init);
  auto repeat                 = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), cuda::no_init);
  const auto count            = cuda::args::deferred{device_num_items.data()};
  const auto env              = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::run_to_run),
    cuda::execution::tune(policy_selector_t{})};

  // Small integers keep every partial sum exact, so the stable order must match the host reference exactly.
  thrust::tabulate(c2h::device_policy.on(stream.get()), input.begin(), input.end(), modulo_seven_t<float>{});
  auto expected = c2h::make_host_buffer<float>(stream, input);
  stream.sync();
  compute_exclusive_scan_reference(expected.begin(), expected.end(), expected.begin(), 0.0f, cuda::std::plus<>{});
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  REQUIRE_THAT_QUIET(first, c2h::Equals(stream, expected));

  // Wide-range values round, so only a fixed reduction order reproduces bit for bit.
  c2h::gen(stream, C2H_SEED(1), input.subspan(0), -1.0e5f, 1.0e5f);
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  for (int iteration = 0; iteration < 3; ++iteration)
  {
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), repeat.begin(), count, env));
    auto host_first  = c2h::make_host_buffer<float>(stream, first);
    auto host_repeat = c2h::make_host_buffer<float>(stream, repeat);
    stream.sync();
    REQUIRE_THAT_QUIET(host_repeat.subspan(0), detail::BitwiseEqualsRange(host_first.subspan(0)));
  }
}

CUB_TEST("DeviceScan immediate and constant counts select the correct overloads", "[device][scan][arguments]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const auto input    = c2h::make_device_buffer<scan_value_t>(stream, {1, 2, 3, 4});
  const auto expected = c2h::make_device_buffer<scan_value_t>(stream, {0, 1, 3, 6});

  const auto check = [&](auto count) {
    auto output = c2h::make_device_buffer<scan_value_t>(stream, input.size(), scan_value_t{});
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, stream));
    {
      auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
      stream.sync();
      REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
    }

    auto data = c2h::make_device_buffer<scan_value_t>(stream, input);
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(data.begin(), count, stream));
    {
      auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
      stream.sync();
      REQUIRE_THAT_QUIET(data, c2h::Equals(stream, host_reference));
    }

    c2h::fill(stream, output, scan_value_t{-1});
    device_exclusive_sum(input.begin(), output.begin(), count, stream);
    {
      auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
      stream.sync();
      REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
    }
  };
  check(cuda::args::immediate{4});
  check(cuda::args::constant<4>{});
}

// Smoke-tests the default fixed-storage path. Batch transitions are covered by the small-tile policies.
CUB_TEST("DeviceScan::ExclusiveSum handles an unbounded deferred int64 count with fixed storage",
         "[device][scan][deferred][batch]",
         CUB_SMALL)
{
  using large_count_t               = int64_t;
  constexpr large_count_t num_items = 5'000'000;

  const auto stream = c2h::make_current_device_stream();

  const auto input = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto expected = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  auto output   = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});

  const auto deferred_num_items = cuda::args::deferred{device_num_items.data()};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items, stream));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), deferred_num_items, stream));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }
}

using scan_batch_sizes = c2h::enum_type_list<int, cub::detail::scan::lookback_default_tiles_per_batch, 1, 17, 128>;
using custom_scan_batch_sizes = c2h::enum_type_list<int, cub::detail::scan::lookback_default_tiles_per_batch, 17>;

CUB_TEST("DeviceScan reusable lookback batches handle exact boundaries",
         "[device][scan][deferred][batch]",
         CUB_SMALL,
         scan_batch_sizes)
{
  constexpr int configured_batch_tiles = c2h::get<0, TestType>::value;
  using large_count_t                  = int64_t;
  constexpr large_count_t batch_items  = configured_batch_tiles * large_count_t{128};
  using policy_selector_t =
    small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, configured_batch_tiles>;
  const large_count_t num_items = GENERATE_COPY(
    large_count_t{0},
    large_count_t{1},
    batch_items - 1,
    batch_items,
    batch_items + 1,
    2 * batch_items,
    (2 * batch_items) + 17);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto expected  = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  auto output    = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(policy_selector_t{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items, env));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            input.begin(), output.begin(), cuda::args::deferred{device_num_items.data()}, env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }

  const auto count_ptr       = device_num_items.data();
  const auto unbounded_count = cuda::args::deferred{count_ptr};
  const auto bounded_count =
    cuda::args::deferred<const large_count_t*, cuda::args::static_bounds<large_count_t{0}, (8 * batch_items) + 17>>{
      count_ptr};
  const auto query_storage = [&](auto count) {
    size_t bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::detail::scan::dispatch(
        nullptr,
        bytes,
        input.begin(),
        output.begin(),
        cuda::std::plus<>{},
        cub::detail::InputValue<scan_value_t>{0},
        count,
        stream.get(),
        policy_selector_t{}));
    return bytes;
  };
  // Both bounds exceed the configured batch size, so temporary storage must stay bounded by that size.
  REQUIRE(query_storage(unbounded_count) == query_storage(bounded_count));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), bounded_count, env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }

  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(input.begin(), expected.begin(), num_items, env));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveSum(
            input.begin(), output.begin(), cuda::args::deferred{device_num_items.data()}, env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }

  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScan(
            input.begin(), expected.begin(), cuda::std::plus<>{}, scan_value_t{7}, num_items, env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScan(
      input.begin(),
      output.begin(),
      cuda::std::plus<>{},
      scan_value_t{7},
      cuda::args::deferred{device_num_items.data()},
      env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }

  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(input.begin(), expected.begin(), cuda::std::plus<>{}, num_items, env));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            input.begin(), output.begin(), cuda::std::plus<>{}, cuda::args::deferred{device_num_items.data()}, env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }
}

template <cub::LookbackDelayAlgorithm Kind, unsigned int Delay, unsigned int L2WriteLatency>
struct batch_wait_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::ScanPolicy
  {
    auto policy = small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>{}(cc);
    constexpr auto delay_policy = cub::detail::scan::make_batched_delay_policy({Kind, Delay, L2WriteLatency});
    using delay_constructor_t =
      cub::detail::delay_constructor_t<delay_policy.kind, delay_policy.delay, delay_policy.l2_write_latency>;
    static_assert(cub::detail::lookback_delay_policy_from_type<delay_constructor_t> == delay_policy);
    static_assert(cub::detail::scan::make_batched_delay_policy(delay_policy) == delay_policy);
    if constexpr (Kind == cub::LookbackDelayAlgorithm::fixed_delay || Kind == cub::LookbackDelayAlgorithm::no_delay)
    {
      static_assert(delay_policy.kind == cub::LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold);
      static_assert(delay_policy.delay == (Kind == cub::LookbackDelayAlgorithm::no_delay ? 0 : Delay));
      static_assert(delay_policy.l2_write_latency == L2WriteLatency);
    }
    else
    {
      static_assert(delay_policy == cub::LookbackDelayPolicy{Kind, Delay, L2WriteLatency});
    }
    policy.lookback.lookback_delay = {Kind, Delay, L2WriteLatency};
    return policy;
  }
};

using custom_no_delay_policy       = batch_wait_policy_selector<cub::LookbackDelayAlgorithm::no_delay, 0, 450>;
using custom_batch_no_delay_policy = cub::detail::scan::batch_policy_selector<custom_no_delay_policy>;
static_assert(custom_no_delay_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay
              == cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::no_delay, 0, 450});
static_assert(custom_batch_no_delay_policy{}(cuda::compute_capability{8, 0}).lookback.lookback_delay
              == cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold, 0, 450});

using batch_wait_policies =
  c2h::type_list<batch_wait_policy_selector<cub::LookbackDelayAlgorithm::fixed_delay, 350, 450>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::fixed_delay, 0, 450>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::fixed_delay, 350, 0>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::fixed_delay, 0, 0>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::no_delay, 0, 450>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::no_delay, 0, 0>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::exponential_backoff, 350, 450>,
                 batch_wait_policy_selector<cub::LookbackDelayAlgorithm::exponential_backon_jitter_window, 350, 450>>;

CUB_TEST("DeviceScan batched lookback supports tuned delay policies",
         "[device][scan][deferred][batch]",
         CUB_SMALL,
         batch_wait_policies)
{
  using policy_selector_t = c2h::get<0, TestType>;
  using large_count_t     = int64_t;
  constexpr large_count_t batch_items =
    static_cast<large_count_t>(cub::detail::scan::lookback_default_tiles_per_batch) * 128;
  const large_count_t num_items = GENERATE_COPY(large_count_t{0}, large_count_t{129}, batch_items + 17);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto expected  = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  auto output    = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(policy_selector_t{})};

  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScan(
            input.begin(), expected.begin(), cuda::std::plus<>{}, scan_value_t{7}, num_items, env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScan(
      input.begin(),
      output.begin(),
      cuda::std::plus<>{},
      scan_value_t{7},
      cuda::args::deferred{device_num_items.data()},
      env));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, host_reference));
  }
}

CUB_TEST("DeviceScan batched lookback preserves noncommutative order",
         "[device][scan][deferred][batch]",
         CUB_SMALL,
         custom_scan_batch_sizes)
{
  constexpr int configured_batch_tiles = c2h::get<0, TestType>::value;
  using large_count_t                  = int64_t;
  constexpr large_count_t num_items    = (configured_batch_tiles * large_count_t{128}) + 17;

  const auto stream = c2h::make_current_device_stream();

  auto host_input = c2h::make_host_buffer<affine_value_t>(stream, static_cast<size_t>(num_items), affine_value_t{});
  for (large_count_t i = 0; i < num_items; ++i)
  {
    host_input[static_cast<size_t>(i)] =
      affine_value_t{static_cast<uint32_t>((2 * (i % 3)) + 1), static_cast<uint32_t>(i % 5)};
  }
  const auto input            = c2h::make_device_buffer<affine_value_t>(stream, host_input);
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto expected  = c2h::make_host_buffer<affine_value_t>(stream, static_cast<size_t>(num_items), affine_value_t{});
  auto output    = c2h::make_device_buffer<affine_value_t>(stream, static_cast<size_t>(num_items), affine_value_t{});
  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::tune(
      small_batch_policy_selector<affine_value_t,
                                  affine_value_t,
                                  affine_value_t,
                                  compose_affine_t,
                                  configured_batch_tiles>{})};

  compute_inclusive_scan_reference(
    host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, affine_value_t{1, 0});
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            input.begin(), output.begin(), compose_affine_t{}, cuda::args::deferred{device_num_items.data()}, env));

  REQUIRE_THAT_QUIET(output, c2h::Equals(stream, expected));
}

// Two persistent grids share the device while each spans several batches, so CTAs of one scan wait for a batch
// handover while the other scan competes for SMs. The small tile forces the batch transitions; with the default
// tuning a single batch would cover the whole input and no CTA would ever wait.
CUB_TEST("DeviceScan batched lookback makes progress on concurrent streams",
         "[device][scan][deferred][batch]",
         CUB_SMALL,
         custom_scan_batch_sizes)
{
  constexpr int configured_batch_tiles = c2h::get<0, TestType>::value;
  using large_count_t                  = int64_t;
  constexpr large_count_t batch_items  = configured_batch_tiles * large_count_t{128};
  constexpr large_count_t num_items    = (2 * batch_items) + 12'345;

  const auto stream = c2h::make_current_device_stream();

  const auto input = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto expected    = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{});
  auto first       = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  auto second      = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  const auto count = cuda::args::deferred{device_num_items.data()};
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items, stream));

  const auto first_stream  = c2h::make_current_device_stream();
  const auto second_stream = c2h::make_current_device_stream();

  const auto tuning = cuda::execution::tune(
    small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, configured_batch_tiles>{});
  first_stream.wait(stream);
  second_stream.wait(stream);

  const auto first_env  = cuda::std::execution::env{cuda::stream_ref{first_stream}, tuning};
  const auto second_env = cuda::std::execution::env{cuda::stream_ref{second_stream}, tuning};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, first_env));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count, second_env));
  first_stream.sync();
  second_stream.sync();

  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(first, c2h::Equals(stream, host_reference));
  }
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, expected);
    stream.sync();
    REQUIRE_THAT_QUIET(second, c2h::Equals(stream, host_reference));
  }
}

CUB_TEST("DeviceScan::ExclusiveSum consumes a deferred count produced in another stream after an event",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity       = 100'000;
  constexpr count_t selected_count = 1'000;

  const auto producer = c2h::make_current_device_stream();
  const auto consumer = c2h::make_current_device_stream();
  cudaEvent_t count_ready{};
  REQUIRE(cudaSuccess == cudaEventCreate(&count_ready));

  const auto input  = cuda::counting_iterator<scan_value_t>{scan_value_t{0}};
  const auto stream = c2h::make_current_device_stream();

  auto selected_items      = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});
  auto device_num_selected = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output              = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto d_selected_items = selected_items.data();
  const auto d_num_selected   = device_num_selected.data();
  const auto num_selected     = cuda::args::deferred{
    d_num_selected, cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};

  size_t select_temp_storage_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      nullptr,
      select_temp_storage_bytes,
      input,
      d_selected_items,
      d_num_selected,
      capacity,
      less_than_t{selected_count},
      producer.get()));

  size_t scan_temp_storage_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            nullptr, scan_temp_storage_bytes, d_selected_items, output.data(), num_selected, consumer.get()));

  const size_t temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, scan_temp_storage_bytes);
  auto temp_storage               = c2h::make_device_buffer<uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  producer.wait(stream);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      temp_storage.data(),
      select_temp_storage_bytes,
      input,
      d_selected_items,
      d_num_selected,
      capacity,
      less_than_t{selected_count},
      producer.get()));
  REQUIRE(cudaSuccess == cudaEventRecord(count_ready, producer.get()));
  REQUIRE(cudaSuccess == cudaStreamWaitEvent(consumer.get(), count_ready, 0));

  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSum(
      temp_storage.data(), scan_temp_storage_bytes, d_selected_items, output.data(), num_selected, consumer.get()));
  consumer.sync();

  REQUIRE(c2h::read_single(stream, device_num_selected) == selected_count);
  auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
  stream.sync();
  for (count_t i = 0; i < selected_count; ++i)
  {
    REQUIRE(host_output[i] == i * (i - 1) / 2);
  }
  REQUIRE(host_output[selected_count] == scan_value_t{-1});

  REQUIRE(cudaSuccess == cudaEventDestroy(count_ready));
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size handles tile boundaries", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 200'000;
  const count_t num_items =
    GENERATE_COPY(count_t{0}, count_t{1}, count_t{127}, count_t{8'447}, count_t{8'448}, count_t{8'449}, capacity);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};
  device_exclusive_sum(input.begin(), output.begin(), count, stream);

  auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
  stream.sync();
  for (count_t i = 0; i < num_items; ++i)
  {
    REQUIRE(host_output[i] == i);
  }
  if (num_items < capacity)
  {
    REQUIRE(host_output[num_items] == scan_value_t{-1});
  }
}

CUB_TEST("DeviceScan::ExclusiveSum accepts deferred span, iterator and bounded sources",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity  = 50'000;
  constexpr count_t num_items = 1'000;

  const auto stream = c2h::make_current_device_stream();

  const auto input      = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output           = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto d_num_items = device_num_items.data();

  const auto check = [&] {
    auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
    stream.sync();
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host_output[i] == i);
    }
  };

  const auto const_count_span = cuda::std::span<const count_t, 1>{d_num_items, 1};
  device_exclusive_sum(input.begin(), output.begin(), cuda::args::deferred{const_count_span}, stream);
  check();

  c2h::fill(stream, output, scan_value_t{-1});
  const auto count_transform = cuda::transform_iterator(d_num_items, cuda::std::identity{});
  device_exclusive_sum(input.begin(), output.begin(), cuda::args::deferred{count_transform}, stream);
  check();

  c2h::fill(stream, output, scan_value_t{-1});
  const auto bounded_count = cuda::args::deferred{
    d_num_items, cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};
  device_exclusive_sum(input.begin(), output.begin(), bounded_count, stream);
  check();
}

// The tests below drive cub::DeviceScan directly rather than through the launch helper, either because they
// need explicit streams, graph capture or repeated invocations. Running them once, under the direct-launch
// variant, avoids rebuilding identical work for every TEST_LAUNCH value.
#if TEST_LAUNCH == 0
CUB_TEST("DeviceScan::ExclusiveSum with a deferred size returns the same result on repeated invocations",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity  = 100'000;
  constexpr count_t num_items = 60'000;

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<scan_value_t>(stream, capacity, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), input.subspan(0), scan_value_t{0}, scan_value_t{9});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto first                  = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});
  auto second                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, stream));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count, stream));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, second);
    REQUIRE_THAT_QUIET(first, c2h::Equals(stream, host_reference));
  }
  REQUIRE(c2h::read_single(stream, first.subspan(num_items, 1)) == scan_value_t{-1});
}

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size matches the immediate result",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity = 100'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{8'448}, count_t{60'000}, capacity);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<scan_value_t>(stream, capacity, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), input.subspan(0), scan_value_t{0}, scan_value_t{9});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto reference              = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});
  auto deferred               = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), reference.begin(), num_items, stream));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            input.begin(), deferred.begin(), cuda::args::deferred{device_num_items.data()}, stream));
  {
    auto host_reference = c2h::make_host_buffer<scan_value_t>(stream, deferred);
    stream.sync();
    REQUIRE_THAT_QUIET(reference, c2h::Equals(stream, host_reference));
  }
}

// A deferred size is compatible with every determinism guarantee. Integral types with a known operator are exactly
// associative, so the guarantee holds however tiles are grouped into batches; fp plus engages the stable look-back
// order, whose 32-tile anchor windows are indexed within a batch and so line up with the batch seeding.
CUB_TEST("DeviceScan::ExclusiveSum with a deferred size accepts run_to_run and gpu_to_gpu determinism",
         "[device][scan][deferred][determinism]",
         CUB_SMALL)
{
  using large_count_t = int64_t;
  constexpr large_count_t batch_items =
    static_cast<large_count_t>(cub::detail::scan::lookback_default_tiles_per_batch) * 128;
  const large_count_t num_items = GENERATE_COPY(large_count_t{30'000}, batch_items + 4'567);
  CAPTURE(num_items);

  const auto stream = c2h::make_current_device_stream();

  const auto input = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto output       = c2h::make_device_buffer<scan_value_t>(stream, static_cast<size_t>(num_items), scan_value_t{-1});
  const auto count  = cuda::args::deferred{device_num_items.data()};
  const auto tuning = small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>{};

  // Exactly associative, so the result must match the closed form regardless of the batch grouping.
  const auto check_exact = [&] {
    auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
    stream.sync();
    for (large_count_t i = 0; i < num_items; ++i)
    {
      if (host_output[static_cast<size_t>(i)] != static_cast<scan_value_t>(i))
      {
        CAPTURE(i, host_output[static_cast<size_t>(i)]);
        return false;
      }
    }
    return true;
  };

  const auto run_to_run = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::run_to_run),
    cuda::execution::tune(tuning)};
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, run_to_run));
  REQUIRE(check_exact());

  c2h::fill(stream, output, scan_value_t{-1});
  const auto gpu_to_gpu = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::gpu_to_gpu),
    cuda::execution::tune(tuning)};
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, gpu_to_gpu));
  REQUIRE(check_exact());
}

// run_to_run over floating-point plus engages the stable look-back order. Repeated launches of the same
// configuration must agree bit for bit, including across batch boundaries.
CUB_TEST("DeviceScan::ExclusiveSum with a deferred size is bitwise reproducible under run_to_run",
         "[device][scan][deferred][determinism]",
         CUB_SMALL,
         custom_scan_batch_sizes)
{
  constexpr int configured_batch_tiles = c2h::get<0, TestType>::value;
  using large_count_t                  = int64_t;
  constexpr large_count_t batch_items  = configured_batch_tiles * large_count_t{128};
  constexpr large_count_t num_items    = batch_items + 4'567;

  const auto stream = c2h::make_current_device_stream();

  auto input = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), input.subspan(0), -1.0e5f, 1.0e5f);
  const auto device_num_items = c2h::make_device_buffer<large_count_t>(stream, 1, large_count_t{num_items});
  auto first                  = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), float{});
  auto repeat                 = c2h::make_device_buffer<float>(stream, static_cast<size_t>(num_items), float{});

  const auto count = cuda::args::deferred{device_num_items.data()};
  const auto env   = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::run_to_run),
    cuda::execution::tune(
      small_batch_policy_selector<float, float, float, cuda::std::plus<>, configured_batch_tiles>{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  for (int i = 0; i < 3; ++i)
  {
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), repeat.begin(), count, env));
    auto host_first  = c2h::make_host_buffer<float>(stream, first);
    auto host_repeat = c2h::make_host_buffer<float>(stream, repeat);
    stream.sync();
    REQUIRE_THAT_QUIET(host_repeat.subspan(0), detail::BitwiseEqualsRange(host_first.subspan(0)));
  }
}

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size supports not_guaranteed determinism",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity  = 50'000;
  constexpr count_t num_items = 30'000;

  const auto stream = c2h::make_current_device_stream();

  const auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            input.begin(), output.begin(), cuda::args::deferred{device_num_items.data()}, env));

  auto host_output = c2h::make_host_buffer<scan_value_t>(stream, output);
  stream.sync();
  for (count_t i = 0; i < num_items; ++i)
  {
    REQUIRE(host_output[i] == i);
  }
}
#endif // TEST_LAUNCH == 0

// Graph capture is what the lid_2 variant exercises, so this replay test only applies there.
#if TEST_LAUNCH == 2
CUB_TEST("captured DeviceScan::ExclusiveSum replays with zero and nonzero deferred counts",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity = 100'000;

  const auto stream = c2h::make_current_device_stream();

  auto input            = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{1});
  auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output           = c2h::make_device_buffer<scan_value_t>(stream, capacity, scan_value_t{-1});

  const auto d_num_items = device_num_items.data();
  const auto count       = cuda::args::deferred{
    d_num_items, cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};

  size_t temp_storage_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, input.begin(), output.begin(), count, stream.get()));
  auto temp_storage = c2h::make_device_buffer<uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  stream.sync();
  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            temp_storage.data(), temp_storage_bytes, input.begin(), output.begin(), count, stream.get()));
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));

  cudaGraphExec_t executable{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

  for (const count_t num_items : {capacity, count_t{0}, count_t{1'000}, capacity})
  {
    cuda::copy_bytes(stream, cuda::std::span{&num_items, 1}, device_num_items);
    c2h::fill(stream, output, scan_value_t{-1});
    REQUIRE(cudaSuccess == cudaGraphLaunch(executable, stream.get()));

    if (num_items == 0)
    {
      REQUIRE(c2h::read_single(stream, output.subspan(0, 1)) == scan_value_t{-1});
    }
    else
    {
      REQUIRE(c2h::read_single(stream, output.subspan(0, 1)) == scan_value_t{0});
      REQUIRE(c2h::read_single(stream, output.subspan(num_items - 1, 1)) == num_items - 1);
      if (num_items < capacity)
      {
        REQUIRE(c2h::read_single(stream, output.subspan(num_items, 1)) == scan_value_t{-1});
      }
    }
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(executable));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}
#endif // TEST_LAUNCH == 2
