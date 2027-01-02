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

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/memory.h>

#include <cuda/argument>
#include <cuda/devices>
#include <cuda/execution.determinism.h> // IWYU pragma: keep
#include <cuda/execution.require.h> // IWYU pragma: keep
#include <cuda/execution.tune.h>
#include <cuda/execution>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream> // IWYU pragma: keep

#include <nv/target>

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "catch2_test_launch_helper.h"
#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector_generators.h>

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
    auto policy                              = selector_t{}(cc);
    policy.algorithm                         = cub::ScanAlgorithm::lookback;
    policy.lookback.threads_per_block        = 128;
    policy.lookback.items_per_thread         = 1;
    policy.lookback.deferred_tiles_per_batch = TilesPerBatch;
    return policy;
  }
};

// A policy transformer that keeps lookahead where CUB selects it by default, which it does for a deferred problem size
// on SM90+, but with small tiles and the given batch tuning. It makes the look-back policy small as well.
template <int TilesPerBatch          = cub::detail::scan::lookahead_default_tiles_per_batch,
          int NumBuffers             = 2,
          int CompletedTilesPerFlush = 8>
struct lookahead_preferred_policy_transformer
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ScanPolicy policy) const
    -> cub::ScanPolicy
  {
    policy.lookback.threads_per_block = 128;
    policy.lookback.items_per_thread  = 1;
    if (policy.algorithm == cub::ScanAlgorithm::lookahead)
    {
      policy.lookahead                                    = cub::ScanLookaheadPolicy{1, 4, 1};
      policy.lookahead.deferred_tiles_per_batch           = TilesPerBatch;
      policy.lookahead.deferred_num_buffers               = NumBuffers;
      policy.lookahead.deferred_completed_tiles_per_flush = CompletedTilesPerFlush;
    }
    return policy;
  }
};

// The policy selector that CUB uses by default to scan values of type T with a deferred problem size.
template <typename T, typename ScanOpT>
using default_deferred_policy_selector =
  cub::detail::scan::policy_selector_from_types<const T*, T*, T, uint64_t, ScanOpT, false, true>;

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
static_assert(default_deferred_int_policy{}(cuda::compute_capability{10, 0}).lookback.deferred_tiles_per_batch
              == 65536);
static_assert(default_immediate_int_policy{}(cuda::compute_capability{10, 0}).lookback.deferred_tiles_per_batch
              == 65536);
static_assert(default_stable_deferred_float_policy{}(cuda::compute_capability{9, 0}).algorithm
              == default_stable_immediate_float_policy{}(cuda::compute_capability{9, 0}).algorithm);
static_assert(default_stable_deferred_float_policy{}(cuda::compute_capability{10, 0}).algorithm
              == default_stable_immediate_float_policy{}(cuda::compute_capability{10, 0}).algorithm);

// DeviceScan runs the policy that PolicyTransformer makes from the default policy for the PTX version this device
// executes, so on pre-SM90 devices or toolchains without lookahead it silently runs look-back. Lookahead tests call
// this to skip visibly instead, and size their inputs from the returned policy. CUB has no public query for the default
// policy of a call, so this names the default policy selector of a scan of T with ScanOpT.
template <typename PolicyTransformer = lookahead_preferred_policy_transformer<>,
          typename T                 = scan_value_t,
          typename ScanOpT           = cuda::std::plus<>>
static cub::ScanLookaheadPolicy lookahead_policy_or_skip()
{
  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));
  const cub::ScanPolicy policy = PolicyTransformer{}(cc, default_deferred_policy_selector<T, ScanOpT>{}(cc));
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

  c2h::device_vector<scan_value_t> input(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(1), input, scan_value_t{0}, scan_value_t{9});

  c2h::device_vector<scan_value_t> selected_items(num_items, scan_value_t{-1});
  c2h::device_vector<count_t> device_num_selected(1, count_t{-1});
  c2h::device_vector<scan_value_t> output(num_items, scan_value_t{-1});

  const auto d_input          = thrust::raw_pointer_cast(input.data());
  const auto d_selected_items = thrust::raw_pointer_cast(selected_items.data());
  const auto d_num_selected   = thrust::raw_pointer_cast(device_num_selected.data());
  const auto d_output         = thrust::raw_pointer_cast(output.data());

  launch(select_then_scan_t{}, d_input, d_selected_items, d_num_selected, d_output, num_items, is_even_t{});

  const count_t selected_count = device_num_selected[0];
  REQUIRE(selected_count >= count_t{0});
  REQUIRE(selected_count <= num_items);

  const c2h::host_vector<scan_value_t> host_selected = selected_items;
  c2h::host_vector<scan_value_t> expected(num_items, scan_value_t{-1});
  compute_exclusive_scan_reference(
    host_selected.begin(),
    host_selected.begin() + selected_count,
    expected.begin(),
    scan_value_t{0},
    cuda::std::plus<>{});
  REQUIRE_THAT_QUIET(output, Equals(expected));
}

CUB_TEST("DeviceScan entry points accept deferred num_items", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 10'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{2}, count_t{1'000}, capacity);
  CAPTURE(num_items);

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{2});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  const auto check = [&](auto expected_at) {
    const c2h::host_vector<scan_value_t> host_output = output;
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host_output[i] == expected_at(i));
    }
    if (num_items < capacity)
    {
      REQUIRE(host_output[num_items] == scan_value_t{-1});
    }
  };

  device_exclusive_sum(input.begin(), output.begin(), count);
  check([](count_t i) {
    return scan_value_t{2} * i;
  });

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  device_inclusive_sum(input.begin(), output.begin(), count);
  check([](count_t i) {
    return scan_value_t{2} * (i + 1);
  });

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  device_exclusive_scan(input.begin(), output.begin(), cuda::std::plus<>{}, scan_value_t{7}, count);
  check([](count_t i) {
    return scan_value_t{7} + (scan_value_t{2} * i);
  });

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  device_inclusive_scan(input.begin(), output.begin(), cuda::std::plus<>{}, count);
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

  const c2h::device_vector<count_t> device_num_items(1, num_items);
  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  // Items past num_items must be left untouched, which also proves the deferred count reached the kernel.
  const auto check = [&](const c2h::device_vector<scan_value_t>& result, auto expected_at) {
    const c2h::host_vector<scan_value_t> host = result;
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host[i] == expected_at(i));
    }
    if (num_items < capacity)
    {
      REQUIRE(host[num_items] == scan_value_t{2});
    }
  };

  c2h::device_vector<scan_value_t> data(capacity, scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(data.begin(), count));
  check(data, [](count_t i) {
    return scan_value_t{2} * i;
  });

  thrust::fill(c2h::device_policy, data.begin(), data.end(), scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(data.begin(), count));
  check(data, [](count_t i) {
    return scan_value_t{2} * (i + 1);
  });

  thrust::fill(c2h::device_policy, data.begin(), data.end(), scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveScan(data.begin(), cuda::std::plus<>{}, scan_value_t{7}, count));
  check(data, [](count_t i) {
    return scan_value_t{7} + (scan_value_t{2} * i);
  });

  thrust::fill(c2h::device_policy, data.begin(), data.end(), scan_value_t{2});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveScan(data.begin(), cuda::std::plus<>{}, count));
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
  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{2});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  const c2h::device_vector<scan_value_t> device_init(1, init);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  const auto check = [&] {
    const c2h::host_vector<scan_value_t> host = output;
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
    cudaSuccess == cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), cuda::std::plus<>{}, init, count));
  check();

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(
            input.begin(),
            output.begin(),
            cuda::std::plus<>{},
            cuda::args::deferred{thrust::raw_pointer_cast(device_init.data())},
            count));
  check();
}

CUB_TEST("DeviceScan with a deferred size accepts a custom lookback policy", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity  = 10'000;
  constexpr count_t num_items = 1'000;

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto env =
    cuda::execution::tune(small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>{});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));
  const c2h::host_vector<scan_value_t> host_output = output;
  for (count_t i = 0; i < num_items; ++i)
  {
    REQUIRE(host_output[i] == i);
  }
}

using lookahead_batch_configs =
  c2h::type_list<lookahead_preferred_policy_transformer<1, 2, 8>,
                 lookahead_preferred_policy_transformer<17, 3, 1>,
                 lookahead_preferred_policy_transformer<2049, 3, 8>,
                 lookahead_preferred_policy_transformer<33, 4, 128>>;

// Runs the two-phase exclusive scan with an initial value of 7 and the tuning of a policy transformer. The environment
// is built here, so the launch helper only has to pass the transformer.
struct tuned_exclusive_scan_t
{
  template <typename InputIteratorT, typename OutputIteratorT, typename NumItemsT, typename PolicyTransformer>
  _CCCL_CDP_API cudaError_t operator()(
    uint8_t* storage,
    size_t& storage_bytes,
    InputIteratorT input,
    OutputIteratorT output,
    NumItemsT num_items,
    PolicyTransformer policy_transformer,
    cudaStream_t stream = nullptr) const
  {
    const auto env = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(policy_transformer)};
    return cub::DeviceScan::ExclusiveScan(
      storage, storage_bytes, input, output, cuda::std::plus<>{}, scan_value_t{7}, num_items, env);
  }
};

CUB_TEST("DeviceScan honors lookahead batch tuning across buffer reuse",
         "[device][scan][deferred][lookahead_tuning]",
         CUB_SMALL,
         lookahead_batch_configs)
{
  using policy_transformer_t      = c2h::get<0, TestType>;
  using large_count_t             = int64_t;
  const auto policy               = lookahead_policy_or_skip<policy_transformer_t>();
  const large_count_t batch_items = large_count_t{policy.deferred_tiles_per_batch} * policy.tile_size();
  const large_count_t ring_items  = policy.deferred_num_buffers * batch_items;
  const large_count_t max_items   = (2 * policy.deferred_num_buffers + 1) * batch_items + 17;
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
  CAPTURE(
    num_items, policy.deferred_tiles_per_batch, policy.deferred_num_buffers, policy.deferred_completed_tiles_per_flush);

  // Tile aggregates of a modulo-7 input repeat every 7 tiles, and no slot-reuse distance of these configs is a multiple
  // of 7, so a stale tile state from a recycled ring slot changes the output.
  c2h::device_vector<scan_value_t> input(num_items + 1, thrust::no_init);
  c2h::gen(c2h::modulo_t{7}, input);
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(num_items + 1, scan_value_t{-1});
  const c2h::host_vector<scan_value_t> host_input = input;
  c2h::host_vector<scan_value_t> expected(num_items + 1, scan_value_t{-1});
  compute_exclusive_scan_reference(
    host_input.begin(), host_input.begin() + num_items, expected.begin(), scan_value_t{7}, cuda::std::plus<>{});

  const auto count_ptr = thrust::raw_pointer_cast(device_num_items.data());
  const auto count     = cuda::args::deferred{count_ptr};
  launch(tuned_exclusive_scan_t{}, input.begin(), output.begin(), count, policy_transformer_t{});
  REQUIRE(output == expected);

  const auto bounded_count = cuda::args::deferred{count_ptr, cuda::args::bounds(large_count_t{0}, max_items)};
  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  launch(tuned_exclusive_scan_t{}, input.begin(), output.begin(), bounded_count, policy_transformer_t{});
  REQUIRE(output == expected);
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

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto env   = cuda::execution::tune(lookahead_preferred_policy_transformer<>{});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));
  const c2h::host_vector<scan_value_t> host_output = output;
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
  using policy_transformer_t = lookahead_preferred_policy_transformer<17>;
  // Lookahead only runs on SM90+, which PDL needs as well.
  const auto policy         = lookahead_policy_or_skip<policy_transformer_t>();
  const count_t batch_items = policy.deferred_tiles_per_batch * policy.tile_size();
  const count_t capacity    = (5 * batch_items) + 17;
  const bool batched        = GENERATE(false, true);
  const count_t upper_bound = batched ? capacity : batch_items;
  const count_t num_items   = GENERATE_COPY(count_t{0}, count_t{1}, upper_bound);
  CAPTURE(batched, num_items);

  const c2h::device_vector<scan_value_t> input(capacity + 1, scan_value_t{1});
  c2h::device_vector<scan_value_t> output(capacity + 1, scan_value_t{-1});
  c2h::device_vector<count_t> device_count(1, count_t{0});
  const auto count_ptr = thrust::raw_pointer_cast(device_count.data());
  const auto count     = cuda::args::deferred{count_ptr, cuda::args::bounds(count_t{0}, upper_bound)};

  size_t storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == tuned_exclusive_scan_t{}(nullptr, storage_bytes, input.begin(), output.begin(), count, policy_transformer_t{}));
  c2h::device_vector<uint8_t> storage(storage_bytes, thrust::no_init);
  REQUIRE(cudaSuccess == launcher(1, 1, 0, nullptr, true).doit(publish_scan_count_pdl, count_ptr, num_items));
  REQUIRE(
    cudaSuccess
    == tuned_exclusive_scan_t{}(
      thrust::raw_pointer_cast(storage.data()),
      storage_bytes,
      input.begin(),
      output.begin(),
      count,
      policy_transformer_t{}));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  c2h::host_vector<scan_value_t> expected(capacity + 1, scan_value_t{-1});
  for (count_t index = 0; index < num_items; ++index)
  {
    expected[index] = scan_value_t{7} + index;
  }
  REQUIRE(output == expected);
}

CUB_TEST("DeviceScan bounded lookahead skips initial and stolen tiles beyond the actual count",
         "[device][scan][deferred][lookahead_bounded]",
         CUB_SMALL)
{
  using large_count_t              = int64_t;
  const auto policy                = lookahead_policy_or_skip();
  const large_count_t tile_items   = policy.tile_size();
  constexpr large_count_t capacity = 1 << 20;
  const large_count_t upper_bound  = policy.deferred_tiles_per_batch * tile_items;
  const large_count_t num_items    = GENERATE_COPY(
    large_count_t{0}, large_count_t{1}, tile_items - 1, tile_items, tile_items + 1, (1024 * tile_items) + 17, capacity);
  CAPTURE(num_items);

  // Only the actual input range must be accessible, even when the declared upper bound is much larger.
  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity + 1, scan_value_t{-1});
  const auto count = cuda::args::deferred{
    thrust::raw_pointer_cast(device_num_items.data()), cuda::args::bounds(large_count_t{0}, upper_bound)};
  const auto env = cuda::execution::tune(lookahead_preferred_policy_transformer<>{});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, env));

  c2h::host_vector<scan_value_t> expected(capacity + 1, scan_value_t{-1});
  for (large_count_t index = 0; index < num_items; ++index)
  {
    expected[index] = static_cast<scan_value_t>(index);
  }
  const c2h::host_vector<scan_value_t> host_output = output;
  REQUIRE(host_output == expected);
}

// The ring tests use batches of 1 and 47 tiles of 128 items, so 64 batches take at most about 385k items and still wrap
// the two-slot ring 32 times. One-tile batches run the deferred_tiles_per_batch == 1 paths. 47-tile batches, which are
// not a multiple of 32, run both the full and the partial 32-tile lookahead windows on top of an incoming batch prefix.
using lookahead_ring_tiles_per_batch = c2h::enum_type_list<int, 1, 47>;
// 64-bit words make the tile state larger than 16 bytes, so lookahead publishes it without a single atomic store.
using affine_words = c2h::type_list<uint32_t, uint64_t>;

CUB_TEST("DeviceScan lookahead ring buffers preserve noncommutative order",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch,
         affine_words)
{
  using large_count_t           = int64_t;
  using word_t                  = c2h::get<1, TestType>;
  using value_t                 = affine_t<word_t>;
  using policy_transformer_t    = lookahead_preferred_policy_transformer<c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_transformer_t, value_t, compose_affine_t>();
  const large_count_t num_items = 64 * large_count_t{policy.deferred_tiles_per_batch} * policy.tile_size() + 17;

  // Odd scales are invertible modulo 2^n, so a wrong batch prefix changes every later output, not just the first few.
  c2h::host_vector<value_t> host_input(num_items, thrust::no_init);
  for (large_count_t index = 0; index < num_items; ++index)
  {
    host_input[index] = value_t{static_cast<word_t>((2 * (index % 3)) + 1), static_cast<word_t>(index % 5)};
  }
  const c2h::device_vector<value_t> input = host_input;
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<value_t> output(num_items, thrust::no_init);
  c2h::host_vector<value_t> expected(num_items, thrust::no_init);
  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto env   = cuda::execution::tune(policy_transformer_t{});

  compute_inclusive_scan_reference(
    host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, value_t{1, 0});
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveScan(input.begin(), output.begin(), compose_affine_t{}, count, env));
  REQUIRE(expected == c2h::host_vector<value_t>(output));

  // The even initial scale makes every output differ from the scan above, so stale outputs cannot pass.
  const value_t init{2, 3};
  compute_inclusive_scan_reference(host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, init);
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), compose_affine_t{}, init, count, env));
  REQUIRE(expected == c2h::host_vector<value_t>(output));
}

CUB_TEST("DeviceScan lookahead ring buffers make progress on concurrent streams",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch)
{
  using large_count_t           = int64_t;
  using policy_transformer_t    = lookahead_preferred_policy_transformer<c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_transformer_t>();
  const large_count_t num_items = 64 * large_count_t{policy.deferred_tiles_per_batch} * policy.tile_size() + 17;

  c2h::device_vector<scan_value_t> input(num_items, thrust::no_init);
  c2h::gen(c2h::modulo_t{7}, input);
  c2h::host_vector<scan_value_t> expected = input;
  compute_exclusive_scan_reference(
    expected.begin(), expected.end(), expected.begin(), scan_value_t{0}, cuda::std::plus<>{});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> first(num_items, scan_value_t{-1});
  c2h::device_vector<scan_value_t> second(num_items, scan_value_t{-1});
  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  cudaStream_t first_stream{};
  cudaStream_t second_stream{};
  REQUIRE(cudaSuccess == cudaStreamCreate(&first_stream));
  REQUIRE(cudaSuccess == cudaStreamCreate(&second_stream));

  const auto tuning     = cuda::execution::tune(policy_transformer_t{});
  const auto first_env  = cuda::std::execution::env{cuda::stream_ref{first_stream}, tuning};
  const auto second_env = cuda::std::execution::env{cuda::stream_ref{second_stream}, tuning};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, first_env));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count, second_env));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(first_stream));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(second_stream));
  REQUIRE(cudaSuccess == cudaStreamDestroy(first_stream));
  REQUIRE(cudaSuccess == cudaStreamDestroy(second_stream));

  REQUIRE(first == expected);
  REQUIRE(second == expected);
}

CUB_TEST("DeviceScan lookahead ring buffers are bitwise reproducible under run_to_run",
         "[device][scan][deferred][lookahead_batch]",
         CUB_SMALL,
         lookahead_ring_tiles_per_batch)
{
  using large_count_t           = int64_t;
  using policy_transformer_t    = lookahead_preferred_policy_transformer<c2h::get<0, TestType>::value>;
  const auto policy             = lookahead_policy_or_skip<policy_transformer_t, float>();
  const large_count_t num_items = 64 * large_count_t{policy.deferred_tiles_per_batch} * policy.tile_size() + 17;

  c2h::device_vector<float> input(static_cast<size_t>(num_items), thrust::no_init);
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<float> first(static_cast<size_t>(num_items), thrust::no_init);
  c2h::device_vector<float> repeat(static_cast<size_t>(num_items), thrust::no_init);
  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto env   = cuda::std::execution::env{
    cuda::execution::require(cuda::execution::determinism::run_to_run), cuda::execution::tune(policy_transformer_t{})};

  // Small integers keep every partial sum exact, so the stable order must match the host reference exactly.
  c2h::gen(c2h::modulo_t{7}, input);
  c2h::host_vector<float> expected = input;
  compute_exclusive_scan_reference(expected.begin(), expected.end(), expected.begin(), 0.0f, cuda::std::plus<>{});
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  REQUIRE(first == expected);

  // Wide-range values round, so only a fixed reduction order reproduces bit for bit.
  c2h::gen(C2H_SEED(1), input, -1.0e5f, 1.0e5f);
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  for (int iteration = 0; iteration < 3; ++iteration)
  {
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), repeat.begin(), count, env));
    REQUIRE_THAT(detail::to_vec(repeat), detail::BitwiseEqualsRange(detail::to_vec(first)));
  }
}

CUB_TEST("DeviceScan immediate and constant counts select the correct overloads", "[device][scan][arguments]", CUB_SMALL)
{
  const c2h::device_vector<scan_value_t> input{1, 2, 3, 4};
  const c2h::device_vector<scan_value_t> expected{0, 1, 3, 6};

  const auto check = [&](auto count) {
    c2h::device_vector<scan_value_t> output(input.size());
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count));
    REQUIRE(output == expected);

    c2h::device_vector<scan_value_t> data = input;
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(data.begin(), count));
    REQUIRE(data == expected);

    thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
    device_exclusive_sum(input.begin(), output.begin(), count);
    REQUIRE(output == expected);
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

  const c2h::device_vector<scan_value_t> input(static_cast<size_t>(num_items), scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> expected(static_cast<size_t>(num_items), scan_value_t{-1});
  c2h::device_vector<scan_value_t> output(static_cast<size_t>(num_items), scan_value_t{-1});

  const auto deferred_num_items = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), deferred_num_items));
  REQUIRE(output == expected);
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

  const c2h::device_vector<scan_value_t> input(static_cast<size_t>(num_items), scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> expected(static_cast<size_t>(num_items), scan_value_t{-1});
  c2h::device_vector<scan_value_t> output(static_cast<size_t>(num_items), scan_value_t{-1});
  const auto env = cuda::execution::tune(policy_selector_t{});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items, env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSum(
      input.begin(), output.begin(), cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())}, env));
  REQUIRE(output == expected);

  const auto count_ptr       = thrust::raw_pointer_cast(device_num_items.data());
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
        nullptr,
        policy_selector_t{}));
    return bytes;
  };
  // Both bounds exceed the configured batch size, so temporary storage must stay bounded by that size.
  REQUIRE(query_storage(unbounded_count) == query_storage(bounded_count));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), bounded_count, env));
  REQUIRE(output == expected);

  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(input.begin(), expected.begin(), num_items, env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveSum(
      input.begin(), output.begin(), cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())}, env));
  REQUIRE(output == expected);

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
      cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())},
      env));
  REQUIRE(output == expected);

  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(input.begin(), expected.begin(), cuda::std::plus<>{}, num_items, env));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            input.begin(),
            output.begin(),
            cuda::std::plus<>{},
            cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())},
            env));
  REQUIRE(output == expected);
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

  const c2h::device_vector<scan_value_t> input(static_cast<size_t>(num_items), scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> expected(static_cast<size_t>(num_items), scan_value_t{-1});
  c2h::device_vector<scan_value_t> output(static_cast<size_t>(num_items), scan_value_t{-1});
  const auto env = cuda::execution::tune(policy_selector_t{});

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
      cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())},
      env));
  REQUIRE(output == expected);
}

CUB_TEST("DeviceScan batched lookback preserves noncommutative order",
         "[device][scan][deferred][batch]",
         CUB_SMALL,
         custom_scan_batch_sizes)
{
  constexpr int configured_batch_tiles = c2h::get<0, TestType>::value;
  using large_count_t                  = int64_t;
  constexpr large_count_t num_items    = (configured_batch_tiles * large_count_t{128}) + 17;

  c2h::host_vector<affine_value_t> host_input(static_cast<size_t>(num_items));
  for (large_count_t i = 0; i < num_items; ++i)
  {
    host_input[static_cast<size_t>(i)] =
      affine_value_t{static_cast<uint32_t>((2 * (i % 3)) + 1), static_cast<uint32_t>(i % 5)};
  }
  const c2h::device_vector<affine_value_t> input = host_input;
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::host_vector<affine_value_t> expected(static_cast<size_t>(num_items));
  c2h::device_vector<affine_value_t> output(static_cast<size_t>(num_items));
  const auto env = cuda::execution::tune(
    small_batch_policy_selector<affine_value_t,
                                affine_value_t,
                                affine_value_t,
                                compose_affine_t,
                                configured_batch_tiles>{});

  compute_inclusive_scan_reference(
    host_input.begin(), host_input.end(), expected.begin(), compose_affine_t{}, affine_value_t{1, 0});
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            input.begin(),
            output.begin(),
            compose_affine_t{},
            cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())},
            env));

  REQUIRE(expected == c2h::host_vector<affine_value_t>(output));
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

  const c2h::device_vector<scan_value_t> input(static_cast<size_t>(num_items), scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> expected(static_cast<size_t>(num_items));
  c2h::device_vector<scan_value_t> first(static_cast<size_t>(num_items), scan_value_t{-1});
  c2h::device_vector<scan_value_t> second(static_cast<size_t>(num_items), scan_value_t{-1});
  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), expected.begin(), num_items));

  cudaStream_t first_stream{};
  cudaStream_t second_stream{};
  REQUIRE(cudaSuccess == cudaStreamCreate(&first_stream));
  REQUIRE(cudaSuccess == cudaStreamCreate(&second_stream));

  const auto tuning = cuda::execution::tune(
    small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>, configured_batch_tiles>{});
  const auto first_env  = cuda::std::execution::env{cuda::stream_ref{first_stream}, tuning};
  const auto second_env = cuda::std::execution::env{cuda::stream_ref{second_stream}, tuning};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, first_env));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count, second_env));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(first_stream));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(second_stream));
  REQUIRE(cudaSuccess == cudaStreamDestroy(first_stream));
  REQUIRE(cudaSuccess == cudaStreamDestroy(second_stream));

  REQUIRE(first == expected);
  REQUIRE(second == expected);
}

CUB_TEST("DeviceScan::ExclusiveSum consumes a deferred count produced in another stream after an event",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity       = 100'000;
  constexpr count_t selected_count = 1'000;

  cudaStream_t producer{};
  cudaStream_t consumer{};
  cudaEvent_t count_ready{};
  REQUIRE(cudaSuccess == cudaStreamCreate(&producer));
  REQUIRE(cudaSuccess == cudaStreamCreate(&consumer));
  REQUIRE(cudaSuccess == cudaEventCreate(&count_ready));

  const auto input = cuda::counting_iterator<scan_value_t>{scan_value_t{0}};
  c2h::device_vector<scan_value_t> selected_items(capacity, scan_value_t{-1});
  c2h::device_vector<count_t> device_num_selected(1, count_t{-1});
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto d_selected_items = thrust::raw_pointer_cast(selected_items.data());
  const auto d_num_selected   = thrust::raw_pointer_cast(device_num_selected.data());
  const auto d_output         = thrust::raw_pointer_cast(output.data());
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
      producer));

  size_t scan_temp_storage_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            nullptr, scan_temp_storage_bytes, d_selected_items, d_output, num_selected, consumer));

  const size_t temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, scan_temp_storage_bytes);
  c2h::device_vector<uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  const auto d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      d_temp_storage,
      select_temp_storage_bytes,
      input,
      d_selected_items,
      d_num_selected,
      capacity,
      less_than_t{selected_count},
      producer));
  REQUIRE(cudaSuccess == cudaEventRecord(count_ready, producer));
  REQUIRE(cudaSuccess == cudaStreamWaitEvent(consumer, count_ready, 0));

  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            d_temp_storage, scan_temp_storage_bytes, d_selected_items, d_output, num_selected, consumer));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(consumer));

  REQUIRE(device_num_selected[0] == selected_count);
  const c2h::host_vector<scan_value_t> host_output = output;
  for (count_t i = 0; i < selected_count; ++i)
  {
    REQUIRE(host_output[i] == i * (i - 1) / 2);
  }
  REQUIRE(host_output[selected_count] == scan_value_t{-1});

  REQUIRE(cudaSuccess == cudaEventDestroy(count_ready));
  REQUIRE(cudaSuccess == cudaStreamDestroy(producer));
  REQUIRE(cudaSuccess == cudaStreamDestroy(consumer));
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size handles tile boundaries", "[device][scan][deferred]", CUB_SMALL)
{
  constexpr count_t capacity = 200'000;
  const count_t num_items =
    GENERATE_COPY(count_t{0}, count_t{1}, count_t{127}, count_t{8'447}, count_t{8'448}, count_t{8'449}, capacity);
  CAPTURE(num_items);

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  device_exclusive_sum(input.begin(), output.begin(), count);

  const c2h::host_vector<scan_value_t> host_output = output;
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

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto d_num_items = thrust::raw_pointer_cast(device_num_items.data());

  const auto check = [&] {
    const c2h::host_vector<scan_value_t> host_output = output;
    for (count_t i = 0; i < num_items; ++i)
    {
      REQUIRE(host_output[i] == i);
    }
  };

  const auto const_count_span = cuda::std::span<const count_t, 1>{d_num_items, 1};
  device_exclusive_sum(input.begin(), output.begin(), cuda::args::deferred{const_count_span});
  check();

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  const auto count_transform = cuda::transform_iterator(d_num_items, cuda::std::identity{});
  device_exclusive_sum(input.begin(), output.begin(), cuda::args::deferred{count_transform});
  check();

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  const auto bounded_count = cuda::args::deferred{
    d_num_items, cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};
  device_exclusive_sum(input.begin(), output.begin(), bounded_count);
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

  c2h::device_vector<scan_value_t> input(capacity, thrust::no_init);
  c2h::gen(C2H_SEED(1), input, scan_value_t{0}, scan_value_t{9});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> first(capacity, scan_value_t{-1});
  c2h::device_vector<scan_value_t> second(capacity, scan_value_t{-1});

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count));
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), second.begin(), count));
  REQUIRE(first == second);
  REQUIRE(first[num_items] == scan_value_t{-1});
}

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size matches the immediate result",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity = 100'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{8'448}, count_t{60'000}, capacity);
  CAPTURE(num_items);

  c2h::device_vector<scan_value_t> input(capacity, thrust::no_init);
  c2h::gen(C2H_SEED(1), input, scan_value_t{0}, scan_value_t{9});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> reference(capacity, scan_value_t{-1});
  c2h::device_vector<scan_value_t> deferred(capacity, scan_value_t{-1});

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), reference.begin(), num_items));
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(
            input.begin(), deferred.begin(), cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())}));
  REQUIRE(reference == deferred);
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

  const c2h::device_vector<scan_value_t> input(static_cast<size_t>(num_items), scan_value_t{1});
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(static_cast<size_t>(num_items), scan_value_t{-1});
  const auto count  = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto tuning = small_batch_policy_selector<scan_value_t, scan_value_t, scan_value_t, cuda::std::plus<>>{};

  // Exactly associative, so the result must match the closed form regardless of the batch grouping.
  const auto check_exact = [&] {
    const c2h::host_vector<scan_value_t> host_output = output;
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
    cuda::execution::require(cuda::execution::determinism::run_to_run), cuda::execution::tune(tuning)};
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), count, run_to_run));
  REQUIRE(check_exact());

  thrust::fill(c2h::device_policy, output.begin(), output.end(), scan_value_t{-1});
  const auto gpu_to_gpu = cuda::std::execution::env{
    cuda::execution::require(cuda::execution::determinism::gpu_to_gpu), cuda::execution::tune(tuning)};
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

  c2h::device_vector<float> input(static_cast<size_t>(num_items), thrust::no_init);
  c2h::gen(C2H_SEED(1), input, -1.0e5f, 1.0e5f);
  const c2h::device_vector<large_count_t> device_num_items(1, num_items);
  c2h::device_vector<float> first(static_cast<size_t>(num_items));
  c2h::device_vector<float> repeat(static_cast<size_t>(num_items));

  const auto count = cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())};
  const auto env   = cuda::std::execution::env{
    cuda::execution::require(cuda::execution::determinism::run_to_run),
    cuda::execution::tune(
      small_batch_policy_selector<float, float, float, cuda::std::plus<>, configured_batch_tiles>{})};

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), first.begin(), count, env));
  for (int i = 0; i < 3; ++i)
  {
    REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(input.begin(), repeat.begin(), count, env));
    REQUIRE_THAT(detail::to_vec(repeat), detail::BitwiseEqualsRange(detail::to_vec(first)));
  }
}

CUB_TEST("DeviceScan::ExclusiveSum with a deferred size supports not_guaranteed determinism",
         "[device][scan][deferred]",
         CUB_SMALL)
{
  constexpr count_t capacity  = 50'000;
  constexpr count_t num_items = 30'000;

  const c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  const c2h::device_vector<count_t> device_num_items(1, num_items);
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSum(
      input.begin(), output.begin(), cuda::args::deferred{thrust::raw_pointer_cast(device_num_items.data())}, env));

  const c2h::host_vector<scan_value_t> host_output = output;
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

  c2h::device_vector<scan_value_t> input(capacity, scan_value_t{1});
  c2h::device_vector<count_t> device_num_items(1, count_t{-1});
  c2h::device_vector<scan_value_t> output(capacity, scan_value_t{-1});

  const auto d_num_items = thrust::raw_pointer_cast(device_num_items.data());
  const auto d_output    = thrust::raw_pointer_cast(output.data());
  const auto count       = cuda::args::deferred{
    d_num_items, cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};

  cudaStream_t stream{};
  REQUIRE(cudaSuccess == cudaStreamCreate(&stream));

  size_t temp_storage_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, input.begin(), output.begin(), count, stream));
  c2h::device_vector<uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  const auto d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, input.begin(), output.begin(), count, stream));
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream, &graph));

  cudaGraphExec_t executable{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

  for (const count_t num_items : {capacity, count_t{0}, count_t{1'000}, capacity})
  {
    REQUIRE(cudaSuccess == cudaMemcpyAsync(d_num_items, &num_items, sizeof(num_items), cudaMemcpyHostToDevice, stream));
    REQUIRE(
      cudaSuccess == cudaMemsetAsync(d_output, 0xff, sizeof(scan_value_t) * static_cast<size_t>(capacity), stream));
    REQUIRE(cudaSuccess == cudaGraphLaunch(executable, stream));
    REQUIRE(cudaSuccess == cudaStreamSynchronize(stream));

    if (num_items == 0)
    {
      REQUIRE(output[0] == scan_value_t{-1});
    }
    else
    {
      REQUIRE(output[0] == scan_value_t{0});
      REQUIRE(output[num_items - 1] == num_items - 1);
      if (num_items < capacity)
      {
        REQUIRE(output[num_items] == scan_value_t{-1});
      }
    }
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(executable));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
  REQUIRE(cudaSuccess == cudaStreamDestroy(stream));
}
#endif // TEST_LAUNCH == 2
