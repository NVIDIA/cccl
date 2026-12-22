// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/detail/choose_offset.cuh> // IWYU pragma: keep
#include <cub/detail/deferred_parameter.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_reduce_deterministic.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_device.cuh> // IWYU pragma: keep

#include <thrust/functional.h>

#if TEST_LAUNCH == 2
#  include <cuda/algorithm>
#endif
#include <cuda/argument>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.determinism.h> // IWYU pragma: keep
#include <cuda/execution.require.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#if TEST_LAUNCH == 0
#  include <cuda/std/execution>
#  include <cuda/stream>
#endif

#include <cstddef>
#include <cstdint>
#include <numeric>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Reduce, device_reduce);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Sum, device_sum);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Min, device_min);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Max, device_max);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::TransformReduce, device_transform_reduce);

using deferred_count_t = decltype(cuda::args::deferred{static_cast<int32_t*>(nullptr)});
static_assert(cuda::std::is_same_v<cub::detail::num_items_offset_t<deferred_count_t>, uint32_t>);

// %PARAM% TEST_LAUNCH lid 0:1:2

template <typename T>
struct select_less_than_device_value_t
{
  const T* bound;

  _CCCL_DEVICE_API bool operator()(const T& value) const
  {
    return value < *bound;
  }
};

struct fixed_reduce_policy_selector_t
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto policy = cub::ReducePassPolicy{32, 1, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::LOAD_DEFAULT};
    return {policy, policy};
  }
};

struct fixed_grid_factory_t : cub::detail::TripleChevronFactory
{
  CUB_RUNTIME_FUNCTION cudaError_t MultiProcessorCount(int& sm_count) const
  {
    sm_count = 1;
    return cudaSuccess;
  }

  template <typename KernelT>
  CUB_RUNTIME_FUNCTION cudaError_t
  MaxSmOccupancy(int& sm_occupancy, KernelT, int, [[maybe_unused]] int dynamic_smem_bytes = 0)
  {
    sm_occupancy = 1;
    return cudaSuccess;
  }
};

template <bool StableReductionOrder = true>
struct fixed_grid_reduce_t
{
  template <typename InputIteratorT, typename OutputIteratorT, typename NumItemsT, typename ReductionOpT, typename InitT>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(
    uint8_t* d_temp_storage,
    size_t& temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    NumItemsT num_items,
    ReductionOpT reduction_op,
    InitT init,
    cudaStream_t stream = nullptr) const
  {
    return cub::detail::reduce::dispatch<cub::detail::use_default, StableReductionOrder>(
      d_temp_storage,
      temp_storage_bytes,
      d_in,
      d_out,
      num_items,
      reduction_op,
      init,
      stream,
      cuda::std::identity{},
      fixed_reduce_policy_selector_t{},
      {},
      fixed_grid_factory_t{});
  }
};

struct fixed_deterministic_reduce_policy_selector_t
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto policy = cub::ReducePassPolicy{32, 1, 1, cub::BLOCK_REDUCE_RAKING, cub::LOAD_DEFAULT};
    return {policy, policy};
  }
};

struct fixed_grid_deterministic_reduce_t
{
  template <typename InputIteratorT, typename OutputIteratorT, typename NumItemsT, typename InitT>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(
    uint8_t* d_temp_storage,
    size_t& temp_storage_bytes,
    InputIteratorT d_in,
    OutputIteratorT d_out,
    NumItemsT num_items,
    InitT init,
    cudaStream_t stream = nullptr) const
  {
    return cub::detail::rfa::dispatch(
      d_temp_storage,
      temp_storage_bytes,
      d_in,
      d_out,
      num_items,
      init,
      stream,
      cuda::std::identity{},
      fixed_deterministic_reduce_policy_selector_t{},
      fixed_grid_factory_t{});
  }
};

struct select_then_reduce_t
{
  template <typename InputIteratorT,
            typename SelectedOutputIteratorT,
            typename NumSelectedIteratorT,
            typename ReduceOutputIteratorT,
            typename NumItemsT,
            typename SelectOpT,
            typename ReductionOpT,
            typename InitT>
  CUB_RUNTIME_FUNCTION cudaError_t operator()(
    uint8_t* d_temp_storage,
    size_t& temp_storage_bytes,
    InputIteratorT d_in,
    SelectedOutputIteratorT d_selected_out,
    NumSelectedIteratorT d_num_selected_out,
    ReduceOutputIteratorT d_reduce_out,
    NumItemsT num_items,
    SelectOpT select_op,
    ReductionOpT reduction_op,
    InitT init,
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
    size_t reduce_temp_storage_bytes{};
    if (const cudaError_t error = cub::DeviceReduce::Reduce(
          nullptr,
          reduce_temp_storage_bytes,
          d_selected_out,
          d_reduce_out,
          deferred_num_items,
          reduction_op,
          init,
          stream);
        error != cudaSuccess)
    {
      return error;
    }

    temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, reduce_temp_storage_bytes);
    if (d_temp_storage == nullptr)
    {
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

    return cub::DeviceReduce::Reduce(
      d_temp_storage,
      reduce_temp_storage_bytes,
      d_selected_out,
      d_reduce_out,
      deferred_num_items,
      reduction_op,
      init,
      stream);
  }
};

using count_types = c2h::type_list<int32_t, uint32_t, int64_t, uint64_t>;

CUB_TEST("DeviceReduce::Reduce accepts deferred num_items", "[device][reduce][deferred]", CUB_SMALL, count_types)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = typename c2h::get<0, TestType>;

  constexpr count_t max_num_items = 100'000;
  const count_t num_items         = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, max_num_items);
  constexpr value_t init          = 42;

  auto input = c2h::make_device_buffer<value_t>(stream, static_cast<size_t>(num_items), cuda::no_init);
  c2h::gen(C2H_SEED(2), input);

  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  device_reduce(
    input.data(), output.data(), cuda::args::deferred{device_num_items.data()}, cuda::std::plus<>{}, init, stream);

  auto host_input = c2h::make_host_buffer<value_t>(stream, input.size(), cuda::no_init);
  c2h::copy_to_host(stream, input, host_input);
  const value_t expected = std::accumulate(host_input.begin(), host_input.end(), init, cuda::std::plus<>{});
  REQUIRE(c2h::read_single(stream, output) == expected);
}

CUB_TEST("DeviceReduce::Reduce with deferred num_items is run-to-run reproducible",
         "[device][reduce][deferred][run_to_run]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  constexpr count_t num_items = 100'000;
  constexpr int num_runs      = 3;

  auto input = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), input, value_t{-100}, value_t{100});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto reference              = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);

  const auto count = cuda::args::deferred{device_num_items.begin()};

  device_reduce(input.data(), reference.data(), count, cuda::std::plus<>{}, value_t{}, stream);
  for (int run = 1; run < num_runs; ++run)
  {
    device_reduce(input.data(), output.data(), count, cuda::std::plus<>{}, value_t{}, stream);
    const auto host_reference = c2h::read_single(stream, reference);
    const auto host_output    = c2h::read_single(stream, output);
    CAPTURE(host_reference, host_output);
    REQUIRE(detail::bitwise_equal{}(host_reference, host_output));
  }
}

CUB_TEST("DeviceReduce::Reduce with a deferred size handles grid boundaries", "[device][reduce][deferred]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t tile_size  = 32;
  constexpr count_t max_blocks = cub::detail::subscription_factor;
  const count_t num_items      = GENERATE_COPY(
    tile_size - 1,
    tile_size,
    tile_size + 1,
    (max_blocks * tile_size) - 1,
    max_blocks * tile_size,
    (max_blocks * tile_size) + 1);

  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.begin()};
  launch(fixed_grid_reduce_t<>{},
         cuda::constant_iterator<value_t>{value_t{1}},
         output.data(),
         count,
         cuda::std::plus<>{},
         value_t{7},
         stream);
  REQUIRE(c2h::read_single(stream, output) == value_t{7} + num_items);
}

CUB_TEST("DeviceReduce atomic dispatch with a deferred size handles grid boundaries",
         "[device][reduce][deferred][not_guaranteed]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  constexpr count_t tile_size  = 32;
  constexpr count_t max_blocks = cub::detail::subscription_factor;
  const count_t num_items      = GENERATE_COPY(
    count_t{0},
    count_t{1},
    tile_size - 1,
    tile_size,
    tile_size + 1,
    (max_blocks * tile_size) - 1,
    max_blocks * tile_size,
    (max_blocks * tile_size) + 1);
  constexpr value_t init = 7.0f;

  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  // Select the atomic implementation directly so this test cannot pass through the run-to-run fallback.
  launch(fixed_grid_reduce_t<false>{},
         cuda::constant_iterator<value_t>{value_t{1}},
         output.data(),
         cuda::args::deferred{device_num_items.data()},
         cuda::std::plus<>{},
         init,
         stream);

  REQUIRE(c2h::read_single(stream, output) == init + static_cast<value_t>(num_items));
}

CUB_TEST("DeviceReduce deterministic dispatch with a deferred size handles grid boundaries",
         "[device][reduce][deferred][gpu_to_gpu]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  // The deterministic dispatch derives its occupancy without consulting the launcher factory, so the worst-case grid
  // size is not fixed here; large_num_items exceeds the capacity of any single-pass grid of 32-thread tiles.
  constexpr count_t tile_size       = 32;
  constexpr count_t large_num_items = 100'000;
  const count_t num_items =
    GENERATE_COPY(count_t{0}, count_t{1}, tile_size - 1, tile_size, tile_size + 1, large_num_items);
  constexpr value_t init = 7.0f;

  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  launch(fixed_grid_deterministic_reduce_t{},
         cuda::constant_iterator<value_t>{value_t{1}},
         output.data(),
         cuda::args::deferred{device_num_items.data()},
         init,
         stream);

  REQUIRE(c2h::read_single(stream, output) == init + static_cast<value_t>(num_items));
}

CUB_TEST("DeviceReduce::Reduce accepts deferred span and fancy-iterator sources",
         "[device][reduce][deferred]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t capacity  = 100'000;
  constexpr count_t num_items = 1'000;

  const auto input      = c2h::make_device_buffer<value_t>(stream, capacity, value_t{1});
  auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output           = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto const_count_span = cuda::std::span<const count_t, 1>{device_num_items.data(), 1};
  device_reduce(
    input.data(), output.data(), cuda::args::deferred{const_count_span}, cuda::std::plus<>{}, value_t{}, stream);
  REQUIRE(c2h::read_single(stream, output) == num_items);

  c2h::fill(stream, output, value_t{-2});
  const auto mutable_count_span = cuda::std::span<count_t, 1>{device_num_items.data(), 1};
  device_reduce(
    input.data(), output.data(), cuda::args::deferred{mutable_count_span}, cuda::std::plus<>{}, value_t{}, stream);
  REQUIRE(c2h::read_single(stream, output) == num_items);

  c2h::fill(stream, output, value_t{-3});
  const auto count_transform = cuda::transform_iterator(device_num_items.data(), cuda::std::identity{});
  device_reduce(
    input.data(), output.data(), cuda::args::deferred{count_transform}, cuda::std::plus<>{}, value_t{}, stream);
  REQUIRE(c2h::read_single(stream, output) == num_items);

  c2h::fill(stream, output, value_t{-4});
  const auto bounded_count = cuda::args::deferred{
    device_num_items.data(), cuda::args::bounds<count_t{0}, capacity>(), cuda::args::bounds(count_t{0}, capacity)};
  device_reduce(input.data(), output.data(), bounded_count, cuda::std::plus<>{}, value_t{}, stream);
  REQUIRE(c2h::read_single(stream, output) == num_items);
}

CUB_TEST("DeviceReduce entry points sharing reduce dispatch accept deferred num_items",
         "[device][reduce][deferred]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t capacity  = 100'000;
  constexpr count_t num_items = 1'000;

  auto input = c2h::make_device_buffer<value_t>(stream, capacity, value_t{2});
  c2h::fill(stream, input.subspan(num_items, 1), value_t{1});
  c2h::fill(stream, input.subspan(num_items + 1, 1), value_t{3});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.data()};

  c2h::fill(stream, output, value_t{-2});
  device_sum(input.data(), output.data(), count, stream);
  REQUIRE(c2h::read_single(stream, output) == value_t{2} * num_items);

  c2h::fill(stream, output, value_t{-3});
  device_min(input.data(), output.data(), count, stream);
  REQUIRE(c2h::read_single(stream, output) == value_t{2});

  c2h::fill(stream, output, value_t{-4});
  device_max(input.data(), output.data(), count, stream);
  REQUIRE(c2h::read_single(stream, output) == value_t{2});

  c2h::fill(stream, output, value_t{-5});
  device_transform_reduce(
    input.data(), output.data(), count, cuda::std::plus<>{}, thrust::square<value_t>{}, value_t{}, stream);
  REQUIRE(c2h::read_single(stream, output) == value_t{4} * num_items);
}

CUB_TEST("DeviceReduce::Reduce consumes a count produced by DeviceSelect::If", "[device][reduce][deferred]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t num_items  = 100'000;
  const count_t selected_count = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, num_items);
  CAPTURE(selected_count);

  const auto d_input       = cuda::counting_iterator<value_t>{value_t{0}};
  auto selected_items      = c2h::make_device_buffer<value_t>(stream, num_items, value_t{num_items + 1});
  auto device_num_selected = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output              = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto select_op = thrust::placeholders::_1 < value_t{selected_count};

  launch(select_then_reduce_t{},
         d_input,
         selected_items.data(),
         device_num_selected.data(),
         output.data(),
         num_items,
         select_op,
         cuda::std::plus<>{},
         value_t{},
         stream);

  const auto expected_sum =
    static_cast<value_t>(selected_count) * static_cast<value_t>(selected_count - 1) / value_t{2};
  REQUIRE(c2h::read_single(stream, device_num_selected) == selected_count);
  REQUIRE(c2h::read_single(stream, output) == expected_sum);
}

#if TEST_LAUNCH == 0
CUB_TEST("DeviceReduce::Reduce consumes a deferred count produced in another stream after an event",
         "[device][reduce][deferred]",
         CUB_SMALL)
{
  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t capacity       = 100'000;
  constexpr count_t selected_count = 1'000;

  const cuda::stream producer = c2h::make_current_device_stream();
  const cuda::stream consumer = c2h::make_current_device_stream();

  const auto d_input       = cuda::counting_iterator<value_t>{value_t{0}};
  auto selected_items      = c2h::make_device_buffer<value_t>(producer, capacity, value_t{capacity + 1});
  auto device_num_selected = c2h::make_device_buffer<count_t>(producer, 1, count_t{-1});
  auto output              = c2h::make_device_buffer<value_t>(consumer, 1, value_t{-1});

  const auto num_selected = cuda::args::deferred{device_num_selected.data()};
  const auto select_op    = thrust::placeholders::_1 < value_t{selected_count};

  size_t select_temp_storage_bytes{};
  const auto select_query_error = cub::DeviceSelect::If(
    nullptr,
    select_temp_storage_bytes,
    d_input,
    selected_items.data(),
    device_num_selected.data(),
    capacity,
    select_op,
    producer.get());
  REQUIRE(cudaSuccess == select_query_error);

  size_t reduce_temp_storage_bytes{};
  const auto reduce_query_error = cub::DeviceReduce::Reduce(
    nullptr,
    reduce_temp_storage_bytes,
    selected_items.data(),
    output.data(),
    num_selected,
    cuda::std::plus<>{},
    value_t{},
    consumer.get());
  REQUIRE(cudaSuccess == reduce_query_error);

  const size_t temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, reduce_temp_storage_bytes);
  auto temp_storage               = c2h::make_device_buffer<uint8_t>(producer, temp_storage_bytes, cuda::no_init);

  const auto select_error = cub::DeviceSelect::If(
    temp_storage.data(),
    select_temp_storage_bytes,
    d_input,
    selected_items.data(),
    device_num_selected.data(),
    capacity,
    select_op,
    producer.get());
  REQUIRE(cudaSuccess == select_error);

  const auto count_ready = producer.record_event();
  consumer.wait(count_ready);

  const auto reduce_error = cub::DeviceReduce::Reduce(
    temp_storage.data(),
    reduce_temp_storage_bytes,
    selected_items.data(),
    output.data(),
    num_selected,
    cuda::std::plus<>{},
    value_t{},
    consumer.get());
  REQUIRE(cudaSuccess == reduce_error);

  REQUIRE(c2h::read_single(consumer, device_num_selected) == selected_count);
  const value_t expected_sum =
    static_cast<value_t>(selected_count) * static_cast<value_t>(selected_count - 1) / value_t{2};
  REQUIRE(c2h::read_single(consumer, output) == expected_sum);
}

CUB_TEST("DeviceReduce environment entry points accept deferred num_items", "[device][reduce][deferred]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = int64_t;
  using count_t = int32_t;

  constexpr count_t num_items = 1'000;
  auto input                  = c2h::make_device_buffer<value_t>(stream, num_items + 2, value_t{2});
  c2h::fill(stream, input.subspan(num_items, 1), value_t{1});
  c2h::fill(stream, input.subspan(num_items + 1, 1), value_t{3});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto count = cuda::args::deferred{device_num_items.begin()};

  const auto reduce_error =
    cub::DeviceReduce::Reduce(input.begin(), output.begin(), count, cuda::std::plus<>{}, value_t{7}, stream);
  REQUIRE(cudaSuccess == reduce_error);
  REQUIRE(c2h::read_single(stream, output) == value_t{7} + (value_t{2} * num_items));

  c2h::fill(stream, output, value_t{-2});
  const auto sum_error = cub::DeviceReduce::Sum(input.begin(), output.begin(), count, stream);
  REQUIRE(cudaSuccess == sum_error);
  REQUIRE(c2h::read_single(stream, output) == value_t{2} * num_items);

  c2h::fill(stream, output, value_t{-3});
  const auto min_error = cub::DeviceReduce::Min(input.begin(), output.begin(), count, stream);
  REQUIRE(cudaSuccess == min_error);
  REQUIRE(c2h::read_single(stream, output) == value_t{2});

  c2h::fill(stream, output, value_t{-4});
  const auto max_error = cub::DeviceReduce::Max(input.begin(), output.begin(), count, stream);
  REQUIRE(cudaSuccess == max_error);
  REQUIRE(c2h::read_single(stream, output) == value_t{2});

  c2h::fill(stream, output, value_t{-5});
  const auto transform_reduce_error = cub::DeviceReduce::TransformReduce(
    input.begin(), output.begin(), count, cuda::std::plus<>{}, thrust::square<value_t>{}, value_t{}, stream);
  REQUIRE(cudaSuccess == transform_reduce_error);
  REQUIRE(c2h::read_single(stream, output) == value_t{4} * num_items);
}

CUB_TEST("DeviceReduce::Reduce supports deferred num_items with not_guaranteed determinism",
         "[device][reduce][deferred]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  constexpr count_t capacity = 100'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, capacity);
  constexpr value_t init     = 3.0f;

  const auto input            = c2h::make_device_buffer<value_t>(stream, capacity, value_t{1});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};
  const auto reduce_error = cub::DeviceReduce::Reduce(
    input.begin(), output.begin(), cuda::args::deferred{device_num_items.begin()}, cuda::std::plus<>{}, init, env);
  REQUIRE(cudaSuccess == reduce_error);
  REQUIRE(c2h::read_single(stream, output) == init + static_cast<value_t>(num_items));
}

using gpu_to_gpu_count_types = c2h::type_list<int32_t, uint32_t, int64_t, uint64_t>;

CUB_TEST("DeviceReduce::Reduce with deferred num_items matches the immediate result bitwise with gpu_to_gpu "
         "determinism",
         "[device][reduce][deferred][gpu_to_gpu]",
         CUB_SMALL,
         gpu_to_gpu_count_types)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = c2h::get<0, TestType>;

  constexpr count_t capacity = 100'000;
  const count_t num_items    = GENERATE_COPY(count_t{0}, count_t{1}, count_t{1'000}, capacity);
  constexpr value_t init     = 3.0f;

  auto input = c2h::make_device_buffer<value_t>(stream, capacity, cuda::no_init);
  c2h::gen(C2H_SEED(1), input, value_t{-100}, value_t{100});
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto reference              = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::gpu_to_gpu)};

  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(input.begin(), reference.begin(), num_items, cuda::std::plus<>{}, init, env));
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(
      input.begin(), output.begin(), cuda::args::deferred{device_num_items.begin()}, cuda::std::plus<>{}, init, env));
  const auto host_reference = c2h::read_single(stream, reference);
  const auto host_output    = c2h::read_single(stream, output);
  CAPTURE(host_reference, host_output);
  REQUIRE(detail::bitwise_equal{}(host_reference, host_output));
}

using gpu_to_gpu_large_count_types = c2h::type_list<uint32_t, int64_t, uint64_t>;

CUB_TEST("DeviceReduce::Reduce with a large deferred num_items matches the immediate result bitwise with gpu_to_gpu "
         "determinism",
         "[device][reduce][deferred][gpu_to_gpu]",
         CUB_SMALL,
         gpu_to_gpu_large_count_types)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = c2h::get<0, TestType>;

  // Exceeds INT32_MAX, so the immediate reference reduces two host-side chunks while the deferred reduction consumes
  // the whole problem in a single launch with 64-bit indexing; RFA results are partition independent, so the results
  // must match bitwise.
  const count_t num_items = (count_t{1} << 31) + GENERATE_COPY(count_t{0}, count_t{12'345});
  constexpr value_t init  = 3.0f;

  const auto input            = cuda::constant_iterator<value_t>{value_t{1}};
  const auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{num_items});
  auto reference              = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);
  auto output                 = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::gpu_to_gpu)};

  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Reduce(input, reference.begin(), num_items, cuda::std::plus<>{}, init, env));
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            input, output.begin(), cuda::args::deferred{device_num_items.begin()}, cuda::std::plus<>{}, init, env));
  const auto host_reference = c2h::read_single(stream, reference);
  const auto host_output    = c2h::read_single(stream, output);
  CAPTURE(host_reference, host_output);
  REQUIRE(detail::bitwise_equal{}(host_reference, host_output));
}
#endif // TEST_LAUNCH == 0

#if TEST_LAUNCH == 2
CUB_TEST("captured DeviceReduce atomic dispatch replays with zero and nonzero deferred counts",
         "[device][reduce][deferred][not_guaranteed]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  constexpr count_t capacity = 100'000;
  constexpr value_t init     = 3.0f;
  constexpr value_t poison   = -1234.0f;

  auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output           = c2h::make_device_buffer<value_t>(stream, 1, poison);

  const auto count = cuda::args::deferred{device_num_items.data()};
  const auto input = cuda::constant_iterator<value_t>{value_t{1}};

  const fixed_grid_reduce_t<false> reduce;
  size_t temp_storage_bytes{};
  const auto query_error =
    reduce(nullptr, temp_storage_bytes, input, output.data(), count, cuda::std::plus<>{}, init, stream.get());
  REQUIRE(cudaSuccess == query_error);
  auto temp_storage = c2h::make_device_buffer<uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
  const auto reduce_error = reduce(
    temp_storage.data(), temp_storage_bytes, input, output.data(), count, cuda::std::plus<>{}, init, stream.get());
  REQUIRE(cudaSuccess == reduce_error);
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));

  cudaGraphExec_t executable{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

  for (const count_t num_items : {capacity, count_t{0}, capacity})
  {
    cuda::copy_bytes(stream, cuda::std::span{&num_items, 1}, device_num_items);
    cuda::copy_bytes(stream, cuda::std::span{&poison, 1}, output);
    REQUIRE(cudaSuccess == cudaGraphLaunch(executable, stream.get()));
    REQUIRE(c2h::read_single(stream, output) == init + static_cast<value_t>(num_items));
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(executable));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}

CUB_TEST("captured DeviceReduce deterministic dispatch replays with zero and nonzero deferred counts",
         "[device][reduce][deferred][gpu_to_gpu]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t = float;
  using count_t = int32_t;

  constexpr count_t capacity = 100'000;
  constexpr value_t init     = 3.0f;
  constexpr value_t poison   = -1234.0f;

  auto device_num_items = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output           = c2h::make_device_buffer<value_t>(stream, 1, poison);

  const auto count = cuda::args::deferred{device_num_items.data()};
  const auto input = cuda::constant_iterator<value_t>{value_t{1}};

  const fixed_grid_deterministic_reduce_t reduce;
  size_t temp_storage_bytes{};
  REQUIRE(cudaSuccess == reduce(nullptr, temp_storage_bytes, input, output.data(), count, init, stream.get()));
  auto temp_storage = c2h::make_device_buffer<uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
  REQUIRE(
    cudaSuccess == reduce(temp_storage.data(), temp_storage_bytes, input, output.data(), count, init, stream.get()));
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));

  cudaGraphExec_t executable{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

  for (const count_t num_items : {capacity, count_t{0}, capacity})
  {
    cuda::copy_bytes(stream, cuda::std::span{&num_items, 1}, device_num_items);
    cuda::copy_bytes(stream, cuda::std::span{&poison, 1}, output);
    REQUIRE(cudaSuccess == cudaGraphLaunch(executable, stream.get()));
    REQUIRE(c2h::read_single(stream, output) == init + static_cast<value_t>(num_items));
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(executable));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}

CUB_TEST("captured DeviceSelect::If to DeviceReduce::Reduce pipeline replays with changing counts",
         "[device][reduce][deferred]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t  = int64_t;
  using count_t  = int32_t;
  using offset_t = cub::detail::choose_offset_t<count_t>;

  constexpr count_t capacity = 100'000;
  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));
  const auto policy = cub::detail::reduce::policy_selector_from_types<value_t, offset_t, cuda::std::plus<>>{}(cc);
  const count_t tile_size =
    static_cast<count_t>(policy.multi_tile.threads_per_block * policy.multi_tile.items_per_thread);

  const auto d_input       = cuda::counting_iterator<value_t>{value_t{0}};
  auto selected_items      = c2h::make_device_buffer<value_t>(stream, capacity, value_t{capacity + 1});
  auto device_bound        = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});
  auto device_num_selected = c2h::make_device_buffer<count_t>(stream, 1, count_t{-1});
  auto output              = c2h::make_device_buffer<value_t>(stream, 1, value_t{-1});

  const auto select_op    = select_less_than_device_value_t<value_t>{device_bound.data()};
  const auto num_selected = cuda::args::deferred{device_num_selected.data()};

  size_t select_temp_storage_bytes{};
  const auto select_query_error = cub::DeviceSelect::If(
    nullptr,
    select_temp_storage_bytes,
    d_input,
    selected_items.data(),
    device_num_selected.data(),
    capacity,
    select_op,
    stream.get());
  REQUIRE(cudaSuccess == select_query_error);

  size_t reduce_temp_storage_bytes{};
  const auto reduce_query_error = cub::DeviceReduce::Reduce(
    nullptr,
    reduce_temp_storage_bytes,
    selected_items.data(),
    output.data(),
    num_selected,
    cuda::std::plus<>{},
    value_t{},
    stream.get());
  REQUIRE(cudaSuccess == reduce_query_error);

  const size_t temp_storage_bytes = cuda::std::max(select_temp_storage_bytes, reduce_temp_storage_bytes);
  auto temp_storage               = c2h::make_device_buffer<uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));
  const auto select_error = cub::DeviceSelect::If(
    temp_storage.data(),
    select_temp_storage_bytes,
    d_input,
    selected_items.data(),
    device_num_selected.data(),
    capacity,
    select_op,
    stream.get());
  REQUIRE(cudaSuccess == select_error);
  const auto reduce_error = cub::DeviceReduce::Reduce(
    temp_storage.data(),
    reduce_temp_storage_bytes,
    selected_items.data(),
    output.data(),
    num_selected,
    cuda::std::plus<>{},
    value_t{},
    stream.get());
  REQUIRE(cudaSuccess == reduce_error);
  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));

  cudaGraphExec_t executable{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

  for (const count_t selected_count :
       {count_t{0}, count_t{1}, tile_size - 1, tile_size, tile_size + 1, capacity, count_t{0}})
  {
    const value_t bound = selected_count;
    cuda::copy_bytes(stream, cuda::std::span{&bound, 1}, device_bound);
    REQUIRE(cudaSuccess == cudaGraphLaunch(executable, stream.get()));
    REQUIRE(c2h::read_single(stream, device_num_selected) == selected_count);
    const value_t expected_sum =
      static_cast<value_t>(selected_count) * static_cast<value_t>(selected_count - 1) / value_t{2};
    REQUIRE(c2h::read_single(stream, output) == expected_sum);
  }

  REQUIRE(cudaSuccess == cudaGraphExecDestroy(executable));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}
#endif // TEST_LAUNCH == 2
