// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/functional.h>
#include <thrust/random.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/cmath>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

using float_type_list =
  c2h::type_list<float
#if _CCCL_PTX_ARCH() >= 600
                 ,
                 double
#endif
                 >;

template <int ItemsPerThread, int BlockSize>
struct custom_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto rp = cub::ReducePassPolicy{
      BlockSize,
      ItemsPerThread,
      4,
      cub::BlockReduceAlgorithm::BLOCK_REDUCE_WARP_REDUCTIONS,
      cub::CacheLoadModifier::LOAD_DEFAULT};
    return {rp, rp};
  }
};

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = typename c2h::get<0, TestType>;
  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 20}));
  auto d_input        = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const type amplitude = static_cast<type>(1);
  c2h::gen(C2H_SEED(2), d_input, -amplitude / (num_items + 1), 2 * amplitude / (num_items + 1));

  auto d_output = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

  auto h_input = c2h::make_host_buffer<type>(stream, d_input.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_input, h_input);
  auto h_actual = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_actual);

  auto h_expected = c2h::make_host_buffer<type>(stream, 1, type{});
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), type{}, cuda::std::plus<type>());

  auto plus_abs = [](type a, type b) {
    const type aa = cuda::std::fabs(a);
    const type ab = cuda::std::fabs(b);
    return cuda::std::plus<type>{}(aa, ab);
  };
  const type sum_abs = std::accumulate(h_input.begin(), h_input.end(), type{}, plus_abs);

  // relative round-off error of recursive summation is proportional to n * type::epsilon,
  // see https://epubs.siam.org/doi/epdf/10.1137/19M1257780

  constexpr type eps      = std::numeric_limits<type>::epsilon();
  const type relative_err = (num_items + 1) * eps;
  const type abs_err      = relative_err * sum_abs;

  REQUIRE_APPROX_EQ_ABS(h_expected, h_actual, abs_err);
}

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with NaN",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using limits_t = cuda::std::numeric_limits<type>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 20}));

  // TODO(bgruber): not using cuda::std::plus falls back to run_to_run determinism. Is this intended?
  constexpr auto min_op = cuda::minimum<type>{};
  constexpr auto init   = cuda::std::numeric_limits<type>::max();

  auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  int num_indices = 0;
  if (num_items > 0)
  {
    num_indices = GENERATE_COPY(take(2, random(1, num_items + 1)));

    CAPTURE(num_indices, num_items);

    // generate random indices to scatter NaNs (no duplicates)
    auto indices                = c2h::make_device_buffer<int>(stream, num_items + 1, 0);
    const auto shuffled_indices = indices.first(num_items);
    thrust::sequence(c2h::device_policy.on(stream.get()), shuffled_indices.begin(), shuffled_indices.end());
    thrust::shuffle(c2h::device_policy.on(stream.get()),
                    shuffled_indices.begin(),
                    shuffled_indices.end(),
                    thrust::default_random_engine{});

    // Take only the first num_indices elements for scattering
    const auto selected_indices = indices.first(num_indices);
    for (int i = 0; i < 2; ++i)
    {
      const type nan_val = i == 0 ? limits_t::signaling_NaN() : limits_t::quiet_NaN();

      auto begin = cuda::constant_iterator(nan_val);
      auto end   = begin + num_indices;

      // sprinkle some NaNs randomly throughout the input
      thrust::scatter(c2h::device_policy.on(stream.get()), begin, end, selected_indices.begin(), d_input.begin());
    }
  }
  else
  {
    CAPTURE(num_indices, num_items);
  }

  auto d_output_p1 = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);
  auto d_output_p2 = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  auto env1 = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::not_guaranteed),
    cuda::execution::tune(custom_policy_selector<1, 128>{})};

  auto env2 = cuda::std::execution::env{
    cuda::stream_ref{stream},
    cuda::execution::require(cuda::execution::determinism::not_guaranteed),
    cuda::execution::tune(custom_policy_selector<2, 256>{})};

  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Reduce(d_input.begin(), d_output_p1.begin(), num_items, min_op, init, env1));
  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Reduce(d_input.begin(), d_output_p2.begin(), num_items, min_op, init, env2));

  auto h_output_p1 = c2h::make_host_buffer<type>(stream, d_output_p1.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output_p1, h_output_p1);
  auto h_output_p2 = c2h::make_host_buffer<type>(stream, d_output_p2.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output_p2, h_output_p2);
  REQUIRE_EQ_WITH_NAN_MATCHING(h_output_p1, h_output_p2);
}

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with different iterators",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));
  const auto env      = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};

  SECTION("device buffer iterators")
  {
    auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
    c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

    auto d_output = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

    REQUIRE(
      cudaSuccess
      == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

    auto h_input = c2h::make_host_buffer<type>(stream, d_input.size(), cuda::no_init);
    c2h::copy_to_host(stream, d_input, h_input);

    auto h_expected = c2h::make_host_buffer<type>(stream, 1, type{});
    // TODO: Use std::reduce once we drop support for GCC 7 and 8
    h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), type{}, cuda::std::plus<type>());
    auto h_output = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
    c2h::copy_to_host(stream, d_output, h_output);

    REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
  }

  SECTION("constant iterator")
  {
    const cuda::constant_iterator<type> input(1.0f);
    auto d_output = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

    REQUIRE(cudaSuccess
            == cub::DeviceReduce::Reduce(input, d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

    auto h_output = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
    c2h::copy_to_host(stream, d_output, h_output);
    REQUIRE(h_output[0] == static_cast<type>(num_items));
  }
}

// Transform that composes casting with thrust::square
template <class T>
struct square_t
{
  __host__ __device__ T operator()(int x) const
  {
    return thrust::square<T>{}(static_cast<T>(x));
  }
};

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with different transform operators",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));

  using input_it_t = cuda::counting_iterator<int>;
  auto input       = input_it_t(1);
  auto d_output    = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  auto* raw_ptr = d_output.data();

  using output_it_t  = decltype(raw_ptr);
  using init_value_t = type;
  using accum_t      = type;
  using transform_t  = square_t<type>;

  std::size_t temp_storage_bytes{};

  auto error = cub::detail::reduce::dispatch<cub::detail::use_default, /* StableReductionOrder */ false>(
    nullptr,
    temp_storage_bytes,
    input,
    raw_ptr,
    num_items,
    cuda::std::plus<type>{},
    init_value_t{},
    stream.get(),
    transform_t{});
  REQUIRE(error == cudaSuccess);

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);

  error = cub::detail::reduce::dispatch<cub::detail::use_default, /* StableReductionOrder */ false>(
    temp_storage.data(),
    temp_storage_bytes,
    input,
    raw_ptr,
    num_items,
    cuda::std::plus<type>{},
    init_value_t{},
    stream.get(),
    transform_t{});
  REQUIRE(error == cudaSuccess);

  auto h_input = cuda::transform_iterator(input, transform_t{});

  auto h_expected = c2h::make_host_buffer<type>(stream, 1, type{});
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input, h_input + num_items, type{}, cuda::std::plus<type>());

  auto h_output = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_output);

  REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
}

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with different init values",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));

  auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  auto d_output = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  const type init_value = static_cast<type>(GENERATE(42, -42, 0));

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, init_value, env));

  auto h_input = c2h::make_host_buffer<type>(stream, d_input.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_input, h_input);
  auto h_expected = c2h::make_host_buffer<type>(stream, 1, type{});
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), init_value, cuda::std::plus<type>());

  auto h_output = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_output);

  REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
}

CUB_TEST("Nondeterministic Device reduce works with an init type narrower than the output type",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({1, 2000, 1 << 20}));

  c2h::device_vector<type> d_input(num_items, type{1});

  // the previous content of the output must not leak into the result
  c2h::device_vector<type> d_output(1, type{2});

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            d_input.begin(), d_output.begin(), num_items, cuda::std::plus<>{}, std::int8_t{0}, env));

  const c2h::host_vector<type> h_output = d_output;
  REQUIRE(h_output[0] == static_cast<type>(num_items));
}

using test_types =
  c2h::type_list<int32_t,
                 unsigned int,
                 float
#if _CCCL_PTX_ARCH() >= 600
                 ,
                 double
#endif
                 >;

CUB_TEST("Nondeterministic Device reduce works with various types on gpu with different input types",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         test_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};
  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));

  type min_value{};
  type max_value{};

  if constexpr (cuda::std::is_unsigned_v<type>)
  {
    min_value = type{0};
    max_value = type{100};
  }
  else
  {
    min_value = type{-50};
    max_value = type{50};
  }

  auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(2), d_input, min_value, max_value);

  auto d_output = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

  auto h_input = c2h::make_host_buffer<type>(stream, d_input.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_input, h_input);

  auto h_expected = c2h::make_host_buffer<type>(stream, 1, type{});
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), type{}, cuda::std::plus<type>{});

  auto h_output = c2h::make_host_buffer<type>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_output);
  if constexpr (cuda::std::is_integral_v<type>)
  {
    REQUIRE(h_expected[0] == h_output[0]);
  }
  else
  {
    REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
  }
}
