// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/memory.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>

#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#include "catch2_test_pdl_helper.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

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
  using type          = typename c2h::get<0, TestType>;
  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 20}));
  c2h::device_vector<type> d_input(num_items, thrust::no_init);

  const type amplitude = static_cast<type>(1);
  c2h::gen(C2H_SEED(2), d_input, -amplitude / (num_items + 1), 2 * amplitude / (num_items + 1));

  c2h::device_vector<type> d_output(1);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

  c2h::host_vector<type> h_input        = d_input;
  const c2h::host_vector<type> h_actual = d_output;

  c2h::host_vector<type> h_expected(1);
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
  using type     = typename c2h::get<0, TestType>;
  using limits_t = cuda::std::numeric_limits<type>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 20}));

  // TODO(bgruber): not using cuda::std::plus falls back to run_to_run determinism. Is this intended?
  constexpr auto min_op = cuda::minimum<type>{};
  constexpr auto init   = cuda::std::numeric_limits<type>::max();

  c2h::device_vector<type> d_input(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  int num_indices = 0;
  if (num_items > 0)
  {
    num_indices = GENERATE_COPY(take(2, random(1, num_items + 1)));

    CAPTURE(num_indices, num_items);

    // generate random indices to scatter NaNs (no duplicates)
    c2h::device_vector<int> indices(num_items);
    thrust::sequence(c2h::device_policy, indices.begin(), indices.end());
    thrust::shuffle(c2h::device_policy, indices.begin(), indices.end(), thrust::default_random_engine{});

    // Take only the first num_indices elements for scattering
    indices.resize(num_indices);
    for (int i = 0; i < 2; ++i)
    {
      const type nan_val = i == 0 ? limits_t::signaling_NaN() : limits_t::quiet_NaN();

      auto begin = cuda::constant_iterator(nan_val);
      auto end   = begin + num_indices;

      // sprinkle some NaNs randomly throughout the input
      thrust::scatter(c2h::device_policy, begin, end, indices.cbegin(), d_input.begin());
    }
  }
  else
  {
    CAPTURE(num_indices, num_items);
  }

  c2h::device_vector<type> d_output_p1(1);
  c2h::device_vector<type> d_output_p2(1);

  auto env1 = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                                        cuda::execution::tune(custom_policy_selector<1, 128>{})};

  auto env2 = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                                        cuda::execution::tune(custom_policy_selector<2, 256>{})};

  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Reduce(d_input.begin(), d_output_p1.begin(), num_items, min_op, init, env1));
  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Reduce(d_input.begin(), d_output_p2.begin(), num_items, min_op, init, env2));

  REQUIRE_EQ_WITH_NAN_MATCHING(d_output_p1, d_output_p2);
}

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with different iterators",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));
  const auto env      = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  SECTION("device_vector iterators")
  {
    c2h::device_vector<type> d_input(num_items, thrust::no_init);
    c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

    c2h::device_vector<type> d_output(1);

    REQUIRE(
      cudaSuccess
      == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

    c2h::host_vector<type> h_input = d_input;

    c2h::host_vector<type> h_expected(1);
    // TODO: Use std::reduce once we drop support for GCC 7 and 8
    h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), type{}, cuda::std::plus<type>());
    const c2h::host_vector<type> h_output = d_output;

    REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
  }

  SECTION("constant iterator")
  {
    const cuda::constant_iterator<type> input(1.0f);
    c2h::device_vector<type> d_output(1);

    REQUIRE(cudaSuccess
            == cub::DeviceReduce::Reduce(input, d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

    c2h::host_vector<type> h_output = d_output;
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
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));

  using input_it_t = cuda::counting_iterator<int>;
  auto input       = input_it_t(1);
  c2h::device_vector<type> d_output(1);

  auto* raw_ptr = thrust::raw_pointer_cast(d_output.data());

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
    nullptr,
    transform_t{});
  REQUIRE(error == cudaSuccess);

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);

  error = cub::detail::reduce::dispatch<cub::detail::use_default, /* StableReductionOrder */ false>(
    thrust::raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    input,
    raw_ptr,
    num_items,
    cuda::std::plus<type>{},
    init_value_t{},
    nullptr,
    transform_t{});
  REQUIRE(error == cudaSuccess);

  auto h_input = cuda::transform_iterator(input, transform_t{});

  c2h::host_vector<type> h_expected(1);
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input, h_input + num_items, type{}, cuda::std::plus<type>());

  REQUIRE_APPROX_EQ_EPSILON(h_expected, d_output, type{0.01});
}

CUB_TEST("Nondeterministic Device reduce works with float and double on gpu with different init values",
         "[reduce][nondeterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(values({0, 1, 20, 100, 2000, 1 << 10}));

  c2h::device_vector<type> d_input(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  c2h::device_vector<type> d_output(1);

  const type init_value = static_cast<type>(GENERATE(42, -42, 0));

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, init_value, env));

  c2h::host_vector<type> h_input = d_input;
  c2h::host_vector<type> h_expected(1);
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), init_value, cuda::std::plus<type>());

  REQUIRE_APPROX_EQ_EPSILON(h_expected, d_output, type{0.01});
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
  using type = typename c2h::get<0, TestType>;

  const auto env      = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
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

  c2h::device_vector<type> d_input(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(2), d_input, min_value, max_value);

  c2h::device_vector<type> d_output(1);

  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env));

  c2h::host_vector<type> h_input = d_input;

  c2h::host_vector<type> h_expected(1);
  // TODO: Use std::reduce once we drop support for GCC 7 and 8
  h_expected[0] = std::accumulate(h_input.begin(), h_input.end(), type{}, cuda::std::plus<type>{});

  const c2h::host_vector<type> h_output = d_output;
  if constexpr (cuda::std::is_integral_v<type>)
  {
    REQUIRE(h_expected == h_output);
  }
  else
  {
    REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
  }
}

// The launches are fill_pdl -> DeviceReduceInitKernel -> DeviceReduceKernel. This catches the PDL grid dependency sync
// missing in both reduce kernels, or the output not being zeroed. It cannot detect the sync missing in only one of
// them, because on H100 the other kernel's sync was enough to wait for the producer.
CUB_TEST("DeviceReduce::Sum not_guaranteed reads its input only after a PDL producer completes",
         "[reduce][nondeterministic][device][pdl]",
         CUB_SMALL)
{
  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  if (cc < cuda::compute_capability{9, 0})
  {
    SKIP("PDL requires CC 9.0+ PTX/SASS");
  }

  using type = float; // float + plus + not_guaranteed takes the atomic code path
  // 1: single block; 1 << 16: multiple blocks, while fill_pdl uses only 64 blocks
  const int num_items = GENERATE(1, 1 << 16);
  CAPTURE(num_items);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  c2h::device_vector<type> data(num_items, type{0});
  c2h::device_vector<type> result(1, type{-1});
  type* d_data   = thrust::raw_pointer_cast(data.data());
  type* d_result = thrust::raw_pointer_cast(result.data());

  size_t temp_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceReduce::Sum(nullptr, temp_bytes, d_data, d_result, num_items, env));
  c2h::device_vector<uint8_t> temp(temp_bytes, thrust::no_init);
  void* d_temp = thrust::raw_pointer_cast(temp.data());

  // warm-up: lazy loading of the kernels is synchronous and would hide a race
  REQUIRE(cudaSuccess == cub::DeviceReduce::Sum(d_temp, temp_bytes, d_data, d_result, num_items, env));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  // the race depends on timing, so try a few times
  for (int iteration = 0; iteration < 10; ++iteration)
  {
    REQUIRE(cudaSuccess == cudaMemsetAsync(d_data, 0, num_items * sizeof(type))); // value a too-early read would see
    REQUIRE(cudaSuccess == fill_pdl(d_data, static_cast<size_t>(num_items), type{1}));
    REQUIRE(cudaSuccess == cub::DeviceReduce::Sum(d_temp, temp_bytes, d_data, d_result, num_items, env));
    REQUIRE(result[0] == static_cast<type>(num_items)); // exact: sums of 1.0f up to 2^16 are representable
  }
}
