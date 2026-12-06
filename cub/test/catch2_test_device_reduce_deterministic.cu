// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/detail/rfa.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>

#include <cstddef>
#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/extended_types.h>

using float_type_list = c2h::type_list<float, double>;

template <int ItemsPerThread, int BlockSize>
struct custom_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto p = cub::ReducePassPolicy{BlockSize, ItemsPerThread, 1, cub::BLOCK_REDUCE_RAKING, cub::LOAD_DEFAULT};
    return {p, p};
  }
};

// Compares the result of a deterministic (RFA) sum with an accurate host sum (Neumaier sum in double precision).
// The tolerance is the RFA error bound, not a percentage of the result, because the result can be near zero.
// See Theorem 6.11 (Eq. 6.25) of Demmel, Ahrens, Nguyen, "Efficient Reproducible Floating Point Summation and BLAS".
template <typename T>
void require_deterministic_sum(const c2h::host_vector<T>& h_input, const c2h::device_vector<T>& d_output, T init = T{})
{
  // Must match `cub::detail::rfa::ReproducibleFloatingAccumulator`
  constexpr int bin_width = cuda::std::is_same_v<T, double> ? 40 : 13;
  constexpr int fold      = 3;

  double sum          = static_cast<double>(init);
  double compensation = 0.0;
  double max_abs      = cuda::std::abs(sum);
  for (const T value : h_input)
  {
    const double x = static_cast<double>(value);
    const double t = sum + x;
    compensation += cuda::std::abs(sum) >= cuda::std::abs(x) ? (sum - t) + x : (x - t) + sum;
    sum     = t;
    max_abs = (cuda::std::max) (max_abs, cuda::std::abs(x));
  }
  const double expected = sum + compensation;

  const double num_items  = static_cast<double>(h_input.size() + 1);
  const double epsilon    = static_cast<double>(cuda::std::numeric_limits<T>::epsilon()) / 2;
  const double conversion = 7 * epsilon / (1 - (6 * cuda::std::sqrt(epsilon)));
  const double binning =
    num_items
    * (cuda::std::max) (cuda::std::ldexp(max_abs, bin_width * (1 - fold)),
                        static_cast<double>(cuda::std::numeric_limits<T>::min()) / 4);
  const double tolerance = ((1 + conversion) * binning) + ((conversion + epsilon) * cuda::std::abs(expected));

  const double output = static_cast<double>(static_cast<T>(d_output[0]));
  CAPTURE(expected, output, tolerance, h_input.size());
  REQUIRE(cuda::std::abs(output - expected) <= tolerance);
}

CUB_TEST("Deterministic Device reduce works with float and double on gpu",
         "[reduce][deterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type          = typename c2h::get<0, TestType>;
  const int num_items = 1 << 20;
  c2h::device_vector<type> d_input(num_items);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  c2h::device_vector<type> d_output(1);

  const type* d_input_ptr = thrust::raw_pointer_cast(d_input.data());

  const auto env = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  auto error =
    cub::DeviceReduce::Reduce(d_input_ptr, d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env);
  REQUIRE(error == cudaSuccess);

  const c2h::host_vector<type> h_input = d_input;
  require_deterministic_sum(h_input, d_output);
}

template <typename FType, typename Iter>
struct cyclic_chunk_accessor
{
  Iter d_chunk;
  size_t chunk_size;

  _CCCL_HOST_DEVICE cyclic_chunk_accessor(Iter d_chunk, size_t chunk_size)
      : d_chunk(d_chunk)
      , chunk_size(chunk_size)
  {}

  _CCCL_HOST_DEVICE FType operator()(size_t idx) const
  {
    return d_chunk[idx % chunk_size];
  }
};

using large_offset_type_list = c2h::type_list<double>;
CUB_TEST("Deterministic Device reduce works with float and double on gpu with large offset types and num_items",
         "[reduce][deterministic]",
         CUB_SMALL,
         large_offset_type_list)
{
  using type = typename c2h::get<0, TestType>;
  const size_t random_num_items =
    static_cast<size_t>(cuda::std::numeric_limits<cuda::std::int32_t>::max()) + GENERATE_COPY(take(1, random(1, 1000)));

  const size_t half_chunk_size = GENERATE_COPY(take(1, random(1, 128)));

  // make the chunk size even, so that we can split it in half
  const size_t chunk_size = half_chunk_size * 2;

  const size_t num_chunks = random_num_items / chunk_size;
  const size_t num_items  = num_chunks * chunk_size;

  c2h::device_vector<type> d_chunk(chunk_size);
  thrust::sequence(thrust::device, d_chunk.begin(), d_chunk.end(), 0);

  // overwrite the second half of the chunk with negative values from the first half
  thrust::transform(
    thrust::device,
    d_chunk.begin(),
    d_chunk.begin() + half_chunk_size,
    d_chunk.begin() + half_chunk_size,
    cuda::std::negate<type>{});

  const cyclic_chunk_accessor<type, decltype(d_chunk.data())> wrapper{d_chunk.data(), chunk_size};
  auto d_input = cuda::transform_iterator(cuda::counting_iterator<size_t>{}, wrapper);
  c2h::device_vector<type> d_output(1);

  const auto env = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  auto error = cub::DeviceReduce::Reduce(d_input, d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env);
  REQUIRE(error == cudaSuccess);

  // expected sum must be zero, as there would be equal number of positive and negative values
  // in the input and they will cancel each other out
  const c2h::host_vector<type> h_expected(1, type{});
  const c2h::host_vector<type> h_output = d_output;

  // output should be exactly equal to expected i.e 0.0
  REQUIRE_APPROX_EQ_ABS(h_expected, h_output, type{1e-10});
}

CUB_TEST("Deterministic Device reduce works with float and double and is deterministic on gpu with different policies ",
         "[reduce][deterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type              = typename c2h::get<0, TestType>;
  constexpr int min_items = 1;
  constexpr int max_items = 1 << 20;

  const int num_items = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  CAPTURE(num_items);

  c2h::device_vector<type> d_input(num_items);

  const type min_val = static_cast<type>(-1000.0f);
  const type max_val = static_cast<type>(1000.0f);

  c2h::gen(C2H_SEED(2), d_input, min_val, max_val);
  c2h::device_vector<type> d_output_p1(1);
  c2h::device_vector<type> d_output_p2(1);

  auto env1 = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::gpu_to_gpu),
                                        cuda::execution::tune(custom_policy_selector<1, 128>{})};

  auto env2 = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::gpu_to_gpu),
                                        cuda::execution::tune(custom_policy_selector<2, 256>{})};

  auto error1 =
    cub::DeviceReduce::Reduce(d_input.begin(), d_output_p1.begin(), num_items, cuda::std::plus<type>{}, type{}, env1);
  REQUIRE(error1 == cudaSuccess);

  auto error2 =
    cub::DeviceReduce::Reduce(d_input.begin(), d_output_p2.begin(), num_items, cuda::std::plus<type>{}, type{}, env2);
  REQUIRE(error2 == cudaSuccess);

  // device RFA result should match the host result
  const c2h::host_vector<type> h_input = d_input;
  require_deterministic_sum(h_input, d_output_p1);

  // Both device RFA results should be strictly equal, as RFA is deterministic
  REQUIRE(d_output_p1 == d_output_p2);
}

CUB_TEST("Deterministic Device reduce works with float and double on gpu with different iterators",
         "[reduce][deterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = 1 << 10;
  const auto env      = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);

  SECTION("device_vector iterators")
  {
    c2h::device_vector<type> d_input(num_items);
    c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

    c2h::device_vector<type> d_output(1);

    auto error =
      cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env);
    REQUIRE(error == cudaSuccess);

    const c2h::host_vector<type> h_input = d_input;
    require_deterministic_sum(h_input, d_output);
  }

  SECTION("constant iterator")
  {
    const cuda::constant_iterator<type> input(1.0f);
    c2h::device_vector<type> d_output(1);

    auto error = cub::DeviceReduce::Reduce(input, d_output.begin(), num_items, cuda::std::plus<type>{}, type{}, env);
    REQUIRE(error == cudaSuccess);

    c2h::host_vector<type> h_expected(1);
    // Requires `cuda::std::accumulate` to produce deterministic result which is required for comparison
    // with the device RFA result.
    // NOTE: `cuda::std::reduce` is not equivalent
    h_expected[0] = cuda::std::accumulate(input, input + num_items, type{}, cuda::std::plus<type>());

    const c2h::host_vector<type> h_output = d_output;
    REQUIRE_APPROX_EQ_EPSILON(h_expected, h_output, type{0.01});
  }
}

template <class T>
struct square_t
{
  __host__ __device__ T operator()(int x) const
  {
    return static_cast<T>(x * x);
  }
};

CUB_TEST("Deterministic Device reduce works with float and double on gpu with different transform operators",
         "[reduce][deterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = 1 << 10;

  using transform_t = square_t<type>;

  const auto input = cuda::counting_iterator<int>(1);
  c2h::device_vector<type> d_output(1);

  const auto env   = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  const auto error = cub::DeviceReduce::TransformReduce(
    input, d_output.begin(), num_items, cuda::std::plus<type>{}, transform_t{}, type{}, env);
  REQUIRE(error == cudaSuccess);

  auto h_input = cuda::transform_iterator(input, transform_t{});

  c2h::host_vector<type> h_expected(1);
  // Requires `cuda::std::accumulate` to produce deterministic result which is required for comparison
  h_expected[0] = cuda::std::accumulate(h_input, h_input + num_items, type{}, cuda::std::plus<type>());

  // device RFA result should be approximately equal to host result
  REQUIRE_APPROX_EQ_EPSILON(h_expected, d_output, type{0.01});
}

CUB_TEST("Deterministic Device reduce works with float and double on gpu with different init values",
         "[reduce][deterministic]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = 1 << 10;

  c2h::device_vector<type> d_input(num_items);
  c2h::gen(C2H_SEED(2), d_input, static_cast<type>(-1000.0), static_cast<type>(1000.0));

  c2h::device_vector<type> d_output(1);

  const type init_value = GENERATE_COPY(
    static_cast<type>(42), cuda::std::numeric_limits<type>::max(), cuda::std::numeric_limits<type>::min());

  const auto env = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  auto error =
    cub::DeviceReduce::Reduce(d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, init_value, env);
  REQUIRE(error == cudaSuccess);

  const c2h::host_vector<type> h_input = d_input;
  require_deterministic_sum(h_input, d_output, init_value);
}

using test_types =
  c2h::type_list<float,
                 double,
                 int8_t,
                 int32_t,
                 int64_t
#if TEST_INT128()
                 ,
                 __int128_t
#endif
                 >;

CUB_TEST("Deterministic Device reduce works with integral types on gpu with different reduction operators",
         "[reduce][deterministic]",
         CUB_SMALL,
         test_types)
{
  using type         = typename c2h::get<0, TestType>;
  using init_value_t = type;

  const auto env          = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  constexpr int num_items = 1 << 10;

  type min_value{};
  type max_value{};

  min_value = static_cast<type>(-50);
  max_value = static_cast<type>(50);

  c2h::device_vector<type> d_input(num_items);
  c2h::gen(C2H_SEED(2), d_input, min_value, max_value);

  if constexpr (cuda::std::is_integral_v<type>)
  {
    SECTION("plus")
    {
      c2h::device_vector<type> d_output(1);

      auto error = cub::DeviceReduce::Reduce(
        d_input.begin(), d_output.begin(), num_items, cuda::std::plus<type>{}, init_value_t{}, env);
      REQUIRE(error == cudaSuccess);

      c2h::host_vector<type> h_input = d_input;

      c2h::host_vector<type> h_expected(1);
      // Requires `cuda::std::accumulate` to produce deterministic result which is required for comparison
      // with the device RFA result.
      // NOTE: `cuda::std::reduce` is not equivalent
      h_expected[0] = cuda::std::accumulate(h_input.begin(), h_input.end(), init_value_t{}, cuda::std::plus<type>{});

      const c2h::host_vector<type> h_output = d_output;
      REQUIRE(h_expected == h_output);
    }

    SECTION("bitwise xor")
    {
      c2h::device_vector<type> d_output(1);

      const init_value_t init_value{};

      auto error = cub::DeviceReduce::Reduce(
        d_input.begin(), d_output.begin(), num_items, cuda::std::bit_xor<>{}, init_value, env);
      REQUIRE(error == cudaSuccess);

      c2h::host_vector<type> h_input = d_input;
      c2h::host_vector<type> h_expected(1);
      h_expected[0] =
        cuda::std::accumulate(h_input.begin(), h_input.end(), type{init_value}, cuda::std::bit_xor<type>{});

      const c2h::host_vector<type> h_output = d_output;
      REQUIRE(h_expected == h_output);
    }

    SECTION("logical or")
    {
      c2h::device_vector<type> d_output(1);

      const init_value_t init_value{};

      auto error = cub::DeviceReduce::Reduce(
        d_input.begin(), d_output.begin(), num_items, cuda::std::logical_or<>{}, init_value, env);
      REQUIRE(error == cudaSuccess);

      c2h::host_vector<type> h_input = d_input;
      c2h::host_vector<type> h_expected(1);
      h_expected[0] =
        cuda::std::accumulate(h_input.begin(), h_input.end(), type{init_value}, cuda::std::logical_or<>{});

      const c2h::host_vector<type> h_output = d_output;
      REQUIRE(h_expected == h_output);
    }
  }

  SECTION("minimum")
  {
    c2h::device_vector<type> d_output(1);

    const init_value_t init_value{cuda::std::numeric_limits<init_value_t>::max()};

    auto error = cub::DeviceReduce::Reduce(
      d_input.begin(), d_output.begin(), num_items, cuda::minimum<init_value_t>{}, init_value, env);
    REQUIRE(error == cudaSuccess);

    c2h::host_vector<type> h_input = d_input;
    c2h::host_vector<type> h_expected(1);
    h_expected[0] = cuda::std::accumulate(h_input.begin(), h_input.end(), type{init_value}, cuda::minimum<>{});

    const c2h::host_vector<type> h_output = d_output;
    REQUIRE(h_expected == h_output);
  }

  SECTION("maximum")
  {
    c2h::device_vector<type> d_output(1);

    const init_value_t init_value{cuda::std::numeric_limits<init_value_t>::min()};

    auto error = cub::DeviceReduce::Reduce(
      d_input.begin(), d_output.begin(), num_items, cuda::maximum<init_value_t>{}, init_value, env);
    REQUIRE(error == cudaSuccess);

    c2h::host_vector<type> h_input = d_input;
    c2h::host_vector<type> h_expected(1);
    h_expected[0] = cuda::std::accumulate(h_input.begin(), h_input.end(), type{init_value}, cuda::maximum<>{});

    const c2h::host_vector<type> h_output = d_output;
    REQUIRE(h_expected == h_output);
  }
}

CUB_TEST("Deterministic Device reduce handles large double values and overflow", "[reduce][deterministic]", CUB_SMALL)
{
  constexpr int num_items = 1024;
  constexpr double inf    = cuda::std::numeric_limits<double>::infinity();

  struct test_case
  {
    double input;
    double expected;
  };

  const auto test = GENERATE_COPY(
    (test_case{0x1p100, 0x1p110}),
    (test_case{-0x1p100, -0x1p110}),
    (test_case{0x1p1000, 0x1p1010}),
    (test_case{-0x1p1000, -0x1p1010}),
    (test_case{0x1p1014, inf}),
    (test_case{-0x1p1014, -inf}));

  const cuda::constant_iterator<double> input(test.input);
  c2h::device_vector<double> d_output(1);

  const auto env   = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);
  const auto error = cub::DeviceReduce::Reduce(input, d_output.begin(), num_items, cuda::std::plus<double>{}, 0.0, env);

  REQUIRE(error == cudaSuccess);

  const double output = d_output[0];
  CAPTURE(test.input, test.expected, output);
  REQUIRE(output == test.expected);
}

template <typename T>
__global__ void rfa_subtraction_kernel(T* output, int* reference_ok)
{
  using accumulator_t = cub::detail::rfa::ReproducibleFloatingAccumulator<T, 3>;

  constexpr int num_bins = accumulator_t::max_index + accumulator_t::max_fold;
  auto* bins             = cub::detail::rfa::get_shared_bin_array<T, num_bins>();

  for (int i = threadIdx.x; i < num_bins; i += blockDim.x)
  {
    bins[i] = accumulator_t::initialize_bin(i);
  }

  __syncthreads();

  if (threadIdx.x == 0)
  {
    accumulator_t lhs;
    accumulator_t rhs;

    lhs = T{128};
    rhs = T{32};

    auto& result = (lhs -= rhs);

    *reference_ok = (&result == &lhs);
    *output       = lhs.conv_to_fp();
  }
}

CUB_TEST(
  "RFA accumulator subtraction returns the left operand", "[reduce][deterministic][rfa]", CUB_SMALL, float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  c2h::device_vector<type> d_output(1);
  c2h::device_vector<int> d_reference_ok(1);

  rfa_subtraction_kernel<type>
    <<<1, 128>>>(thrust::raw_pointer_cast(d_output.data()), thrust::raw_pointer_cast(d_reference_ok.data()));

  REQUIRE(cudaGetLastError() == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

  const type output      = d_output[0];
  const int reference_ok = d_reference_ok[0];

  REQUIRE(output == type{96});
  REQUIRE(reference_ok == 1);
}
