// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_reduce.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_reference.h>
#include <thrust/iterator/iterator_adaptor.h>
#include <thrust/iterator/iterator_facade.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/iterator_traversal_tags.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda/algorithm>
#include <cuda/argument>
#include <cuda/buffer>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Reduce, device_reduce);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Sum, device_sum);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::TransformReduce, device_transform_reduce);

// %PARAM% TEST_LAUNCH lid 0:1:2

// List of types to test
using custom_t           = c2h::custom_type_t<c2h::accumulateable_t, c2h::equal_comparable_t>;
using iterator_type_list = c2h::type_list<type_pair<custom_t>, type_pair<std::int64_t>>;

struct float_convertible
{
  float value;

  __host__ __device__ operator float() const
  {
    return value;
  }

  // These overloads must not participate in CUB's internal loads or accumulation.
  template <typename It, typename Offset>
  friend __device__ void load_transform_item(It&, Offset&&, float& item, cuda::std::identity&)
  {
    item = 42.0f;
  }

  template <typename Accum, typename It>
  friend __device__ void accumulate_transformed(Accum& sum, It&, int&, cuda::std::identity&)
  {
    sum += 42.0f;
  }

  template <typename Accum>
  friend __device__ Accum& operator+=(Accum& sum, float_convertible item)
  {
    return sum += item.value + 1.0f;
  }
};

CUB_TEST("Device reduce reads proxy references before applying the transform", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items = GENERATE(17, 1025, 8193);
  const auto input    = c2h::make_device_buffer<float_convertible>(stream, num_items, float_convertible{3.0f});
  auto output         = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  // Preserve device-reference proxies while borrowing the buffer allocation.
  const auto first = cuda::std::make_reverse_iterator(thrust::device_pointer_cast(input.data()) + num_items);
  {
    // Dereferencing must produce a device-reference proxy to exercise the proxy-load regression.
    // Inspect the declared reference type to avoid a compiler issue with decltype(*first) on GCC 7.
    using iterator_t = cuda::std::remove_cv_t<decltype(first)>;
    // NVCC 13.5 requires typename here in C++17 mode.
    // NOLINTNEXTLINE(readability-redundant-typename)
    using reference_t = typename iterator_t::reference;
    static_assert(cuda::std::is_same_v<reference_t, thrust::device_reference<const float_convertible>>,
                  "Keep a device-reference proxy to exercise proxy loads");
  }
  const float sum = 3.0f * static_cast<float>(num_items);

  SECTION("identity")
  {
    device_reduce(first, output.data(), num_items, cuda::std::plus<float>{}, 1.0f, stream);
    REQUIRE(c2h::read_single(stream, output) == 1.0f + sum);
  }

  SECTION("gpu-to-gpu ignores unrelated overloads found by ADL")
  {
    auto env = cuda::std::execution::env{
      cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::gpu_to_gpu)};
    device_reduce(first, output.data(), num_items, cuda::std::plus<float>{}, 1.0f, env);
    REQUIRE(c2h::read_single(stream, output) == 1.0f + sum);

    auto count = c2h::make_device_buffer<std::int64_t>(stream, 1, num_items);
    device_reduce(first, output.data(), cuda::args::deferred{count.begin()}, cuda::std::plus<float>{}, 2.0f, env);
    REQUIRE(c2h::read_single(stream, output) == 2.0f + sum);
  }

  SECTION("negate")
  {
    device_transform_reduce(
      first, output.data(), num_items, cuda::std::plus<float>{}, cuda::std::negate<float>{}, 1.0f, stream);
    REQUIRE(c2h::read_single(stream, output) == 1.0f - sum);
  }
}

struct base_value
{
  __host__ __device__ virtual ~base_value();

  __host__ __device__ virtual int get() const
  {
    return 4;
  }
};

// NVCC 12 warns about execution space annotations on a destructor defaulted on its first declaration.
__host__ __device__ inline base_value::~base_value() = default;

struct derived_value final : base_value
{
  __host__ __device__ int get() const override
  {
    return 7;
  }
};

struct value_proxy
{
  derived_value value;

  __host__ __device__ operator const base_value&() const
  {
    return value;
  }
};

struct make_value_proxy
{
  __host__ __device__ value_proxy operator()(int) const
  {
    return {};
  }
};

struct read_value
{
  __host__ __device__ int operator()(const base_value& value) const
  {
    return value.get();
  }
};

CUB_TEST("Device transform reduce avoids slicing proxy references in a partial tile", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  // Construct the derived object on the device and borrow it through a base reference.
  using iterator = thrust::transform_iterator<make_value_proxy, cuda::counting_iterator<int>, value_proxy, base_value>;
  const iterator first{cuda::counting_iterator<int>{0}, make_value_proxy{}};
  const int num_items = GENERATE(17, 257, 1025, 8193);
  auto output         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  device_transform_reduce(first, output.data(), num_items, cuda::std::plus<int>{}, read_value{}, 0, stream);
  REQUIRE(c2h::read_single(stream, output) == 7 * num_items);
}

struct index_category_iterator
    : thrust::iterator_adaptor<index_category_iterator,
                               const int*,
                               int,
                               thrust::device_system_tag,
                               thrust::random_access_traversal_tag,
                               const int&,
                               std::ptrdiff_t>
{
  using iterator_adaptor::iterator_adaptor;
  using iterator_adaptor::operator[];
  __host__ __device__ const int& operator[](int&) const = delete;
};

CUB_TEST("Device reduce preserves the subscript expression for scalar input", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int n      = GENERATE(17, 1025, 8193);
  const auto input = c2h::make_device_buffer<int>(stream, n, 3);
  auto output      = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  device_sum(index_category_iterator{input.data()}, output.begin(), n, stream);
  REQUIRE(c2h::read_single(stream, output) == 3 * n);
}

struct read_lvalue
{
  __host__ __device__ int operator()(const volatile int& value) const
  {
    return value;
  }

  __host__ __device__ int operator()(const int&&) const
  {
    return 0;
  }
};

CUB_TEST("Device reduce reads volatile input references", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items      = GENERATE(17, 257, 1025, 8193);
  auto input               = c2h::make_device_buffer<int>(stream, 2 * num_items, 3);
  const auto skipped_value = c2h::make_host_buffer<int>(stream, {100});
  cuda::copy_bytes(stream, skipped_value, input.subspan(1, 1)); // The stride must skip this element.
  auto output             = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  const volatile int* ptr = input.data();

  const auto first = cuda::make_strided_iterator(ptr, 2);
  device_reduce(first, output.data(), num_items, cuda::std::plus<int>{}, 1, stream);
  REQUIRE(c2h::read_single(stream, output) == 1 + (3 * num_items));

  device_transform_reduce(first, output.data(), num_items, cuda::std::plus<int>{}, cuda::std::negate<int>{}, 1, stream);
  REQUIRE(c2h::read_single(stream, output) == 1 - (3 * num_items));

  // A value loaded from a volatile reference must still reach the transform as an lvalue in the tail.
  device_transform_reduce(first, output.data(), num_items, cuda::std::plus<int>{}, read_lvalue{}, 0, stream);
  REQUIRE(c2h::read_single(stream, output) == 3 * num_items);
}

/**
 * @brief Helper function to test large problem sizes, including problems requiring 64-bit offset
 * types.
 */
template <typename T, typename OffsetT>
void test_big_indices_helper(OffsetT num_items)
{
  const auto stream = c2h::make_current_device_stream();
  const cuda::constant_iterator<T> const_iter(T{1});
  auto out = c2h::make_device_buffer<std::size_t>(stream, 1, cuda::no_init);
  device_sum(const_iter, out.data(), num_items, stream);
  const std::size_t result = c2h::read_single(stream, out);

  REQUIRE(result == num_items);
}

CUB_TEST("Device sum works for big indices", "[reduce][device]", CUB_SMALL)
{
  test_big_indices_helper<std::size_t, std::uint32_t>(1ull << 30);
  test_big_indices_helper<std::size_t, std::uint32_t>(1ull << 31);
  test_big_indices_helper<std::size_t, std::uint32_t>((1ull << 32) - 1);
  test_big_indices_helper<std::size_t, std::uint64_t>(1ull << 33);
}

CUB_TEST("Device reduce works with fancy input iterators", "[reduce][device]", CUB_SMALL, iterator_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using params   = params_t<TestType>;
  using item_t   = typename params::item_t;
  using output_t = typename params::output_t;
  using offset_t = int32_t;

  constexpr int max_items    = 5000000;
  constexpr int min_items    = 1;
  constexpr int num_segments = 1;

  // Generate the input sizes to test for
  const int num_items = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  // Prepare input data
  item_t default_constant{};
  init_default_constant(default_constant);
  auto in_it = cuda::constant_iterator(default_constant);

  using op_t         = cuda::std::plus<>;
  using init_value_t = output_t;

  // Binary reduction operator
  auto reduction_op = op_t{};

  // Prepare verification data
  using accum_t                  = cuda::std::__accumulator_t<op_t, item_t, init_value_t>;
  const output_t expected_result = compute_single_problem_reference(in_it, in_it + num_items, reduction_op, accum_t{});

  // Run test
  auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
  device_reduce(in_it, out_result.data(), num_items, reduction_op, init_value_t{}, stream);

  // Verify result
  REQUIRE(expected_result == c2h::read_single(stream, out_result));
}

CUB_TEST("Device reduce compiles with discard output iterator", "[reduce][device]", CUB_SMALL, iterator_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using params   = params_t<TestType>;
  using item_t   = typename params::item_t;
  using output_t = typename params::output_t;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  // Generate the input sizes to test for
  const int num_items = GENERATE_COPY(values({
    min_items,
    max_items,
  }));

  // Prepare input data
  item_t default_constant{};
  init_default_constant(default_constant);
  auto in_it = cuda::constant_iterator(default_constant);

  using op_t         = cuda::std::plus<>;
  using init_value_t = output_t;

  // Binary reduction operator
  auto reduction_op = op_t{};

  // Run test
  device_reduce(in_it, cuda::discard_iterator(), num_items, reduction_op, init_value_t{}, stream);
}
