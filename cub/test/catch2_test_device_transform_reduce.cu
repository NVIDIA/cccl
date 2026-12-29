// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_reduce.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <algorithm>
#include <cstdint>
#include <numeric>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::TransformReduce, device_transform_reduce);

// %PARAM% TEST_LAUNCH lid 0:1:2

using types = c2h::type_list<std::uint32_t, std::uint64_t>;

template <class T>
struct square_t
{
  __host__ __device__ T operator()(const T& x) const
  {
    return x * x;
  }
};

CUB_TEST("Device transform reduce works with pointers", "[reduce][device]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using item_t         = c2h::get<0, TestType>;
  using reduction_op_t = cuda::std::plus<>;
  using transform_op_t = square_t<item_t>;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const int num_items = GENERATE_COPY(take(3, random(min_items, max_items)));

  const item_t init{42};
  auto input            = c2h::gen_buffers<item_t>(stream, C2H_SEED(2), num_items + 1);
  const auto& in        = input.d_items;
  const auto& h_in      = input.h_items;
  auto out              = c2h::make_device_buffer<item_t>(stream, 1, cuda::no_init);
  auto h_transformed_in = c2h::make_host_buffer<item_t>(stream, num_items, cuda::no_init);

  SECTION("when aligned")
  {
    device_transform_reduce(in.data(), out.data(), num_items, reduction_op_t{}, transform_op_t{}, init, stream);

    std::transform(h_in.begin(), h_in.end() - 1, h_transformed_in.begin(), transform_op_t{});
    const item_t expected = std::accumulate(h_transformed_in.begin(), h_transformed_in.end(), init);

    INFO("num_items: " << num_items);
    REQUIRE(expected == c2h::read_single(stream, out));
  }

  SECTION("when unaligned")
  {
    device_transform_reduce(in.data() + 1, out.data(), num_items, reduction_op_t{}, transform_op_t{}, init, stream);

    std::transform(h_in.begin() + 1, h_in.end(), h_transformed_in.begin(), transform_op_t{});
    const item_t expected = std::accumulate(h_transformed_in.begin(), h_transformed_in.end(), init);

    INFO("num_items: " << num_items);
    REQUIRE(expected == c2h::read_single(stream, out));
  }
}

CUB_TEST("Device transform reduce works with iterators", "[reduce][device]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using item_t         = c2h::get<0, TestType>;
  using init_value_t   = item_t;
  using reduction_op_t = cuda::std::plus<>;
  using transform_op_t = square_t<item_t>;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const int num_items = GENERATE_COPY(take(3, random(min_items, max_items)));

  const item_t magic_val{2};
  const auto in = c2h::make_device_buffer<item_t>(stream, num_items, magic_val);
  auto out      = c2h::make_device_buffer<item_t>(stream, 1, cuda::no_init);

  device_transform_reduce(
    in.begin(), out.begin(), num_items, reduction_op_t{}, transform_op_t{}, init_value_t{}, stream);

  const item_t expected = num_items * magic_val * magic_val;
  const item_t actual   = c2h::read_single(stream, out);

  INFO("num_items: " << num_items);
  REQUIRE(expected == actual);
}

struct input_t
{
  std::uint32_t a;
  std::uint32_t b;
};

struct transformed_input_t
{
  std::uint64_t a;
  std::uint64_t b;
};

struct init_value_t
{
  char a;
  char b;
};

struct accum_t
{
  std::uint64_t a;
  std::uint64_t b;

  __host__ __device__ accum_t()
      : a{42}
      , b{42}
  {}

  __host__ __device__ accum_t(const transformed_input_t& other)
      : a{other.a}
      , b{other.b}
  {}

  __host__ __device__ accum_t(const init_value_t& other)
      : a{static_cast<std::uint64_t>(other.a)}
      , b{static_cast<std::uint64_t>(other.b)}
  {}

  __host__ __device__ accum_t& operator=(const transformed_input_t& other)
  {
    a = other.a;
    b = other.b;
    return *this;
  }
};

struct output_t
{
  std::uint64_t a;
  std::uint64_t b;

  __host__ __device__ output_t()
      : a{42}
      , b{42}
  {}

  __host__ __device__ output_t(const accum_t& other)
      : a{other.a}
      , b{other.b}
  {}

  __host__ __device__ output_t(const init_value_t& other)
      : a{static_cast<std::uint64_t>(other.a)}
      , b{static_cast<std::uint64_t>(other.b)}
  {}
};

struct transform_op_t
{
  __host__ __device__ transformed_input_t operator()(const input_t& x) const
  {
    return {static_cast<std::uint64_t>(x.a * x.a), static_cast<std::uint64_t>(x.b * x.b)};
  }
};

struct reduction_op_t
{
  __host__ __device__ accum_t operator()(accum_t x, accum_t y) const
  {
    accum_t result{};
    result.a = x.a + y.a;
    result.b = x.b + y.b;
    return result;
  }
};

CUB_TEST("Device transform reduce doesn't let input type into reduction op", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const int num_items = GENERATE_COPY(take(3, random(min_items, max_items)));

  const init_value_t init{3, 3};
  const input_t magic_val{2, 2};

  const auto in = c2h::make_device_buffer<input_t>(stream, num_items, magic_val);
  auto out      = c2h::make_device_buffer<output_t>(stream, 1, cuda::no_init);

  device_transform_reduce(in.data(), out.data(), num_items, reduction_op_t{}, transform_op_t{}, init, stream);

  const std::uint64_t expected = (static_cast<std::uint64_t>(num_items) * magic_val.a * magic_val.a) + init.a;
  const output_t actual        = c2h::read_single(stream, out);

  INFO("num_items: " << num_items);
  REQUIRE(expected == actual.a);
  REQUIRE(expected == actual.b);
}
