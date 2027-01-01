// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <cub/device/device_for.cuh>

#include <thrust/count.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/std/array>
#include <cuda/std/mdspan>
#include <cuda/std/span>
#include <cuda/std/utility>

#include <cstddef>
#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>
#include <c2h/utility.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>
#include <catch2_test_launch_helper.h>

// %PARAM% TEST_LAUNCH lid 0:1:2
// %PARAM% TEST_TYPES types 0:1

DECLARE_LAUNCH_WRAPPER(cub::DeviceFor::ForEachInExtents, device_for_each_in_extents);

/***********************************************************************************************************************
 * Host reference
 **********************************************************************************************************************/

template <int Rank = 0, typename T, typename ExtentType, typename... IndicesType>
static void fill_linear_impl(
  cuda::host_buffer<T>& vector, [[maybe_unused]] const ExtentType& ext, size_t& pos, IndicesType... indices)
{
  if constexpr (Rank == ExtentType::rank())
  {
    vector[pos++] = {indices...};
  }
  else
  {
    using IndexType = typename ExtentType::index_type;
    for (IndexType i = 0; i < ext.extent(Rank); ++i)
    {
      fill_linear_impl<Rank + 1>(vector, ext, pos, indices..., i);
    }
  }
}

template <typename T, typename IndexType, size_t... Extents>
static void fill_linear(cuda::host_buffer<T>& vector, const cuda::std::extents<IndexType, Extents...>& ext)
{
  size_t pos = 0;
  fill_linear_impl(vector, ext, pos);
}

/***********************************************************************************************************************
 * Function Objects
 **********************************************************************************************************************/

template <typename IndexType, int Size>
struct LinearStore
{
  using data_t = cuda::std::array<IndexType, Size>;

  cuda::std::span<data_t> d_output_raw;

  template <typename... TArgs>
  __device__ void operator()(IndexType idx, TArgs... args)
  {
    static_assert(sizeof...(TArgs) == Size, "wrong number of arguments");
    d_output_raw[idx] = {args...};
  }
};

/***********************************************************************************************************************
 * TEST CASES
 **********************************************************************************************************************/

using index_types = c2h::type_list<
#if TEST_TYPES == 0
  int8_t,
  uint8_t,
  int16_t,
  uint16_t
#elif TEST_TYPES == 1
  int32_t,
  uint32_t
#  if _CCCL_HAS_INT128()
  ,
  int64_t,
  uint64_t
#  endif // _CCCL_HAS_INT128()
#endif // TEST_TYPES
  >;

// int8_t/uint8_t are not enabled because they easily overflow
using index_types_dynamic = c2h::type_list<
#if TEST_TYPES == 0
  int16_t,
  uint16_t
#elif TEST_TYPES == 1
  int32_t,
  uint32_t
#  if _CCCL_HAS_INT128()
  ,
  int64_t,
  uint64_t
#  endif // _CCCL_HAS_INT128()
#endif // TEST_TYPES
  >;

using dimensions =
  c2h::type_list<cuda::std::index_sequence<>,
                 cuda::std::index_sequence<5>,
                 cuda::std::index_sequence<5, 3>,
                 cuda::std::index_sequence<5, 3, 4>,
                 cuda::std::index_sequence<3, 2, 5, 4>>;

template <typename IndexType, size_t... Dimensions>
auto build_static_extents(IndexType, cuda::std::index_sequence<Dimensions...>)
  -> cuda::std::extents<IndexType, Dimensions...>
{
  return {};
}

CUB_TEST("DeviceFor::ForEachInExtents static", "[ForEachInExtents][static][device]", CUB_SMALL, index_types, dimensions)
{
  const auto stream = c2h::make_current_device_stream();

  using index_type    = c2h::get<0, TestType>;
  using dims          = c2h::get<1, TestType>;
  auto ext            = build_static_extents(index_type{}, dims{});
  constexpr auto rank = ext.rank();
  using data_t        = cuda::std::array<index_type, rank>;
  using store_op_t    = LinearStore<index_type, rank>;
  auto d_output       = c2h::make_device_buffer<data_t>(stream, cub::detail::size(ext), data_t{});
  auto h_output       = c2h::make_host_buffer<data_t>(stream, cub::detail::size(ext), data_t{});
  CAPTURE(c2h::type_name<index_type>());

  device_for_each_in_extents(ext, store_op_t{d_output.subspan(0)}, stream);
  auto h_output_gpu = c2h::make_host_buffer<data_t>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_output_gpu);
  fill_linear(h_output, ext);
  REQUIRE_THAT_QUIET(h_output_gpu.subspan(0), Catch::Matchers::RangeEquals(h_output.subspan(0)));
}

CUB_TEST("DeviceFor::ForEachInExtents 3D dynamic", "[ForEachInExtents][dynamic][device]", CUB_SMALL, index_types_dynamic)
{
  const auto stream = c2h::make_current_device_stream();

  [[maybe_unused]] constexpr int rank = 3;
  using index_type                    = c2h::get<0, TestType>;
  using data_t                        = cuda::std::array<index_type, rank>;
  using store_op_t                    = LinearStore<index_type, rank>;
  auto X                              = GENERATE_COPY(take(3, random(2, 10)));
  auto Y                              = GENERATE_COPY(take(3, random(2, 10)));
  auto Z                              = GENERATE_COPY(take(3, random(2, 10)));
  const cuda::std::dextents<index_type, 3> ext{X, Y, Z};
  auto d_output = c2h::make_device_buffer<data_t>(stream, cub::detail::size(ext), data_t{});
  auto h_output = c2h::make_host_buffer<data_t>(stream, cub::detail::size(ext), data_t{});
  CAPTURE(c2h::type_name<index_type>(), X, Y, Z);

  device_for_each_in_extents(ext, store_op_t{d_output.subspan(0)}, stream);
  auto h_output_gpu = c2h::make_host_buffer<data_t>(stream, d_output.size(), cuda::no_init);
  c2h::copy_to_host(stream, d_output, h_output_gpu);
  fill_linear(h_output, ext);
#if !_CCCL_COMPILER(MSVC)
  REQUIRE_THAT_QUIET(h_output_gpu.subspan(0), Catch::Matchers::RangeEquals(h_output.subspan(0)));
#endif // !_CCCL_COMPILER(MSVC)
}

//----------------------------------------------------------------------------------------------------------------------
//

struct incrementer_t
{
  int* d_counts;

  template <class OffsetT>
  __device__ void operator()(OffsetT i, OffsetT)
  {
    atomicAdd(d_counts + i, 1); // Check if `i` was served more than once
  }
};

CUB_TEST("DeviceFor::ForEachInExtents works", "[ForEachInExtents]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int max_items  = 5000000;
  constexpr int min_items  = 1;
  using offset_t           = int;
  using ext_t              = cuda::std::dextents<offset_t, 1>;
  const offset_t num_items = GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);
  device_for_each_in_extents(ext_t{num_items}, incrementer_t{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));
  REQUIRE(num_of_once_marked_items == num_items);
}

struct call_counter_t
{
  int* d_count;

  template <class... Ts>
  __device__ void operator()(Ts...) const
  {
    atomicAdd(d_count, 1);
  }
};

CUB_TEST("DeviceFor::ForEachInExtents handles extents with a zero dimension", "[ForEachInExtents][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  auto count = c2h::make_device_buffer<int>(stream, 1, 0);
  const call_counter_t op{count.data()};

  SECTION("dynamic extents")
  {
    device_for_each_in_extents(cuda::std::dextents<int, 2>{0, 5}, op, stream);
    device_for_each_in_extents(cuda::std::dextents<int, 2>{5, 0}, op, stream);
    device_for_each_in_extents(cuda::std::dextents<int, 3>{3, 0, 4}, op, stream);
  }

  SECTION("static extents")
  {
    device_for_each_in_extents(cuda::std::extents<int, 0, 5>{}, op, stream);
    device_for_each_in_extents(cuda::std::extents<int, 5, 0>{}, op, stream);
    device_for_each_in_extents(cuda::std::extents<int, 3, cuda::std::dynamic_extent, 4>{0}, op, stream);
  }

  REQUIRE(c2h::read_single(stream, count) == 0);
}
