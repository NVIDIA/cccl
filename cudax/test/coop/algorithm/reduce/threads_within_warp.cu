//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/devices>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/coop/algorithm>
#include <cuda/experimental/coop/group>

#include <testing.cuh>

#include <c2h/catch2_test_helper.h>
#include <c2h/extended_types.h>
#include <c2h/generators.h>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

constexpr int warp_size = 32;

/***********************************************************************************************************************
 * Thread Reduce Wrapper Kernels
 **********************************************************************************************************************/

template <bool Broadcasted>
struct ReduceKernel
{
  template <class Config, unsigned NThreadsInGroup, int NumItems, class T, class RedOp>
  __device__ void operator()(
    Config config,
    cuda::std::integral_constant<unsigned, NThreadsInGroup>,
    cuda::std::integral_constant<int, NumItems>,
    const T* __restrict__ d_in,
    T* __restrict__ d_out,
    RedOp red_op)
  {
    const cudax::coop::this_warp warp{config};
    const auto group = cudax::coop::make_group<cudax::coop::generic_group>(
      cudax::coop::non_exhaustive,
      cuda::gpu_thread,
      warp,
      cudax::coop::group_by{cuda::std::integral_constant<cuda::std::size_t, NThreadsInGroup>{}},
      cudax::coop::lane_synchronizer{});

    // All threads that are not part of the groups should exit early.
    if (!group.has_value())
    {
      return;
    }

    // We want to work only with one group, all other groups should exit early.
    if (group->rank(warp) > 0)
    {
      return;
    }

    T thread_data[NumItems];
    for (int i = 0; i < NumItems; ++i)
    {
      thread_data[i] = d_in[cuda::gpu_thread.rank_as<int>(*group) + i * cuda::gpu_thread.count_as<int>(*group)];
    }

    if constexpr (Broadcasted)
    {
      const auto result = cudax::coop::reduce(cudax::broadcasted, *group, thread_data, red_op);

      d_out[cuda::gpu_thread.rank(*group)] = result;
    }
    else
    {
      const auto result = cudax::coop::reduce(*group, thread_data, red_op);

      REQUIRE(result.has_value() == cuda::gpu_thread.is_root_rank(*group));
      if (cuda::gpu_thread.is_root_rank(*group))
      {
        *d_out = result.value();
      }
    }
  }
};

/***********************************************************************************************************************
 * Type list definition
 **********************************************************************************************************************/

using integral_type_list =
  c2h::type_list<cuda::std::int8_t, cuda::std::int16_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;

using fp_type_list = c2h::type_list<float, double>;

using operator_integral_list =
  c2h::type_list<cuda::std::plus<>,
                 cuda::std::multiplies<>,
                 cuda::std::bit_and<>,
                 cuda::std::bit_or<>,
                 cuda::std::bit_xor<>,
                 cuda::minimum<>,
                 cuda::maximum<>>;

using nthreads_in_group_list = c2h::enum_type_list<unsigned, 1, 2, 12, 31, 32>;

using operator_fp_list = c2h::type_list<cuda::std::plus<>, cuda::std::multiplies<>, cuda::minimum<>, cuda::maximum<>>;

/***********************************************************************************************************************
 * Verify results and kernel launch
 **********************************************************************************************************************/

template <class T>
void verify_results(const T& expected_data, const T& test_results)
{
  if constexpr (cuda::std::is_floating_point_v<T>)
  {
    REQUIRE_THAT(expected_data, Catch::Matchers::WithinRel(test_results, T{0.05}));
  }
  else
  {
    REQUIRE(expected_data == test_results);
  }
}

template <unsigned NThreadsInGroup, class T, class RedOp, bool Broadcasted = false>
void run_reduce_kernel(
  cuda::stream_ref stream,
  cuda::std::integral_constant<unsigned, NThreadsInGroup>,
  int num_items,
  const c2h::device_vector<T>& in,
  c2h::device_vector<T>& out,
  RedOp red_op,
  cuda::std::bool_constant<Broadcasted> = {})
{
  const auto config  = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<warp_size>());
  const auto in_ptr  = thrust::raw_pointer_cast(in.data());
  const auto out_ptr = thrust::raw_pointer_cast(out.data());
  const ReduceKernel<Broadcasted> kernel{};

  switch (num_items)
  {
    case 1:
      cuda::launch(
        stream,
        config,
        kernel,
        cuda::std::integral_constant<unsigned, NThreadsInGroup>{},
        cuda::std::integral_constant<int, 1>{},
        in_ptr,
        out_ptr,
        red_op);
      break;
    case 2:
      cuda::launch(
        stream,
        config,
        kernel,
        cuda::std::integral_constant<unsigned, NThreadsInGroup>{},
        cuda::std::integral_constant<int, 2>{},
        in_ptr,
        out_ptr,
        red_op);
      break;
    case 3:
      cuda::launch(
        stream,
        config,
        kernel,
        cuda::std::integral_constant<unsigned, NThreadsInGroup>{},
        cuda::std::integral_constant<int, 3>{},
        in_ptr,
        out_ptr,
        red_op);
      break;
    case 4:
      cuda::launch(
        stream,
        config,
        kernel,
        cuda::std::integral_constant<unsigned, NThreadsInGroup>{},
        cuda::std::integral_constant<int, 4>{},
        in_ptr,
        out_ptr,
        red_op);
      break;
    default:
      FAIL("Unsupported number of items");
  }
  stream.sync();
}

constexpr int max_size  = 4;
constexpr int num_seeds = 10;

/***********************************************************************************************************************
 * Test cases
 **********************************************************************************************************************/

_CCCL_DIAG_SUPPRESS_MSVC(4244) // warning C4244: '=': conversion from 'int' to '_Tp', possible loss of data

C2H_TEST("reduce/threads_within_warp Integral Type Tests",
         "[reduce][threads_within_warp]",
         integral_type_list,
         operator_integral_list,
         nthreads_in_group_list)
{
  using value_t                    = c2h::get<0, TestType>;
  using op_t                       = c2h::get<1, TestType>;
  using nthreads_in_group_t        = c2h::get<2, TestType>;
  constexpr auto reduce_op         = op_t{};
  constexpr auto operator_identity = cuda::identity_element<op_t, value_t>();
  constexpr auto nthreads_in_group = nthreads_in_group_t::value;
  CAPTURE(c2h::type_name<value_t>(), max_size, c2h::type_name<decltype(reduce_op)>());
  c2h::device_vector<value_t> d_in(max_size * nthreads_in_group);
  c2h::device_vector<value_t> d_out(1);
  c2h::gen(C2H_SEED(num_seeds), d_in, cuda::std::numeric_limits<value_t>::min());
  c2h::host_vector<value_t> h_in = d_in;
  const cuda::stream stream{cuda::devices[0]};
  for (int num_items = 1; num_items <= max_size; ++num_items)
  {
    auto reference_result =
      cuda::std::accumulate(h_in.begin(), h_in.begin() + num_items * nthreads_in_group, operator_identity, reduce_op);
    run_reduce_kernel(stream, nthreads_in_group_t{}, num_items, d_in, d_out, reduce_op);
    verify_results(reference_result, c2h::host_vector<value_t>(d_out)[0]);
  }
}

C2H_TEST("reduce/threads_within_warp Floating-Point Type Tests",
         "[reduce][threads_within_warp]",
         fp_type_list,
         operator_fp_list,
         nthreads_in_group_list)
{
  using value_t                    = c2h::get<0, TestType>;
  using op_t                       = c2h::get<1, TestType>;
  using nthreads_in_group_t        = c2h::get<2, TestType>;
  constexpr auto reduce_op         = op_t{};
  constexpr auto nthreads_in_group = nthreads_in_group_t::value;
  const auto operator_identity     = cuda::identity_element<op_t, value_t>();
  CAPTURE(c2h::type_name<value_t>(), max_size, c2h::type_name<decltype(reduce_op)>());
  c2h::device_vector<value_t> d_in(max_size * nthreads_in_group);
  c2h::device_vector<value_t> d_out(1);
  c2h::gen(C2H_SEED(num_seeds), d_in, cuda::std::numeric_limits<value_t>::min());
  c2h::host_vector<value_t> h_in = d_in;
  const cuda::stream stream{cuda::devices[0]};
  for (int num_items = 1; num_items <= max_size; ++num_items)
  {
    auto reference_result =
      cuda::std::accumulate(h_in.begin(), h_in.begin() + num_items * nthreads_in_group, operator_identity, reduce_op);
    run_reduce_kernel(stream, nthreads_in_group_t{}, num_items, d_in, d_out, reduce_op);
    verify_results(reference_result, c2h::host_vector<value_t>(d_out)[0]);
  }
}

C2H_TEST(
  "reduce/threads_within_warp Broadcasted", "[reduce][threads_within_warp]", integral_type_list, nthreads_in_group_list)
{
  using value_t                    = c2h::get<0, TestType>;
  using op_t                       = cuda::std::plus<>;
  using nthreads_in_group_t        = c2h::get<1, TestType>;
  constexpr auto reduce_op         = op_t{};
  constexpr auto operator_identity = cuda::identity_element<op_t, value_t>();
  constexpr auto nthreads_in_group = nthreads_in_group_t::value;
  CAPTURE(c2h::type_name<value_t>(), max_size, c2h::type_name<decltype(reduce_op)>());
  c2h::device_vector<value_t> d_in(max_size * nthreads_in_group);
  c2h::gen(C2H_SEED(num_seeds), d_in, cuda::std::numeric_limits<value_t>::min());
  c2h::host_vector<value_t> h_in = d_in;
  const cuda::stream stream{cuda::devices[0]};
  for (int num_items = 1; num_items <= max_size; ++num_items)
  {
    c2h::device_vector<value_t> d_out(nthreads_in_group);
    auto reference_result =
      cuda::std::accumulate(h_in.begin(), h_in.begin() + num_items * nthreads_in_group, operator_identity, reduce_op);
    run_reduce_kernel(stream, nthreads_in_group_t{}, num_items, d_in, d_out, reduce_op, cuda::std::true_type{});
    verify_results(c2h::host_vector<value_t>(nthreads_in_group, reference_result), c2h::host_vector<value_t>(d_out));
  }
}

namespace
{
template <bool WithinWarp, class T>
struct PartialTileReduceKernel
{
  template <class Parent, class Width>
  __device__ void test(const Parent& parent, Width width, T* out)
  {
    const cudax::coop::generic_group group{
      cuda::gpu_thread,
      parent,
      cudax::coop::group_by{width, cudax::coop::keep_partial},
      cudax::coop::lane_synchronizer{}};
    const auto rank  = cuda::gpu_thread.rank_as<unsigned>(cuda::block);
    const auto value = static_cast<T>(rank + 1);

    T data[]{value};
    const auto result   = cudax::coop::reduce(group, data, cuda::std::plus<>{});
    out[3 * rank]       = result.has_value() ? T{1} : T{0};
    out[(3 * rank) + 1] = result.has_value() ? *result : T{0};

    T broadcast_data[]{value};
    out[(3 * rank) + 2] = cudax::coop::reduce(cudax::broadcasted, group, broadcast_data, cuda::std::plus<>{});
  }

  template <class Config, class Width>
  __device__ void operator()(const Config& config, Width width, T* out)
  {
    if constexpr (WithinWarp)
    {
      test(cudax::coop::this_warp{config}, width, out);
    }
    else
    {
      test(cudax::coop::this_block{config}, width, out);
    }
  }
};

template <bool WithinWarp, class T, class Config, class Width>
void verify_partial_tile_reduce(cuda::stream_ref stream, const Config& config, Width width, unsigned count)
{
  c2h::device_vector<T> out(3 * count, T{-1});
  cuda::launch(stream, config, PartialTileReduceKernel<WithinWarp, T>{}, width, thrust::raw_pointer_cast(out.data()));
  stream.sync();
  const c2h::host_vector<T> results = out;
  const unsigned tile_width         = width;

  // Compute the expected result independently of the device mapping metadata.
  for (unsigned rank = 0; rank < count; ++rank)
  {
    const auto first     = rank / tile_width * tile_width;
    const auto remaining = count - first;
    const auto size      = remaining < tile_width ? remaining : tile_width;
    // The arithmetic series has an exact integer sum.
    const auto expected_sum = size * ((2 * first) + size + 1) / 2;
    const auto expected     = static_cast<T>(expected_sum);
    CAPTURE(count, tile_width, rank);
    REQUIRE(results[3 * rank] == (rank == first ? T{1} : T{0}));
    REQUIRE(results[(3 * rank) + 1] == (rank == first ? expected : T{0}));
    REQUIRE(results[(3 * rank) + 2] == expected);
  }
}
} // namespace

C2H_TEST("reduce with a partial final tile", "[reduce][threads_within_warp]")
{
  const cuda::stream stream{cuda::devices[0]};
  const auto static_config  = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<76>());
  const auto dynamic_config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims(dim3{76, 1, 1}));
  const auto small_config   = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<12>());
  const auto warp_config    = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<32>());

  verify_partial_tile_reduce<false, int>(stream, static_config, cuda::std::cw<32u>, 76);
  verify_partial_tile_reduce<false, float>(stream, static_config, 32u, 76);
  verify_partial_tile_reduce<false, float>(stream, dynamic_config, cuda::std::cw<32u>, 76);
  verify_partial_tile_reduce<false, int>(stream, dynamic_config, 32u, 76);
  verify_partial_tile_reduce<false, int>(stream, small_config, cuda::std::cw<32u>, 12);
  verify_partial_tile_reduce<true, int>(stream, warp_config, cuda::std::cw<7u>, 32);
  verify_partial_tile_reduce<true, float>(stream, warp_config, 7u, 32);
  stream.sync();
}
