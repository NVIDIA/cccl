// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/warp/warp_exchange.cuh>

#include <cstdint>

#include "catch2_test_warp_exchange.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/generator_common.h>

namespace
{
using inout_types = c2h::type_list<std::uint16_t, std::int32_t, std::int64_t, double>;

using items_per_thread = c2h::enum_type_list<int, 2, 4, 8, 16, 32>;

template <class TestType>
struct params_t
{
  using in_type  = c2h::get<0, TestType>;
  using out_type = c2h::get<0, TestType>;

  static constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  static constexpr int items_per_thread     = c2h::get<1, TestType>::value;
  static constexpr int total_warps          = total_warps_t<logical_warp_threads>::value();
  static constexpr int tile_size            = logical_warp_threads * items_per_thread;
  static constexpr int total_item_count     = total_warps * tile_size;
};
} // namespace

CUB_TEST("Blocked to striped works", "[exchange][warp][shfl]", CUB_SMALL, inout_types, items_per_thread)
{
  using params   = params_t<TestType>;
  using in_type  = typename params::in_type;
  using out_type = typename params::out_type;
  c2h::device_vector<out_type> d_out(params::total_item_count, out_type{});
  c2h::device_vector<in_type> d_in(params::total_item_count);

  c2h::gen(c2h::modulo_t{d_in.size()}, d_in);

  warp_exchange<params::logical_warp_threads, params::items_per_thread, params::total_warps, cub::WARP_EXCHANGE_SHUFFLE>(
    d_in, d_out, blocked_to_striped{});
  c2h::host_vector<out_type> h_expected_output(d_out.size());
  fill_striped<params::logical_warp_threads,
               params::items_per_thread,
               params::logical_warp_threads * params::total_warps>(h_expected_output.begin());

  REQUIRE(h_expected_output == d_out);
}

CUB_TEST("Striped to blocked works", "[exchange][warp][shfl]", CUB_SMALL, inout_types, items_per_thread)
{
  using params   = params_t<TestType>;
  using in_type  = typename params::in_type;
  using out_type = typename params::out_type;
  c2h::device_vector<out_type> d_out(params::total_item_count, out_type{});

  c2h::host_vector<in_type> h_in(params::total_item_count);
  fill_striped<params::logical_warp_threads,
               params::items_per_thread,
               params::logical_warp_threads * params::total_warps>(h_in.begin());
  c2h::device_vector<in_type> d_in = h_in;

  warp_exchange<params::logical_warp_threads, params::items_per_thread, params::total_warps, cub::WARP_EXCHANGE_SHUFFLE>(
    d_in, d_out, striped_to_blocked{});
  c2h::device_vector<out_type> d_expected_output(d_out.size());
  c2h::gen(c2h::modulo_t{d_out.size()}, d_expected_output);

  REQUIRE(d_expected_output == d_out);
}

namespace
{
struct no_default_ctor_t
{
  int value;

  __host__ __device__ no_default_ctor_t(int v)
      : value(v)
  {}

  __host__ __device__ operator int() const
  {
    return value;
  }
};

constexpr int no_default_ctor_items = 4;

__global__ void no_default_ctor_kernel(int* errors)
{
  using warp_exchange_t =
    cub::WarpExchange<no_default_ctor_t, no_default_ctor_items, no_default_ctor_items, cub::WARP_EXCHANGE_SHUFFLE>;
  typename warp_exchange_t::TempStorage temp_storage;

  const int lane = static_cast<int>(threadIdx.x) % no_default_ctor_items;
  const int base =
    (static_cast<int>(threadIdx.x) / no_default_ctor_items) * no_default_ctor_items * no_default_ctor_items;
  no_default_ctor_t items[no_default_ctor_items] = {
    base + lane * no_default_ctor_items + 0,
    base + lane * no_default_ctor_items + 1,
    base + lane * no_default_ctor_items + 2,
    base + lane * no_default_ctor_items + 3};
  warp_exchange_t{temp_storage}.BlockedToStriped(items, items);
  for (int i = 0; i < no_default_ctor_items; i++)
  {
    if (items[i].value != base + i * no_default_ctor_items + lane)
    {
      atomicAdd(errors, 1);
    }
  }
}
} // namespace

CUB_TEST_CASE("Blocked to striped works with types that are not default constructible",
              "[exchange][warp][shfl]",
              CUB_SMALL)
{
  c2h::device_vector<int> d_errors(1, 0);
  no_default_ctor_kernel<<<1, 32>>>(thrust::raw_pointer_cast(d_errors.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(d_errors[0] == 0);
}
