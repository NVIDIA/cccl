// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_transform.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/dispatch_transform_tile_config.cuh>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// The tile dispatch path only exists when nvcc is invoked with --enable-tile and the user opts in via
// CCCL_ENABLE_EXPERIMENTAL_TILE_TRANSFORM_DISPATCH. In any other build this file compiles to a single skipped test.
#if _CCCL_CUB_TILE_TRANSFORM_DISPATCH_ENABLED()
#  include <cuda/buffer>
#  include <cuda/stream>

#  include <algorithm>

#  include <cuda_tile.h>

#  include "catch2_test_launch_helper.h"
#  include <c2h/buffer_generators.cuh>
#  include <c2h/buffer_utils.cuh>
#  include <c2h/checked_memory_resource.cuh>
#  include <c2h/device_and_stream.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::Transform, transform_many);

namespace ct = ::cuda::tiles;

// Unary: v * v.
struct square_op
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class T>
  _CCCL_API T operator()(T v) const
  {
    return static_cast<T>(v * v);
  }
};

// Binary: a + b.
struct add_op
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class A, class B>
  _CCCL_API auto operator()(A a, B b) const
  {
    return static_cast<A>(a + b);
  }
};

CUB_NAMESPACE_BEGIN
namespace detail::transform::tile
{
template <class T>
inline constexpr bool tile_eligible_v<square_op, T, 1> = true;
template <>
struct tile_operator<square_op>
{
  using type = square_op;
};

template <class T>
inline constexpr bool tile_eligible_v<add_op, T, 2> = true;
template <>
struct tile_operator<add_op>
{
  using type = add_op;
};
} // namespace detail::transform::tile
CUB_NAMESPACE_END

// Unsigned types so arithmetic wraps deterministically and matches the host reference bit-for-bit.
using tile_types = c2h::type_list<::cuda::std::uint32_t, ::cuda::std::uint64_t>;

// Sizes span the runtime preconditions: multiples of 16 (with aligned c2h buffers) take the tile
// kernel; the others fall back to the standard CUB dispatch. Both must produce identical results.
#  define TILE_TRANSFORM_SIZES GENERATE(::cuda::std::int64_t{0}, 16, 32, 128, 1024, 4096, 65536, 17, 127, 1000)

CUB_TEST("DeviceTransform tile dispatch: unary scalar op routed through its tile_operator substitute",
         "[device][transform][tile]",
         CUB_SMALL,
         tile_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type                           = c2h::get<0, TestType>;
  const ::cuda::std::int64_t num_items = TILE_TRANSFORM_SIZES;
  CAPTURE(c2h::type_name<type>(), num_items);

  const auto in = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto result   = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  transform_many(::cuda::std::make_tuple(in.d_items.data()), result.data(), num_items, square_op{}, stream);

  auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(in.h_items.begin(), in.h_items.end(), reference_h.begin(), square_op{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

CUB_TEST("DeviceTransform tile dispatch: binary scalar op routed through its tile_operator substitute",
         "[device][transform][tile]",
         CUB_SMALL,
         tile_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type                           = c2h::get<0, TestType>;
  const ::cuda::std::int64_t num_items = TILE_TRANSFORM_SIZES;
  CAPTURE(c2h::type_name<type>(), num_items);

  const auto a = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto b = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto result  = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  transform_many(
    ::cuda::std::make_tuple(a.d_items.data(), b.d_items.data()), result.data(), num_items, add_op{}, stream);

  auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a.h_items.begin(), a.h_items.end(), b.h_items.begin(), reference_h.begin(), add_op{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

#else // !_CCCL_CUB_TILE_TRANSFORM_DISPATCH_ENABLED()

CUB_TEST("DeviceTransform tile dispatch requires --enable-tile", "[device][transform][tile]", CUB_SMALL)
{
  SUCCEED("tile transform dispatch not enabled in this build");
}

#endif // _CCCL_CUB_TILE_TRANSFORM_DISPATCH_ENABLED()
