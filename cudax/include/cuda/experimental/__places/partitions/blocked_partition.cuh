//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Definition of the `blocked_partition` strategy
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/__cmath/min_max.h>
#include <cuda/std/__algorithm/min.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>

#include <cuda/experimental/__places/partitions/cyclic_shape.cuh>
#include <cuda/experimental/__places/places.cuh>
#include <cuda/experimental/__stf/utility/dimensions.cuh>

#include <array>
#include <utility>

namespace cuda::experimental::places
{
template <::std::ptrdiff_t which_dim = -1>
class blocked_partition_custom
{
public:
  _CCCL_HIDE_FROM_ABI blocked_partition_custom() = default;

  template <size_t dimensions>
  _CCCL_HOST_DEVICE_API static auto apply(const box<dimensions>& in, pos4 place_position, dim4 grid_dims)
  {
    ::std::array<::std::pair<::std::ptrdiff_t, ::std::ptrdiff_t>, dimensions> bounds;
    size_t target_dim = (which_dim == -1) ? dimensions - 1 : size_t(which_dim);
    target_dim        = (::cuda::min) (target_dim, dimensions - 1);

    //        if constexpr (dimensions > 1) {
    for (size_t d = 0; d < dimensions; d++)
    {
      // First position in this dimension (included)
      bounds[d].first = in.get_begin(d);
      // Last position in this dimension (excluded)
      bounds[d].second = in.get_end(d);
    }
    //        }

    const size_t nplaces             = grid_dims.x;
    ::std::ptrdiff_t dim_beg         = bounds[target_dim].first;
    ::std::ptrdiff_t dim_end         = bounds[target_dim].second;
    const size_t cnt                 = dim_end - dim_beg;
    const ::std::ptrdiff_t part_size = static_cast<::std::ptrdiff_t>((cnt + nplaces - 1) / nplaces);

    // If first = second, this means it's an empty shape. This may happen
    // when there are more entries in grid_dims than in the shape for
    // example
    bounds[target_dim].first  = (::cuda::std::min) (dim_beg + (part_size * place_position.x), dim_end);
    bounds[target_dim].second = (::cuda::std::min) (dim_beg + (part_size * (place_position.x + 1)), dim_end);

    return box(bounds);
  }

  template <typename mdspan_shape_t>
  _CCCL_HOST_DEVICE_API static auto apply(const mdspan_shape_t& in, pos4 place_position, dim4 grid_dims)
  {
    constexpr size_t dimensions = mdspan_shape_t::rank();

    ::std::array<::std::pair<::std::ptrdiff_t, ::std::ptrdiff_t>, dimensions> bounds;
    for (size_t d = 0; d < dimensions; d++)
    {
      bounds[d].first  = 0;
      bounds[d].second = in.extent(d);
    }

    // Last position in this dimension (excluded)
    size_t target_dim = (which_dim == -1) ? dimensions - 1 : size_t(which_dim);
    target_dim        = (::cuda::min) (target_dim, dimensions - 1);

    ::std::ptrdiff_t dim_end = in.extent(target_dim);

    // The last dimension is split across the different places
    size_t nplaces            = grid_dims.x;
    size_t part_size          = (in.extent(target_dim) + nplaces - 1) / nplaces;
    bounds[target_dim].first  = (::cuda::std::min) ((::std::ptrdiff_t) part_size * place_position.x, dim_end);
    bounds[target_dim].second = (::cuda::std::min) ((::std::ptrdiff_t) part_size * (place_position.x + 1), dim_end);

    return box<dimensions>(bounds);
  }

  _CCCL_HOST_DEVICE_API static void get_executor(pos4* result, pos4 data_coords, dim4 data_dims, dim4 grid_dims)
  {
    // Find the largest dimension
    const size_t rank = data_dims.get_rank();
    size_t target_dim = (which_dim == -1) ? rank : size_t(which_dim);
    target_dim        = (::cuda::min) (target_dim, rank);

    const size_t extent = data_dims.get(target_dim);

    const size_t nplaces = grid_dims.x;
    _CCCL_ASSERT(nplaces > 0, "blocked partition requires a non-empty grid");

    const size_t part_size = (extent + nplaces - 1) / nplaces;
    // A zero part_size (empty extent, or extent + nplaces - 1 wrapping) would
    // make the division below SIGFPE; allocate_nd() rejects such geometries
    // before the mapper runs
    _CCCL_ASSERT(part_size > 0, "blocked partition applied to an empty or wrapping extent");

    // Get the coordinate in the selected dimension
    const size_t c = data_coords.get(target_dim);

    *result = pos4(c / part_size);
  }
};

//! Partitions a multidimensional box or shape into contiguous blocks along a selected dimension.
//!
//! This partitioning strategy divides the data space into contiguous blocks, distributing them
//! across execution places. By default, partitioning occurs along the last dimension, but a
//! specific dimension can be selected using the template parameter. This approach ensures
//! good spatial locality and is particularly effective for regular data access patterns.
//!
//! When mapping element coordinates (get_executor), the selected dimension is
//! clamped to the highest axis whose extent is greater than one: -1 always
//! selects that axis, and a larger explicit dimension is clamped down to it
//! (e.g. blocked_partition_custom<2> on extents {n, 1, 1, 1} partitions along
//! axis 0).
using blocked_partition = blocked_partition_custom<>;

#ifdef UNITTESTED_FILE
UNITTEST("blocked partition with very large data arrays")
{
  // blocked_partition splits along a single dimension (the highest-rank one
  // by default) and maps to grid_dims.x places.

  // 400 x 300 x 200 x 1000 = 24,000,000,000 elements (~24 billion)
  dim4 massive_4d_dims(400, 300, 200, 1000);
  EXPECT(massive_4d_dims.size() == 24000000000ULL);
  EXPECT(massive_4d_dims.size() > (1ULL << 34));

  // Partition the t-dimension (rank 3, extent 1000) into 4 blocks
  dim4 grid_dims(4);

  pos4 first_coord(0, 0, 0, 0);
  pos4 middle_coord(200, 150, 100, 500);
  pos4 last_coord(399, 299, 199, 999);

  pos4 first_pos;
  pos4 middle_pos;
  pos4 last_pos;
  blocked_partition::get_executor(&first_pos, first_coord, massive_4d_dims, grid_dims);
  blocked_partition::get_executor(&middle_pos, middle_coord, massive_4d_dims, grid_dims);
  blocked_partition::get_executor(&last_pos, last_coord, massive_4d_dims, grid_dims);

  // part_size = ceil(1000/4) = 250
  // t=0   -> block 0, t=500 -> block 2, t=999 -> block 3
  EXPECT(first_pos.x == 0);
  EXPECT(middle_pos.x == 2);
  EXPECT(last_pos.x == 3);
};

#endif // UNITTESTED_FILE
} // namespace cuda::experimental::places
