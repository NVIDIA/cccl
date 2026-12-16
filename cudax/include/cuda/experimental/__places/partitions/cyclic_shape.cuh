//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Define explicit shapes
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/cstdio>

#include <cuda/experimental/__stf/utility/dimensions.cuh>

#include <array>
#include <tuple>

namespace cuda::experimental::places
{
using ::cuda::experimental::stf::box;
using ::cuda::experimental::stf::dim4;
using ::cuda::experimental::stf::each;
using ::cuda::experimental::stf::pos4;

// Naming the tuple outside the class template avoids an NVCC 12.0 frontend crash.
using __cyclic_shape_bounds _CCCL_NODEBUG = ::std::tuple<size_t, size_t, size_t>;

/**
 * @brief An cyclic shape is a shape or rank 'dimensions' where the bounds are
 * explicit in each dimension, and where we jump between elements with a
 * specific stride.
 *
 * @tparam dimensions the rank of the shape
 */
template <size_t dimensions = 1>
class cyclic_shape
{
public:
  ///@{ @name Constructors

  /// Construct and explicit shape from a list of lower and upper bounds
  _CCCL_API explicit cyclic_shape(const ::std::array<__cyclic_shape_bounds, dimensions>& list)
  {
    size_t i = 0;
    for (auto& e : list)
    {
      begins[i]  = ::std::get<0>(e);
      ends[i]    = ::std::get<1>(e);
      strides[i] = ::std::get<2>(e);
      // printf("CYCLIC SHAPE : dim %ld : %ld %ld %ld\n", i, begin, end, stride);
      i++;
    }
  }

  /// Construct and explicit shape from a list of lower and upper bounds
  _CCCL_HOST_DEVICE_API cyclic_shape(const ::std::array<size_t, dimensions>& begins_,
                                     const ::std::array<size_t, dimensions>& ends_,
                                     const ::std::array<size_t, dimensions>& strides_)
      : begins(begins_)
      , ends(ends_)
      , strides(strides_)
  {}

  _CCCL_HOST_DEVICE_API void print() const
  {
    printf("CYCLIC SHAPE\n");
    for (size_t i = 0; i < dimensions; i++)
    {
      ::printf("\t%ld:%ld:%ld\n", begins[i], ends[i], strides[i]);
    }
  }

  ///@}

  /// Get the total number of elements in this explicit shape
  _CCCL_HOST_DEVICE_API ::std::ptrdiff_t size() const
  {
    size_t res = 1;
    for (size_t d = 0; d < dimensions; d++)
    {
      res *= (ends[d] - begins[d] + strides[d] - 1) / strides[d];
    }

    return static_cast<::std::ptrdiff_t>(res);
  }

  // Overload the equality operator to check if two shapes are equal
  _CCCL_HOST_DEVICE_API bool operator==(const cyclic_shape& other) const
  {
    for (size_t i = 0; i < dimensions; ++i)
    {
      if (begins[i] != other.begins[i] || ends[i] != other.ends[i] || strides[i] != other.strides[i])
      {
        // printf("BEGIN[%ld] %ld != OTHER BEGIN[%ld] %ld\n", i, begins[i] , i , other.begins[i]);
        return false;
      }
    }
    return true;
  }

  /// get the dimensionnality of the explicit shape
  _CCCL_HOST_DEVICE_API size_t get_rank() const
  {
    return dimensions;
  }

  // Iterator class for cyclic_shape
  class iterator
  {
    cyclic_shape* shape;
    size_t index;
    ::std::array<size_t, dimensions> current; // Array to store the current position in each dimension

  public:
    _CCCL_HOST_DEVICE_API iterator(cyclic_shape& s, size_t idx = 0)
        : shape(&s)
        , index(idx)
        , current(s.begins)
    {}

    // Overload the dereference operator to get the current position
    _CCCL_HOST_DEVICE_API auto& operator*()
    {
      if constexpr (dimensions == 1)
      {
        return current[0];
      }
      else
      {
        return current;
      }
    }

    // Overload the pre-increment operator to move to the next position
    _CCCL_HOST_DEVICE_API iterator& operator++()
    {
      index++;

      for (const auto dim : ::cuda::experimental::places::each(0, dimensions))
      {
        current[dim] += shape->strides[dim]; // Increment the current position by the stride
        // fprintf(stderr, "current[%ld] += %ld\n", dim, shape.get_stride(dim));

        // printf("TEST current[%ld] (%ld) > shape.ends[%ld] (%ld)\n", dim, current[dim], dim, shape.ends[dim]);
        if (current[dim] < shape->ends[dim])
        {
          break;
        }
        // Wrap around to the begin value if the current position exceeds the end value
        current[dim] = shape->begins[dim];
      }

      return *this;
    }

    // Overload the equality operator to check if two iterators are equal
    _CCCL_HOST_DEVICE_API bool operator==(const iterator& other) const
    { /*printf("EQUALITY TEST index %d %d shape equal ? %s\n", index,
         other.index, (&shape == &other.shape)?"yes":"no"); */
      // printf("check == : index %d %d => %s shape equal ? %s\n", index, other.index, (index ==
      // other.index)?"yes":"no", (shape == other.shape)?"yes":"no");
      return shape == other.shape && index == other.index;
    }

    // Overload the inequality operator to check if two iterators are not equal
    _CCCL_HOST_DEVICE_API bool operator!=(const iterator& other) const
    {
      return !(*this == other);
    }
  };

  // Functions to create the begin and end iterators
  _CCCL_HOST_DEVICE_API iterator begin()
  {
    return iterator(*this);
  }

  _CCCL_HOST_DEVICE_API iterator end()
  {
    size_t total_positions = 1;
    for (const auto i : ::cuda::experimental::places::each(0, dimensions))
    {
      const auto begin  = begins[i]; // included
      const auto end    = ends[i]; // excluded
      const auto stride = strides[i];
      total_positions *= (end - begin + stride - 1) / stride;
    }
    // The first invalid position is index with "total_positions", even if there is no entry in the range
    return iterator(*this, total_positions);
  }

private:
  ::std::array<size_t, dimensions> begins;
  ::std::array<size_t, dimensions> ends;
  ::std::array<size_t, dimensions> strides;
};

/**
 * @brief Apply a round-robin distribution of elements
 */
class cyclic_partition
{
public:
  _CCCL_HIDE_FROM_ABI cyclic_partition() = default;

  template <size_t dimensions>
  _CCCL_HOST_DEVICE_API static auto apply(const box<dimensions>& in, pos4 place_position, dim4 grid_dims)
  {
    ::std::array<size_t, dimensions> begins{};
    ::std::array<size_t, dimensions> ends{};
    ::std::array<size_t, dimensions> strides{};
    for (size_t d = 0; d < dimensions; d++)
    {
      begins[d]  = in.get_begin(d) + place_position.get(d);
      ends[d]    = in.get_end(d);
      strides[d] = grid_dims.get(d);
    }

    return cyclic_shape<dimensions>(begins, ends, strides);
  }

  template <typename mdspan_shape_t>
  _CCCL_HOST_DEVICE_API static auto apply(const mdspan_shape_t& in, pos4 place_position, dim4 grid_dims)
  {
    constexpr size_t dimensions = mdspan_shape_t::rank();

    ::std::array<::std::tuple<size_t, size_t, size_t>, dimensions> bounds;
    for (size_t d = 0; d < dimensions; d++)
    {
      // Can't assign the whole tuple because the assignment needs to run on device.
      ::std::get<0>(bounds[d]) = place_position.get(d);
      ::std::get<1>(bounds[d]) = in.extent(d);
      ::std::get<2>(bounds[d]) = grid_dims.get(d);
    }

    return cyclic_shape<dimensions>(bounds);
  }

  /**
   * @brief Inverse of `apply` for zero-based data coordinates: in a round-robin
   * distribution the owner of an element is its coordinate modulo the grid
   * extent, independently in each dimension.
   */
  _CCCL_HOST_DEVICE_API static void get_executor(pos4* result, pos4 data_coords, dim4 /*data_dims*/, dim4 grid_dims)
  {
    _CCCL_ASSERT(data_coords.x >= 0 && data_coords.y >= 0 && data_coords.z >= 0 && data_coords.t >= 0,
                 "get_executor requires zero-based (non-negative) coordinates");
    _CCCL_ASSERT(grid_dims.x >= 1 && grid_dims.y >= 1 && grid_dims.z >= 1 && grid_dims.t >= 1,
                 "get_executor requires nonzero grid extents");
    *result = pos4(data_coords.x % static_cast<::std::ptrdiff_t>(grid_dims.x),
                   data_coords.y % static_cast<::std::ptrdiff_t>(grid_dims.y),
                   data_coords.z % static_cast<::std::ptrdiff_t>(grid_dims.z),
                   data_coords.t % static_cast<::std::ptrdiff_t>(grid_dims.t));
  }
};

#ifdef UNITTESTED_FILE
UNITTEST("cyclic_shape<3>")
{
  // Expect to iterate over Card({0, 2, 4, 6}x{1, 3}x{10, 15}) = 4*2*2 = 16 items
  const size_t expected_cnt = 16;
  size_t cnt                = 0;
  cyclic_shape<3> shape{{::std::make_tuple(0, 7, 2), ::std::make_tuple(1, 5, 2), ::std::make_tuple(10, 20, 5)}};
  for ([[maybe_unused]] const auto& pos : shape)
  {
    //// Use the position in each dimension
    // ::std::cout << "(";
    // for (const auto& p: pos) {
    //    ::std::cout << p << ", ";
    //}
    // ::std::cout << ")" << ::'\n';
    EXPECT(cnt < expected_cnt);
    cnt++;
  }

  EXPECT(cnt == expected_cnt);
};

UNITTEST("cyclic_shape<1> size rounds up stragglers")
{
  cyclic_shape<1> shape{{::std::make_tuple(0, 7, 2)}};
  size_t cnt = 0;

  for ([[maybe_unused]] const auto& pos : shape)
  {
    EXPECT(cnt < 4);
    cnt++;
  }

  EXPECT(cnt == 4);
  EXPECT(shape.size() == 4);
};

UNITTEST("empty cyclic_shape<1>")
{
  cyclic_shape<1> shape{{::std::make_tuple(7, 7, 1)}};

  const auto it_end   = shape.end();
  const auto it_begin = shape.begin();
  if (it_end != it_begin)
  {
    fprintf(stderr, "Error: begin() != end()\n");
    abort();
  }

  // There should be no entry in this range
  for ([[maybe_unused]] const auto& pos : shape)
  {
    abort();
  }
};

UNITTEST("apply cyclic ")
{
  const box<3> e({{0, 7}, {1, 5}, {10, 20}});

  const size_t dim0 = 2;
  const size_t dim1 = 2;

  size_t cnt = 0;

  const size_t expected_cnt = 7 * 4 * 10;

  for (size_t i0 = 0; i0 < dim0; i0++)
  {
    for (size_t i1 = 0; i1 < dim1; i1++)
    {
      auto c = cyclic_partition::apply(e, pos4(i0, i1), dim4(dim0, dim1));
      for ([[maybe_unused]] const auto& pos : c)
      {
        //// Use the position in each dimension
        // ::std::cout << " (";
        // for (const auto& p: pos) {
        //    ::std::cout << p << ", ";
        //}
        // ::std::cout << ")" << ::'\n';

        // avoid infinite loops
        EXPECT(cnt < expected_cnt);

        cnt++;
      }
    }
  }

  // We must have gone over all elements exactly once
  EXPECT(cnt == expected_cnt);
};

UNITTEST("cyclic get_executor is the inverse of apply")
{
  // Zero-based box so that apply and get_executor use the same coordinate
  // origin: apply assigns coordinate c to place (c % grid extent) per dimension.
  const box<3> e({{0, 7}, {0, 5}, {0, 20}});

  const size_t dim0 = 2;
  const size_t dim1 = 3;
  const dim4 grid_dims(dim0, dim1);
  const dim4 data_dims(7, 5, 20);

  size_t cnt = 0;
  for (size_t i0 = 0; i0 < dim0; i0++)
  {
    for (size_t i1 = 0; i1 < dim1; i1++)
    {
      auto c = cyclic_partition::apply(e, pos4(i0, i1), grid_dims);
      for (const auto& pos : c)
      {
        pos4 owner;
        cyclic_partition::get_executor(&owner, pos4(pos[0], pos[1], pos[2]), data_dims, grid_dims);
        EXPECT(owner == pos4(i0, i1));
        cnt++;
      }
    }
  }

  // Every element must be visited exactly once and map back to its place
  EXPECT(cnt == 7 * 5 * 20);
};
#endif // UNITTESTED_FILE
} // namespace cuda::experimental::places
