//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <mdspan>

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/mdspan>
#include <cuda/std/utility>

#include "test_macros.h"

template <class Mapping>
TEST_FUNC constexpr void test_rank2_trailing_empty(const Mapping& mapping)
{
  // [mdspan.sub.map.common-8]: if first_<index_type, k>(slices...) == extents().extent(k)
  // for any rank index k of extents(), offset must be mapping.required_span_size().
  // Rank-reducing slices reduce SubExtents::rank() below Extents::rank(), so trailing
  // dimensions k >= SubExtents::rank() must still be checked.
  const auto expected = static_cast<size_t>(mapping.required_span_size());
  const auto ext1     = mapping.extents().extent(1);

  { // scalar index + empty pair slice at end of dim 1
    const auto res = cuda::std::submdspan_mapping(mapping, 0, cuda::std::pair{ext1, ext1});
    assert(res.offset == expected);
    assert(res.mapping.extents().extent(0) == 0);
  }

  { // non-zero scalar index + empty pair slice at end of dim 1
    const auto res = cuda::std::submdspan_mapping(mapping, 1, cuda::std::pair{ext1, ext1});
    assert(res.offset == expected);
    assert(res.mapping.extents().extent(0) == 0);
  }

  { // scalar index + zero-extent strided_slice at end of dim 1
    const auto res = cuda::std::submdspan_mapping(mapping, 1, cuda::std::strided_slice{ext1, size_t{0}, size_t{1}});
    assert(res.offset == expected);
    assert(res.mapping.extents().extent(0) == 0);
  }
}

template <class Layout>
TEST_FUNC constexpr void test_layout_basic()
{
  constexpr char data[24] = {};

  { // 2D non-empty mapping with rank-reducing slice + trailing empty slice
    const typename Layout::template mapping<cuda::std::dims<2>> mapping{cuda::std::dims<2>{4, 6}};
    test_rank2_trailing_empty(mapping);

    const cuda::std::mdspan md{data, mapping};
    const auto sub = cuda::std::submdspan(md, 1, cuda::std::pair{size_t{6}, size_t{6}});
    assert(sub.empty());
    assert(sub.extent(0) == 0);
    assert(sub.data_handle() == data + mapping.required_span_size());
  }

  { // 2D zero-extent trailing dimension with rank-reducing slice + full_extent
    const typename Layout::template mapping<cuda::std::dims<2>> mapping{cuda::std::dims<2>{4, 0}};
    const auto res = cuda::std::submdspan_mapping(mapping, 1, cuda::std::full_extent);
    assert(res.offset == 0);
    assert(res.mapping.extents().extent(0) == 0);

    const cuda::std::mdspan md{data, mapping};
    const auto sub = cuda::std::submdspan(md, 1, cuda::std::full_extent);
    assert(sub.empty());
    assert(sub.extent(0) == 0);
    assert(sub.data_handle() == data);
  }

  { // 3D mapping with two scalar slices + trailing empty slice on dim 2
    const typename Layout::template mapping<cuda::std::dims<3>> mapping{cuda::std::dims<3>{2, 3, 4}};
    const auto res = cuda::std::submdspan_mapping(mapping, 1, 2, cuda::std::pair{size_t{4}, size_t{4}});
    assert(res.offset == static_cast<size_t>(mapping.required_span_size()));
    assert(res.mapping.extents().extent(0) == 0);

    const cuda::std::mdspan md{data, mapping};
    const auto sub = cuda::std::submdspan(md, 1, 2, cuda::std::strided_slice{size_t{4}, size_t{0}, size_t{1}});
    assert(sub.empty());
    assert(sub.extent(0) == 0);
    assert(sub.data_handle() == data + mapping.required_span_size());
  }

  { // 3D mapping with one scalar slice + full_extent + trailing empty slice on dim 2
    const typename Layout::template mapping<cuda::std::dims<3>> mapping{cuda::std::dims<3>{2, 3, 4}};
    const auto res =
      cuda::std::submdspan_mapping(mapping, 1, cuda::std::full_extent, cuda::std::pair{size_t{4}, size_t{4}});
    assert(res.offset == static_cast<size_t>(mapping.required_span_size()));
    assert(res.mapping.extents().extent(0) == 3);
    assert(res.mapping.extents().extent(1) == 0);
  }
}

TEST_FUNC constexpr bool test()
{
  test_layout_basic<cuda::std::layout_right>();
  test_layout_basic<cuda::std::layout_left>();

  { // layout_stride: required_span_size() == (2 - 1) * 10 + (3 - 1) * 2 + 1 == 15
    constexpr char strided_data[15] = {};
    const cuda::std::layout_stride::mapping<cuda::std::dims<2>> mapping{
      cuda::std::dims<2>{2, 3}, cuda::std::array<size_t, 2>{10, 2}};
    assert(mapping.required_span_size() == 15);
    test_rank2_trailing_empty(mapping);

    const cuda::std::mdspan md{strided_data, mapping};
    const auto sub = cuda::std::submdspan(md, 1, cuda::std::pair{size_t{3}, size_t{3}});
    assert(sub.empty());
    assert(sub.extent(0) == 0);
    assert(sub.data_handle() == strided_data + mapping.required_span_size());
  }

  { // layout_stride with zero-extent trailing dimension
    constexpr char empty_data[1] = {};
    const cuda::std::layout_stride::mapping<cuda::std::dims<2>> mapping{
      cuda::std::dims<2>{4, 0}, cuda::std::array<size_t, 2>{10, 2}};
    const auto res = cuda::std::submdspan_mapping(mapping, 1, cuda::std::full_extent);
    assert(res.offset == 0);
    assert(res.mapping.extents().extent(0) == 0);

    const cuda::std::mdspan md{empty_data, mapping};
    const auto sub = cuda::std::submdspan(md, 1, cuda::std::full_extent);
    assert(sub.empty());
    assert(sub.extent(0) == 0);
    assert(sub.data_handle() == empty_data);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
