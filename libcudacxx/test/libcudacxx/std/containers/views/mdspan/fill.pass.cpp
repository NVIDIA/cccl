//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <mdspan>

// template<class Dst, class T = typename Dst::value_type>
//   constexpr void fill(const Dst& dst, const T& value);

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

struct assign_from_int
{
  int value = 0;

  TEST_FUNC constexpr assign_from_int& operator=(int other)
  {
    value = other;
    return *this;
  }
};

struct increment_on_assignment
{
  int value = 0;

  TEST_FUNC constexpr increment_on_assignment& operator=(const increment_on_assignment& other)
  {
    value = other.value + 1;
    return *this;
  }
};

struct skipping_accessor
{
  using offset_policy    = skipping_accessor;
  using element_type     = int;
  using reference        = int&;
  using data_handle_type = int*;

  int* accesses;

  TEST_FUNC constexpr reference access(data_handle_type data, cuda::std::size_t offset) const
  {
    ++*accesses;
    return data[2 * offset];
  }

  TEST_FUNC constexpr data_handle_type offset(data_handle_type data, cuda::std::size_t offset) const
  {
    return data + 2 * offset;
  }
};

struct not_assignable
{
  TEST_FUNC constexpr not_assignable& operator=(const not_assignable&) = delete;
};

template <class Dst, class T, class = void>
inline constexpr bool can_fill = false;

template <class Dst, class T>
inline constexpr bool
  can_fill<Dst, T, cuda::std::void_t<decltype(cuda::std::fill(cuda::std::declval<Dst>(), cuda::std::declval<T>()))>> =
    true;

using extents_1d_2  = cuda::std::extents<int, 2>;
using extents_2d    = cuda::std::extents<int, 2, 3>;
using dextents_2d   = cuda::std::extents<int, cuda::std::dynamic_extent, 3>;
using static_mdspan = cuda::std::mdspan<int, extents_2d>;

static_assert(can_fill<static_mdspan, int>);
static_assert(can_fill<static_mdspan, short>);
static_assert(!can_fill<int, int>);
static_assert(!can_fill<cuda::std::mdspan<const int, extents_2d>, int>);
static_assert(!can_fill<cuda::std::mdspan<not_assignable, extents_1d_2>, not_assignable>);

TEST_FUNC constexpr bool test_static_fill()
{
  cuda::std::array<int, 6> values{};
  cuda::std::mdspan<int, extents_2d> md(values.data());

  cuda::std::fill(md, 7);

  for (int i = 0; i < 6; ++i)
  {
    assert(values[i] == 7);
  }

  return true;
}

TEST_FUNC constexpr bool test_dynamic_fill()
{
  cuda::std::array<int, 6> values{};
  cuda::std::mdspan<int, dextents_2d> md(values.data(), dextents_2d{2});

  cuda::std::fill(md, 9);

  for (int i = 0; i < 6; ++i)
  {
    assert(values[i] == 9);
  }

  return true;
}

template <class Accessor>
TEST_FUNC constexpr void test_layout_left_fill()
{
  alignas(32) int values[7] = {0, 0, 0, 13, 0, 0, -1};
  cuda::std::mdspan<int, dextents_2d, cuda::std::layout_left, Accessor> md(values, dextents_2d{2});

  cuda::std::fill(md, values[3]);

  for (int i = 0; i < 6; ++i)
  {
    assert(values[i] == 13);
  }
  assert(values[6] == -1);
}

template <int ColStride>
TEST_FUNC constexpr void test_layout_stride_fill()
{
  cuda::std::array<int, 2 * ColStride + 3> values{};
  cuda::std::array<int, 2> strides{1, ColStride};

  cuda::std::layout_stride::mapping<extents_2d> mapping(extents_2d{}, strides);
  cuda::std::mdspan<int, extents_2d, cuda::std::layout_stride> md(values.data(), mapping);

  cuda::std::fill(md, 5);

  for (int i = 0; i < 2 * ColStride + 2; ++i)
  {
    assert(values[i] == (i % ColStride < 2 ? 5 : 0));
  }
  assert(values.back() == 0);
}

TEST_FUNC constexpr void test_empty_fill()
{
  using empty_extents = cuda::std::extents<int, 3, cuda::std::dynamic_extent>;
  cuda::std::mdspan<int, empty_extents> right(nullptr, empty_extents{0});
  cuda::std::mdspan<int, empty_extents, cuda::std::layout_left> left(nullptr, empty_extents{0});
  cuda::std::layout_stride::mapping<empty_extents> mapping(empty_extents{0}, cuda::std::array<int, 2>{1, 4});
  cuda::std::mdspan<int, empty_extents, cuda::std::layout_stride> stride(nullptr, mapping);

  cuda::std::fill(right, 9);
  cuda::std::fill(left, 9);
  cuda::std::fill(stride, 9);
}

TEST_FUNC constexpr void test_assignment_order()
{
  increment_on_assignment values[6]{};
  values[1].value = 4;
  cuda::std::mdspan<increment_on_assignment, extents_2d, cuda::std::layout_left> md(values);

  cuda::std::fill(md, values[1]);

  int expected[6] = {5, 5, 5, 6, 5, 6};
  for (int i = 0; i < 6; ++i)
  {
    assert(values[i].value == expected[i]);
  }
}

TEST_FUNC constexpr void test_custom_accessor_fill()
{
  int values[12]{};
  int accesses = 0;
  cuda::std::mdspan<int, extents_2d, cuda::std::layout_left, skipping_accessor> md(values, {}, {&accesses});

  cuda::std::fill(md, 11);

  assert(accesses == 6);
  for (int i = 0; i < 12; ++i)
  {
    assert(values[i] == (i % 2 == 0 ? 11 : 0));
  }
}

TEST_FUNC constexpr bool test_rank_zero_fill()
{
  int value = 0;
  cuda::std::mdspan<int, cuda::std::extents<int>> md(&value);

  cuda::std::fill(md, 42);

  assert(value == 42);

  return true;
}

TEST_FUNC constexpr bool test_heterogeneous_fill()
{
  cuda::std::array<assign_from_int, 6> values{};
  cuda::std::mdspan<assign_from_int, extents_2d> md(values.data());

  cuda::std::fill(md, 17);

  for (int i = 0; i < 6; ++i)
  {
    assert(values[i].value == 17);
  }

  return true;
}

TEST_FUNC constexpr bool test()
{
  test_static_fill();
  test_dynamic_fill();
  test_layout_left_fill<cuda::std::default_accessor<int>>();
  test_layout_left_fill<cuda::std::aligned_accessor<int, 32>>();
  test_layout_stride_fill<2>();
  test_layout_stride_fill<3>();
  test_empty_fill();
  test_assignment_order();
  test_custom_accessor_fill();
  test_rank_zero_fill();
  test_heterogeneous_fill();

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
