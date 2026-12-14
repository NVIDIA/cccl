//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// linalg::transposed with a layout other than layout_left, layout_right and layout_stride uses
// layout_transpose<Layout>, and transposing that again gives back Layout ([linalg.transp.transposed]).

#include <cuda/std/cassert>
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include "test_macros.h"

// a layout policy that is not one of the standard ones; it maps like layout_right
struct layout_custom
{
  template <class Extents>
  struct mapping : cuda::std::layout_right::mapping<Extents>
  {
    using base         = cuda::std::layout_right::mapping<Extents>;
    using layout_type  = layout_custom;
    using extents_type = Extents;

    TEST_HOST_DEVICE_FUNC constexpr mapping() noexcept
        : base()
    {}
    TEST_HOST_DEVICE_FUNC constexpr explicit mapping(const Extents& e) noexcept
        : base(e)
    {}
  };
};

template <class Extents>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test(const Extents& ext)
{
  int data[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  cuda::std::mdspan<int, Extents, layout_custom> a(data, typename layout_custom::template mapping<Extents>(ext));

  auto t = cuda::std::linalg::transposed(a);
  static_assert(
    cuda::std::is_same_v<typename decltype(t)::layout_type, cuda::std::linalg::layout_transpose<layout_custom>>);
  static_assert(cuda::std::is_same_v<typename decltype(t)::element_type, int>);
  assert(t.extent(0) == a.extent(1));
  assert(t.extent(1) == a.extent(0));
  using index_type = typename Extents::index_type;
  for (index_type i = 0; i < a.extent(0); ++i)
  {
    for (index_type j = 0; j < a.extent(1); ++j)
    {
      assert((t(j, i) == a(i, j)));
    }
  }
  assert(t.mapping().nested_mapping() == a.mapping());
  assert(t.is_strided() && t.stride(0) == a.stride(1) && t.stride(1) == a.stride(0));

  auto tt = cuda::std::linalg::transposed(t);
  static_assert(cuda::std::is_same_v<decltype(tt), cuda::std::mdspan<int, Extents, layout_custom>>);
  assert(tt.mapping() == a.mapping());
  assert(tt.data_handle() == a.data_handle());
  assert((tt(1, 2) == a(1, 2)));
  return true;
}

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  test(cuda::std::dextents<int, 2>(3, 4));
  test(cuda::std::extents<int, 3, 4>());
  test(cuda::std::extents<size_t, cuda::std::dynamic_extent, 4>(3));
  test(cuda::std::extents<short, 3, cuda::std::dynamic_extent>(4));
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020
  static_assert(test());
#endif // TEST_STD_VER >= 2020
  return 0;
}
