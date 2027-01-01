//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/string_view>

// constexpr const_reverse_iterator crbegin() const noexcept;

#include <cuda/std/cassert>
#include <cuda/std/memory>
#include <cuda/std/string_view>
#include <cuda/std/type_traits>

#include "literal.h"
#include "test_macros.h"

template <class SV>
TEST_FUNC constexpr void test_crbegin()
{
  using CharT = typename SV::value_type;
  using It    = typename SV::const_reverse_iterator;

  static_assert(cuda::std::is_same_v<It, decltype(SV{}.crbegin())>);
  static_assert(noexcept(SV{}.crbegin()));

  {
    const CharT* str = TEST_STRLIT(CharT, "a");
    SV sv{str};
    assert(cuda::std::addressof(*sv.crbegin()) == str);
  }
  {
    const CharT* str = TEST_STRLIT(CharT, "Hello world!");
    SV sv{str};
    assert(cuda::std::addressof(*sv.crbegin()) == str + 11);
  }
}

TEST_FUNC constexpr bool test()
{
  test_crbegin<cuda::std::string_view>();
#if _CCCL_HAS_CHAR8_T()
  test_crbegin<cuda::std::u8string_view>();
#endif // _CCCL_HAS_CHAR8_T()
  test_crbegin<cuda::std::u16string_view>();
  test_crbegin<cuda::std::u32string_view>();
#if _CCCL_HAS_WCHAR_T()
  test_crbegin<cuda::std::wstring_view>();
#endif // _CCCL_HAS_WCHAR_T()

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
