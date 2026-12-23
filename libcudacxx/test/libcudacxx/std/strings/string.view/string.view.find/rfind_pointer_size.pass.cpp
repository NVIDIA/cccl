//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/string_view>

// constexpr size_type rfind(const charT* s, size_type pos = npos) const;

#include <cuda/std/cassert>
#include <cuda/std/string_view>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "literal.h"
#include "test_macros.h"

template <class SV>
TEST_FUNC constexpr void test_rfind(const SV& sv, const typename SV::value_type* str, typename SV::size_type x)
{
  assert(sv.rfind(str) == x);
  if (x != SV::npos)
  {
    typename SV::size_type pos = sv.size();
    typename SV::size_type n   = SV::traits_type::length(str);
    assert(x <= pos && x + n <= sv.size());
  }
}

template <class SV>
TEST_FUNC constexpr void
test_rfind(const SV& sv, const typename SV::value_type* str, typename SV::size_type pos, typename SV::size_type x)
{
  assert(sv.rfind(str, pos) == x);
  if (x != SV::npos)
  {
    typename SV::size_type n = SV::traits_type::length(str);
    assert(x <= pos && x + n <= sv.size());
  }
}

template <class SV>
TEST_FUNC constexpr void test_rfind()
{
  using CharT = typename SV::value_type;
  using SizeT = typename SV::size_type;

  static_assert(cuda::std::is_same_v<SizeT, decltype(SV{}.rfind(cuda::std::declval<const CharT*>()))>);
  static_assert(cuda::std::is_same_v<SizeT, decltype(SV{}.rfind(cuda::std::declval<const CharT*>(), SizeT{}))>);

  static_assert(noexcept(SV{}.rfind(cuda::std::declval<const CharT*>())));
  static_assert(noexcept(SV{}.rfind(cuda::std::declval<const CharT*>(), SizeT{})));

  const auto str1 = TEST_STRLIT(CharT, "");
  const auto str2 = TEST_STRLIT(CharT, "abcde");
  const auto str3 = TEST_STRLIT(CharT, "abcdeabcde");
  const auto str4 = TEST_STRLIT(CharT, "abcdeabcdeabcdeabcde");

  {
    SV sv{str1};
    test_rfind(sv, str1, 0);
    test_rfind(sv, str2, SV::npos);
    test_rfind(sv, str3, SV::npos);
    test_rfind(sv, str4, SV::npos);
    test_rfind(sv, str1, 0, 0);
    test_rfind(sv, str2, 0, SV::npos);
    test_rfind(sv, str3, 0, SV::npos);
    test_rfind(sv, str4, 0, SV::npos);
    test_rfind(sv, str1, 1, 0);
    test_rfind(sv, str2, 1, SV::npos);
    test_rfind(sv, str3, 1, SV::npos);
    test_rfind(sv, str4, 1, SV::npos);
  }
#if !_CCCL_TILE_COMPILATION() // blows up
  {
    SV sv{str2};
    test_rfind(sv, str1, 5);
    test_rfind(sv, str2, 0);
    test_rfind(sv, str3, SV::npos);
    test_rfind(sv, str4, SV::npos);
    test_rfind(sv, str1, 0, 0);
    test_rfind(sv, str2, 0, 0);
    test_rfind(sv, str3, 0, SV::npos);
    test_rfind(sv, str4, 0, SV::npos);
    test_rfind(sv, str1, 1, 1);
    test_rfind(sv, str2, 1, 0);
    test_rfind(sv, str3, 1, SV::npos);
    test_rfind(sv, str4, 1, SV::npos);
    test_rfind(sv, str1, 2, 2);
    test_rfind(sv, str2, 2, 0);
    test_rfind(sv, str3, 2, SV::npos);
    test_rfind(sv, str4, 2, SV::npos);
    test_rfind(sv, str1, 4, 4);
    test_rfind(sv, str2, 4, 0);
    test_rfind(sv, str3, 4, SV::npos);
    test_rfind(sv, str4, 4, SV::npos);
    test_rfind(sv, str1, 5, 5);
    test_rfind(sv, str2, 5, 0);
    test_rfind(sv, str3, 5, SV::npos);
    test_rfind(sv, str4, 5, SV::npos);
    test_rfind(sv, str1, 6, 5);
    test_rfind(sv, str2, 6, 0);
    test_rfind(sv, str3, 6, SV::npos);
    test_rfind(sv, str4, 6, SV::npos);
  }
  {
    SV sv{str3};
    test_rfind(sv, str1, 10);
    test_rfind(sv, str2, 5);
    test_rfind(sv, str3, 0);
    test_rfind(sv, str4, SV::npos);
    test_rfind(sv, str1, 0, 0);
    test_rfind(sv, str2, 0, 0);
    test_rfind(sv, str3, 0, 0);
    test_rfind(sv, str4, 0, SV::npos);
    test_rfind(sv, str1, 1, 1);
    test_rfind(sv, str2, 1, 0);
    test_rfind(sv, str3, 1, 0);
    test_rfind(sv, str4, 1, SV::npos);
    test_rfind(sv, str1, 5, 5);
    test_rfind(sv, str2, 5, 5);
    test_rfind(sv, str3, 5, 0);
    test_rfind(sv, str4, 5, SV::npos);
    test_rfind(sv, str1, 9, 9);
    test_rfind(sv, str2, 9, 5);
    test_rfind(sv, str3, 9, 0);
    test_rfind(sv, str4, 9, SV::npos);
    test_rfind(sv, str1, 10, 10);
    test_rfind(sv, str2, 10, 5);
    test_rfind(sv, str3, 10, 0);
    test_rfind(sv, str4, 10, SV::npos);
    test_rfind(sv, str1, 11, 10);
    test_rfind(sv, str2, 11, 5);
    test_rfind(sv, str3, 11, 0);
    test_rfind(sv, str4, 11, SV::npos);
  }
  {
    SV sv{str4};
    test_rfind(sv, str1, 20);
    test_rfind(sv, str2, 15);
    test_rfind(sv, str3, 10);
    test_rfind(sv, str4, 0);
    test_rfind(sv, str1, 0, 0);
    test_rfind(sv, str2, 0, 0);
    test_rfind(sv, str3, 0, 0);
    test_rfind(sv, str4, 0, 0);
    test_rfind(sv, str1, 1, 1);
    test_rfind(sv, str2, 1, 0);
    test_rfind(sv, str3, 1, 0);
    test_rfind(sv, str4, 1, 0);
    test_rfind(sv, str1, 10, 10);
    test_rfind(sv, str2, 10, 10);
    test_rfind(sv, str3, 10, 10);
    test_rfind(sv, str4, 10, 0);
    test_rfind(sv, str1, 19, 19);
    test_rfind(sv, str2, 19, 15);
    test_rfind(sv, str3, 19, 10);
    test_rfind(sv, str4, 19, 0);
    test_rfind(sv, str1, 20, 20);
    test_rfind(sv, str2, 20, 15);
    test_rfind(sv, str3, 20, 10);
    test_rfind(sv, str4, 20, 0);
    test_rfind(sv, str1, 21, 20);
    test_rfind(sv, str2, 21, 15);
    test_rfind(sv, str3, 21, 10);
    test_rfind(sv, str4, 21, 0);
  }
#endif // !_CCCL_TILE_COMPILATION() // blows up
}

TEST_FUNC constexpr bool test()
{
  test_rfind<cuda::std::string_view>();
#if _CCCL_HAS_CHAR8_T()
  test_rfind<cuda::std::u8string_view>();
#endif // _CCCL_HAS_CHAR8_T()
  test_rfind<cuda::std::u16string_view>();
  test_rfind<cuda::std::u32string_view>();
#if _CCCL_HAS_WCHAR_T()
  test_rfind<cuda::std::wstring_view>();
#endif // _CCCL_HAS_WCHAR_T()

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
