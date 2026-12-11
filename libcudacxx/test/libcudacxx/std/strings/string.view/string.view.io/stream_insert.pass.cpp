//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/string_view>

// template<class charT, class traits, class Allocator>
//   basic_ostream<charT, traits>&
//   operator<<(basic_ostream<charT, traits>& os,
//              const basic_string_view<charT,traits> str);

// UNSUPPORTED: nvrtc

#include <cuda/std/cassert>
#include <cuda/std/string_view>
#include <cuda/std/type_traits>

#include <nv/target>

#include <ios>
#include <sstream>
#include <streambuf>
#include <string>

#include "literal.h"

template <class CharT>
void test_with_default_type_traits()
{
  using OS = std::basic_ostringstream<CharT>;
  using SV = cuda::std::basic_string_view<CharT>;

  // check that cuda::std::char_traits are mapped to std::char_traits
  static_assert(cuda::std::is_same_v<typename OS::char_type, CharT>);
  static_assert(cuda::std::is_same_v<typename OS::traits_type, std::char_traits<CharT>>);
  static_assert(cuda::std::is_same_v<typename SV::value_type, CharT>);
  static_assert(cuda::std::is_same_v<typename SV::traits_type, cuda::std::char_traits<CharT>>);

  const CharT* str = TEST_STRLIT(CharT, "some text");

  // 1. test basic write without formatting
  {
    OS out{};
    SV sv{str};

    out << sv;
    assert(out.good());
    assert(out.str() == str);
  }

  // 2. test basic write with formatting
  {
    OS out{};
    SV sv{str};

    out.width(12);
    out << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "   some text"));
  }

  // 3. test left adjusted write with a fill character
  {
    OS out{};
    SV sv{str};

    out.width(12);
    out.fill(CharT('*'));
    out.setf(std::ios_base::left, std::ios_base::adjustfield);
    out << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "some text***"));
  }

  // 4. test write with a width that is smaller than the string
  {
    OS out{};
    SV sv{str};

    out.width(4);
    out << sv << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "some textsome text"));
  }

  // 5. test write to a stream that is not good
  {
    OS out{};
    SV sv{str};

    out.setstate(std::ios_base::failbit);
    out << sv;
    assert(out.fail());
    assert(out.str().empty());
  }
}

template <class CharT>
struct custom_type_traits
    : private std::char_traits<CharT>
    , private cuda::std::char_traits<CharT>
{
  using char_type  = typename cuda::std::char_traits<CharT>::char_type;
  using int_type   = typename cuda::std::char_traits<CharT>::int_type;
  using pos_type   = typename std::char_traits<CharT>::pos_type;
  using off_type   = typename std::char_traits<CharT>::off_type;
  using state_type = typename std::char_traits<CharT>::state_type;

  using cuda::std::char_traits<CharT>::assign;
  using cuda::std::char_traits<CharT>::eq;
  using cuda::std::char_traits<CharT>::lt;
  using cuda::std::char_traits<CharT>::compare;
  using cuda::std::char_traits<CharT>::length;
  using cuda::std::char_traits<CharT>::find;
  using cuda::std::char_traits<CharT>::move;
  using cuda::std::char_traits<CharT>::copy;
  using cuda::std::char_traits<CharT>::to_char_type;
  using cuda::std::char_traits<CharT>::to_int_type;
  using cuda::std::char_traits<CharT>::eq_int_type;
  using std::char_traits<CharT>::eof;
  using std::char_traits<CharT>::not_eof;
};

template <class CharT>
void test_with_custom_type_traits()
{
  using OS = std::basic_ostringstream<CharT, custom_type_traits<CharT>>;
  using SV = cuda::std::basic_string_view<CharT, custom_type_traits<CharT>>;

  // check that cuda::std::char_traits are mapped to std::char_traits
  static_assert(cuda::std::is_same_v<typename OS::char_type, CharT>);
  static_assert(cuda::std::is_same_v<typename OS::traits_type, custom_type_traits<CharT>>);
  static_assert(cuda::std::is_same_v<typename SV::value_type, CharT>);
  static_assert(cuda::std::is_same_v<typename SV::traits_type, custom_type_traits<CharT>>);

  const CharT* str = TEST_STRLIT(CharT, "some text");

  // 1. test basic write without formatting
  {
    OS out{};
    SV sv{str};

    out << sv;
    assert(out.good());
    assert(out.str() == str);
  }

  // 2. test basic write with formatting
  {
    OS out{};
    SV sv{str};

    out.width(12);
    out << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "   some text"));
  }

  // 3. test left adjusted write with a fill character
  {
    OS out{};
    SV sv{str};

    out.width(12);
    out.fill(CharT('*'));
    out.setf(std::ios_base::left, std::ios_base::adjustfield);
    out << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "some text***"));
  }

  // 4. test write with a width that is smaller than the string
  {
    OS out{};
    SV sv{str};

    out.width(4);
    out << sv << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == TEST_STRLIT(CharT, "some textsome text"));
  }

  // 5. test write to a stream that is not good
  {
    OS out{};
    SV sv{str};

    out.setstate(std::ios_base::failbit);
    out << sv;
    assert(out.fail());
    assert(out.str().empty());
  }
}

// A stream without a ctype facet for CharT, e.g. a char16_t stream, cannot produce a default fill character. Inserting
// a string_view that needs no padding must not request it.
template <class CharT>
void test_without_ctype_facet()
{
  using OS = std::basic_ostringstream<CharT>;
  using SV = cuda::std::basic_string_view<CharT>;

  const CharT* str = TEST_STRLIT(CharT, "some text");

  // 1. test basic write without formatting
  {
    OS out{};
    SV sv{str};

    out << sv;
    assert(out.good());
    assert(out.str() == str);
  }

  // 2. test write with a width that is smaller than the string
  {
    OS out{};
    SV sv{str};

    out.width(4);
    out << sv;
    assert(out.good());
    assert(out.width() == 0);
    assert(out.str() == str);
  }
}

#if TEST_HAS_EXCEPTIONS()
struct output_error
{};

// A stream buffer that accepts a fixed number of characters and throws afterwards
template <class CharT>
struct throwing_streambuf : std::basic_streambuf<CharT>
{
  using int_type = typename std::basic_streambuf<CharT>::int_type;

  std::streamsize capacity_;
  std::streamsize written_ = 0;

  explicit throwing_streambuf(std::streamsize capacity)
      : capacity_{capacity}
  {}

  int_type overflow(int_type ch) override
  {
    if (written_ == capacity_)
    {
      throw output_error{};
    }
    ++written_;
    return ch;
  }

  std::streamsize xsputn(const CharT*, std::streamsize count) override
  {
    // write some of the characters before throwing
    const auto n = count < capacity_ - written_ ? count : capacity_ - written_;
    written_ += n;
    if (n < count)
    {
      throw output_error{};
    }
    return n;
  }
};

// [ostream.formatted.reqmts]: an exception thrown by the output sets badbit, and is only propagated if badbit is in the
// exception mask of the stream.
template <class CharT>
void test_throwing_output()
{
  using SV = cuda::std::basic_string_view<CharT>;

  const CharT* str = TEST_STRLIT(CharT, "some text");

  // 1. test an exception when writing the string without badbit in the exception mask
  {
    throwing_streambuf<CharT> buf{4};
    std::basic_ostream<CharT> out{&buf};
    SV sv{str};

    out << sv;
    assert(out.bad());
    assert(buf.written_ == 4);
  }

  // 2. test an exception when writing the string with badbit in the exception mask
  {
    throwing_streambuf<CharT> buf{4};
    std::basic_ostream<CharT> out{&buf};
    out.exceptions(std::ios_base::badbit);
    SV sv{str};

    bool caught = false;
    try
    {
      out << sv;
    }
    catch (const output_error&)
    {
      caught = true;
    }
    assert(caught);
    assert(out.bad());
  }

  // 3. test an exception when writing the leading padding without badbit in the exception mask
  {
    throwing_streambuf<CharT> buf{2};
    std::basic_ostream<CharT> out{&buf};
    SV sv{str};

    out.width(12);
    out << sv;
    assert(out.bad());
    assert(buf.written_ == 2);
  }

  // 4. test an exception when writing the trailing padding with badbit in the exception mask
  {
    throwing_streambuf<CharT> buf{10};
    std::basic_ostream<CharT> out{&buf};
    out.exceptions(std::ios_base::badbit);
    out.setf(std::ios_base::left, std::ios_base::adjustfield);
    SV sv{str};

    out.width(12);
    bool caught = false;
    try
    {
      out << sv;
    }
    catch (const output_error&)
    {
      caught = true;
    }
    assert(caught);
    assert(out.bad());
  }

  // 5. test that an exception mask without badbit does not propagate the exception
  {
    throwing_streambuf<CharT> buf{4};
    std::basic_ostream<CharT> out{&buf};
    out.exceptions(std::ios_base::failbit);
    SV sv{str};

    out << sv;
    assert(out.bad());
  }
}
#endif // TEST_HAS_EXCEPTIONS()

template <class CharT>
void test_type()
{
  test_with_default_type_traits<CharT>();
  test_with_custom_type_traits<CharT>();
#if TEST_HAS_EXCEPTIONS()
  test_throwing_output<CharT>();
#endif // TEST_HAS_EXCEPTIONS()
}

void test()
{
  test_type<char>();
#if _CCCL_HAS_WCHAR_T()
  test_type<wchar_t>();
#endif // _CCCL_HAS_WCHAR_T()
  // libc++ does not define `std::ctype` for those character types, so their streams cannot be inserted into at all
#if !_CCCL_HOST_STD_LIB(LIBCXX)
  test_without_ctype_facet<char16_t>();
  test_without_ctype_facet<char32_t>();
#endif // !_CCCL_HOST_STD_LIB(LIBCXX)
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test();))
  return 0;
}
