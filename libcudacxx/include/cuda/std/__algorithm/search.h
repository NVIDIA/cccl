//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_SEARCH_H
#define _CUDA_STD___ALGORITHM_SEARCH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/comp.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/next.h>
#include <cuda/std/__utility/pair.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

_CCCL_EXEC_CHECK_DISABLE
template <class _Iter1, class _Sent1, class _Iter2, class _Sent2, class _Pred, class _Proj1, class _Proj2>
[[nodiscard]] _CCCL_API constexpr pair<_Iter1, _Iter1> __search_forward_impl(
  _Iter1 __first1, _Sent1 __last1, _Iter2 __first2, _Sent2 __last2, _Pred& __pred, _Proj1& __proj1, _Proj2& __proj2)
{
  if (__first2 == __last2)
  {
    return ::cuda::std::make_pair(__first1, __first1); // Everything matches an empty sequence
  }
  while (true)
  {
    // Find first element in sequence 1 that matches *__first2, with a minimum of loop checks
    while (true)
    {
      if (__first1 == __last1) // return __last1 if no element matches *__first2
      {
        return ::cuda::std::make_pair(__first1, __first1);
      }
      if (::cuda::std::invoke(__pred, ::cuda::std::invoke(__proj1, *__first1), ::cuda::std::invoke(__proj2, *__first2)))
      {
        break;
      }
      ++__first1;
    }
    // *__first1 matches *__first2, now match elements after here
    _Iter1 __m1 = __first1;
    _Iter2 __m2 = __first2;
    while (true)
    {
      if (++__m2 == __last2) // If pattern exhausted, __first1 is the answer (works for 1 element pattern)
      {
        return ::cuda::std::make_pair(__first1, ++__m1);
      }
      if (++__m1 == __last1) // Otherwise if source exhausted, pattern not found
      {
        return ::cuda::std::make_pair(__m1, __m1);
      }
      // if there is a mismatch, restart with a new __first1
      if (!::cuda::std::invoke(__pred, ::cuda::std::invoke(__proj1, *__m1), ::cuda::std::invoke(__proj2, *__m2)))
      {
        ++__first1;
        break;
      } // else there is a match, check next elements
    }
  }
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Iter1, class _Iter2, class _Sent2, class _Pred, class _Proj1, class _Proj2, class _Diff1, class _Diff2>
[[nodiscard]] _CCCL_API constexpr pair<_Iter1, _Iter1> __search_random_access_impl(
  _Iter1 __first1,
  _Iter2 __first2,
  _Sent2 __last2,
  _Pred& __pred,
  _Proj1& __proj1,
  _Proj2& __proj2,
  _Diff1 __size1,
  _Diff2 __size2)
{
  // Take advantage of knowing source and pattern lengths.  Stop short when source is smaller than pattern
  if (__size2 == 0)
  {
    return ::cuda::std::make_pair(__first1, __first1);
  }
  const _Iter1 __last1 = __first1 + __size1;
  if (__size1 < __size2)
  {
    return ::cuda::std::make_pair(__last1, __last1);
  }
  const _Iter1 __s = __last1 - _Diff1(__size2 - 1); // Start of pattern match can't go beyond here

  while (true)
  {
    while (true)
    {
      if (__first1 == __s)
      {
        return ::cuda::std::make_pair(__last1, __last1);
      }
      if (::cuda::std::invoke(__pred, ::cuda::std::invoke(__proj1, *__first1), ::cuda::std::invoke(__proj2, *__first2)))
      {
        break;
      }
      ++__first1;
    }

    _Iter1 __m1 = __first1;
    _Iter2 __m2 = __first2;
    while (true)
    {
      if (++__m2 == __last2)
      {
        return ::cuda::std::make_pair(__first1, __first1 + _Diff1(__size2));
      }
      ++__m1; // no need to check range on __m1 because __s guarantees we have enough source
      if (!::cuda::std::invoke(__pred, ::cuda::std::invoke(__proj1, *__m1), ::cuda::std::invoke(__proj2, *__m2)))
      {
        ++__first1;
        break;
      }
    }
  }
}

//! Finds the first subsequence of [__first1, __last1) that matches [__first2, __last2) under @c __pred after applying
//! the projections. Returns the matching subsequence, or an empty one at the end of the first sequence.
template <class _Iter1, class _Sent1, class _Iter2, class _Sent2, class _Pred, class _Proj1, class _Proj2>
[[nodiscard]] _CCCL_API constexpr pair<_Iter1, _Iter1> __search_impl(
  _Iter1 __first1, _Sent1 __last1, _Iter2 __first2, _Sent2 __last2, _Pred& __pred, _Proj1& __proj1, _Proj2& __proj2)
{
  if constexpr (sized_sentinel_for<_Sent1, _Iter1> && sized_sentinel_for<_Sent2, _Iter2>)
  {
    const auto __size1 = __last1 - __first1;
    const auto __size2 = __last2 - __first2;
    if constexpr (random_access_iterator<_Iter1> && random_access_iterator<_Iter2>)
    {
      return ::cuda::std::__search_random_access_impl(
        __first1, __first2, __last2, __pred, __proj1, __proj2, __size1, __size2);
    }
    else if (__size1 < __size2) // A needle longer than the haystack cannot match.
    {
      __first1 = ::cuda::std::ranges::next(__first1, __last1);
      return ::cuda::std::make_pair(__first1, __first1);
    }
  }
  return ::cuda::std::__search_forward_impl(__first1, __last1, __first2, __last2, __pred, __proj1, __proj2);
}

template <class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
[[nodiscard]] _CCCL_API constexpr _ForwardIterator1
search(_ForwardIterator1 __first1,
       _ForwardIterator1 __last1,
       _ForwardIterator2 __first2,
       _ForwardIterator2 __last2,
       _BinaryPredicate __pred)
{
  identity __proj{};
  return ::cuda::std::__search_impl(__first1, __last1, __first2, __last2, __pred, __proj, __proj).first;
}

template <class _ForwardIterator1, class _ForwardIterator2>
[[nodiscard]] _CCCL_API constexpr _ForwardIterator1
search(_ForwardIterator1 __first1, _ForwardIterator1 __last1, _ForwardIterator2 __first2, _ForwardIterator2 __last2)
{
  return ::cuda::std::search(__first1, __last1, __first2, __last2, __equal_to{});
}

template <class _ForwardIterator, class _Searcher>
[[nodiscard]] _CCCL_API constexpr _ForwardIterator
search(_ForwardIterator __f, _ForwardIterator __l, const _Searcher& __s)
{
  return __s(__f, __l).first;
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_SEARCH_H
