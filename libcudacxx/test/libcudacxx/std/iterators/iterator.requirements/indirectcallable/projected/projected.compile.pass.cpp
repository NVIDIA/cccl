//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// projected

#include <cuda/std/concepts>
#include <cuda/std/functional>
#include <cuda/std/iterator>

#include "indirectly_readable.h"
#include "MoveOnly.h"
#include "test_iterators.h"
#include "test_macros.h"

using IntPtr = cuda::std::projected<int const*, cuda::std::identity>;
static_assert(cuda::std::same_as<IntPtr::value_type, int>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<IntPtr>()), int const&>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<IntPtr>, cuda::std::ptrdiff_t>);

struct S
{};

using Cpp17InputIterator = cuda::std::projected<cpp17_input_iterator<S*>, int S::*>;
static_assert(cuda::std::same_as<Cpp17InputIterator::value_type, int>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<Cpp17InputIterator>()), int&>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<Cpp17InputIterator>, cuda::std::ptrdiff_t>);

using Cpp20InputIterator = cuda::std::projected<cpp20_input_iterator<S*>, int S::*>;
static_assert(cuda::std::same_as<Cpp20InputIterator::value_type, int>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<Cpp20InputIterator>()), int&>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<Cpp20InputIterator>, cuda::std::ptrdiff_t>);

using ForwardIterator = cuda::std::projected<forward_iterator<S*>, int (S::*)()>;
static_assert(cuda::std::same_as<ForwardIterator::value_type, int>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<ForwardIterator>()), int>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<ForwardIterator>, cuda::std::ptrdiff_t>);

using BidirectionalIterator = cuda::std::projected<bidirectional_iterator<S*>, S* (S::*) () const>;
static_assert(cuda::std::same_as<BidirectionalIterator::value_type, S*>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<BidirectionalIterator>()), S*>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<BidirectionalIterator>, cuda::std::ptrdiff_t>);

using RandomAccessIterator = cuda::std::projected<random_access_iterator<S*>, S && (S::*) ()>;
static_assert(cuda::std::same_as<RandomAccessIterator::value_type, S>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<RandomAccessIterator>()), S&&>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<RandomAccessIterator>, cuda::std::ptrdiff_t>);

using ContiguousIterator = cuda::std::projected<contiguous_iterator<S*>, S& (S::*) () const>;
static_assert(cuda::std::same_as<ContiguousIterator::value_type, S>);
static_assert(cuda::std::same_as<decltype(*cuda::std::declval<ContiguousIterator>()), S&>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<ContiguousIterator>, cuda::std::ptrdiff_t>);

template <class I, class F>
_CCCL_CONCEPT projectable = _CCCL_REQUIRES_EXPR((I, F))(typename(cuda::std::projected<I, F>));

static_assert(!projectable<int, void (*)(int)>); // int isn't indirectly_readable
static_assert(!projectable<S, void (*)(int)>); // S isn't weakly_incrementable
static_assert(!projectable<int*, void(int)>); // void(int) doesn't satisfy indirectly_regular_unary_invcable

// P2609R3: a projected prvalue can be consumed by value even when it cannot be copied.
using projected_move_only = cuda::std::projected<int*, MoveOnly (*)(int)>;
using unary               = bool (*)(MoveOnly);
using binary              = bool (*)(MoveOnly, MoveOnly);
static_assert(cuda::std::indirectly_unary_invocable<unary, projected_move_only>);
static_assert(cuda::std::indirectly_regular_unary_invocable<unary, projected_move_only>);
static_assert(cuda::std::indirect_unary_predicate<unary, projected_move_only>);
static_assert(cuda::std::indirect_binary_predicate<binary, projected_move_only, projected_move_only>);
static_assert(cuda::std::indirect_equivalence_relation<binary, projected_move_only>);
static_assert(cuda::std::indirect_strict_weak_order<binary, projected_move_only>);
static_assert(!cuda::std::indirectly_unary_invocable<unary, MoveOnly*>);

using nested = cuda::std::projected<projected_move_only, cuda::std::identity>;
static_assert(cuda::std::same_as<cuda::std::iter_common_reference_t<nested>, MoveOnly&&>);
static_assert(cuda::std::indirect_unary_predicate<unary, nested>);

struct derived_projected : projected_move_only
{};
static_assert(!cuda::std::indirect_unary_predicate<unary, derived_projected>);

// The projection can return different types for the iterator's value and reference.
struct token;
struct proxy_projection
{
  TEST_FUNC long operator()(T1<token>&) const;
  TEST_FUNC short operator()(T2<token>&) const;
  TEST_FUNC long operator()(Common<token>) const;
};
using projected_proxy = cuda::std::projected<IndirectlyReadable<token>, proxy_projection>;
static_assert(cuda::std::same_as<cuda::std::iter_reference_t<projected_proxy>, short>);
static_assert(cuda::std::same_as<cuda::std::iter_common_reference_t<projected_proxy>, long>);

int main(int, char**)
{
  return 0;
}
