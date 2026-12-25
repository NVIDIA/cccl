//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <cuda/std/tuple>

// template <class... Types> class tuple;

// template <class... UTypes>
//   explicit tuple(UTypes&&... u);

// XFAIL: gcc-4.8, gcc-4.9
// XFAIL: msvc-19.12, msvc-19.13

#include <cuda/std/cassert>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "MoveOnly.h"
#include "test_convertible.h"
#include "test_macros.h"

struct Empty
{};
struct A
{
  int id_;
  TEST_FUNC explicit constexpr A(int i)
      : id_(i)
  {}
};

struct NoDefault
{
  NoDefault() = delete;
};

// Make sure the _Up... constructor SFINAEs out when the types that
// are not explicitly initialized are not all default constructible.
// Otherwise, cuda::std::is_constructible would return true but instantiating
// the constructor would fail.
TEST_FUNC void test_default_constructible_extension_sfinae()
{
  {
    using Tuple = cuda::std::tuple<MoveOnly, NoDefault>;

    static_assert(!cuda::std::is_constructible<Tuple, MoveOnly>::value);

    static_assert(cuda::std::is_constructible<Tuple, MoveOnly, NoDefault>::value);
  }
  {
    using Tuple = cuda::std::tuple<MoveOnly, MoveOnly, NoDefault>;

    static_assert(!cuda::std::is_constructible<Tuple, MoveOnly, MoveOnly>::value);

    static_assert(cuda::std::is_constructible<Tuple, MoveOnly, MoveOnly, NoDefault>::value);
  }
  {
    // Same idea as above but with a nested tuple type.
    using Tuple       = cuda::std::tuple<MoveOnly, NoDefault>;
    using NestedTuple = cuda::std::tuple<MoveOnly, Tuple, MoveOnly, MoveOnly>;

    static_assert(!cuda::std::is_constructible<NestedTuple, MoveOnly, MoveOnly, MoveOnly, MoveOnly>::value);

    static_assert(cuda::std::is_constructible<NestedTuple, MoveOnly, Tuple, MoveOnly, MoveOnly>::value);
  }
  // testing extensions
  {
    // Only the elements after the supplied argument need default constructors.
    static_assert(cuda::std::is_constructible_v<cuda::std::tuple<NoDefault, int, int>, NoDefault>);
    static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int, NoDefault, int>, int>);
    static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int, int, NoDefault>, int>);
  }
  {
    using Tuple       = cuda::std::tuple<MoveOnly, int>;
    using NestedTuple = cuda::std::tuple<MoveOnly, Tuple, MoveOnly, MoveOnly>;

    static_assert(cuda::std::is_constructible<NestedTuple, MoveOnly, MoveOnly, MoveOnly, MoveOnly>::value);

    static_assert(cuda::std::is_constructible<NestedTuple, MoveOnly, Tuple, MoveOnly, MoveOnly>::value);
  }
}

int main(int, char**)
{
  {
    cuda::std::tuple<MoveOnly> t(MoveOnly(0));
    assert(cuda::std::get<0>(t) == 0);
  }
  {
    cuda::std::tuple<MoveOnly, MoveOnly> t(MoveOnly(0), MoveOnly(1));
    assert(cuda::std::get<0>(t) == 0);
    assert(cuda::std::get<1>(t) == 1);
  }
  {
    cuda::std::tuple<MoveOnly, MoveOnly, MoveOnly> t(MoveOnly(0), MoveOnly(1), MoveOnly(2));
    assert(cuda::std::get<0>(t) == 0);
    assert(cuda::std::get<1>(t) == 1);
    assert(cuda::std::get<2>(t) == 2);
  }
  // extensions, MSVC issues
#if defined(_CUDA_STD_VERSION) && !TEST_COMPILER(MSVC)
  {
    using E   = MoveOnly;
    using Tup = cuda::std::tuple<E, E, E>;
    // Test that the reduced arity initialization extension is only
    // allowed on the explicit constructor.
    static_assert(test_convertible<Tup, E, E, E>());

    Tup t(E(0), E(1));
    static_assert(!test_convertible<Tup, E, E>());
    assert(cuda::std::get<0>(t) == 0);
    assert(cuda::std::get<1>(t) == 1);
    assert(cuda::std::get<2>(t) == MoveOnly());

    Tup t2(E(0));
    static_assert(!test_convertible<Tup, E>());
    assert(cuda::std::get<0>(t2) == 0);
    assert(cuda::std::get<1>(t2) == E());
    assert(cuda::std::get<2>(t2) == E());
  }
#endif
  {
    [[maybe_unused]] constexpr cuda::std::tuple<Empty> t0{Empty()};
  }
  {
    constexpr cuda::std::tuple<A, A> t(3, 2);
    static_assert(cuda::std::get<0>(t).id_ == 3);
  }
  {
    // Omit both an empty base and a scalar after two explicitly initialized elements.
    constexpr cuda::std::tuple<A, int, Empty, int> t(3, 2);
    static_assert(cuda::std::get<0>(t).id_ == 3);
    static_assert(cuda::std::get<1>(t) == 2);
    static_assert(cuda::std::get<3>(t) == 0);
  }
  // Check that SFINAE is properly applied with the default reduced arity
  // constructor extensions.
  test_default_constructible_extension_sfinae();

  return 0;
}
