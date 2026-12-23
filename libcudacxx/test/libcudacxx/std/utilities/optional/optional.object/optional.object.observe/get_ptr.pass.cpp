//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/optional>

// constexpr T* optional<T>::get_ptr() noexcept;
// constexpr const T* optional<T>::get_ptr() const noexcept;
// constexpr T* optional<T&>::get_ptr() const noexcept;

#include <cuda/std/cassert>
#include <cuda/std/memory>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "operator_hijacker.h"
#include "test_macros.h"

template <class T>
TEST_FUNC constexpr void test()
{
  using Opt   = cuda::std::optional<T>;
  using Value = cuda::std::remove_reference_t<T>;

  {
    Opt opt;
    assert(opt.get_ptr() == nullptr);
    assert(cuda::std::as_const(opt).get_ptr() == nullptr);
  }

  {
    Value value{};
    Opt opt{value};
    const Opt& copt = opt;

    static_assert(cuda::std::is_same_v<decltype(opt.get_ptr()), Value*>);
    static_assert(cuda::std::is_same_v<decltype(copt.get_ptr()), decltype(cuda::std::addressof(*copt))>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::move(opt).get_ptr()), Value*>);

    static_assert(noexcept(opt.get_ptr()));
    static_assert(noexcept(copt.get_ptr()));

    assert(opt.get_ptr() == cuda::std::addressof(*opt));
    assert(copt.get_ptr() == cuda::std::addressof(*copt));

    if constexpr (cuda::std::is_reference_v<T>)
    {
      assert(opt.get_ptr() == cuda::std::addressof(value));
      assert(Opt{value}.get_ptr() == cuda::std::addressof(value));
    }
  }
}

TEST_FUNC constexpr bool test()
{
  test<operator_hijacker>();
  test<const operator_hijacker>();
  test<operator_hijacker&>();
  test<const operator_hijacker&>();

  return true;
}

int main(int, char**)
{
  test();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF

  return 0;
}
