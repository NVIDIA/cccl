//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/functional>

struct object
{
  int field;
  bool test() const;
};

int main(int, char**)
{
  constexpr int (*fn)(int)                 = nullptr;
  constexpr int object::* field            = nullptr;
  constexpr bool (object::*method)() const = nullptr;

  // expected-error@*:* 3 {{the callable must not be null}}
  (void) cuda::std::bind_front<fn>(1); // expected-error 0-1 {{no matching function for call to 'bind_front'}}
  (void) cuda::std::bind_back<field>(); // expected-error 0-1 {{no matching function for call to 'bind_back'}}
  (void) cuda::std::not_fn<method>();
  return 0;
}
