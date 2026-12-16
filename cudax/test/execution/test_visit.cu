//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm>

#include <cuda/experimental/execution.cuh>

#include "testing.cuh" // IWYU pragma: keep

namespace
{
struct S0
{};
struct S1
{
  int a;
};
struct S2
{
  int a, b;
};
static_assert(cudax_async::structured_binding_size<S0> == 0);
static_assert(cudax_async::structured_binding_size<S1> == 1);
static_assert(cudax_async::structured_binding_size<S2> == 2);

template <class Fn>
struct recursive_lambda
{
  template <class... Args>
  auto operator()(Args&&... args)
  {
    return fn(*this, cuda::std::forward<Args>(args)...);
  }

  Fn fn;
};

template <class Fn>
recursive_lambda(Fn) -> recursive_lambda<Fn>;

C2H_TEST("sender visitation API works", "[visit]")
{
  int leaves = 0;
  int depth  = 0;

  auto snd = cudax_async::when_all(
    cudax_async::just(3), //
    cudax_async::just(0.1415),
    cudax_async::then(cudax_async::just(0.1415), [](double f) {
      return f;
    }));
  auto snd1 = std::move(snd) | cudax_async::then([](int x, double y, double z) {
                return x + y + z;
              });

  auto count_leaves = recursive_lambda{
    [](auto& self, int& leaf_count, auto, auto&, auto&... child) {
      leaf_count += (sizeof...(child) == 0);
      (cudax_async::visit(self, child, leaf_count), ...);
    },
  };

  cudax_async::visit(count_leaves, snd1, leaves);
  CHECK(leaves == 3);

  auto max_depth = recursive_lambda{
    [i = 0](auto& self, int& max_d, auto, auto&, auto&... child) mutable {
      ++i;
      max_d = cuda::std::max(max_d, i);
      (cudax_async::visit(self, child, max_d), ...);
      --i;
    },
  };

  cudax_async::visit(max_depth, snd1, depth);
  CHECK(depth == 4);
}
} // namespace
