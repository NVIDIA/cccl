//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! Filtering token arguments must preserve the submitted indices of real
//! dependencies, including when aliases have been merged.

#include <cuda/experimental/stf.cuh>

using namespace cuda::experimental::stf;

template <class Ctx>
void run()
{
  Ctx ctx;
  auto t    = ctx.token();
  auto u    = ctx.token();
  int x[]   = {1, 2};
  int y[]   = {3, 4, 5};
  auto a    = ctx.logical_data(x, 2);
  auto b    = ctx.logical_data(y, 3);
  int calls = 0;

  ctx.task(t.read(), u.read())->*[&](cudaStream_t) {
    ++calls;
  };
  ctx.task(t.read(), b.read(), u.read(), a.read(), b.read(), t.write())
      ->*[&](cudaStream_t, auto first, auto second, auto alias) {
            EXPECT(first.size() == 3);
            EXPECT(second.size() == 2);
            EXPECT(alias.data_handle() == first.data_handle());
            ++calls;
          };
  ctx.task(t.read(), a.read(), u.rw())->*[&](cudaStream_t, void_interface, auto x_arg, void_interface) {
    EXPECT(x_arg.size() == 2);
    ++calls;
  };
  ctx.finalize();
  EXPECT(calls == 3);
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
