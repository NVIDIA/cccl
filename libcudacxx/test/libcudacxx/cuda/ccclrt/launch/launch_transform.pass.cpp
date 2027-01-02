//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc

#include <cuda/launch>
#include <cuda/std/cassert>

#include <nv/target>

template <class Result>
struct argument
{
  int& count;
};

struct action
{
  int& count;

  explicit action(int& active)
      : count(active)
  {
    ++count;
  }

  action(const action&) = delete;
  action(action&&)      = delete;

  ~action()
  {
    --count;
  }

  int transformed_argument() const&&
  {
    return count;
  }
};

template <class Result>
Result transform_launch_argument(cuda::stream_ref, argument<Result> arg)
{
  return Result(arg.count);
}

template <class Result>
void test()
{
  const cuda::stream_ref stream{cudaStream_t{}};
  int active = 0;
  // The action must survive the call until the end of the caller's full-expression.
  const bool alive = cuda::launch_transform(stream, argument<Result>{active}) == 1 && active == 1;
  assert(alive);
  assert(active == 0);
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test<action>(); test<const action>();))
  return 0;
}
