//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Ensure that an error is detected if a thread starts a second task of a graph context
 *        before it has ended the first one
 *
 * A started graph task holds the graph mutex of its context until it is ended, so the second
 * start() would lock a mutex its thread already holds. The check is an assertion: without
 * assertions there is nothing to test.
 */

#include <cuda/experimental/stf.cuh>

#include <cassert>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <signal.h> // NOLINT(modernize-deprecated-headers)

using namespace cuda::experimental::stf;

bool should_abort = false;

void cleanupRoutine(int /*unused*/)
{
  if (should_abort)
  {
    exit(EXIT_SUCCESS);
  }
  else
  {
    fprintf(stderr, "Unexpected SIGABRT !\n");
    exit(EXIT_FAILURE);
  }
}

int main()
{
#ifdef CCCL_ENABLE_HOST_ASSERTIONS
  /* Setup an handler to catch the SIGABRT signal during the programming error */
#  if _CCCL_COMPILER(MSVC)
  signal(SIGABRT, &cleanupRoutine);
#  else // ^^^ _CCCL_COMPILER(MSVC) ^^^ / vvv !_CCCL_COMPILER(MSVC)
  struct sigaction sigabrt_action{};
  memset(&sigabrt_action, 0, sizeof(sigabrt_action));
  sigabrt_action.sa_handler = &cleanupRoutine;

  if (sigaction(SIGABRT, &sigabrt_action, nullptr) != 0)
  {
    perror("sigaction SIGABRT");
    exit(EXIT_FAILURE);
  }
#  endif // !_CCCL_COMPILER(MSVC)

  graph_ctx ctx;

  // The two tasks have nothing in common but their context
  auto ltoken1 = ctx.token();
  auto ltoken2 = ctx.token();

  auto t1 = ctx.task(ltoken1.write());
  auto t2 = ctx.task(ltoken2.write());

  t1.start();
  should_abort = true;
  t2.start();
  t2.end();
  t1.end();

  assert(0 && "This should not be reached");
  return EXIT_FAILURE;
#else // ^^^ CCCL_ENABLE_HOST_ASSERTIONS ^^^ / vvv !CCCL_ENABLE_HOST_ASSERTIONS vvv
  return EXIT_SUCCESS;
#endif // !CCCL_ENABLE_HOST_ASSERTIONS
}
