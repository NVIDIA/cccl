//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief Mechanism to dispatch computation over a set of execution places.
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/type_traits>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/cassert>

#include <cuda/experimental/__places/place_partition.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/stf_places_extended_exports.cuh>
#include <cuda/experimental/__stf/internal/stf_places_partition_into_stf.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>

#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace cuda::experimental::stf
{
namespace reserved
{
/* A very simple hash function to give the impression of a random distribution of indices */
inline size_t customHash(size_t value)
{
  size_t hash = value;

  // Mix the bits using XOR and bit shifts
  hash ^= (hash << 13);
  hash ^= (hash >> 17);
  hash ^= (hash << 5);

  return hash;
}
} // end namespace reserved

class stackable_ctx;

inline bool stackable_disabled()
{
  static const bool disabled = [] {
    const char* env_val = ::std::getenv("DISABLE_STACKABLE");
    return env_val && env_val[0] == '1';
  }();
  return disabled;
}

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
/* TODO : introduce a policy to decide whether or not to use threads, and the thread-index mapping (currently random) */
template <typename context_t, typename exec_place_t, bool use_threads = true>
inline void loop_dispatch(
  context_t& ctx,
  exec_place_t root_exec_place,
  place_partition_scope scope,
  size_t start,
  size_t end,
  ::std::function<void(size_t)> func)
{
  auto partition = place_partition(ctx.async_resources(), root_exec_place, scope);

  size_t cnt = end - start;

  size_t place_cnt = partition.size();

  const size_t nthreads = (::cuda::std::min) (place_cnt, cnt);

  int head = -1;

  if constexpr (::cuda::std::is_same_v<::cuda::std::remove_reference_t<context_t>, stackable_ctx>)
  {
    // Ensure the calling thread has a context head so workers can use the same level (root if never set).
    if (!ctx.has_head_set())
    {
      ctx.set_head_offset(ctx.get_root_offset());
    }
    head = ctx.get_head_offset();
    // fprintf(stderr, "LOOP DISPATCH on stackable ctx ... head %d\n", head);
  }

  ::std::vector<::std::thread> threads;

  // loop in reversed order so that tid=0 comes last, and we can execute it
  // in the calling thread while other threads are working
  for (size_t tid = nthreads; tid-- > 0;)
  {
    // Work that should be performed by thread "tid"
    auto tid_work = [=, &ctx, &func]() {
      // TODO we should have a prologue and epilogue (per place)
      if constexpr (::cuda::std::is_same_v<::cuda::std::remove_reference_t<context_t>, stackable_ctx>)
      {
        ctx.set_head_offset(head);
      }

      // Distribute subplaces in a round robin fashion
      ::std::vector<::std::shared_ptr<exec_place>> thread_affinity;
      for (size_t i = tid; i < place_cnt; i += nthreads)
      {
        thread_affinity.push_back(::std::make_shared<exec_place>(partition.get(i)));
      }
      ctx.push_affinity(mv(thread_affinity));

      for (size_t i = start; i < end; i++)
      {
        // TODO The mapping function should be passed as an option too
        if (reserved::customHash(i) % nthreads == tid)
        {
          func(i);
        }
      }

      ctx.pop_affinity();
    };

    if (!use_threads || tid == 0)
    {
      // This is done by the current thread
      tid_work();
    }
    else
    {
      threads.emplace_back(tid_work);
    }
  }

  // If we don't use threads, check none was created
  assert(use_threads || threads.size() == 0);

  // Wait for all threads to complete
  if (use_threads)
  {
    for (auto& thread : threads)
    {
      thread.join();
    }
  }
}

/*
 * Overload of loop_dispatch which automatically selects the partitioning scope
 */
template <typename context_t, typename exec_place_t, bool use_threads = true>
inline void loop_dispatch(
  context_t& ctx, exec_place_t root_exec_place, size_t start, size_t end, ::std::function<void(size_t)> func)
{
  // Partition among devices by default
  place_partition_scope scope = place_partition_scope::cuda_device;

  if (getenv("CUDASTF_GREEN_CONTEXT_SIZE"))
  {
    scope = place_partition_scope::green_context;
  }

  loop_dispatch<context_t, exec_place_t, use_threads>(ctx, mv(root_exec_place), scope, start, end, mv(func));
}

/*
 * Overload of loop_dispatch which automatically selects the current affinity
 * based on the ctx (or takes all devices) and selects the scope
 */
template <typename context_t, bool use_threads = true>
inline void loop_dispatch(context_t& ctx, size_t start, size_t end, ::std::function<void(size_t)> func)
{
  // Partition among devices by default
  place_partition_scope scope = place_partition_scope::cuda_device;

  if (getenv("CUDASTF_GREEN_CONTEXT_SIZE"))
  {
    scope = place_partition_scope::green_context;
  }

  // The type of the "exec_place_t" differs if we already use a vector of
  // pointers to places, or an actual execution place, so we do not factorize
  // it yet.
  if (ctx.has_affinity())
  {
    loop_dispatch<context_t, ::std::vector<::std::shared_ptr<exec_place>>, use_threads>(
      ctx, ctx.current_affinity(), scope, start, end, mv(func));
  }
  else
  {
    loop_dispatch<context_t, exec_place, use_threads>(ctx, exec_place::all_devices(), scope, start, end, mv(func));
  }
}
#endif // _CCCL_DOXYGEN_INVOKED
} // end namespace cuda::experimental::stf
