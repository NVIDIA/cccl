//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: function-to-pointer decay is unsupported in tile code
// error: taking address of a function is unsupported in tile code

// UNSUPPORTED: nvrtc

#include <cuda/devices>
#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/cassert>
#include <cuda/std/execution>
#include <cuda/std/memory>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <nv/target>

_CCCL_DIAG_SUPPRESS_GCC("-Wattributes") // __visibility__ attribute ignored

template <class Policy>
void test(Policy pol)
{
  namespace execution = cuda::std::execution;

  cuda::stream_ref default_stream{::cudaStream_t{}};
  { // Ensure that the plain policy does not provide a stream
    assert(cuda::__call_or(::cuda::get_stream, default_stream, pol) == default_stream);
  }

  { // Ensure that we can attach a stream to an execution policy
    cuda::stream stream{cuda::device_ref{0}};
    auto pol_with_stream = pol.with(cuda::get_stream, stream);
    assert(cuda::get_stream(pol_with_stream) == stream);

    using stream_policy_t = decltype(pol_with_stream);
    static_assert(cuda::std::is_execution_policy_v<stream_policy_t>);
  }

  { // Ensure that attaching a stream multiple times just overwrites the old stream
    cuda::stream stream{cuda::device_ref{0}};
    auto pol_with_stream = pol.with(cuda::get_stream, stream);
    assert(cuda::get_stream(pol_with_stream) == stream);

    cuda::stream other_stream{cuda::device_ref{0}};
    decltype(auto) pol_with_other_stream = pol_with_stream.with(cuda::get_stream, other_stream);

    // The original stream remains unchanged
    assert(cuda::get_stream(pol_with_stream) == stream);
    assert(cuda::get_stream(pol_with_other_stream) == other_stream);
  }
}

void test()
{
  namespace execution = cuda::std::execution;
  static_assert(!execution::__queryable_with<execution::sequenced_policy, ::cuda::get_stream_t>);
  static_assert(!execution::__queryable_with<execution::parallel_policy, ::cuda::get_stream_t>);
  static_assert(!execution::__queryable_with<execution::parallel_unsequenced_policy, ::cuda::get_stream_t>);
  static_assert(!execution::__queryable_with<execution::unsequenced_policy, ::cuda::get_stream_t>);

  test(cuda::execution::gpu);

  // Ensure that all works even if we have a memory resource
  // The default memory pool requires stream-ordered memory pools, which are not supported on all devices
  if (cuda::device_attributes::memory_pools_supported(cuda::device_ref{0}))
  {
    cuda::device_memory_pool_ref resource = ::cuda::device_default_memory_pool(::cuda::device_ref{0});
    test(cuda::execution::gpu.with(cuda::mr::get_memory_resource, resource));
  }
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test();))

  return 0;
}
