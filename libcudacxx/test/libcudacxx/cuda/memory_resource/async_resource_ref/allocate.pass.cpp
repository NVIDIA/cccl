//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: function-to-pointer decay is unsupported in tile code
// error: taking address of a function is unsupported in tile code

// UNSUPPORTED: msvc-19.16
// UNSUPPORTED: nvrtc

// cuda::mr::resource_ref properties

#include <cuda/memory_resource>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include <nv/target>

#include "types.h"

void test_allocate()
{
  { // allocate_sync(size, alignment) - explicit alignment
    test_resource<cuda::mr::host_accessible> input{42};
    cuda::mr::resource_ref<cuda::mr::host_accessible> ref{input};

    // Ensure that we properly pass on the allocate function
    assert(input.allocate_sync(0, 0) == ref.allocate_sync(0, alignof(cuda::std::max_align_t)));

    int expected_after_deallocate = 1337;
    ref.deallocate_sync(static_cast<void*>(&expected_after_deallocate), 0, alignof(cuda::std::max_align_t));
    assert(input._val == expected_after_deallocate);
  }

  { // allocate_sync(size, alignment)
    test_resource<cuda::mr::host_accessible> input{42};
    cuda::mr::resource_ref<cuda::mr::host_accessible> ref{input};

    // Ensure that we properly pass on the allocate function
    assert(input.allocate_sync(0, 0) == ref.allocate_sync(0, 0));

    int expected_after_deallocate = 1337;
    ref.deallocate_sync(static_cast<void*>(&expected_after_deallocate), 0, 0);
    assert(input._val == expected_after_deallocate);
  }
}

void test_allocate_async()
{
  { // allocate(stream, size, alignment) - explicit alignment
    test_resource<cuda::mr::host_accessible> input{42};
    cuda::mr::resource_ref<cuda::mr::host_accessible> ref{input};

    // Ensure that we properly pass on the allocate function
    assert(input.allocate(::cudaStream_t{}, 0, 0) == ref.allocate(::cudaStream_t{}, 0, 0));

    int expected_after_deallocate = 1337;
    ref.deallocate(::cudaStream_t{}, static_cast<void*>(&expected_after_deallocate), 0, alignof(cuda::std::max_align_t));
    assert(input._val == expected_after_deallocate);
  }

  { // allocate(stream, size, alignment)
    test_resource<cuda::mr::host_accessible> input{42};
    cuda::mr::resource_ref<cuda::mr::host_accessible> ref{input};

    // Ensure that we properly pass on the allocate function
    assert(input.allocate(::cudaStream_t{}, 0, 0) == ref.allocate(::cudaStream_t{}, 0, 0));

    int expected_after_deallocate = 1337;
    ref.deallocate(::cudaStream_t{}, static_cast<void*>(&expected_after_deallocate), 0, 0);
    assert(input._val == expected_after_deallocate);
  }
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test_allocate(); test_allocate_async();))

  return 0;
}
