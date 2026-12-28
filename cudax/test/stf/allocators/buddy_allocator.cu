//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector> // IWYU pragma: keep

/**
 * @brief Ensure the buddy allocation is working properly on the different backends
 */

using namespace cuda::experimental::stf;

// Check the metadata directly so the test does not depend on GPU scheduling.
static void test_merged_prereqs()
{
  reserved::buddy_allocator_metadata allocator(1024, {});
  event_list initial;
  const auto left  = allocator.allocate(512, initial);
  const auto right = allocator.allocate(512, initial);

  const event a = std::make_shared<event_impl>();
  const event b = std::make_shared<event_impl>();
  event_list first(a);
  event_list second(b);
  allocator.deallocate(left, 512, first);
  allocator.deallocate(right, 512, second);

  event_list merged;
  const auto offset = allocator.allocate(1024, merged);
  EXPECT(offset == 0);
  EXPECT(merged.size() == 2);
  EXPECT((std::find(merged.begin(), merged.end(), a) != merged.end()));
  EXPECT((std::find(merged.begin(), merged.end(), b) != merged.end()));
}

template <typename ctx_t>
void test_buddy()
{
  ctx_t ctx;
  ctx.set_allocator(block_allocator<buddy_allocator>(ctx));

  std::vector<logical_data<slice<char>>> data;
  for (size_t i = 0; i < 10; i++)
  {
    const size_t s = (1 + (i % 8)) * 1024ULL * 1024ULL;
    auto l         = ctx.logical_data(shape_of<slice<char>>(s));
    data.push_back(l);

    ctx.task(l.write())->*[](cudaStream_t, auto) {};
  }

  ctx.finalize();
}

int main(int, char**)
{
  test_merged_prereqs();
  test_buddy<stream_ctx>();
  test_buddy<graph_ctx>();
  test_buddy<context>();
}
