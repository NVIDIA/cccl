//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! A token reader must order the next writer without recording the same
//! completion a second time on a storage instance.

#include <cuda/experimental/stf.cuh>

using namespace cuda::experimental::stf;

constexpr int readers = 17;

__global__ void mark(int* marks, int i)
{
  marks[i] = 1;
}

__global__ void count_readers(int* marks)
{
  int count = 0;
  for (int i = 0; i < readers; ++i)
  {
    count += marks[i];
  }
  marks[readers] = count;
}

template <class Ctx>
void run()
{
  Ctx ctx;
  auto t     = ctx.token();
  int value  = 1;
  auto data  = ctx.logical_data(&value, 1);
  auto place = data_place::current_device();

  // Only the token orders the writer after these independent stores.
  int* marks = nullptr;
  cuda_safe_call(cudaMalloc(&marks, (readers + 1) * sizeof(int)));
  ctx.task(t.write())->*[=](cudaStream_t s) {
    cuda_safe_call(cudaMemsetAsync(marks, 0, (readers + 1) * sizeof(int), s));
  };

  // Cross the graph join threshold. Check the two lists before a writer
  // clears them, independently of how the backend represents a join.
  for (int i = 0; i < readers; ++i)
  {
    ctx.task(t.read(place), data.read(place))->*[=](cudaStream_t s, auto) {
      mark<<<1, 1, 0, s>>>(marks, i);
    };
  }

  EXPECT(!t.get_state().current_readers.get_done_prereqs().empty());
  EXPECT(t.get_data_instance(t.find_instance_id(place)).get_write_prereq().empty());
  EXPECT(!data.get_data_instance(data.find_instance_id(place)).get_write_prereq().empty());

  // Merging read and write on the same token must still consume the readers.
  ctx.task(t.read(place), t.write(place))->*[=](cudaStream_t s) {
    count_readers<<<1, 1, 0, s>>>(marks);
  };
  EXPECT(t.get_state().current_readers.empty());
  EXPECT(t.get_state().current_writer.has_value());
  ctx.finalize();

  int count = 0;
  cuda_safe_call(cudaMemcpy(&count, marks + readers, sizeof(int), cudaMemcpyDeviceToHost));
  cuda_safe_call(cudaFree(marks));
  EXPECT(count == readers);
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
