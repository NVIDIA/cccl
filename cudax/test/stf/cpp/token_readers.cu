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

template <class Ctx>
void run()
{
  Ctx ctx;
  auto t     = ctx.token();
  int value  = 1;
  auto data  = ctx.logical_data(&value, 1);
  auto place = data_place::current_device();

  // Cross the graph join threshold. Check the two lists before a writer
  // clears them, independently of how the backend represents a join.
  for (int i = 0; i < 17; ++i)
  {
    ctx.task(t.read(place), data.read(place))->*[](cudaStream_t, auto) {};
  }

  EXPECT(!t.get_state().current_readers.get_done_prereqs().empty());
  EXPECT(t.get_data_instance(t.find_instance_id(place)).get_write_prereq().empty());
  EXPECT(!data.get_data_instance(data.find_instance_id(place)).get_write_prereq().empty());

  // Merging read and write on the same token must still consume the readers.
  ctx.task(t.read(place), t.write(place))->*[](cudaStream_t) {};
  EXPECT(t.get_state().current_readers.empty());
  EXPECT(t.get_state().current_writer.has_value());
  ctx.finalize();
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
