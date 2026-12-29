//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! Unfreezing a token forwards the completion to logical readers only.

#include <cuda/experimental/stf.cuh>

using namespace cuda::experimental::stf;

template <class Ctx>
void run()
{
  Ctx ctx;
  auto t     = ctx.token();
  auto place = data_place::current_device();
  for (int i = 0; i < 17; ++i)
  {
    auto frozen = ctx.freeze(t, access_mode::read);
    // No writer precedes these independent reads.
    auto view = frozen.get(place);
    EXPECT(view.second.empty());

    // Supply an independent completion in the same backend.
    auto src = ctx.token();
    ctx.task(src.write())->*[](cudaStream_t) {};
    frozen.unfreeze(src.get_state().current_writer->get_done_prereqs());
  }

  EXPECT(!t.get_state().current_readers.get_done_prereqs().empty());
  EXPECT(t.get_data_instance(t.find_instance_id(place)).get_write_prereq().empty());
  ctx.task(t.rw())->*[](cudaStream_t) {};
  EXPECT(t.get_state().current_readers.empty());
  ctx.finalize();
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
