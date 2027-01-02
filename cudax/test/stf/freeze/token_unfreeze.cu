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

  // No get() here. Supply work ordered after the previous writer without
  // reading t. The next writer must still wait for that completion.
  auto frozen   = ctx.freeze(t, access_mode::read);
  auto src      = ctx.token();
  auto external = ctx.task(src.write());
  external.set_input_events(t.get_state().current_writer->get_done_prereqs());
  external->*[](cudaStream_t) {};
  const auto completion = src.get_state().current_writer->get_done_prereqs();
  EXPECT(completion.size() == 1);
  frozen.unfreeze(completion);
  EXPECT(t.get_data_instance(t.find_instance_id(place)).get_write_prereq().empty());

  const auto& expected = *completion.begin();
  auto writer          = ctx.task(t.write());
  writer->*[&](cudaStream_t) {
    bool found = false;
    for (const auto& e : writer.get_ready_prereqs())
    {
      found |= *e == *expected;
    }
    EXPECT(found);
  };
  EXPECT(t.get_state().current_readers.empty());
  ctx.finalize();
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
