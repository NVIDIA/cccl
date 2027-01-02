// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

#include <cuda/experimental/__stf/stream/interfaces/slice.cuh>
#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <algorithm>
#include <memory>

using namespace cuda::experimental::stf;

void expect_includes(const event_list& events, const event_list& expected)
{
  EXPECT(!expected.empty());
  for (const auto& required : expected)
  {
    EXPECT(::std::any_of(events.begin(), events.end(), [&](const auto& e) {
      return *e == *required;
    }));
  }
}

// Inspect the copy's inputs before the stream backend optimizes them. This
// checks the dependency even if the earlier reader has already finished.
struct checked_slice : slice_stream_interface<int>
{
  using slice_stream_interface<int>::slice_stream_interface;

  event_list expected;
  event_list copy_done;
  instance_id_t copy_source = instance_id_t::invalid;

  void data_copy(backend_ctx_untyped& ctx,
                 const data_place& dst,
                 instance_id_t dst_id,
                 const data_place& src,
                 instance_id_t src_id,
                 event_list& prereqs) override
  {
    const bool rebuilding = dst == data_place::device(0) && !expected.empty();
    if (rebuilding)
    {
      expect_includes(prereqs, expected);
    }
    slice_stream_interface<int>::data_copy(ctx, dst, dst_id, src, src_id, prereqs);
    if (rebuilding)
    {
      copy_source = src_id;
      copy_done   = prereqs;
    }
  }
};

int main()
{
  int value = 17;
  stream_ctx ctx;
  auto data = ::std::make_shared<checked_slice>(make_slice(&value, 1));
  logical_data<slice<int>> handle(ctx, data, data_place::host());
  const auto gpu = exec_place::device(0);

  // The device copy is shared. Its reader must finish before reuse.
  ctx.task(gpu, handle.read())->*[](cudaStream_t, auto) {};
  const auto id        = handle.find_instance_id(data_place::device(0));
  const auto& instance = handle.get_data_instance(id);
  EXPECT(!instance.get_read_prereq().empty());
  EXPECT(!instance.get_write_prereq().empty());
  data->expected.merge(instance.get_read_prereq(), instance.get_write_prereq());

  // Combine on the host, then rebuild into the device copy just read.
  auto sum = ::std::make_shared<slice_reduction_op_sum<int>>();
  ctx.host_launch(handle.relaxed(sum))->*[](auto x) {
    x(0) += 42;
  };
  ctx.task(gpu, handle.read())->*[](cudaStream_t, auto) {};

  // A later reconstruction can reuse the old source while this copy is
  // pending. Its next writer must wait for the copy to finish reading.
  EXPECT(data->copy_source != instance_id_t::invalid);
  expect_includes(handle.get_data_instance(data->copy_source).get_write_prereq(), data->copy_done);
  expect_includes(handle.get_data_instance(id).get_read_prereq(), data->copy_done);
  ctx.finalize();
  EXPECT(value == 17 + 42);
}
