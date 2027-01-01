//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>

using namespace cuda::experimental::stf;

template <typename T>
void check_mode(const stackable_logical_data<T>& x, int parent, access_mode expected)
{
  const auto frozen = x.get_ld(parent).is_frozen();
  EXPECT(frozen.first);
  EXPECT(frozen.second == expected);
}

template <typename F>
void expect_rejected(F f)
{
  try
  {
    f();
  }
  catch (const ::std::logic_error&)
  {
    return;
  }
  EXPECT(false, "expected read-only access violation");
}

void nested_promotion()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int value      = 7;
  int seen       = 0;
  int previous   = 0;
  auto x         = ctx.logical_data(make_slice(&value, 1));
  auto y         = ctx.logical_data(make_slice(&seen, 1));
  auto z         = ctx.logical_data(make_slice(&previous, 1));
  auto token     = ctx.token();

  // The read import can overlap this reader. Promotion must wait for it.
  ctx.parallel_for(x.shape(), x.read(), z.write(), token.read())->*[] __device__(size_t i, auto in, auto out) {
    out(i) = in(i);
  };

  const auto readers = x.get_ld(root).get_state().current_readers.get_done_prereqs();
  EXPECT(readers.size() != 0);

  {
    auto outer       = ctx.graph_scope();
    const int parent = ctx.get_head_offset();
    {
      auto inner = ctx.graph_scope();
      ctx.parallel_for(x.shape(), x.read(), y.write(), token.read())->*[] __device__(size_t i, auto in, auto out) {
        out(i) = in(i);
      };
      check_mode(x, root, access_mode::read);
      check_mode(x, parent, access_mode::read);
      check_mode(token, root, access_mode::read);
      check_mode(y, root, access_mode::write);

      // A write after a read needs the original value at graph entry.
      // Conversely, y was first written, so this read needs only the new value.
      ctx.parallel_for(x.shape(), x.write(), y.read(), token.rw())->*[] __device__(size_t i, auto out, auto in) {
        out(i) = in(i) + 4;
      };
      check_mode(x, root, access_mode::rw);
      check_mode(x, parent, access_mode::rw);
      check_mode(token, root, access_mode::rw);
      check_mode(y, root, access_mode::write);
      check_mode(y, parent, access_mode::write);

      // Check the actual graph entry waits independently of GPU scheduling.
      const auto& waits = ctx.get_node(parent)->ctx_prereqs;
      for (const auto& reader : readers)
      {
        EXPECT(::std::any_of(waits.begin(), waits.end(), [&](const auto& e) {
          return e->unique_prereq_id == reader->unique_prereq_id;
        }));
      }
    }
    ctx.parallel_for(x.shape(), x.rw())->*[] __device__(size_t i, auto inout) {
      inout(i)++;
    };
  }

  ctx.finalize();
  EXPECT(previous == 7);
  EXPECT(seen == 7);
  EXPECT(value == 12);
}

void descendant_write()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int value      = 3;
  int seen       = 0;
  auto x         = ctx.logical_data(make_slice(&value, 1));
  auto y         = ctx.logical_data(make_slice(&seen, 1));
  {
    auto outer = ctx.graph_scope();
    ctx.parallel_for(x.shape(), x.read(), y.write())->*[] __device__(size_t i, auto in, auto out) {
      out(i) = in(i);
    };
    check_mode(x, root, access_mode::read);
    {
      auto inner = ctx.graph_scope();
      ctx.parallel_for(x.shape(), x.rw())->*[] __device__(size_t i, auto inout) {
        inout(i) *= 2;
      };
      check_mode(x, root, access_mode::rw);
    }
  }
  ctx.finalize();
  EXPECT(seen == 3);
  EXPECT(value == 6);
}

void fixed_ancestor()
{
  stackable_ctx ctx;
  auto x         = ctx.token();
  const int root = ctx.get_head_offset();
  {
    auto outer = ctx.graph_scope();
    x.push(access_mode::read);
    const int parent = ctx.get_head_offset();
    auto inner       = ctx.graph_scope();
    const int child  = ctx.get_head_offset();
    x.validate_access(child, ctx, access_mode::read);
    expect_rejected([&] {
      x.validate_access(child, ctx, access_mode::write);
    });
    check_mode(x, root, access_mode::read);
    check_mode(x, parent, access_mode::read);
  }
  ctx.finalize();
}

// A rejected reader must not turn another sibling's implicit read into a shared grant.
void rejected_sibling(bool declared_read_only)
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int value      = 3;
  auto x         = ctx.logical_data(make_slice(&value, 1));
  auto y         = ctx.token();
  if (declared_read_only)
  {
    y.set_read_only();
  }

  ctx.push();
  const int first = ctx.get_head_offset();
  ctx.parallel_for(x.shape(), x.read())->*[] __device__(size_t, auto) {};

  ctx.set_head_offset(root);
  ctx.push();
  if (!declared_read_only)
  {
    y.push(access_mode::read);
  }
  const int second      = ctx.get_head_offset();
  const auto registered = ctx.get_node(second)->pushed_data.size();
  expect_rejected([&] {
    ctx.parallel_for(x.shape(), x.read(), y.write())->*[] __device__(size_t, auto) {};
  });
  expect_rejected([&] {
    ctx.parallel_for(x.shape(), y.write(), x.read())->*[] __device__(size_t, auto) {};
  });
  expect_rejected([&] {
    ctx.task(x.read()).add_deps(y.write()).start();
  });
  EXPECT(ctx.get_node(second)->pushed_data.size() == registered);
  ctx.pop();

  ctx.set_head_offset(first);
  ctx.parallel_for(x.shape(), x.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 7;
  };
  check_mode(x, root, access_mode::rw);
  ctx.pop();
  ctx.finalize();
  EXPECT(value == 10);
}

void rejected_promotion()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  auto x         = ctx.token();
  auto alias     = x;
  auto y         = ctx.token();
  auto z         = ctx.token();
  y.set_read_only();

  // A promotion would add this reader's event to the outer graph.
  int value    = 1;
  const auto v = ctx.logical_data(make_slice(&value, 1));
  ctx.parallel_for(v.shape(), v.read(), x.read())->*[] __device__(size_t, auto) {};
  EXPECT(x.get_ld(root).get_state().current_readers.get_done_prereqs().size() != 0);
  ctx.push();
  const int outer = ctx.get_head_offset();
  ctx.push();
  x.validate_access(ctx.get_head_offset(), ctx, access_mode::read);
  const auto waits = ctx.get_node(outer)->ctx_prereqs.size();
  expect_rejected([&] {
    ctx.task(x.read(), z.read()).add_deps(alias.rw(), y.write()).start();
  });
  check_mode(x, root, access_mode::read);
  check_mode(x, outer, access_mode::read);
  EXPECT(ctx.get_node(outer)->ctx_prereqs.size() == waits);
  EXPECT(!z.get_ld(root).is_frozen().first);
  ctx.pop();
  ctx.pop();
  ctx.finalize();
}

// A reduction after a read promotes y. The other sibling must see a real
// shared read of x regardless of the order of the two dependencies.
void reduction_after_read(bool reduction_first)
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int values[]   = {3, 5, 9};
  int result     = 2;
  auto x         = ctx.logical_data(make_slice(values, 3));
  auto y         = ctx.logical_data(scalar_view<int>(&result));

  ctx.push();
  const int first = ctx.get_head_offset();
  ctx.parallel_for(x.shape(), x.read())->*[] __device__(size_t, auto) {};

  ctx.set_head_offset(root);
  ctx.push();
  ctx.parallel_for(box(1), y.read())->*[] __device__(size_t, auto) {};
  check_mode(y, root, access_mode::read);
  if (reduction_first)
  {
    ctx.parallel_for(x.shape(), y.reduce(reducer::sum<int>{}), x.read())->*[] __device__(size_t i, int& sum, auto in) {
      sum += in(i);
    };
  }
  else
  {
    ctx.parallel_for(x.shape(), x.read(), y.reduce(reducer::sum<int>{}))->*[] __device__(size_t i, auto in, int& sum) {
      sum += in(i);
    };
  }
  check_mode(y, root, access_mode::rw);
  ctx.pop();

  ctx.set_head_offset(first);
  expect_rejected([&] {
    x.push(access_mode::rw);
  });
  ctx.pop();
  ctx.finalize();
  EXPECT(result == 17);
}

void accumulating_reduction_after_read()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int result     = 2;
  auto y         = ctx.logical_data(scalar_view<int>(&result));
  ctx.push();
  ctx.parallel_for(box(1), y.read())->*[] __device__(size_t, auto) {};
  ctx.parallel_for(box(3), y.reduce(reducer::sum<int>{}, no_init{}))->*[] __device__(size_t, int& sum) {
    sum += 5;
  };
  check_mode(y, root, access_mode::rw);
  ctx.pop();
  ctx.finalize();
  EXPECT(result == 17);
}

void shared_read()
{
  stackable_ctx ctx;
  auto x         = ctx.token();
  const int root = ctx.get_head_offset();
  ctx.push();
  const int first = ctx.get_head_offset();
  x.validate_access(first, ctx, access_mode::read);
  ctx.set_head_offset(root);
  ctx.push();
  x.validate_access(ctx.get_head_offset(), ctx, access_mode::read);
  ctx.pop();

  // The sibling's completion is still pending on the shared freeze.
  ctx.set_head_offset(first);
  expect_rejected([&] {
    x.validate_access(first, ctx, access_mode::rw);
  });
  check_mode(x, root, access_mode::read);
  ctx.pop();
  ctx.finalize();
}

void declared_read_only()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  auto x         = ctx.token();
  auto alias     = x;
  alias.set_read_only();
  EXPECT(x.is_read_only());
  expect_rejected([&] {
    x.push(access_mode::rw);
  });
  expect_rejected([&] {
    x.validate_access(root, ctx, access_mode::write);
  });
  {
    auto outer       = ctx.graph_scope();
    const int parent = ctx.get_head_offset();
    auto inner       = ctx.graph_scope();
    const int child  = ctx.get_head_offset();
    // Reject the entire request before creating even the outer import.
    expect_rejected([&] {
      x.push(access_mode::write);
    });
    EXPECT(!x.get_ld(root).is_frozen().first);
    x.validate_access(child, ctx, access_mode::read);
    for (auto mode : {access_mode::write, access_mode::rw, access_mode::reduce, access_mode::reduce_no_init})
    {
      expect_rejected([&] {
        x.push(mode);
      });
      expect_rejected([&] {
        x.validate_access(child, ctx, mode);
      });
    }
    // A read imported under the declaration never opted into promotion.
    alias.set_read_only(false);
    expect_rejected([&] {
      x.push(access_mode::rw);
    });
    check_mode(x, root, access_mode::read);
    check_mode(x, parent, access_mode::read);
  }
  {
    auto scope = ctx.graph_scope();
    x.push(access_mode::write);
    check_mode(x, root, access_mode::write);
    x.set_read_only();
    expect_rejected([&] {
      alias.push(access_mode::rw);
    });
  }
  ctx.finalize();
}

void late_declarations()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  int value      = 7;
  int observed   = 0;
  auto x         = ctx.logical_data(make_slice(&value, 1));
  auto y         = ctx.logical_data(make_slice(&observed, 1));
  {
    auto outer       = ctx.graph_scope();
    const int parent = ctx.get_head_offset();
    x.validate_access(parent, ctx, access_mode::read);
    {
      auto inner      = ctx.graph_scope();
      const int child = ctx.get_head_offset();
      ctx.parallel_for(x.shape(), x.read(), y.write())->*[] __device__(size_t i, auto in, auto out) {
        out(i) = in(i);
      };
      x.set_read_only();
      expect_rejected([&] {
        x.push(access_mode::rw);
      });
      expect_rejected([&] {
        x.validate_access(child, ctx, access_mode::write);
      });
      check_mode(x, root, access_mode::read);
      check_mode(x, parent, access_mode::read);
    }
    x.set_read_only(false);
    x.push(access_mode::read);
    x.push(access_mode::read);
    expect_rejected([&] {
      x.push(access_mode::write);
    });
    auto middle       = ctx.graph_scope();
    const int skipped = ctx.get_head_offset();
    auto inner        = ctx.graph_scope();
    x.push(access_mode::read);
    expect_rejected([&] {
      x.validate_access(ctx.get_head_offset(), ctx, access_mode::rw);
    });
    check_mode(x, parent, access_mode::read);
    check_mode(x, skipped, access_mode::read);
  }
  // A scoped promise ends at pop. A new writable grant permits read tasks,
  // but cannot be retroactively declared read-only.
  {
    auto scope = ctx.graph_scope();
    ctx.parallel_for(x.shape(), x.rw())->*[] __device__(size_t i, auto inout) {
      inout(i)++;
    };
    x.validate_access(ctx.get_head_offset(), ctx, access_mode::read);
    expect_rejected([&] {
      x.push(access_mode::read);
    });
    check_mode(x, root, access_mode::rw);
  }
  ctx.finalize();
  EXPECT(observed == 7);
  EXPECT(value == 8);
}

void explicit_read_at_data_root()
{
  stackable_ctx ctx;
  int result = 0;
  auto y     = ctx.logical_data(make_slice(&result, 1));
  {
    auto scope = ctx.graph_scope();
    auto x     = ctx.logical_data_no_export(y.shape());
    ctx.parallel_for(x.shape(), x.write())->*[] __device__(size_t i, auto out) {
      out(i) = 7;
    };
    // This level owns x. There is no incoming grant to fix.
    x.push(access_mode::read);
    expect_rejected([&] {
      x.push(access_mode::write);
    });
    {
      auto child = ctx.graph_scope();
      expect_rejected([&] {
        x.validate_access(ctx.get_head_offset(), ctx, access_mode::rw);
      });
    }
    ctx.parallel_for(x.shape(), x.read(), y.write())->*[] __device__(size_t i, auto in, auto out) {
      out(i) = in(i);
    };
  }
  ctx.finalize();
  EXPECT(result == 7);
}

int main()
{
  declared_read_only();
  late_declarations();
  explicit_read_at_data_root();
  nested_promotion();
  descendant_write();
  fixed_ancestor();
  shared_read();
  rejected_sibling(false);
  rejected_sibling(true);
  rejected_promotion();
  reduction_after_read(false);
  reduction_after_read(true);
  accumulating_reduction_after_read();
}
