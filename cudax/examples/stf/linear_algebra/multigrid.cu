// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * @file
 * @brief Record a recursive multigrid V-cycle once and replay it with CUDASTF.
 *
 * Each level creates a coarse problem and hands it to a nested graph scope.
 * The coarsest solve can run on the CPU or GPU. In either case the parent
 * consumes its correction on the GPU without managing any transfers.
 */

#include <cuda/experimental/stf.cuh>

#include <cmath>
#include <cstddef>
#include <cstdio>

using namespace cuda::experimental::stf;

using grid = stackable_logical_data<slice<double>>;

inline constexpr size_t coarse_size = 7;

// Solve 2 u[i] - u[i-1] - u[i+1] = b[i] with zero boundary values.
// One weighted Jacobi sweep with weight 2/3 writes to a separate grid.
void smooth(stackable_ctx& ctx, grid u, grid b, grid result)
{
  ctx.parallel_for(u.shape(), u.read(), b.read(), result.write())->*[] __device__(size_t i, auto x, auto rhs, auto y) {
    const double left  = i == 0 ? 0.0 : x(i - 1);
    const double right = i + 1 == x.extent(0) ? 0.0 : x(i + 1);
    y(i)               = (x(i) + left + right + rhs(i)) / 3.0;
  };
}

// Apply the explicit inverse of the small tridiagonal matrix, one row per point.
void solve_coarsest(stackable_ctx& ctx, grid u, grid b, const exec_place& where)
{
  ctx.parallel_for(where, u.shape(), b.read(), u.write())
      ->*[] __host__ __device__(size_t i, slice<const double> rhs, slice<double> x) {
            double sum = 0.0;
            for (size_t j = 0; j < coarse_size; ++j)
            {
              const size_t lo = i < j ? i : j;
              const size_t hi = i < j ? j : i;
              sum += (lo + 1) * (coarse_size - hi) * rhs(j);
            }
            x(i) = sum / (coarse_size + 1);
          };
}

void v_cycle(stackable_ctx& ctx, grid u, grid b, const exec_place& coarse_place)
{
  const size_t n = u.shape().size();
  if (n == coarse_size)
  {
    solve_coarsest(ctx, u, b, coarse_place);
    return;
  }

  // The smoother's workspace stays in this scope. Only the coarse right-hand
  // side and correction are shared with the recursive call.
  auto tmp = ctx.logical_data_no_export(u.shape());
  const shape_of<slice<double>> coarse_shape(n / 2);
  auto coarse_rhs = ctx.logical_data(coarse_shape);
  auto correction = ctx.logical_data(coarse_shape);

  smooth(ctx, u, b, tmp);
  smooth(ctx, tmp, b, u);

  // Reuse the scratch grid for the residual.
  ctx.parallel_for(u.shape(), u.read(), b.read(), tmp.write())->*[] __device__(size_t i, auto x, auto rhs, auto r) {
    const double left  = i == 0 ? 0.0 : x(i - 1);
    const double right = i + 1 == x.extent(0) ? 0.0 : x(i + 1);
    r(i)               = rhs(i) - 2.0 * x(i) + left + right;
  };

  // Full weighting uses (1,2,1)/4. The coarse mesh spacing doubles, so
  // scaling the equation by the squared spacing cancels the factor 1/4.
  // Start the correction from zero on each visit to this level.
  ctx.parallel_for(coarse_shape, tmp.read(), coarse_rhs.write(), correction.write())
      ->*[] __device__(size_t j, auto r, auto rhs, auto e) {
            rhs(j) = r(2 * j) + 2.0 * r(2 * j + 1) + r(2 * j + 2);
            e(j)   = 0.0;
          };

  {
    const auto child = ctx.graph_scope();
    coarse_rhs.push(access_mode::read);
    correction.push(access_mode::rw);
    v_cycle(ctx, correction, coarse_rhs, coarse_place);
  }

  // The parent can now use the child's correction to update the fine grid.
  ctx.parallel_for(u.shape(), correction.read(), u.rw())->*[] __device__(size_t i, auto e, auto x) {
    const size_t j = i / 2;
    if (i % 2 == 1)
    {
      x(i) += e(j);
    }
    else
    {
      const double left  = j == 0 ? 0.0 : e(j - 1);
      const double right = j == e.extent(0) ? 0.0 : e(j);
      x(i) += 0.5 * (left + right);
    }
  };

  smooth(ctx, u, b, tmp);
  smooth(ctx, tmp, b, u);
}

void solve(const exec_place& coarse_place)
{
  // Six grids with 255, 127, 63, 31, 15 and 7 interior points.
  constexpr size_t n = (coarse_size + 1) * 32 - 1;
  constexpr double h = 1.0 / (n + 1);
  double solution[n] = {};
  double rhs[n];

  // -u'' = 6x on [0,1] has the solution x - x^3, also exact on the grid.
  for (size_t i = 0; i < n; ++i)
  {
    const double x = (i + 1) * h;
    rhs[i]         = 6.0 * x * h * h;
  }

  stackable_ctx ctx;
  auto u = ctx.logical_data(solution);
  auto b = ctx.logical_data(rhs);
  {
    stackable_ctx::launchable_graph_scope cycle(ctx);
    u.push(access_mode::rw);
    b.push(access_mode::read);
    v_cycle(ctx, u, b, coarse_place);

    // Each replay starts with the previous iterate. The correction grids
    // are cleared inside the graph on every pass.
    for (int pass = 0; pass < 8; ++pass)
    {
      cycle.launch();
    }
  }
  ctx.finalize();

  for (size_t i = 0; i < n; ++i)
  {
    const double x = (i + 1) * h;
    EXPECT(std::abs(solution[i] - (x - x * x * x)) < 1e-8);
  }
}

int main()
{
  solve(exec_place::current_device());
  solve(exec_place::host());
  std::printf("Multigrid converged with both GPU and CPU coarse solves.\n");
  return 0;
}
