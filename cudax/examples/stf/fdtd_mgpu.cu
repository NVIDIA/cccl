//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief An example solving Maxwell equations in 3D using FDTD on multiple devices
 */

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace cuda::experimental::stf;

// FIXME : MSVC has trouble with box constructors
#if !_CCCL_COMPILER(MSVC)
void write_vtk_2D(const std::string& filename, slice<const double, 3> Ez, double dx, double dy, double /*unused*/)
{
  FILE* f = fopen(filename.c_str(), "w");

  const size_t pos_z = Ez.extent(2) / 2;
  const size_t nx    = Ez.extent(0);

  const size_t size = Ez.extent(0) * Ez.extent(1);

  fprintf(f, "# vtk DataFile Version 3.0\n");
  fprintf(f, "vtk output\n");
  fprintf(f, "ASCII\n");
  fprintf(f, "DATASET UNSTRUCTURED_GRID\n");
  fprintf(f, "POINTS %ld float\n", 4 * size);

  for (size_t y = 0; y < Ez.extent(1); y++)
  {
    for (size_t x = 0; x < Ez.extent(0); x++)
    {
      fprintf(f, "%lf %lf 0.0\n", dx * static_cast<double>(x + 0), dy * static_cast<double>(y + 0));
      fprintf(f, "%lf %lf 0.0\n", dx * static_cast<double>(x + 1), dy * static_cast<double>(y + 0));
      fprintf(f, "%lf %lf 0.0\n", dx * static_cast<double>(x + 1), dy * static_cast<double>(y + 1));
      fprintf(f, "%lf %lf 0.0\n", dx * static_cast<double>(x + 0), dy * static_cast<double>(y + 1));
    }
  }

  fprintf(f, "CELLS %ld %ld\n", size, 5 * size);

  size_t cell_id = 0;
  for (size_t y = 0; y < Ez.extent(1); y++)
  {
    for (size_t x = 0; x < Ez.extent(0); x++)
    {
      const size_t point_offset = cell_id * 4;
      fprintf(f,
              "4 %d %d %d %d\n",
              (int) (point_offset + 0),
              (int) (point_offset + 1),
              (int) (point_offset + 2),
              (int) (point_offset + 3));

      cell_id++;
    }
  }

  fprintf(f, "CELL_TYPES %ld\n", size);

  for (size_t ii = 0; ii < size; ii++)
  {
    fprintf(f, "5\n");
  }

  fprintf(f, "CELL_DATA %ld\n", size);
  fprintf(f, "SCALARS Ez double 1\n");
  fprintf(f, "LOOKUP_TABLE default\n");

  for (size_t y = 0; y < Ez.extent(1); y++)
  {
    for (size_t x = 0; x < Ez.extent(0); x++)
    {
      fprintf(f, "%lf\n", Ez(x, y, pos_z));
    }
  }

  fclose(f);
}

// Define the source function
__host__ __device__ double Source(double t, double x, [[maybe_unused]] double y, [[maybe_unused]] double z)
{
  constexpr double pi         = 3.14159265358979323846;
  constexpr double freq       = 1e9;
  constexpr double omega      = (2 * pi * freq);
  constexpr double wavelength = 3e8 / freq;
  constexpr double k          = 2 * pi / wavelength;
  return sin((k * x) - (omega * t));
}
#endif // !_CCCL_COMPILER(MSVC)

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) // NOLINT(misc-const-correctness)
{
#if !_CCCL_COMPILER(MSVC)
  context ctx;

  // Initialize the time loop
  size_t timesteps = 10;
  if (argc > 1)
  {
    timesteps = (size_t) ::std::stol(argv[1]);
  }

  // No output by default
  int output_freq = -1;
  if (argc > 2)
  {
    output_freq = ::std::stoi(argv[2]);
  }

  // Default value : grid of all devices
  exec_place where = exec_place::all_devices();

  if (argc > 3)
  {
    switch (::std::stoi(argv[3]))
    {
      case 0:
        where = exec_place::host();
        break;
      case 1:
        where = exec_place::current_device();
        break;
      case 2:
        where = exec_place::all_devices();
        break;
      case 3:
        where = exec_place::repeat(exec_place::current_device(), 8);
        break;
      default:
        fprintf(stderr, "Invalid exec place argument\n");
        abort();
    }

    fprintf(stderr, "Running on %s\n", where.to_string().c_str());
  }

  if (argc > 4)
  {
    const int use_graph = ::std::stoi(argv[4]);
    if (use_graph)
    {
      ctx = graph_ctx();
    }

    fprintf(stderr, "Use %s backend.\n", use_graph ? "graph" : "stream");
  }

  // Domain dimensions
  const size_t SIZE_X = 100;
  const size_t SIZE_Y = 100;
  const size_t SIZE_Z = 100;

  // Grid spacing
  const double DX = 0.01;
  const double DY = 0.01;
  const double DZ = 0.01;

  // Define the electric and magnetic fields
  auto data_shape = shape_of<slice<double, 3>>(SIZE_X, SIZE_Y, SIZE_Z);

  // One structured partition drives every task's decomposition AND the data
  // placement: dimension 2 blocked over the grid of devices (change the spec
  // entry to split any other dimension). Interior boxes below iterate each
  // place's owned coordinates restricted to the box, and uneven sizes are
  // handled by predication.
  auto part = make_partition(data_shape, partition_spec{whole, whole, blocked<0>}, where.get_dims());
  auto lEx  = ctx.logical_data(data_shape);
  auto lEy  = ctx.logical_data(data_shape);
  auto lEz  = ctx.logical_data(data_shape);
  auto lHx  = ctx.logical_data(data_shape);
  auto lHy  = ctx.logical_data(data_shape);
  auto lHz  = ctx.logical_data(data_shape);

  // Define the permittivity and permeability of the medium
  auto lepsilon = ctx.logical_data(data_shape);
  auto lmu      = ctx.logical_data(data_shape);

  const double EPSILON = 8.85e-12; // Permittivity of free space
  const double MU      = 1.256e-6; // Permeability of free space

  // CFL condition DT <= min(DX, DY, DZ) * sqrt(epsilon_max * mu_max)
  double DT = 0.25 * std::min({DX, DY, DZ}) * sqrt(EPSILON * MU);

  // Initialize E
  ctx.parallel_for(part, where, data_shape, lEx.write(), lEy.write(), lEz.write())
      ->*[] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Ex, auto Ey, auto Ez) {
            Ex(i, j, k) = 0.0;
            Ey(i, j, k) = 0.0;
            Ez(i, j, k) = 0.0;
          };

  // Initialize H
  ctx.parallel_for(part, where, data_shape, lHx.write(), lHy.write(), lHz.write())
      ->*[] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Hx, auto Hy, auto Hz) {
            Hx(i, j, k) = 0.0;
            Hy(i, j, k) = 0.0;
            Hz(i, j, k) = 0.0;
          };

  // Initialize permittivity and permeability fields
  ctx.parallel_for(part, where, data_shape, lepsilon.write(), lmu.write())
      ->*[=] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto epsilon, auto mu) {
            epsilon(i, j, k) = EPSILON;
            mu(i, j, k)      = MU;
          };

  // Set the source function at the center of the grid

  const size_t center_x = SIZE_X / 2;
  const size_t center_y = SIZE_Y / 2;
  const size_t center_z = SIZE_Z / 2;

  // Index shapes for the electric and magnetic fields
  box Es({1ul, SIZE_X - 1}, {1ul, SIZE_Y - 1}, {1ul, SIZE_Z - 1});
  box Hs({0ul, SIZE_X - 1}, {0ul, SIZE_Y - 1}, {0ul, SIZE_Z - 1});

  ctx.repeat(timesteps)->*[&](context repeat_ctx, size_t n) {
    // Update the electric fields

    // Update Ex
    repeat_ctx.parallel_for(part, where, Es, lEx.rw(), lHy.read(), lHz.read(), lepsilon.read())
        ->*[=] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Ex, auto Hy, auto Hz, auto epsilon) {
              Ex(i, j, k) =
                Ex(i, j, k)
                + ((DT / (epsilon(i, j, k) * DX)) * (Hz(i, j, k) - Hz(i, j - 1, k) - Hy(i, j, k) + Hy(i, j, k - 1)));
            };

    // Update Ey
    repeat_ctx.parallel_for(part, where, Es, lEy.rw(), lHx.read(), lHz.read(), lepsilon.read())
        ->*[=] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Ey, auto Hx, auto Hz, auto epsilon) {
              Ey(i, j, k) =
                Ey(i, j, k)
                + ((DT / (epsilon(i, j, k) * DY)) * (Hx(i, j, k) - Hx(i, j, k - 1) - Hz(i, j, k) + Hz(i - 1, j, k)));
            };

    // Update Ez and inject the point source in the same volumetric pass
    repeat_ctx.parallel_for(part, where, Es, lEz.rw(), lHx.read(), lHy.read(), lepsilon.read())
        ->*[=] _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Ez, auto Hx, auto Hy, auto epsilon) {
              Ez(i, j, k) =
                Ez(i, j, k)
                + ((DT / (epsilon(i, j, k) * DZ)) * (Hy(i, j, k) - Hy(i - 1, j, k) - Hx(i, j, k) + Hx(i, j - 1, k)));
              if (i == center_x && j == center_y && k == center_z)
              {
                Ez(i, j, k) += Source(
                  static_cast<double>(n) * DT,
                  static_cast<double>(i) * DX,
                  static_cast<double>(j) * DY,
                  static_cast<double>(k) * DZ);
              }
            };

    // Update the magnetic fields

    // Update Hx
    repeat_ctx.parallel_for(part, where, Hs, lHx.rw(), lEy.read(), lEz.read(), lmu.read())
        ->*[=]
      _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Hx, auto Ey, auto Ez, auto mu) {
        Hx(i, j, k) =
          Hx(i, j, k) - ((DT / (mu(i, j, k) * DY)) * (Ez(i, j + 1, k) - Ez(i, j, k) - Ey(i, j, k + 1) + Ey(i, j, k)));
      };

    // Update Hy
    repeat_ctx.parallel_for(part, where, Hs, lHy.rw(), lEx.read(), lEz.read(), lmu.read())
        ->*[=]
      _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Hy, auto Ex, auto Ez, auto mu) {
        Hy(i, j, k) =
          Hy(i, j, k) - ((DT / (mu(i, j, k) * DZ)) * (Ex(i, j, k + 1) - Ex(i, j, k) - Ez(i + 1, j, k) + Ez(i, j, k)));
      };

    // Update Hz
    repeat_ctx.parallel_for(part, where, Hs, lHz.rw(), lEx.read(), lEy.read(), lmu.read())
        ->*[=]
      _CCCL_DEVICE(size_t i, size_t j, size_t k, auto Hz, auto Ex, auto Ey, auto mu) {
        Hz(i, j, k) =
          Hz(i, j, k) - ((DT / (mu(i, j, k) * DX)) * (Ey(i + 1, j, k) - Ey(i, j, k) - Ex(i, j + 1, k) + Ex(i, j, k)));
      };

    if (output_freq > 0 && n % output_freq == 0)
    {
      repeat_ctx.host_launch(lEz.read())->*[=](auto Ez) {
        // Output the electric field at the center of the grid
        fprintf(stderr, "%ld\t%le\n", n, Ez(center_x, center_y, center_z));

        const std::string filename = "Ez" + std::to_string(n) + ".vtk";

        // Dump a 2D slice of Ez in VTK
        write_vtk_2D(filename, Ez, DX, DY, DZ);
      };
    }
  };

  ctx.finalize();
#endif // !_CCCL_COMPILER(MSVC)
}
