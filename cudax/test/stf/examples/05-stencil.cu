//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/slice.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cuda::experimental::stf;

static stream_ctx ctx;

/*
 * DATA BLOCKS
 *   | GHOSTS | DATA | GHOSTS |
 */
template <typename T>
class data_block
{
public:
  data_block(size_t beg, size_t end, size_t GHOST_SIZE)
      : beg(beg)
      , end(end)
      , block_size(end - beg)
      , ghost_size(GHOST_SIZE)
      , array(std::vector<T>(block_size + (2 * ghost_size)))
      , left_interface(std::vector<T>(ghost_size))
      , right_interface(std::vector<T>(ghost_size))
      , handle(ctx.logical_data(&array[0], block_size + (2 * ghost_size)))
      , left_handle(ctx.logical_data(&left_interface[0], ghost_size))
      , right_handle(ctx.logical_data(&right_interface[0], ghost_size))
  {}

  T check_sum()
  {
    T sum = 0.0;

    ctx.task(exec_place::host(), handle.read())->*[&](cudaStream_t stream, auto sn) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      const T* h_center = sn.data_handle();
      for (size_t offset = ghost_size; offset < ghost_size + block_size; offset++)
      {
        sum += h_center[offset];
      }
    };

    return sum;
  }

  size_t get_block_size() const
  {
    return block_size;
  }

  size_t get_ghost_size() const
  {
    return ghost_size;
  }

  int get_preferred_devid() const
  {
    return preferred_device;
  }

  void set_preferred_devid(int device)
  {
    preferred_device = device;
  }

  logical_data<slice<T>>& get_handle()
  {
    return handle;
  }

  logical_data<slice<T>>& get_left_handle()
  {
    return left_handle;
  }

  logical_data<slice<T>>& get_right_handle()
  {
    return right_handle;
  }

private:
  size_t beg;
  size_t end;
  size_t block_size;
  size_t ghost_size;
  int preferred_device = 0;

  std::vector<T> array;
  std::vector<T> left_interface;
  std::vector<T> right_interface;

  // HANDLE = whole data + boundaries
  logical_data<slice<T>> handle;
  // A piece of data to store the left part of the block
  logical_data<slice<T>> left_handle;
  // A piece of data to store the right part of the block
  logical_data<slice<T>> right_handle;
};

// array and array1 have a size of (cnt + 2*ghost_size)
template <typename T>
__global__ void stencil_kernel(size_t cnt, size_t ghost_size, T* array, const T* array1)
{
  for (size_t idx = threadIdx.x + (blockIdx.x * blockDim.x); idx < cnt; idx += blockDim.x * gridDim.x)
  {
    const size_t idx2 = idx + ghost_size;
    array[idx2]       = (0.9 * array1[idx2]) + (0.05 * array1[idx2 - 1]) + (0.05 * array1[idx2 + 1]);
  }
}

// bn1.array = bn.array
template <typename T>
void stencil(data_block<T>& bn, data_block<T>& bn1)
{
  const int dev = bn.get_preferred_devid();

  ctx.task(exec_place::device(dev), bn.get_handle().rw(), bn1.get_handle().read())
      ->*[&](cudaStream_t stream, auto sN, auto sN1) {
            stencil_kernel<T>
              <<<32, 64, 0, stream>>>(bn.get_block_size(), bn.get_ghost_size(), sN.data_handle(), sN1.data_handle());
          };
}

template <typename T>
__global__ void copy_kernel(size_t cnt, T* dst, const T* src)
{
  for (size_t idx = threadIdx.x + (blockIdx.x * blockDim.x); idx < cnt; idx += blockDim.x * gridDim.x)
  {
    dst[idx] = src[idx];
  }
}

template <typename T>
void copy_task(
  size_t cnt, logical_data<slice<T>>& dst, size_t offset_dst, logical_data<slice<T>>& src, size_t offset_src, int dev)
{
  ctx.task(exec_place::device(dev), dst.rw(), src.read())->*[&](cudaStream_t stream, auto dstS, auto srcS) {
    const int nblocks = (cnt > 64) ? 32 : 1;
    copy_kernel<T><<<nblocks, 64, 0, stream>>>(cnt, dstS.data_handle() + offset_dst, srcS.data_handle() + offset_src);
  };
}

template <typename T>
void update_inner_interfaces(data_block<T>& bn)
{
  // LEFT
  copy_task<T>(
    bn.get_ghost_size(), bn.get_left_handle(), 0, bn.get_handle(), bn.get_ghost_size(), bn.get_preferred_devid());

  // RIGHT
  copy_task<T>(
    bn.get_ghost_size(), bn.get_right_handle(), 0, bn.get_handle(), bn.get_block_size(), bn.get_preferred_devid());
}

// Copy left/right handles from neighbours to the array
template <typename T>
void update_outer_interfaces(data_block<T>& bn, data_block<T>& left, data_block<T>& right)
{
  // update_outer_interface_left
  copy_task<T>(bn.get_ghost_size(), bn.get_handle(), 0, left.get_right_handle(), 0, bn.get_preferred_devid());

  // update_outer_interface_right
  copy_task<T>(
    bn.get_ghost_size(),
    bn.get_handle(),
    bn.get_ghost_size() + bn.get_block_size(),
    right.get_left_handle(),
    0,
    bn.get_preferred_devid());
}

// bn1.array = bn.array
template <typename T>
void copy_array(data_block<T>& bn, data_block<T>& bn1)
{
  assert(bn.get_preferred_devid() == bn1.get_preferred_devid());
  copy_task<T>(
    bn.get_block_size() + (2 * bn.get_ghost_size()), bn1.get_handle(), 0, bn.get_handle(), 0, bn.get_preferred_devid());
}

int main(int argc, char** argv) // NOLINT(misc-const-correctness)
{
  int NITER         = 500;
  size_t NBLOCKS    = 4;
  size_t BLOCK_SIZE = 2048 * 1024;

  if (argc > 1)
  {
    NITER = ::std::stoi(argv[1]);
  }

  if (argc > 2)
  {
    NBLOCKS = ::std::stoi(argv[2]);
  }

  const size_t GHOST_SIZE = 1;

  size_t TOTAL_SIZE = NBLOCKS * BLOCK_SIZE;

  int ndevs;
  cuda_safe_call(cudaGetDeviceCount(&ndevs));

  // fprintf(stderr, "GOT %d devices\n", ndevs);

  double* U0 = new double[NBLOCKS * BLOCK_SIZE];
  for (size_t idx = 0; idx < NBLOCKS * BLOCK_SIZE; idx++)
  {
    U0[idx] = (idx == 0) ? 1.0 : 0.0;
  }

  std::vector<data_block<double>> Un;
  std::vector<data_block<double>> Un1;

  // Create blocks and allocates host data
  for (size_t b = 0; b < NBLOCKS; b++)
  {
    const size_t beg = b * BLOCK_SIZE;
    const size_t end = (b + 1) * BLOCK_SIZE;

    Un.emplace_back(beg, end, 1ull);
    Un1.emplace_back(beg, end, 1ull);
  }

  for (size_t b = 0; b < NBLOCKS; b++)
  {
    Un[b].set_preferred_devid(static_cast<int>(b % ndevs));
    Un1[b].set_preferred_devid(static_cast<int>(b % ndevs));
  }

  // Fill blocks with initial values. For the sake of simplicity, we are
  // using a synchronization primitive and host code, but this could have
  // been written asynchronously using host callbacks.
  for (size_t b = 0; b < NBLOCKS; b++)
  {
    size_t beg = b * BLOCK_SIZE;

    ctx.task(exec_place::host(), Un1[b].get_handle().rw())->*[&](cudaStream_t stream, auto sUn1) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      double* Un1_vals = sUn1.data_handle();

      for (size_t local_idx = 0; local_idx < BLOCK_SIZE; local_idx++)
      {
        Un1_vals[local_idx + GHOST_SIZE] = U0[(beg + local_idx + TOTAL_SIZE) % TOTAL_SIZE];
      }
    };
  }

  for (int iter = 0; iter < NITER; iter++)
  {
    for (size_t b = 0; b < NBLOCKS; b++)
    {
      // Update the internal copies of the left and right boundaries
      update_inner_interfaces(Un1[b]);
    }

    for (size_t b = 0; b < NBLOCKS; b++)
    {
      // Apply ghost cells from neighbours to put then in the "center" array
      update_outer_interfaces(Un1[b], Un1[(b - 1 + NBLOCKS) % NBLOCKS], Un1[(b + 1) % NBLOCKS]);
    }

    // UPDATE Un from Un1
    for (size_t b = 0; b < NBLOCKS; b++)
    {
      stencil(Un[b], Un1[b]);
    }

    for (size_t b = 0; b < NBLOCKS; b++)
    {
      // Save Un into Un1
      copy_array(Un[b], Un1[b]);
    }

// NOLINTNEXTLINE(readability-avoid-unconditional-preprocessor-if)
#if 0
    // We make sure that the total sum of elements remains constant
    if (iter % 250 == 0)
    {
      double check_sum = 0.0;
      for (size_t b = 0; b < NBLOCKS; b++)
      {
        check_sum += Un[b].check_sum();
      }

      // fprintf(stderr, "iter %d : CHECK SUM = %e\n", iter, check_sum);
    }
#endif
  }

  // In this stencil, the sum of the elements is supposed to be a constant
  double check_sum = 0.0;
  for (size_t b = 0; b < NBLOCKS; b++)
  {
    check_sum += Un[b].check_sum();
  }

  const double err = fabs(check_sum - 1.0);
  EXPECT(err < 0.0001);

  ctx.finalize();
}
