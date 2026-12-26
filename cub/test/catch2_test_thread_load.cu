// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/thread/thread_load.cuh>

#include <thrust/memory.h>

#include <cuda/std/cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

struct non_default_constructible
{
  int a;
  int b;

  __host__ __device__ explicit non_default_constructible(int value)
      : a(value)
      , b(-value)
  {}
};

template <cub::CacheLoadModifier Modifier, typename T>
__global__ void thread_load_kernel(const T* input, T* output)
{
  output[threadIdx.x] = cub::ThreadLoad<Modifier>(input + threadIdx.x);
}

using modifiers =
  c2h::enum_type_list<cub::CacheLoadModifier,
                      cub::LOAD_DEFAULT,
                      cub::LOAD_CA,
                      cub::LOAD_CG,
                      cub::LOAD_CS,
                      cub::LOAD_CV,
                      cub::LOAD_LDG,
                      cub::LOAD_VOLATILE>;

CUB_TEST("ThreadLoad works with non-default-constructible types", "[thread][load]", CUB_SMALL, modifiers)
{
  using T                 = non_default_constructible;
  constexpr auto modifier = c2h::get<0, TestType>::value;
  constexpr int num_items = 128;

  c2h::host_vector<T> h_input;
  for (int i = 0; i < num_items; i++)
  {
    h_input.push_back(T(i));
  }
  const c2h::device_vector<T> d_input(h_input);
  c2h::device_vector<T> d_output(num_items, T(0));

  thread_load_kernel<modifier>
    <<<1, num_items>>>(thrust::raw_pointer_cast(d_input.data()), thrust::raw_pointer_cast(d_output.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<T> h_output(d_output);
  for (int i = 0; i < num_items; i++)
  {
    REQUIRE(h_output[i].a == i);
    REQUIRE(h_output[i].b == -i);
  }
}

struct alignas(32) aligned_to_32_bytes
{
  int values[8];
};

// LOAD_LDG loads types aligned to 32 bytes with a single access on sm_100 and newer, and with two 16 byte accesses
// before
CUB_TEST("ThreadLoad loads types aligned to 32 bytes", "[thread][load]", CUB_SMALL, modifiers)
{
  using T                 = aligned_to_32_bytes;
  constexpr auto modifier = c2h::get<0, TestType>::value;
  constexpr int num_items = 128;

  c2h::host_vector<T> h_input(num_items);
  for (int i = 0; i < num_items; i++)
  {
    for (int j = 0; j < 8; j++)
    {
      h_input[i].values[j] = (8 * i) + j;
    }
  }
  const c2h::device_vector<T> d_input(h_input);
  c2h::device_vector<T> d_output(num_items);

  thread_load_kernel<modifier>
    <<<1, num_items>>>(thrust::raw_pointer_cast(d_input.data()), thrust::raw_pointer_cast(d_output.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<T> h_output(d_output);
  for (int i = 0; i < num_items; i++)
  {
    for (int j = 0; j < 8; j++)
    {
      REQUIRE(h_output[i].values[j] == (8 * i) + j);
    }
  }
}

// Records in its copy constructor whether the object it was copied from was misaligned
struct alignas(64) alignment_checking
{
  int values[16];
  bool copied_from_misaligned;

  alignment_checking() = default;

  __host__ __device__ alignment_checking(const alignment_checking& other)
      : copied_from_misaligned(reinterpret_cast<cuda::std::uintptr_t>(&other) % alignof(alignment_checking) != 0)
  {
    for (int i = 0; i < 16; i++)
    {
      values[i] = other.values[i];
    }
  }

  alignment_checking& operator=(const alignment_checking&) = default;
};

template <cub::CacheLoadModifier Modifier>
__global__ void thread_load_alignment_kernel(const alignment_checking* input, bool* copied_from_misaligned)
{
  copied_from_misaligned[threadIdx.x] = cub::ThreadLoad<Modifier>(input + threadIdx.x).copied_from_misaligned;
}

// ThreadLoad copies the loaded T out of an array of smaller words, which must be aligned like T. The copy constructor
// of alignment_checking takes the address of the words, so they live in local memory where the alignment is visible.
CUB_TEST("ThreadLoad copies over-aligned types from aligned storage", "[thread][load]", CUB_SMALL, modifiers)
{
  constexpr auto modifier = c2h::get<0, TestType>::value;
  constexpr int num_items = 128;

  const c2h::device_vector<alignment_checking> d_input(num_items);
  c2h::device_vector<bool> d_copied_from_misaligned(num_items, true);

  thread_load_alignment_kernel<modifier><<<1, num_items>>>(
    thrust::raw_pointer_cast(d_input.data()), thrust::raw_pointer_cast(d_copied_from_misaligned.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<bool> h_copied_from_misaligned(d_copied_from_misaligned);
  REQUIRE(h_copied_from_misaligned == c2h::host_vector<bool>(num_items, false));
}
