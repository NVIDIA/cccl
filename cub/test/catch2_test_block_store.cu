// SPDX-FileCopyrightText: Copyright (c) 2011-2022, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/block/block_store.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/iterator/cache_modified_output_iterator.cuh>
#include <cub/thread/thread_store.cuh>
#include <cub/util_arch.cuh>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/memory.h>

#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <cstdint>
#include <ostream>
#include <type_traits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector_generators.h>

template <int ItemsPerThread, int ThreadsInBlock, cub::BlockStoreAlgorithm /* StoreAlgorithm */>
struct output_idx
{
  static __device__ int get(int item)
  {
    return (static_cast<int>(threadIdx.x) * ItemsPerThread) + item;
  }
};

template <int ItemsPerThread, int ThreadsInBlock>
struct output_idx<ItemsPerThread, ThreadsInBlock, cub::BlockStoreAlgorithm::BLOCK_STORE_STRIPED>
{
  static __device__ int get(int item)
  {
    return static_cast<int>(threadIdx.x) + (ThreadsInBlock * item);
  }
};

template <typename InputIteratorT,
          typename OutputIteratorT,
          int ItemsPerThread,
          int ThreadsInBlock,
          cub::BlockStoreAlgorithm StoreAlgorithm>
__global__ void kernel(std::integral_constant<bool, true>, InputIteratorT input, OutputIteratorT output, int num_items)
{
  using input_t       = cub::detail::it_value_t<InputIteratorT>;
  using block_store_t = cub::BlockStore<input_t, ThreadsInBlock, ItemsPerThread, StoreAlgorithm>;
  using storage_t     = typename block_store_t::TempStorage;

  __shared__ storage_t storage;
  block_store_t block_store(storage);

  input_t data[ItemsPerThread];

  for (int i = 0; i < ItemsPerThread; i++)
  {
    const int idx = output_idx<ItemsPerThread, ThreadsInBlock, StoreAlgorithm>::get(i);

    if (idx < num_items)
    {
      data[i] = input[idx];
    }
  }

  if (ItemsPerThread * ThreadsInBlock == num_items)
  {
    block_store.Store(output, data);
  }
  else
  {
    block_store.Store(output, data, num_items);
  }
}

template <typename InputIteratorT,
          typename OutputIteratorT,
          int ItemsPerThread,
          int ThreadsInBlock,
          cub::BlockStoreAlgorithm /* StoreAlgorithm */>
__global__ void kernel(std::integral_constant<bool, false>, InputIteratorT input, OutputIteratorT output, int num_items)
{
  for (int i = 0; i < ItemsPerThread; i++)
  {
    const int idx = output_idx<ItemsPerThread, ThreadsInBlock, cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT>::get(i);

    if (idx < num_items)
    {
      output[idx] = input[idx];
    }
  }
}

template <int ItemsPerThread,
          int ThreadsInBlock,
          cub::BlockStoreAlgorithm StoreAlgorithm,
          typename InputIteratorT,
          typename OutputIteratorT>
void block_store(InputIteratorT input, OutputIteratorT output, int num_items)
{
  using input_t                       = cub::detail::it_value_t<InputIteratorT>;
  using block_store_t                 = cub::BlockStore<input_t, ThreadsInBlock, ItemsPerThread, StoreAlgorithm>;
  using storage_t                     = typename block_store_t::TempStorage;
  constexpr bool sufficient_resources = sizeof(storage_t) <= cub::detail::max_smem_per_block;

  kernel<InputIteratorT, OutputIteratorT, ItemsPerThread, ThreadsInBlock, StoreAlgorithm>
    <<<1, ThreadsInBlock>>>(std::integral_constant<bool, sufficient_resources>{}, input, output, num_items);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

// %PARAM% IPT it 1:11

using types     = c2h::type_list<std::uint8_t, std::int32_t, std::int64_t>;
using vec_types = c2h::type_list<long2, double2>;

using even_threads_in_block = c2h::enum_type_list<int, 32, 128>;
using odd_threads_in_block  = c2h::enum_type_list<int, 15, 65>;
using a_block_size          = c2h::enum_type_list<int, 256>;

using items_per_thread = c2h::enum_type_list<int, IPT>;
using store_algorithm =
  c2h::enum_type_list<cub::BlockStoreAlgorithm,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_STRIPED,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_VECTORIZE,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_WARP_TRANSPOSE,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED>;

using odd_store_algorithm =
  c2h::enum_type_list<cub::BlockStoreAlgorithm,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_STRIPED,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_VECTORIZE,
                      cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE>;

template <class TestType>
struct params_t
{
  using type = typename c2h::get<0, TestType>;

  static constexpr int items_per_thread                     = c2h::get<1, TestType>::value;
  static constexpr int threads_in_block                     = c2h::get<2, TestType>::value;
  static constexpr int tile_size                            = items_per_thread * threads_in_block;
  static constexpr cub::BlockStoreAlgorithm store_algorithm = c2h::get<3, TestType>::value;
};

CUB_TEST("Block store works with even block sizes",
         "[store][block]",
         CUB_SMALL,
         types,
         items_per_thread,
         even_threads_in_block,
         store_algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_input(GENERATE_COPY(take(10, random(0, params::tile_size))));
  c2h::gen(C2H_SEED(10), d_input);

  c2h::device_vector<type> d_output(d_input.size());

  block_store<params::items_per_thread, params::threads_in_block, params::store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()),
    static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}

CUB_TEST("Block store works with even odd sizes",
         "[store][block]",
         CUB_SMALL,
         types,
         items_per_thread,
         odd_threads_in_block,
         odd_store_algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_input(GENERATE_COPY(take(10, random(0, params::tile_size))));
  c2h::gen(C2H_SEED(10), d_input);

  c2h::device_vector<type> d_output(d_input.size());

  block_store<params::items_per_thread, params::threads_in_block, params::store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()),
    static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}

// WAR bug in vec type handling in NVCC 12.0 + GCC 11.4 + C++20
#if !(_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0) && _CCCL_COMPILER(GCC, ==, 11, 4) && _CCCL_STD_VER == 2020)
CUB_TEST("Block store works with even vector types",
         "[store][block]",
         CUB_SMALL,
         vec_types,
         items_per_thread,
         a_block_size,
         store_algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_input(GENERATE_COPY(take(10, random(0, params::tile_size))));
  c2h::gen(C2H_SEED(10), d_input);

  c2h::device_vector<type> d_output(d_input.size());

  block_store<params::items_per_thread, params::threads_in_block, params::store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()),
    static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}
#endif // !(NVCC 12.0 and GCC 11.4 and C++20)

CUB_TEST("Block store works with custom types", "[store][block]", CUB_SMALL, items_per_thread, store_algorithm)
{
  using type                                                = c2h::custom_type_t<c2h::equal_comparable_t>;
  constexpr int items_per_thread                            = c2h::get<0, TestType>::value;
  constexpr int threads_in_block                            = 64;
  constexpr int tile_size                                   = items_per_thread * threads_in_block;
  static constexpr cub::BlockStoreAlgorithm store_algorithm = c2h::get<1, TestType>::value;

  c2h::device_vector<type> d_input(GENERATE_COPY(take(10, random(0, tile_size))));
  c2h::gen(C2H_SEED(10), d_input);

  c2h::device_vector<type> d_output(d_input.size());

  block_store<items_per_thread, threads_in_block, store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()),
    static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}

struct three_ints_t
{
  int a;
  int b;
  int c;

  __host__ __device__ friend bool operator==(const three_ints_t& l, const three_ints_t& r)
  {
    return l.a == r.a && l.b == r.b && l.c == r.c;
  }

  friend std::ostream& operator<<(std::ostream& os, const three_ints_t& v)
  {
    return os << "{" << v.a << ", " << v.b << ", " << v.c << "}";
  }
};
static_assert(sizeof(three_ints_t) == 12);

CUB_TEST("Block store works with 12-byte types", "[store][block]", CUB_SMALL, items_per_thread, store_algorithm)
{
  using type                                                = three_ints_t;
  constexpr int items_per_thread                            = c2h::get<0, TestType>::value;
  constexpr int threads_in_block                            = 64;
  constexpr int tile_size                                   = items_per_thread * threads_in_block;
  static constexpr cub::BlockStoreAlgorithm store_algorithm = c2h::get<1, TestType>::value;

  c2h::host_vector<type> h_input(GENERATE_COPY(take(10, random(0, tile_size))));
  for (int i = 0; i < static_cast<int>(h_input.size()); ++i)
  {
    h_input[i] = type{i, (3 * i) + 1, -i};
  }
  c2h::device_vector<type> d_input = h_input;
  c2h::device_vector<type> d_output(d_input.size());

  block_store<items_per_thread, threads_in_block, store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()),
    static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}

CUB_TEST("Block store works with caching iterators", "[store][block]", CUB_SMALL, items_per_thread, store_algorithm)
{
  using type                                                = int;
  constexpr int items_per_thread                            = c2h::get<0, TestType>::value;
  constexpr int threads_in_block                            = 64;
  constexpr int tile_size                                   = items_per_thread * threads_in_block;
  static constexpr cub::BlockStoreAlgorithm store_algorithm = c2h::get<1, TestType>::value;

  c2h::device_vector<type> d_input(GENERATE_COPY(take(10, random(0, tile_size))));
  c2h::gen(C2H_SEED(10), d_input);

  c2h::device_vector<type> d_output(d_input.size());
  const cub::CacheModifiedOutputIterator<cub::CacheStoreModifier::STORE_DEFAULT, type> out(
    thrust::raw_pointer_cast(d_output.data()));

  block_store<items_per_thread, threads_in_block, store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()), out, static_cast<int>(d_input.size()));

  REQUIRE(d_input == d_output);
}

#if IPT == 1
CUB_TEST("Vectorized block store with different alignment cases",
         "[store][block]",
         CUB_SMALL,
         c2h::enum_type_list<int, 1, 4, 7>)
{
  using type                     = int;
  constexpr int items_per_thread = c2h::get<0, TestType>::value;
  ;
  constexpr int threads_in_block                            = 64;
  constexpr int tile_size                                   = items_per_thread * threads_in_block;
  static constexpr cub::BlockStoreAlgorithm store_algorithm = cub::BlockStoreAlgorithm::BLOCK_STORE_VECTORIZE;
  const int offset_for_elements                             = GENERATE_COPY(0, 1, 2, 3, 4);

  c2h::device_vector<type> d_input(tile_size);
  c2h::gen(C2H_SEED(2), d_input);

  CAPTURE(offset_for_elements, tile_size);
  c2h::device_vector<type> d_input_ref(tile_size + offset_for_elements);
  thrust::copy_n(d_input.begin(), tile_size, d_input_ref.begin() + offset_for_elements);
  thrust::fill_n(d_input_ref.begin(), offset_for_elements, 0);

  c2h::device_vector<type> d_output(d_input.size() + offset_for_elements);
  thrust::fill_n(d_output.begin(), offset_for_elements, 0);

  block_store<items_per_thread, threads_in_block, store_algorithm>(
    thrust::raw_pointer_cast(d_input.data()),
    thrust::raw_pointer_cast(d_output.data()) + offset_for_elements,
    static_cast<int>(d_input.size()));

  REQUIRE(d_input_ref == d_output);
}

constexpr int vectorized_items_per_thread = 4;
constexpr int vectorized_threads_in_block = 64;
constexpr int vectorized_tile_size        = vectorized_items_per_thread * vectorized_threads_in_block;

template <typename T, typename OutputIteratorT>
__global__ void vectorized_full_tile_store_kernel(const int* input, OutputIteratorT output)
{
  // construct each item from an int, so T need not be default constructible
  const int* thread_input = input + (threadIdx.x * vectorized_items_per_thread);
  T data[vectorized_items_per_thread] = {T(thread_input[0]), T(thread_input[1]), T(thread_input[2]), T(thread_input[3])};
  cub::BlockStore<T, vectorized_threads_in_block, vectorized_items_per_thread, cub::BLOCK_STORE_VECTORIZE>().Store(
    output, data);
}

template <typename T, typename OutputIteratorT>
void vectorized_full_tile_store(const c2h::device_vector<int>& d_input, OutputIteratorT output)
{
  vectorized_full_tile_store_kernel<T>
    <<<1, vectorized_threads_in_block>>>(thrust::raw_pointer_cast(d_input.data()), output);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

CUB_TEST_CASE("Vectorized block store converts to outputs of a different value type", "[store][block]", CUB_SMALL)
{
  c2h::device_vector<int> d_input(vectorized_tile_size);
  c2h::gen(C2H_SEED(1), d_input);
  c2h::device_vector<long long> d_output(vectorized_tile_size, thrust::no_init);
  long long* output = thrust::raw_pointer_cast(d_output.data());

  SECTION("pointer")
  {
    vectorized_full_tile_store<int>(d_input, output);
  }
  SECTION("contiguous iterator")
  {
    vectorized_full_tile_store<int>(d_input, cuda::std::span<long long>(output, vectorized_tile_size).begin());
  }

  REQUIRE(c2h::device_vector<long long>(d_input.begin(), d_input.end()) == d_output);
}

struct non_default_constructible
{
  int value;

  __host__ __device__ explicit non_default_constructible(int value)
      : value(value)
  {}
};

CUB_TEST_CASE("Vectorized block store works with non-default-constructible types", "[store][block]", CUB_SMALL)
{
  using T = non_default_constructible;

  c2h::device_vector<int> d_input(vectorized_tile_size);
  c2h::gen(C2H_SEED(1), d_input);
  c2h::device_vector<T> d_output(vectorized_tile_size, T(0));
  T* output = thrust::raw_pointer_cast(d_output.data());

  SECTION("pointer")
  {
    vectorized_full_tile_store<T>(d_input, output);
  }
  SECTION("contiguous iterator")
  {
    vectorized_full_tile_store<T>(d_input, cuda::std::span<T>(output, vectorized_tile_size).begin());
  }

  const c2h::host_vector<int> h_input(d_input);
  const c2h::host_vector<T> h_output(d_output);
  for (int i = 0; i < vectorized_tile_size; i++)
  {
    REQUIRE(h_output[i].value == h_input[i]);
  }
}

template <cub::BlockStoreAlgorithm Algorithm, int BlockThreads, typename T>
__global__ void single_item_transpose_store_kernel(const T* d_in, T* d_out_full, T* d_out_guarded, int valid_items)
{
  using block_store_t = cub::BlockStore<T, BlockThreads, 1, Algorithm>;
  static_assert(::cuda::std::is_same_v<typename block_store_t::TempStorage, cub::Uninitialized<cub::NullType>>);
  __shared__ typename block_store_t::TempStorage temp_storage;

  T items[1] = {d_in[threadIdx.x]};
  block_store_t(temp_storage).Store(d_out_full, items);
  block_store_t(temp_storage).Store(d_out_guarded, items, valid_items);
}

template <cub::BlockStoreAlgorithm Algorithm>
void test_single_item_transpose_store()
{
  constexpr int block_threads = 128;
  constexpr int valid_items   = 73;
  constexpr int sentinel      = -1;

  c2h::device_vector<int> d_in(block_threads);
  c2h::gen(C2H_SEED(1), d_in);

  c2h::device_vector<int> d_out_full(block_threads, sentinel);
  c2h::device_vector<int> d_out_guarded(block_threads, sentinel);

  single_item_transpose_store_kernel<Algorithm, block_threads, int><<<1, block_threads>>>(
    thrust::raw_pointer_cast(d_in.data()),
    thrust::raw_pointer_cast(d_out_full.data()),
    thrust::raw_pointer_cast(d_out_guarded.data()),
    valid_items);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  REQUIRE(d_out_full == d_in);

  c2h::host_vector<int> expected_partial = d_in;
  for (int i = valid_items; i < block_threads; ++i)
  {
    expected_partial[i] = sentinel;
  }
  const c2h::device_vector<int> d_expected_partial = expected_partial;
  REQUIRE(d_out_guarded == d_expected_partial);
}

CUB_TEST_CASE("BlockStore uses NullType TempStorage when ItemsPerThread is 1", "[store][block]", CUB_SMALL)
{
  using null_storage_t = cub::Uninitialized<cub::NullType>;

  STATIC_REQUIRE(
    ::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_DIRECT>::TempStorage, null_storage_t>);
  STATIC_REQUIRE(::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_STRIPED>::TempStorage,
                                        null_storage_t>);
  STATIC_REQUIRE(::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_VECTORIZE>::TempStorage,
                                        null_storage_t>);
  STATIC_REQUIRE(::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_TRANSPOSE>::TempStorage,
                                        null_storage_t>);
  STATIC_REQUIRE(
    ::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_WARP_TRANSPOSE>::TempStorage,
                           null_storage_t>);
  STATIC_REQUIRE(
    ::cuda::std::is_same_v<typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED>::TempStorage,
                           null_storage_t>);
  STATIC_REQUIRE(sizeof(typename cub::BlockStore<int, 128, 1, cub::BLOCK_STORE_WARP_TRANSPOSE>::TempStorage)
                 == sizeof(null_storage_t));
  STATIC_REQUIRE(
    sizeof(typename cub::BlockStore<double, 64, 1, cub::BLOCK_STORE_TRANSPOSE>::TempStorage) == sizeof(null_storage_t));
  STATIC_REQUIRE(
    sizeof(typename cub::BlockStore<int, 128, 2, cub::BLOCK_STORE_TRANSPOSE>::TempStorage) > sizeof(null_storage_t));
  STATIC_REQUIRE(sizeof(typename cub::BlockStore<int, 128, 2, cub::BLOCK_STORE_WARP_TRANSPOSE>::TempStorage)
                 > sizeof(null_storage_t));
  STATIC_REQUIRE(sizeof(typename cub::BlockStore<int, 128, 2, cub::BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED>::TempStorage)
                 > sizeof(null_storage_t));

  test_single_item_transpose_store<cub::BLOCK_STORE_TRANSPOSE>();
  test_single_item_transpose_store<cub::BLOCK_STORE_WARP_TRANSPOSE>();
  test_single_item_transpose_store<cub::BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED>();
}
#endif
