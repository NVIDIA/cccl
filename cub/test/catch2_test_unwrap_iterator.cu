// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/iterator/cache_modified_input_iterator.cuh>

#include <thrust/functional.h>
#include <thrust/iterator/detail/tagged_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_input_output_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/pointer.h>
#include <thrust/zip_function.h>

#include <cuda/__container/heterogeneous_iterator.h>
#include <cuda/cmath>
#include <cuda/iterator>
#include <cuda/std/__iterator/bounded_iter.h>
#include <cuda/std/array>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "cub_test_macros.h"

template <typename T, typename Array>
__device__ void load_array(const T* ptr, Array& regs)
{
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int k = 0; k < static_cast<int>(regs.size()); ++k)
  {
    regs[k] = ptr[k];
  }
}

template <typename Ptrs, typename Regs, cuda::std::size_t... Is>
__device__ void load_to_registers(const Ptrs& ptrs, Regs& regs, cuda::std::index_sequence<Is...>)
{
  (load_array(cuda::std::get<Is>(ptrs), cuda::std::get<Is>(regs)), ...);
}

template <typename... Arrays, cuda::std::size_t... Is>
__device__ auto data_pointers(cuda::std::tuple<Arrays...>& regs, cuda::std::index_sequence<Is...>)
{
  return cuda::std::tuple<typename Arrays::value_type*...>{cuda::std::get<Is>(regs).data()...};
}

template <int ItemsPerThread, typename... Ts>
__device__ auto make_registers(const cuda::std::tuple<Ts*...>&)
{
  return cuda::std::tuple<cuda::std::array<cuda::std::remove_const_t<Ts>, ItemsPerThread>...>{};
}

// Each thread loads ItemsPerThread consecutive items twice: once directly through the iterator, and once by loading the
// iterator's raw pointers into registers and reading through the iterator rebound onto these registers.
template <int ItemsPerThread, typename It>
__global__ void load_kernel(It it, int num_threads)
{
  using value_t = cuda::std::iter_value_t<It>;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= num_threads)
  {
    return;
  }

  const It thread_it = it + tid * ItemsPerThread;

  // load directly through the iterator
  value_t direct_items[ItemsPerThread];
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      direct_items[i] = thread_it[i];
    }
  }

  // load through the rebound iterator
  value_t rebound_items[ItemsPerThread];
  {
    // load the raw pointers' data into registers and rebind the iterator onto them
    const auto ptrs        = cuda::__unwrap_iterator_adaptor(thread_it);
    constexpr auto indices = cuda::std::make_index_sequence<cuda::std::tuple_size_v<decltype(ptrs)>>{};
    auto regs              = make_registers<ItemsPerThread>(ptrs);
    load_to_registers(ptrs, regs, indices);
    It rebound_it = thread_it;
    cuda::__rebind_iterator_adaptor(rebound_it, data_pointers(regs, indices));

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      rebound_items[i] = rebound_it[i];
    }
  }

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    REQUIRE(direct_items[i] == rebound_items[i]);
  }
}

// Returns a distinct shared memory buffer of N elements of type T for each Index
template <typename T, int N, cuda::std::size_t Index>
__device__ T* shared_buffer()
{
  __shared__ T buffer[N];
  return buffer;
}

template <int N, typename... Ts, cuda::std::size_t... Is>
__device__ auto make_shared_buffers(const cuda::std::tuple<Ts*...>&, cuda::std::index_sequence<Is...>)
{
  return cuda::std::tuple<cuda::std::remove_const_t<Ts>*...>{shared_buffer<cuda::std::remove_const_t<Ts>, N, Is>()...};
}

template <int N, typename Ptrs, typename Buffers, cuda::std::size_t... Is>
__device__ void load_to_shared(const Ptrs& ptrs, const Buffers& buffers, cuda::std::index_sequence<Is...>)
{
  (
    [&] {
      for (int i = static_cast<int>(threadIdx.x); i < N; i += static_cast<int>(blockDim.x))
      {
        cuda::std::get<Is>(buffers)[i] = cuda::std::get<Is>(ptrs)[i];
      }
    }(),
    ...);
}

// Each block loads a tile of BlockThreads * ItemsPerThread consecutive items, and each thread reads its ItemsPerThread
// items of the tile twice: once directly through the iterator, and once through the block's iterator rebound onto
// shared memory, into which the block copied the data behind the iterator's raw pointers.
template <int BlockThreads, int ItemsPerThread, typename It>
__global__ void load_shared_kernel(It it)
{
  using value_t            = cuda::std::iter_value_t<It>;
  constexpr int tile_items = BlockThreads * ItemsPerThread;
  const It block_it        = it + static_cast<int>(blockIdx.x) * tile_items;
  const int thread_offset  = static_cast<int>(threadIdx.x) * ItemsPerThread;

  // load directly through the iterator
  value_t direct_items[ItemsPerThread];
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      direct_items[i] = block_it[thread_offset + i];
    }
  }

  // load through the rebound iterator
  value_t rebound_items[ItemsPerThread];
  {
    // load the raw pointers' data into shared memory and rebind the iterator onto it
    const auto ptrs        = cuda::__unwrap_iterator_adaptor(block_it);
    constexpr auto indices = cuda::std::make_index_sequence<cuda::std::tuple_size_v<decltype(ptrs)>>{};
    const auto buffers     = make_shared_buffers<tile_items>(ptrs, indices);
    load_to_shared<tile_items>(ptrs, buffers, indices);
    __syncthreads();
    It rebound_it = block_it;
    cuda::__rebind_iterator_adaptor(rebound_it, buffers);

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      rebound_items[i] = rebound_it[thread_offset + i];
    }
  }

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    REQUIRE(direct_items[i] == rebound_items[i]);
  }
}

constexpr int block_threads = 128;
constexpr int num_threads   = 3 * block_threads + 5;
constexpr int max_items     = num_threads * 7;

template <int ItemsPerThread, typename It>
void check_rebind(It it)
{
  load_kernel<ItemsPerThread><<<cuda::ceil_div(num_threads, block_threads), block_threads>>>(it, num_threads);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  // only launch full tiles
  load_shared_kernel<block_threads, ItemsPerThread><<<num_threads / block_threads, block_threads>>>(it);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

template <typename It>
void check_rebind(It it)
{
  check_rebind<1>(it);
  check_rebind<4>(it);
  check_rebind<7>(it);
}

template <typename Ptrs, typename Regs, cuda::std::size_t... Is>
__device__ void require_equal(const Ptrs& ptrs, const Regs& regs, cuda::std::index_sequence<Is...>)
{
  (
    [&] {
      for (int i = 0; i < static_cast<int>(cuda::std::get<Is>(regs).size()); ++i)
      {
        REQUIRE(cuda::std::get<Is>(regs)[i] == cuda::std::get<Is>(ptrs)[i]);
      }
    }(),
    ...);
}

// Each thread stores ItemsPerThread consecutive items twice: once directly through the iterator, and once through the
// iterator rebound onto registers. The registers must then hold the same values as the iterator's raw pointers.
template <int ItemsPerThread, typename It, typename Gen>
__global__ void store_kernel(It it, Gen gen, int num_threads)
{
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= num_threads)
  {
    return;
  }

  const It thread_it = it + tid * ItemsPerThread;

  // store directly through the iterator
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    thread_it[i] = gen(tid * ItemsPerThread + i);
  }

  // rebind the iterator onto registers
  const auto ptrs        = cuda::__unwrap_iterator_adaptor(thread_it);
  constexpr auto indices = cuda::std::make_index_sequence<cuda::std::tuple_size_v<decltype(ptrs)>>{};
  auto regs              = make_registers<ItemsPerThread>(ptrs);
  It rebound_it          = thread_it;
  cuda::__rebind_iterator_adaptor(rebound_it, data_pointers(regs, indices));

  // store through the rebound iterator
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    rebound_it[i] = gen(tid * ItemsPerThread + i);
  }

  require_equal(ptrs, regs, indices);
}

template <int ItemsPerThread, typename It, typename Gen>
void check_store(It it, Gen gen)
{
  store_kernel<ItemsPerThread><<<cuda::ceil_div(num_threads, block_threads), block_threads>>>(it, gen, num_threads);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

template <typename It, typename Gen = cuda::std::identity>
void check_store(It it, Gen gen = {})
{
  check_store<1>(it, gen);
  check_store<4>(it, gen);
  check_store<7>(it, gen);
}

// Rebinding onto other pointers on the host must produce an iterator of the same type that unwraps to these pointers.
template <typename It, typename... Ts>
void check_round_trip(It it, cuda::std::tuple<Ts*...> new_ptrs)
{
  STATIC_REQUIRE(cuda::std::tuple_size_v<cuda::__unwrapped_iterator_t<It>> == sizeof...(Ts));
  It rebound = it;
  cuda::__rebind_iterator_adaptor(rebound, new_ptrs);
  CHECK(cuda::__unwrap_iterator_adaptor(rebound) == cuda::__unwrapped_iterator_t<It>{new_ptrs});
}

template <typename T>
c2h::device_vector<T> make_sequence(int size = max_items)
{
  c2h::device_vector<T> v(size);
  thrust::sequence(v.begin(), v.end(), T{1});
  return v;
}

CUB_TEST("rebinding handles contiguous iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>();
  int other[1]{};

  int* ptr = thrust::raw_pointer_cast(ints.data());
  CHECK(cuda::__unwrap_iterator_adaptor(ptr) == cuda::std::tuple<int*>{ptr});
  check_round_trip(ptr, cuda::std::tuple<int*>{other});
  check_rebind(ptr);

  const int* cptr = ptr;
  check_round_trip(cptr, cuda::std::tuple<int*>{other});
  check_rebind(cptr);

  CHECK(cuda::__unwrap_iterator_adaptor(ints.begin()) == cuda::std::tuple<int*>{ptr});
  check_round_trip(ints.begin(), cuda::std::tuple<int*>{other});
  check_rebind(ints.begin());

  check_round_trip(ints.cbegin(), cuda::std::tuple<int*>{other});
  check_rebind(ints.cbegin());
}

CUB_TEST("rebinding rebuilds all CCCL contiguous iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>();
  int* ptr  = thrust::raw_pointer_cast(ints.data());
  int other[1]{};
  const auto other_ptrs = cuda::std::tuple<int*>{other};

  const auto span = cuda::std::span<int>{ptr, max_items};
  check_round_trip(span.begin(), other_ptrs);
  check_rebind(span.begin());
  check_round_trip(cuda::std::span<const int>{span}.begin(), other_ptrs);
  check_rebind(cuda::std::span<const int>{span}.begin());

  // the bounds move along with the pointer
  const auto bounded = cuda::std::__make_bounded_iter(ptr, ptr, ptr + max_items);
  check_round_trip(bounded, other_ptrs);
  check_rebind(bounded);

  check_round_trip(thrust::device_ptr<int>{ptr}, other_ptrs);
  check_rebind(thrust::device_ptr<int>{ptr});

  check_round_trip(thrust::cuda::pointer<int>{ptr}, other_ptrs);
  check_rebind(thrust::cuda::pointer<int>{ptr});

  using tagged_t = thrust::detail::tagged_iterator<int*, thrust::cuda::tag>;
  check_round_trip(tagged_t{ptr}, other_ptrs);
  check_rebind(tagged_t{ptr});

  using heterogeneous_t = cuda::heterogeneous_iterator<int, cuda::mr::device_accessible>;
  check_round_trip(heterogeneous_t{ptr}, other_ptrs);
  check_rebind(heterogeneous_t{ptr});

  c2h::host_vector<int> host_ints(1);
  check_round_trip(host_ints.begin(), other_ptrs);
  check_round_trip(host_ints.cbegin(), other_ptrs);
}

CUB_TEST("rebinding keeps opaque iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>(max_items * 3);
  int* ptr  = thrust::raw_pointer_cast(ints.data());

  check_round_trip(cuda::counting_iterator<int>{42}, cuda::std::tuple<>{});
  check_rebind(cuda::counting_iterator<int>{42});

  check_round_trip(cuda::constant_iterator<int>{42}, cuda::std::tuple<>{});
  check_rebind(cuda::constant_iterator<int>{42});

  // strided iterators are not contiguous
  check_round_trip(cuda::strided_iterator{ptr, 3}, cuda::std::tuple<>{});
  check_rebind(cuda::strided_iterator{ptr, 3});

  // reverse iterators hold a pointer, but traverse the storage backwards
  const auto reverse_it = cuda::std::reverse_iterator{ptr + max_items};
  check_round_trip(reverse_it, cuda::std::tuple<>{});
  check_rebind(reverse_it);
  STATIC_REQUIRE(
    cuda::std::tuple_size_v<
      cuda::__unwrapped_iterator_t<thrust::detail::tagged_iterator<decltype(reverse_it), thrust::cuda::tag>>>
    == 0);

  // the cache modifier would be applied to the rebound pointer, so the iterator must not be unwrapped
  STATIC_REQUIRE(
    cuda::std::tuple_size_v<cuda::__unwrapped_iterator_t<cub::CacheModifiedInputIterator<cub::LOAD_CG, int>>> == 0);
}

CUB_TEST("rebinding handles transform iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>();
  int* ptr  = thrust::raw_pointer_cast(ints.data());
  int other[1]{};

  const auto cuda_it = cuda::transform_iterator{ptr, thrust::square<>{}};
  CHECK(cuda::__unwrap_iterator_adaptor(cuda_it) == cuda::std::tuple<int*>{ptr});
  check_round_trip(cuda_it, cuda::std::tuple<int*>{other});
  check_rebind(cuda_it);

  const auto thrust_it = thrust::make_transform_iterator(ints.cbegin(), cuda::std::negate<>{});
  check_round_trip(thrust_it, cuda::std::tuple<int*>{other});
  check_rebind(thrust_it);

  // transform of an opaque iterator
  const auto counting_it = cuda::transform_iterator{cuda::counting_iterator<int>{3}, thrust::square<>{}};
  check_round_trip(counting_it, cuda::std::tuple<>{});
  check_rebind(counting_it);
}

CUB_TEST("rebinding only rebinds the index of permutation iterators", "[util][iterator]", CUB_SMALL)
{
  auto values  = make_sequence<float>();
  auto indices = make_sequence<int>();
  thrust::sequence(indices.begin(), indices.end(), max_items - 1, -1); // reversed

  float* values_ptr = thrust::raw_pointer_cast(values.data());
  int* indices_ptr  = thrust::raw_pointer_cast(indices.data());
  int other[1]{};

  const auto it = cuda::permutation_iterator{values_ptr, indices_ptr};
  CHECK(cuda::__unwrap_iterator_adaptor(it) == cuda::std::tuple<int*>{indices_ptr});
  check_round_trip(it, cuda::std::tuple<int*>{other});
  check_rebind(it);
}

CUB_TEST("rebinding handles nested zip iterators", "[util][iterator]", CUB_SMALL)
{
  auto floats = make_sequence<float>();
  auto ints   = make_sequence<int>();
  auto longs  = make_sequence<long>();

  const float* floats_ptr = thrust::raw_pointer_cast(floats.data());
  int* ints_ptr           = thrust::raw_pointer_cast(ints.data());
  long* longs_ptr         = thrust::raw_pointer_cast(longs.data());
  float other_floats[1]{};
  int other_ints[1]{};
  long other_longs[1]{};

  // zip(transform(float*), zip(int*, counting), constant, thrust::transform(device_vector<long>::iterator))
  const auto it = cuda::zip_iterator{
    cuda::transform_iterator{floats_ptr, thrust::square<>{}},
    cuda::zip_iterator{ints_ptr, cuda::counting_iterator<int>{7}},
    cuda::constant_iterator<short>{3},
    thrust::make_transform_iterator(longs.begin(), cuda::std::negate<>{})};

  // pointers are extracted depth first
  CHECK(cuda::__unwrap_iterator_adaptor(it)
        == cuda::std::tuple<const float*, int*, long*>{floats_ptr, ints_ptr, longs_ptr});
  check_round_trip(it, cuda::std::tuple<float*, int*, long*>{other_floats, other_ints, other_longs});
  check_rebind(it);
}

CUB_TEST("rebinding handles zip transform iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints    = make_sequence<int>(max_items * 2);
  auto doubles = make_sequence<double>();

  int* ints_ptr       = thrust::raw_pointer_cast(ints.data());
  double* doubles_ptr = thrust::raw_pointer_cast(doubles.data());
  int other_ints[1]{};
  double other_doubles[1]{};

  using namespace thrust::placeholders;
  const auto it = cuda::zip_transform_iterator{
    _1 + 10.0 * _2,
    cuda::zip_transform_iterator{cuda::std::plus<>{}, ints_ptr, cuda::strided_iterator{ints_ptr, 2}},
    doubles_ptr};
  CHECK(cuda::__unwrap_iterator_adaptor(it) == cuda::std::tuple<int*, double*>{ints_ptr, doubles_ptr});
  check_round_trip(it, cuda::std::tuple<int*, double*>{other_ints, other_doubles});
  check_rebind(it);
}

CUB_TEST("rebinding handles thrust zip iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints    = make_sequence<int>();
  auto doubles = make_sequence<double>();
  int other_ints[1]{};
  double other_doubles[1]{};

  const auto it = thrust::make_zip_iterator(
    cuda::transform_iterator{thrust::raw_pointer_cast(ints.data()), thrust::square<>{}},
    doubles.cbegin(),
    cuda::counting_iterator<int>{0});
  check_round_trip(it, cuda::std::tuple<int*, double*>{other_ints, other_doubles});
  check_rebind(it);
}

CUB_TEST("rebinding handles a deep mix of cuda and thrust iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints      = make_sequence<int>();
  auto indices   = make_sequence<int>();
  auto floats    = make_sequence<float>();
  auto doubles   = make_sequence<double>();
  auto longs     = make_sequence<long>(max_items * 2);
  auto shorts    = make_sequence<short>();
  auto uchars    = make_sequence<unsigned char>();
  auto unsigneds = make_sequence<unsigned>();
  thrust::sequence(indices.begin(), indices.end(), max_items - 1, -1); // reversed

  int* ints_ptr             = thrust::raw_pointer_cast(ints.data());
  const int* indices_ptr    = thrust::raw_pointer_cast(indices.data());
  const double* doubles_ptr = thrust::raw_pointer_cast(doubles.data());
  short* shorts_ptr         = thrust::raw_pointer_cast(shorts.data());
  unsigned char* uchars_ptr = thrust::raw_pointer_cast(uchars.data());
  unsigned* unsigneds_ptr   = thrust::raw_pointer_cast(unsigneds.data());

  // thrust::zip(
  //   cuda::zip(
  //     cuda::transform(thrust::zip(device_vector<int>::iterator, counting), cuda::zip_function(plus)),
  //     constant,
  //     thrust::transform(cuda::permutation(float*, device_vector<int>::const_iterator), negate)),
  //   cuda::zip_transform(_1 + _2 * _3,
  //     cuda::transform(cuda::zip(device_vector<double>::const_iterator, constant), thrust::zip_function(multiplies)),
  //     strided(long*),
  //     thrust::transform(short*, thrust::square)),
  //   counting,
  //   thrust::transform(
  //     cuda::zip(unsigned char*,
  //               counting,
  //               cuda::transform(cuda::zip(constant, device_vector<unsigned>::iterator),
  //               cuda::zip_function(multiplies))),
  //     thrust::zip_function(_1 * _2 - _3)))
  using namespace thrust::placeholders;
  const auto a = cuda::zip_iterator{
    cuda::transform_iterator{thrust::make_zip_iterator(ints.begin(), cuda::counting_iterator<int>{5}),
                             cuda::zip_function{cuda::std::plus<>{}}},
    cuda::constant_iterator<char>{'x'},
    thrust::make_transform_iterator(
      cuda::permutation_iterator{thrust::raw_pointer_cast(floats.data()), indices.cbegin()}, cuda::std::negate<>{})};
  const auto b = cuda::zip_transform_iterator{
    _1 + _2 * _3,
    cuda::transform_iterator{cuda::zip_iterator{doubles.cbegin(), cuda::constant_iterator<int>{2}},
                             thrust::make_zip_function(cuda::std::multiplies<>{})},
    cuda::strided_iterator{thrust::raw_pointer_cast(longs.data()), 2},
    thrust::make_transform_iterator(shorts_ptr, thrust::square<>{})};
  const auto c = cuda::counting_iterator<long long>{100};
  const auto d = thrust::make_transform_iterator(
    cuda::zip_iterator{
      uchars_ptr,
      cuda::counting_iterator<int>{-3},
      cuda::transform_iterator{cuda::zip_iterator{cuda::constant_iterator<float>{1.5f}, unsigneds.begin()},
                               cuda::zip_function{cuda::std::multiplies<>{}}}},
    thrust::make_zip_function(_1 * _2 - _3));
  const auto it = thrust::make_zip_iterator(a, b, c, d);

  using ptrs_t = cuda::std::tuple<int*, const int*, const double*, short*, unsigned char*, unsigned*>;
  CHECK(cuda::__unwrap_iterator_adaptor(it)
        == ptrs_t{ints_ptr, indices_ptr, doubles_ptr, shorts_ptr, uchars_ptr, unsigneds_ptr});

  int other_ints[1]{};
  double other_doubles[1]{};
  short other_shorts[1]{};
  unsigned char other_uchars[1]{};
  unsigned other_unsigneds[1]{};
  check_round_trip(it,
                   cuda::std::tuple<int*, int*, double*, short*, unsigned char*, unsigned*>{
                     other_ints, other_ints, other_doubles, other_shorts, other_uchars, other_unsigneds});
  check_rebind(it);
}

CUB_TEST("rebinding keeps move and counted iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>();
  int* ptr  = thrust::raw_pointer_cast(ints.data());

  // move and counted iterators do not support rebinding, so they are kept as they are
  const auto move_it = cuda::std::move_iterator{ptr};
  check_round_trip(move_it, cuda::std::tuple<>{});
  check_rebind(move_it);

  // counted iterators over a pointer are contiguous storage, but cannot be rebuilt from a pointer
  const auto counted_it = cuda::std::counted_iterator{ptr, max_items};
  check_round_trip(counted_it, cuda::std::tuple<>{});
  check_rebind(counted_it);
}

CUB_TEST("rebinding only rebinds the index of thrust permutation iterators", "[util][iterator]", CUB_SMALL)
{
  auto values  = make_sequence<float>();
  auto indices = make_sequence<int>();
  thrust::sequence(indices.begin(), indices.end(), max_items - 1, -1); // reversed
  int other[1]{};

  const auto it = thrust::make_permutation_iterator(values.cbegin(), indices.cbegin());
  CHECK(cuda::__unwrap_iterator_adaptor(it) == cuda::std::tuple<const int*>{thrust::raw_pointer_cast(indices.data())});
  check_round_trip(it, cuda::std::tuple<int*>{other});
  check_rebind(it);
}

CUB_TEST("rebinding handles output iterators", "[util][iterator]", CUB_SMALL)
{
  auto ints = make_sequence<int>();
  auto more = make_sequence<int>();
  int* ptr  = thrust::raw_pointer_cast(ints.data());
  int other[1]{};
  const auto other_ptrs = cuda::std::tuple<int*>{other};

  check_store(ptr);
  check_store(ints.begin());

  using namespace thrust::placeholders;
  const auto cuda_it = cuda::transform_output_iterator{ptr, cuda::std::negate<>{}};
  check_round_trip(cuda_it, other_ptrs);
  check_store(cuda_it);

  const auto thrust_it = thrust::make_transform_output_iterator(ints.begin(), _1 * 3);
  check_round_trip(thrust_it, other_ptrs);
  check_store(thrust_it);

  // transform input output iterators can be read and written
  const auto cuda_io_it = cuda::transform_input_output_iterator{ptr, thrust::square<>{}, _1 + 7};
  check_round_trip(cuda_io_it, other_ptrs);
  check_rebind(cuda_io_it);
  check_store(cuda_io_it);

  const auto thrust_io_it =
    thrust::make_transform_input_output_iterator(ints.begin(), cuda::std::negate<>{}, thrust::square<>{});
  check_round_trip(thrust_io_it, other_ptrs);
  check_rebind(thrust_io_it);
  check_store(thrust_io_it);

  // nested output iterators
  const auto nested_it = cuda::transform_output_iterator{
    thrust::make_transform_output_iterator(cuda::transform_output_iterator{ptr, _1 - 1}, thrust::square<>{}),
    cuda::std::negate<>{}};
  check_round_trip(nested_it, other_ptrs);
  check_store(nested_it);
}
