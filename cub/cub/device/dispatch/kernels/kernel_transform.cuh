// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/iket_support.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/type_size.cuh>
#include <cub/device/dispatch/tuning/tuning_transform.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <thrust/detail/raw_reference_cast.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cuda/__async_copy>
#include <cuda/__cmath/pow2.h>
#include <cuda/__cmath/round_up.h>
#include <cuda/__functional/always_true_false.h>
#include <cuda/__iterator/contiguous_iterator_adaptor.h>
#include <cuda/__memcpy_async/elect_one.h>
#include <cuda/__memory/aligned_ptr.h>
#include <cuda/__memory/uninitialized.h>
#include <cuda/__ptx/instructions/elect_sync.h>
#include <cuda/__ptx/instructions/mbarrier_arrive.h>
#include <cuda/__ptx/instructions/mbarrier_expect_tx.h>
#include <cuda/__ptx/instructions/mbarrier_init.h>
#include <cuda/__ptx/instructions/mbarrier_wait.h>
#include <cuda/__ptx/instructions/prefetch.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cccl/ptx_isa.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__cstring/memcpy.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__memory/construct_at.h>
#include <cuda/std/__memory/is_sufficiently_aligned.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__tuple_dir/apply.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__type_traits/always_false.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivial.h>
#include <cuda/std/__type_traits/is_volatile.h>
#include <cuda/std/__type_traits/remove_pointer.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>

#include <nv/target>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes") // __visibility__ attribute ignored
_CCCL_DIAG_SUPPRESS_NVHPC(attribute_requires_external_linkage)
// cudafe++ makes device-only functions with a deduced return type return void when compiling for host, which causes
// host compilers to warn about applying [[nodiscard]] to a function that returns void.
_CCCL_DIAG_SUPPRESS_NVHPC(nodiscard_doesnt_apply)
#if _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)
_CCCL_DIAG_SUPPRESS_CLANG("-Wignored-attributes")
#endif // _CCCL_CUDA_COMPILER(NVCC, <, 13, 0)

CUB_NAMESPACE_BEGIN

namespace detail::transform
{
_CCCL_IKET_CREATE_PUSH_POP_RANGE(Load);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(BarrierSetup);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(BulkCopy);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ExpectTx);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(SyncAndBarrierWait);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ProcessAndStore);

// Iterators that are contiguous or can be unwrapped to a pointer are prefetched or loaded in vectors from their
// underlying memory. Loaded elements are then read through the original iterator, rebound onto the loaded registers.
// Unwrapping and rebinding are no-ops for pointers.
template <typename It>
inline constexpr bool is_contiguous_or_can_unwrap =
  THRUST_NS_QUALIFIER::is_contiguous_iterator_v<It> || ::cuda::__iter_can_unwrap<It>;

template <typename It>
using contiguous_or_unwrapped_value_t = ::cuda::std::
  conditional_t<is_contiguous_or_can_unwrap<It>, it_value_t<::cuda::__unwrapped_iterator_t<It>>, it_value_t<It>>;

// Prefetches (at least on Hopper) a 128 byte cache line. Prefetching out-of-bounds addresses has no side effects
// TODO(bgruber): there is also the cp.async.bulk.prefetch instruction available on Hopper. May improve perf a tiny bit
// as we need to create less instructions to prefetch the same amount of data.
template <typename T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void prefetch(const T* addr)
{
#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(NV_PROVIDES_SM_90, (::cuda::ptx::prefetch_L1_32B(addr); return;))
#endif // __cccl_ptx_isa >= 940
  ::cuda::ptx::prefetch_L2(addr);
}

template <int BlockDim, int PrefetchStride, typename It>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void prefetch_tile([[maybe_unused]] It begin, [[maybe_unused]] int items)
{
  if constexpr (is_contiguous_or_can_unwrap<It>)
  {
    // we cannot prefetch volatile memory, since prefetch takes a pointer to non-volatile
    if constexpr (!::cuda::std::is_volatile_v<::cuda::std::remove_pointer_t<::cuda::__unwrapped_iterator_t<It>>>)
    {
      const int items_bytes = items * sizeof(contiguous_or_unwrapped_value_t<It>);

      // prefetch does not stall and unrolling just generates a lot of unnecessary computations and predicate handling
      _CCCL_PRAGMA_NOUNROLL()
      for (int offset = threadIdx.x * PrefetchStride; offset < items_bytes; offset += BlockDim * PrefetchStride)
      {
        _CUB::detail::transform::prefetch(
          reinterpret_cast<const char*>(::cuda::__unwrap_iterator_adaptor(begin)) + offset);
      }
    }
  }
}

// TODO(bgruber): I would love if we could make _CCCL_PRAGMA_UNROLL(UnrollFactor) portably accept some sentinel value
// that would disable the pragma and leave it to the compiler to choose whether to unroll or not. nvcc supports
// _CCCL_PRAGMA_UNROLL(-1), but issues a warning though. Trying to suppress this warning inside the _CCCL_PRAGMA_UNROLL
// macro kills MSVC. Also clang in CUDA mode does not support a non-positive unroll factor.
template <int UnrollFactor, typename F>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void unrolled_for(int count, F&& body)
{
  static_assert(UnrollFactor >= 0,
                "unroll_factor must be zero (ignore unroll hint) or positive (unroll with the given factor)");
  if constexpr (UnrollFactor > 0)
  {
    _CCCL_PRAGMA_UNROLL(UnrollFactor)
    for (int i = 0; i < count; ++i)
    {
      body(i);
    }
  }
  else
  {
    for (int i = 0; i < count; ++i)
    {
      body(i);
    }
  }
}

template <int ThreadsPerBlock,
          int UnrollFactor,
          typename FullTile,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... RandomAccessIteratorIn>
_CCCL_DEVICE_API void prefetch_process_tile(
  FullTile full_tile,
  int& num_elem_per_thread,
  const int& valid_items,
  Predicate& pred,
  F& f,
  RandomAccessIteratorOut& out,
  RandomAccessIteratorIn... ins)
{
  _CUB::detail::transform::unrolled_for<UnrollFactor>(num_elem_per_thread, [&](int j) {
    const int idx = (j * ThreadsPerBlock) + threadIdx.x;
    if (full_tile || idx < valid_items)
    {
      if (pred(THRUST_NS_QUALIFIER::raw_reference_cast(ins[idx])...))
      {
        // we have to unwrap Thrust's proxy references here for backward compatibility (try zip_iterator.cu test)
        out[idx] = f(THRUST_NS_QUALIFIER::raw_reference_cast(ins[idx])...);
      }
    }
  });
}

// This kernel guarantees that objects passed as arguments to the user-provided transformation function f reside in
// global memory. No intermediate copies are taken. If the parameter type of f is a reference, taking the address of the
// parameter yields a global memory address.
template <int ThreadsPerBlock,
          int PrefetchByteStride,
          int UnrollFactor,
          typename Offset,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... RandomAccessIteratorIn>
_CCCL_DEVICE_API void transform_kernel_prefetch(
  Offset num_items,
  int num_elem_per_thread,
  Predicate pred,
  F f,
  RandomAccessIteratorOut out,
  RandomAccessIteratorIn... ins)
{
  const int tile_size   = ThreadsPerBlock * num_elem_per_thread;
  const Offset offset   = static_cast<Offset>(blockIdx.x) * tile_size;
  const int valid_items = static_cast<int>((::cuda::std::min) (num_items - offset, static_cast<Offset>(tile_size)));

  // move index and iterator domain to the block/thread index, to reduce arithmetic in the loops below
  {
    (..., (void) (ins += offset));
    out += offset;
  }

  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  (..., _CUB::detail::transform::prefetch_tile<ThreadsPerBlock, PrefetchByteStride>(ins, valid_items));

  if (tile_size == valid_items)
  {
    _CUB::detail::transform::prefetch_process_tile<ThreadsPerBlock, UnrollFactor>(
      ::cuda::std::true_type{}, num_elem_per_thread, valid_items, pred, f, out, ins...);
  }
  else
  {
    _CUB::detail::transform::prefetch_process_tile<ThreadsPerBlock, UnrollFactor>(
      ::cuda::std::false_type{}, num_elem_per_thread, valid_items, pred, f, out, ins...);
  }

  // benchmarking showed that triggering at the end is 1% better than right after prefetching
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
}

#if _CCCL_CTK_BELOW(13, 0)
struct alignas(32) aligned32_t
{
  longlong4 data;
};
#endif // _CCCL_CTK_BELOW(13, 0)

template <int Bytes>
_CCCL_HOST_DEVICE_API _CCCL_CONSTEVAL auto load_store_type()
{
  static_assert(::cuda::is_power_of_two(Bytes));
  if constexpr (Bytes == 1)
  {
    return ::cuda::std::int8_t{};
  }
  else if constexpr (Bytes == 2)
  {
    return ::cuda::std::int16_t{};
  }
  else if constexpr (Bytes == 4)
  {
    return ::cuda::std::int32_t{};
  }
  else if constexpr (Bytes == 8)
  {
    return ::cuda::std::int64_t{};
  }
  else if constexpr (Bytes == 16)
  {
    static_assert(alignof(int4) == 16);
    return int4{};
  }
  else if constexpr (Bytes == 32)
  {
#if _CCCL_CTK_BELOW(13, 0)
    static_assert(alignof(aligned32_t) == 32);
    return aligned32_t{};
#else // ^^^ _CCCL_CTK_BELOW(13, 0) ^^^ / vvv _CCCL_CTK_AT_LEAST(13, 0) vvv
    return longlong4_32a{};
#endif // _CCCL_CTK_AT_LEAST(13, 0)
  }
  else
  {
    return ::cuda::std::array<int, Bytes / sizeof(int)>{};
  }
}

template <typename It, typename T>
[[nodiscard]] _CCCL_DEVICE_API auto rebind_to_ptr([[maybe_unused]] It it, T* ptr)
{
  if constexpr (::cuda::__iter_can_unwrap<It>)
  {
    ::cuda::__rebind_iterator_adaptor(it, ptr);
    return it;
  }
  else
  {
    return static_cast<const T*>(ptr);
  }
}

template <int ThreadsPerBlock, int VecSize, int LoadStoreCount, typename It, typename Input>
_CCCL_DEVICE_API void vectorized_load_tile(It in, Input& input)
{
  using value_t = contiguous_or_unwrapped_value_t<It>;
  if constexpr (is_contiguous_or_can_unwrap<It>)
  {
    // TODO(bgruber): we could add a max_load_store_size to the policy to avoid huge load types and huge alignment
    // requirements
    using load_t   = decltype(_CUB::detail::transform::load_store_type<sizeof(value_t) * VecSize>());
    auto in_vec    = reinterpret_cast<const load_t*>(::cuda::__unwrap_iterator_adaptor(in)) + threadIdx.x;
    auto input_vec = reinterpret_cast<load_t*>(input.data());
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < LoadStoreCount; ++i)
    {
      input_vec[i] = in_vec[i * ThreadsPerBlock];
    }
  }
  else
  {
    in += threadIdx.x * VecSize; // NOLINT(bugprone-misplaced-widening-cast)
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < LoadStoreCount; ++i)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int j = 0; j < VecSize; ++j)
      {
        // NOLINTNEXTLINE(bugprone-misplaced-widening-cast)
        input[(i * VecSize) + j] = in[(i * VecSize * ThreadsPerBlock) + j];
      }
    }
  }
}

template <int ThreadsPerBlock, int ItemsPerThread, int VecSize, typename... RandomAccessIteratorsIn>
struct vectorized_tile
{
  // The input arrays are parameters, since a pack of local variables cannot be declared
  template <typename F, typename OutputArray, typename... Inputs>
  _CCCL_DEVICE_API static void
  load_and_transform(F& f, OutputArray& output, RandomAccessIteratorsIn&... ins, Inputs... inputs)
  {
    [[maybe_unused]] constexpr int load_store_count = ItemsPerThread / VecSize;

    // load inputs
    _CCCL_PDL_GRID_DEPENDENCY_SYNC();
    (_CUB::detail::transform::vectorized_load_tile<ThreadsPerBlock, VecSize, load_store_count>(ins, inputs), ...);

    // Benchmarks showed up to 38% slowdown on H200 (some improvements as well), so omitted. See #5249 for details.
    // _CCCL_PDL_TRIGGER_NEXT_LAUNCH();

    // process
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      output[i] =
        f(THRUST_NS_QUALIFIER::raw_reference_cast(_CUB::detail::transform::rebind_to_ptr(ins, inputs.data())[i])...);
    }
  }
};

// TODO(bgruber): In C++20, we should just pass TransformPolicy by value.
template <int ThreadsPerBlock,
          int ItemsPerThread,
          int VecSize,
          int PrefetchByteStride,
          int PrefetchUnrollFactor,
          typename Offset,
          typename F,
          typename RandomAccessIteratorOut,
          typename... RandomAccessIteratorsIn>
_CCCL_DEVICE_API void transform_kernel_vectorized(
  Offset num_items,
  int num_elem_per_thread_prefetch,
  bool can_vectorize,
  F f,
  RandomAccessIteratorOut out,
  RandomAccessIteratorsIn... ins)
{
  // constexpr int ThreadsPerBlock    = Policy.vectorized.ThreadsPerBlock;
  // constexpr int ItemsPerThread = Policy.vectorized.ItemsPerThread;
  // constexpr int VecSize         = Policy.vectorized.VecSize;
  _CCCL_ASSERT(!can_vectorize || (ItemsPerThread == num_elem_per_thread_prefetch), "");
  constexpr int tile_size = ThreadsPerBlock * ItemsPerThread;
  const Offset offset     = static_cast<Offset>(blockIdx.x) * tile_size;
  const int valid_items   = static_cast<int>((::cuda::std::min) (num_items - offset, static_cast<Offset>(tile_size)));

  // if we cannot vectorize or don't have a full tile, fall back to prefetch kernel
  if (!can_vectorize || valid_items != tile_size)
  {
    _CUB::detail::transform::transform_kernel_prefetch<ThreadsPerBlock, PrefetchByteStride, PrefetchUnrollFactor>(
      num_items,
      num_elem_per_thread_prefetch,
      ::cuda::always_true{},
      ::cuda::std::move(f),
      ::cuda::std::move(out),
      ins...);
    return;
  }

  // move index and iterator domain to the block/thread index, to reduce arithmetic in the loops below
  {
    (..., (void) (ins += offset));
    out += offset;
  }

  // An output iterator that unwraps to a pointer (e.g. a transform_output_iterator over a pointer) is written through
  // into registers of the unwrapped type, which are then stored in vectors.
  constexpr bool unwrap_output = ::cuda::__iter_can_unwrap<RandomAccessIteratorOut>;
  using output_t               = contiguous_or_unwrapped_value_t<RandomAccessIteratorOut>;
  using result_t = ::cuda::std::decay_t<::cuda::std::invoke_result_t<F, const it_value_t<RandomAccessIteratorsIn>&...>>;
  constexpr int load_store_count = ItemsPerThread / VecSize;
  static_assert(ItemsPerThread % VecSize == 0, "The items per thread must be a multiple of the vector size");

  constexpr bool can_vectorize_store =
    is_contiguous_or_can_unwrap<RandomAccessIteratorOut> && ::cuda::is_trivially_copyable_v<output_t>;

  // if we can vectorize, we convert f's return type to the output type right away, so we can reinterpret later
  constexpr bool convert_results        = can_vectorize_store && !unwrap_output;
  using output_array_t                  = ::cuda::std::conditional_t<convert_results, output_t, result_t>;
  constexpr auto output_array_alignment = convert_results ? sizeof(output_t) * VecSize : alignof(result_t);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  ::cuda::__uninitialized<output_array_t[ItemsPerThread], output_array_alignment> output;

  _CUB::detail::transform::vectorized_tile<ThreadsPerBlock, ItemsPerThread, VecSize, RandomAccessIteratorsIn...>::
    load_and_transform(
      f,
      output,
      ins...,
      ::cuda::__uninitialized<contiguous_or_unwrapped_value_t<RandomAccessIteratorsIn>[ItemsPerThread],
                              sizeof(contiguous_or_unwrapped_value_t<RandomAccessIteratorsIn>) * VecSize>{}...);

  // write output
  if constexpr (can_vectorize_store && unwrap_output)
  {
    // vector path through an output iterator adaptor
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    ::cuda::__uninitialized<output_t[ItemsPerThread], sizeof(output_t) * VecSize> unwrapped_output;
    auto rebound_out = out;
    ::cuda::__rebind_iterator_adaptor(rebound_out, unwrapped_output.data());
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      rebound_out[i] = output[i];
    }

    using store_t   = decltype(_CUB::detail::transform::load_store_type<sizeof(output_t) * VecSize>());
    auto output_vec = reinterpret_cast<const store_t*>(unwrapped_output.data());
    auto out_vec    = reinterpret_cast<store_t*>(::cuda::__unwrap_iterator_adaptor(out)) + threadIdx.x;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < load_store_count; ++i)
    {
      out_vec[i * ThreadsPerBlock] = output_vec[i];
    }
  }
  else if constexpr (can_vectorize_store)
  {
    // vector path
    using store_t   = decltype(_CUB::detail::transform::load_store_type<sizeof(output_t) * VecSize>());
    auto output_vec = reinterpret_cast<const store_t*>(output.data());
    auto out_vec    = reinterpret_cast<store_t*>(out) + threadIdx.x;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < load_store_count; ++i)
    {
      out_vec[i * ThreadsPerBlock] = output_vec[i];
    }
  }
  else
  {
    // serial path
    out += threadIdx.x * VecSize; // NOLINT(bugprone-misplaced-widening-cast)
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < load_store_count; ++i)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int j = 0; j < VecSize; ++j)
      {
        // NOLINTNEXTLINE(bugprone-misplaced-widening-cast)
        out[(i * VecSize * ThreadsPerBlock) + j] = output[(i * VecSize) + j];
      }
    }
  }
}

// Implementation notes on memcpy_async and UBLKCP kernels regarding copy alignment and padding
//
// For performance considerations of memcpy_async:
// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#asynchronous-data-copies
//
// We basically have to align the base pointer to 16 bytes, and copy a multiple of 16 bytes. To achieve this, when we
// copy a tile of data from an input buffer, we round down the pointer to the start of the tile to the next lower
// address that is a multiple of 16 bytes. This introduces head padding. We also round up the total number of bytes to
// copy (including head padding) to a multiple of 16 bytes, which introduces tail padding. For the bulk copy kernel, we
// should align to 128 bytes instead of 16 on Hopper.
//
// However, padding memory copies like that may access the input buffer out-of-bounds. Here are some thoughts:
// * According to the CUDA Best Practices guide
// (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#a-sequential-but-misaligned-access-pattern), "Memory
// allocated through the CUDA Runtime API, such as via cudaMalloc(), is guaranteed to be aligned to at least 256 bytes."
// * Memory protection is usually done on memory page level, which is even larger than 256 bytes for CUDA and 4KiB on
// Intel x86 and 4KiB+ ARM. Front and tail padding thus never leaves the memory page of the input buffer.
// * This should count for device memory, but also for device accessible memory living on the host.
// * The base pointer alignment and size rounding also never leaves the size of a cache line.
//
// Copying larger data blocks with head and tail padding should thus be legal. Nevertheless, an out-of-bounds read is
// still technically undefined behavior in C++. Also, compute-sanitizer flags at least such reads after the end of a
// buffer. Therefore, we lean on the safer side and protect against out of bounds reads at the beginning and end.

// A note on size and alignment: The size of a type is at least as large as its alignment. We rely on this fact in some
// conditions.
// This is guaranteed by the C++ standard, and follows from the definition of arrays: the difference between neighboring
// array element addresses is sizeof element type and each array element needs to fulfill the alignment requirement of
// the element type.

template <int ThreadsPerBlock>
_CCCL_DEVICE_API void memcpy_async_aligned(void* dst, const void* src, unsigned bytes_to_copy)
{
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(src), "");
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(dst), "");
  _CCCL_ASSERT(bytes_to_copy % ldgsts_size_and_align == 0, "");

  // allowing unrolling generates a LOT more instructions and is usually slower (confirmed by benchmark)
  _CCCL_PRAGMA_NOUNROLL()
  for (unsigned offset = threadIdx.x * ldgsts_size_and_align; offset < bytes_to_copy;
       offset += ThreadsPerBlock * ldgsts_size_and_align)
  {
    asm volatile(
      "cp.async.cg.shared.global [%0], [%1], %2, %3;"
      :
      : "r"(static_cast<uint32_t>(::__cvta_generic_to_shared(static_cast<char*>(dst) + offset))),
        "l"(static_cast<const char*>(src) + offset),
        "n"(ldgsts_size_and_align),
        "n"(ldgsts_size_and_align)
      : "memory");
    // same as: __pipeline_memcpy_async(static_cast<char*>(dst) + offset, static_cast<const char*>(src) + offset,
    //                                  ldgsts_size_and_align);
  }

  asm volatile("cp.async.commit_group;"); // same as: __pipeline_commit();
}

template <int ThreadsPerBlock>
_CCCL_DEVICE_API void
memcpy_async_maybe_unaligned(void* dst, const void* src, unsigned bytes_to_copy, unsigned head_padding)
{
  // early exiting if (head_padding == 0 && bytes_to_copy % ldgsts_size_and_align == 0) does not yield a benefit

  const char* src_ptr = static_cast<const char*>(src);
  char* dst_ptr       = static_cast<char*>(dst);

  // handle tiny copies to simplify head/tail bytes computations below
  if (bytes_to_copy < ldgsts_size_and_align)
  {
    if (threadIdx.x < bytes_to_copy)
    {
      dst_ptr[threadIdx.x] = src_ptr[threadIdx.x];
    }
    return;
  }

  const unsigned head_bytes = (ldgsts_size_and_align - head_padding) % ldgsts_size_and_align;
  const unsigned tail_bytes = (bytes_to_copy - head_bytes) % ldgsts_size_and_align;

  // pipeline the async copies before loading the head and tail elements
  _CCCL_ASSERT(bytes_to_copy >= (head_bytes + tail_bytes), "");
  const unsigned aligned_bytes_to_copy = bytes_to_copy - head_bytes - tail_bytes;
  if (aligned_bytes_to_copy > 0)
  {
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(dst_ptr + head_bytes), "");
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(src_ptr + head_bytes), "");
    _CCCL_ASSERT(aligned_bytes_to_copy % ldgsts_size_and_align == 0, "");
    _CUB::detail::transform::memcpy_async_aligned<ThreadsPerBlock>(
      dst_ptr + head_bytes, src_ptr + head_bytes, aligned_bytes_to_copy);
  }

  // TODO(bgruber): ahendriksen suggested to copy elements instead of bytes, but it generates about 20 instructions more
  // ahendriksen: we perform both loads first and then both writes. this reduces the total latency
  char head_byte;
  char tail_byte;
  if (threadIdx.x < head_bytes)
  {
    head_byte = src_ptr[threadIdx.x];
  }
  if (threadIdx.x < tail_bytes)
  {
    tail_byte = src_ptr[bytes_to_copy - tail_bytes + threadIdx.x];
  }
  if (threadIdx.x < head_bytes)
  {
    dst_ptr[threadIdx.x] = head_byte;
  }
  if (threadIdx.x < tail_bytes)
  {
    dst_ptr[bytes_to_copy - tail_bytes + threadIdx.x] = tail_byte;
  }
}

// Turning this function into a lambda will make nvcc generate it once for each iterator instead of for each distinct
// value type (which may be less).
template <int ThreadsPerBlock, typename AlignedPtr, typename Offset>
_CCCL_DEVICE_API auto
copy_and_return_smem_dst(AlignedPtr aligned_ptr, unsigned& smem_offset, Offset offset, char* smem, int valid_items)
{
  using T = typename decltype(aligned_ptr)::value_type;
  // because SMEM base pointer and bytes_to_copy are always multiples of ldgsts_size_and_align, we only need to align
  // the SMEM start for types with larger alignment
  _CCCL_ASSERT(smem_offset % ldgsts_size_and_align == 0, "");
  if constexpr (alignof(T) > ldgsts_size_and_align)
  {
    smem_offset = ::cuda::round_up(smem_offset, unsigned{alignof(T)});
  }
  const char* const src = aligned_ptr.__ptr_ + (offset * sizeof(T));
  char* const dst       = smem + smem_offset;
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(src), "");
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(dst), "");

  unsigned bytes_to_copy;
  if constexpr (alignof(T) < ldgsts_size_and_align)
  {
    static_assert(::cuda::is_power_of_two(ldgsts_size_and_align));
    bytes_to_copy =
      ::cuda::round_up(aligned_ptr.__head_padding_ + (unsigned{sizeof(T)} * valid_items), ldgsts_size_and_align);
  }
  else
  {
    _CCCL_ASSERT(aligned_ptr.__head_padding_ == 0, "");
    bytes_to_copy = unsigned{sizeof(T)} * valid_items;
  }

  smem_offset += bytes_to_copy; // leaves aligned address for follow-up copy
  _CUB::detail::transform::memcpy_async_aligned<ThreadsPerBlock>(dst, src, bytes_to_copy);
  const char* const dst_start_of_data = dst + (alignof(T) < ldgsts_size_and_align ? aligned_ptr.__head_padding_ : 0);
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<alignof(T)>(dst_start_of_data), "");
  return reinterpret_cast<const T*>(dst_start_of_data);
}

template <int ThreadsPerBlock, typename AlignedPtr, typename Offset>
_CCCL_DEVICE_API auto copy_and_return_smem_dst_fallback(
  AlignedPtr aligned_ptr, unsigned& smem_offset, Offset offset, char* smem, int valid_items, int tile_size)
{
  // TODO(bgruber): drop handling of head bytes and just read OOB, since gmem buffers are always sufficiently aligned

  using T = typename decltype(aligned_ptr)::value_type;
  // because SMEM base pointer and tile_size are always multiples of 16-byte, we only need to align the SMEM start
  // for types with larger alignment
  _CCCL_ASSERT(tile_size % ldgsts_size_and_align == 0, "");
  _CCCL_ASSERT(smem_offset % ldgsts_size_and_align == 0, "");
  if constexpr (alignof(T) > ldgsts_size_and_align)
  {
    smem_offset = ::cuda::round_up(smem_offset, unsigned{alignof(T)});
  }
  _CCCL_ASSERT(alignof(T) < ldgsts_size_and_align || aligned_ptr.__head_padding_ == 0, "");
  const unsigned head_padding = alignof(T) < ldgsts_size_and_align ? aligned_ptr.__head_padding_ : 0;

  const char* src = aligned_ptr.__ptr_ + (offset * sizeof(T)) + head_padding;
  char* dst       = smem + smem_offset + head_padding;
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<alignof(T)>(src), "");
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<alignof(T)>(dst), "");
  const unsigned bytes_to_copy = unsigned{sizeof(T)} * valid_items;
  _CUB::detail::transform::memcpy_async_maybe_unaligned<ThreadsPerBlock>(dst, src, bytes_to_copy, head_padding);

  // add ldgsts_size_and_align to account for this tile's head padding, which only exists for types with a smaller
  // alignment
  smem_offset += (alignof(T) < ldgsts_size_and_align ? ldgsts_size_and_align : 0) + (int{sizeof(T)} * tile_size);

  return reinterpret_cast<T*>(dst);
}

template <typename Predicate, typename F, typename RandomAccessIteratorOut>
struct ldgsts_transform_op
{
  Predicate& pred;
  F& f;
  RandomAccessIteratorOut& out;
  const int& idx;

  template <typename... Its>
  _CCCL_DEVICE_API void operator()(const Its&... rebound_inputs) const
  {
    // a rebound iterator may still produce Thrust's proxy references, which we unwrap like the prefetch kernel does
    if (pred(THRUST_NS_QUALIFIER::raw_reference_cast(rebound_inputs[idx])...))
    {
      out[idx] = f(THRUST_NS_QUALIFIER::raw_reference_cast(rebound_inputs[idx])...);
    }
  }
};

template <int ThreadsPerBlock,
          int UnrollFactor,
          typename FullTile,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename SmemPtrs>
_CCCL_DEVICE_API void ldgsts_process_tile(
  FullTile full_tile,
  int& num_elem_per_thread,
  const int& valid_items,
  Predicate& pred,
  F& f,
  RandomAccessIteratorOut& out,
  const SmemPtrs& smem_ptrs)
{
  _CUB::detail::transform::unrolled_for<UnrollFactor>(num_elem_per_thread, [&](int j) {
    const int idx = (j * ThreadsPerBlock) + threadIdx.x;
    if (full_tile || idx < valid_items)
    {
      ::cuda::std::apply(ldgsts_transform_op<Predicate, F, RandomAccessIteratorOut>{pred, f, out, idx}, smem_ptrs);
    }
  });
}

// Like __aligned_ptr, but uses the unwrapped iterator (see cuda::__iter_can_unwrap) instead, while storing the original
// iterator as well. The kernel rebuilds the original iterator in place over the staged elements to read them.
// The parentheses around the default argument are necessary. Otherwise, nvcc from CUDA 12.0, 12.9 and 13.0 and MSVC
// fail with "mismatched delimiters in default argument expression".
template <typename It, bool = (::cuda::__iter_can_unwrap<It>)>
struct aligned_unwrapped_ptr : ::cuda::device::__aligned_ptr<it_value_t<It>>
{
  static constexpr bool unwrappable = false;

  _CCCL_HIDE_FROM_ABI aligned_unwrapped_ptr() = default;

  _CCCL_FORCEINLINE _CCCL_HOST_DEVICE_API aligned_unwrapped_ptr(It ptr, unsigned alignment)
      : ::cuda::device::__aligned_ptr<it_value_t<It>>{::cuda::device::__make_aligned_ptr(ptr, alignment)}
  {}
};

template <typename It>
struct aligned_unwrapped_ptr<It, true> : ::cuda::device::__aligned_ptr<it_value_t<::cuda::__unwrapped_iterator_t<It>>>
{
  using unwrapped_it                = ::cuda::__unwrapped_iterator_t<It>;
  static constexpr bool unwrappable = true;

  It original;

  _CCCL_HIDE_FROM_ABI aligned_unwrapped_ptr() = default;

  _CCCL_FORCEINLINE _CCCL_HOST_DEVICE_API aligned_unwrapped_ptr(It it, unsigned alignment)
      : ::cuda::device::__aligned_ptr<it_value_t<unwrapped_it>>{
          ::cuda::device::__make_aligned_ptr(::cuda::__unwrap_iterator_adaptor(it), alignment)}
      , original{it}
  {}
};

// Like rebind_to_ptr for an iterator, but rebuilds the original iterator stored in an aligned pointer. Taking the
// aligned pointer by value keeps the SASS for contiguous iterators on Hopper.
template <typename It, bool Unwrappable, typename T>
[[nodiscard]] _CCCL_DEVICE_API auto
rebind_to_ptr([[maybe_unused]] aligned_unwrapped_ptr<It, Unwrappable> aligned_ptr, T* ptr)
{
  if constexpr (Unwrappable)
  {
    return _CUB::detail::transform::rebind_to_ptr(aligned_ptr.original, ptr);
  }
  else
  {
    return static_cast<const T*>(ptr);
  }
}

// The staged elements of each input, read through the original iterators rebound onto them (e.g. transform_iterators).
template <typename SmemPtrs, typename... AlignedPtrs, ::cuda::std::size_t... Is>
[[nodiscard]] _CCCL_FORCEINLINE _CCCL_DEVICE_API auto ldgsts_rebind_smem_ptrs(
  const SmemPtrs& smem_ptrs, ::cuda::std::index_sequence<Is...>, const AlignedPtrs&... aligned_ptrs)
{
  // SMEM is read-only, but the original iterator from the user may have been built over a pointer to non-const
  // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
  return ::cuda::std::tuple{_CUB::detail::transform::rebind_to_ptr(
    aligned_ptrs, const_cast<typename AlignedPtrs::value_type*>(::cuda::std::get<Is>(smem_ptrs)))...};
  // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
}

// TODO(bgruber): In C++20, we should just pass TransformPolicy by value.
// note: there is no PDL in this kernel since PDL is not supported below Hopper and this kernel is intended for Ampere
template <int ThreadsPerBlock,
          int UnrollFactor,
          typename Offset,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... Its>
_CCCL_DEVICE_API void transform_kernel_ldgsts(
  Offset num_items,
  int num_elem_per_thread,
  Predicate pred,
  F f,
  RandomAccessIteratorOut out,
  aligned_unwrapped_ptr<Its>... aligned_ptrs)
{
  // SMEM is 16-byte aligned by default
  extern __shared__ char smem[];
  static_assert(ldgsts_size_and_align <= 16);
  // the code assumes tile_size (in elements) is a multiple of ldgsts_size_and_align, so tile offsets stay aligned for
  // any input type
  static_assert(ThreadsPerBlock % ldgsts_size_and_align == 0,
                "TransformPolicy: async_copy.threads_per_block must be a multiple of 16 when algorithm is "
                "TransformAlgorithm::ldgsts");
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<ldgsts_size_and_align>(smem), "");

  // constexpr int ThreadsPerBlock = Policy.async_copy.ThreadsPerBlock;
  const int tile_size   = ThreadsPerBlock * num_elem_per_thread;
  const Offset offset   = static_cast<Offset>(blockIdx.x) * tile_size;
  const int valid_items = static_cast<int>((::cuda::std::min) (num_items - offset, static_cast<Offset>(tile_size)));

  [[maybe_unused]] unsigned smem_offset = 0;
  // TODO(bgruber): drop checking first block, since gmem buffers are always sufficiently aligned. But this would not
  // work for inputs in host stack memory ...
  const bool inner_blocks = 0 < blockIdx.x && blockIdx.x + 2 < gridDim.x;
  // TODO(bgruber): if we used SMEM offsets instead of pointers, we need less registers (but no perf increase)
  [[maybe_unused]] const auto smem_ptrs = ::cuda::std::tuple<const typename aligned_unwrapped_ptr<Its>::value_type*...>{
    (inner_blocks ? _CUB::detail::transform::copy_and_return_smem_dst<ThreadsPerBlock>(
                      aligned_ptrs, smem_offset, offset, smem, valid_items)
                  : _CUB::detail::transform::copy_and_return_smem_dst_fallback<ThreadsPerBlock>(
                      aligned_ptrs, smem_offset, offset, smem, valid_items, tile_size))...};

  // the staged tiles must fit into the dynamic shared memory that the dispatch requested
  _CCCL_ASSERT(
    static_cast<int>(smem_offset) <= _CUB::detail::transform::memcpy_async_dyn_smem_for_tile_size<sizeof...(Its)>(
      ::cuda::std::array<iterator_info, sizeof...(Its)>{_CUB::detail::make_iterator_info<Its>()...}, tile_size),
    "The staged tiles exceed the requested dynamic shared memory");

  asm volatile("cp.async.wait_group %0;" : : "n"(0)); // same as: __pipeline_wait_prior(0);
  __syncthreads();

  // move the whole index and iterator to the block/thread index, to reduce arithmetic in the loops below
  out += offset;

  // TODO(bgruber): fbusato suggests to move the valid_items and smem_base_ptrs by threadIdx.x before the loop below

  // rebinding is a no-op for inputs that are not unwrappable
  const auto rebound_smem_ptrs = _CUB::detail::transform::ldgsts_rebind_smem_ptrs(
    smem_ptrs, ::cuda::std::index_sequence_for<Its...>{}, aligned_ptrs...);

  // explicitly calling the tile processing on literal true/false lets the compiler emit it twice
  if (tile_size == valid_items)
  {
    _CUB::detail::transform::ldgsts_process_tile<ThreadsPerBlock, UnrollFactor>(
      ::cuda::std::true_type{}, num_elem_per_thread, valid_items, pred, f, out, rebound_smem_ptrs);
  }
  else
  {
    _CUB::detail::transform::ldgsts_process_tile<ThreadsPerBlock, UnrollFactor>(
      ::cuda::std::false_type{}, num_elem_per_thread, valid_items, pred, f, out, rebound_smem_ptrs);
  }
}

#if __cccl_ptx_isa >= 920
template <int BulkCopyAlignment, int TilePadding, typename Offset>
struct ublkcp_bulk_copy_tile_ignore_oob_op
{
  const Offset& offset;
  char*& smem;
  const int& valid_items;
  uint64_t& bar;
  ::cuda::std::uint32_t& total_copied;
  const int& tile_size;

  template <typename AlignedPtr>
  _CCCL_DEVICE_API void operator()(AlignedPtr aligned_ptr) const
  {
    using T         = typename AlignedPtr::value_type;
    const char* src = aligned_ptr.__ptr_ + offset * sizeof(T);
    char* dst       = smem;
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<BulkCopyAlignment>(src), "");
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<BulkCopyAlignment>(dst), "");

    unsigned head_padding = 0;
    if constexpr (alignof(T) < BulkCopyAlignment)
    {
      head_padding = aligned_ptr.__head_padding_;
    }
    else
    {
      _CCCL_ASSERT(aligned_ptr.__head_padding_ == 0, "");
    }
    const unsigned bytes_to_copy =
      ::cuda::device::__bulk_load_unaligned_ignore_oob(dst, src, unsigned{sizeof(T)} * valid_items, head_padding, &bar);
    total_copied += bytes_to_copy;

    smem += TilePadding + int{sizeof(T)} * tile_size;
    _CCCL_ASSERT(bytes_to_copy <= unsigned{sizeof(T)} * tile_size + BulkCopyAlignment, "");
  }
};
#endif // __cccl_ptx_isa >= 920

template <int BulkCopyAlignment, int TilePadding, typename Offset>
struct ublkcp_bulk_copy_tile_op
{
  const Offset& offset;
  char*& smem;
  const int& tile_size;
  ::cuda::std::uint32_t& total_copied;
  uint64_t& bar;

  template <typename AlignedPtr>
  _CCCL_DEVICE_API void operator()(AlignedPtr aligned_ptr) const
  {
    using T         = typename AlignedPtr::value_type;
    const char* src = aligned_ptr.__ptr_ + (offset * sizeof(T));
    char* dst       = smem;
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<BulkCopyAlignment>(src), "");
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<BulkCopyAlignment>(dst), "");

    // TODO(bgruber): we could precompute bytes_to_copy on the host
    unsigned bytes_to_copy;
    if constexpr (alignof(T) < BulkCopyAlignment)
    {
      static_assert(::cuda::is_power_of_two(bulk_copy_size_multiple));
      bytes_to_copy =
        ::cuda::round_up(aligned_ptr.__head_padding_ + (unsigned{sizeof(T)} * tile_size), bulk_copy_size_multiple);
    }
    else
    {
      _CCCL_ASSERT(aligned_ptr.__head_padding_ == 0, "");
      bytes_to_copy = unsigned{sizeof(T)} * tile_size;
    }

    total_copied += ::cuda::device::__bulk_load(dst, src, bytes_to_copy, &bar);

    smem += TilePadding + (int{sizeof(T)} * tile_size);
    _CCCL_ASSERT(bytes_to_copy <= (unsigned{sizeof(T)} * tile_size) + BulkCopyAlignment, "");
  }
};

template <int BulkCopyAlignment, int TilePadding, typename Offset>
struct ublkcp_bulk_copy_tile_fallback_op
{
  const Offset& offset;
  char*& smem;
  const int& valid_items;
  uint64_t& bar;
  const bool& elected;
  ::cuda::std::uint32_t& total_copied;
  const int& tile_size;

  template <typename AlignedPtr>
  _CCCL_DEVICE_API void operator()(AlignedPtr aligned_ptr) const
  {
    using T = typename AlignedPtr::value_type;

    _CCCL_ASSERT(alignof(T) < BulkCopyAlignment || aligned_ptr.__head_padding_ == 0, "");
    const unsigned head_padding = alignof(T) < BulkCopyAlignment ? aligned_ptr.__head_padding_ : 0;

    const char* src = aligned_ptr.__ptr_ + (offset * sizeof(T)) + head_padding;
    char* dst       = smem + head_padding;
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<alignof(T)>(src), "");
    _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<alignof(T)>(dst), "");
    const unsigned bytes_to_copy = unsigned{sizeof(T)} * valid_items;
    // byte-wise head and tail copies measured best here (word-wise copies cost 8 SASS instructions)
    ::cuda::device::__bulk_load_unaligned_precise<BulkCopyAlignment, 1>(
      dst, src, bytes_to_copy, head_padding, &bar, threadIdx.x, elected, total_copied);

    // add padding to account for this tile's head padding
    smem += TilePadding + (int{sizeof(T)} * tile_size);
  }
};

template <int BulkCopyAlignment, int TilePadding, int StoreVecSize>
struct ublkcp_load_in_vec_op
{
  char*& smem;
  const int& tile_size;
  const int& v;

  template <typename AlignedPtr>
  _CCCL_DEVICE_API auto operator()(AlignedPtr aligned_ptr) const
  {
    using T = typename AlignedPtr::value_type;
    // head_padding = in_ptr % bulk_copy_alignment, and in_ptr is a valid T*, so it's aligned to
    // alignof(T), i.e. in_ptr % alignof(T) == 0. Both alignof(T) and bulk_copy_alignment are powers of two.
    //
    // Two cases:
    //
    // 1. alignof(T) >= bulk_copy_alignment. Then bulk_copy_alignment divides alignof(T).
    // Since in_ptr is a multiple of alignof(T), it's automatically a multiple of bulk_copy_alignment too.
    // In this case, head_padding is provably 0. Compiler can constant fold this.
    // 2. alignof(T) < bulk_copy_alignment. The type's own alignment is weaker than the bulk-copy boundary,
    // so in_ptr can sit anywhere, i.e. head_padding can be nonzero. Must use the real runtime
    // aligned_ptr.__head_padding_.
    //
    // NOTE: we only require the size of the output type to be < 16B; there are no bounds on the size of the input
    // type; case 1 can definitely happen!
    _CCCL_ASSERT(alignof(T) < BulkCopyAlignment || aligned_ptr.__head_padding_ == 0, "");
    const unsigned head_padding = alignof(T) < BulkCopyAlignment ? aligned_ptr.__head_padding_ : 0;
    const T* base               = reinterpret_cast<const T*>(smem + head_padding);
    smem += TilePadding + (int{sizeof(T)} * tile_size);
    // Gather this input's store_vec_size elements for output-vector v into a register array.
    // we take the maximal alignment out of alignof(T) and 16 bytes. This is because compiler assume
    // natural alignment on bigger types (e.g. 32 bytes). If input is narrower, we will waste a few (0-16)
    // registers
    constexpr ::cuda::std::size_t in_vec_align = (::cuda::std::max) (alignof(T), alignof(int4));
    ::cuda::__uninitialized<T[StoreVecSize], in_vec_align> in_vec;
    constexpr int in_vec_bytes = int{sizeof(T)} * StoreVecSize;
    // since store_vec_size is pow2, sizeof(T) is pow2, in_vec_bytes must be pow2
    // if in_vec_bytes is a multiple of 16, we do vectorised load from smem into reg
    if constexpr (in_vec_bytes % int{sizeof(int4)} == 0)
    {
      constexpr int n = in_vec_bytes / int{sizeof(int4)};
      const int4* s   = reinterpret_cast<const int4*>(base) + (v * n);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < n; ++i)
      {
        reinterpret_cast<int4*>(in_vec.data())[i] = s[i];
      }
    }
    // if in_vec_bytes is not a multiple of 16, since it is pow2, in_vec_bytes < 16.
    // this ensures load_store_type<in_vec_bytes> never fail
    else
    {
      using sub_t                              = decltype(_CUB::detail::transform::load_store_type<in_vec_bytes>());
      *reinterpret_cast<sub_t*>(in_vec.data()) = reinterpret_cast<const sub_t*>(base)[v];
    }
    return in_vec;
  }
};

template <int BulkCopyAlignment, int TilePadding>
struct ublkcp_fetch_operand_op
{
  const char*& smem;
  const int& tile_size;
  const int& idx;

  template <typename AlignedPtr>
  [[nodiscard]] _CCCL_DEVICE_API auto operator()(AlignedPtr aligned_ptr) const
  {
    using T                          = typename AlignedPtr::value_type;
    const unsigned head_padding      = alignof(T) < BulkCopyAlignment ? aligned_ptr.__head_padding_ : 0;
    [[maybe_unused]] const char* src = smem + head_padding;
    smem += TilePadding + (int{sizeof(T)} * tile_size);
    // returns by value, so what the iterator produces only needs to be movable
    if constexpr (AlignedPtr::unwrappable)
    {
      // the iterator was rebound to the tile in shared memory by ublkcp_rebind_to_smem_op
      return aligned_ptr.original[idx];
    }
    else
    {
      // computing the address for each element keeps the SASS for contiguous iterators
      return reinterpret_cast<const T*>(src)[idx];
    }
  }
};

// Rebuilds the original iterator of an unwrappable input in place over its tile in shared memory. This only needs the
// address of the tile, so it can be done before the bulk copy has finished. Contiguous iterators are left alone.
template <int BulkCopyAlignment, int TilePadding>
struct ublkcp_rebind_to_smem_op
{
  char*& smem;
  const int& tile_size;

  template <typename AlignedPtr>
  _CCCL_DEVICE_API void operator()(AlignedPtr& aligned_ptr) const
  {
    using T                          = typename AlignedPtr::value_type;
    const unsigned head_padding      = alignof(T) < BulkCopyAlignment ? aligned_ptr.__head_padding_ : 0;
    [[maybe_unused]] char* const dst = smem + head_padding;
    smem += TilePadding + (int{sizeof(T)} * tile_size);
    if constexpr (AlignedPtr::unwrappable)
    {
      ::cuda::__rebind_iterator_adaptor(aligned_ptr.original, reinterpret_cast<T*>(dst));
    }
  }
};

// Returns what to read the elements in the registers through, e.g. a transform_iterator rebuilt over them. Taking
// the aligned pointers by value keeps the SASS for contiguous iterators on Hopper.
template <typename InVecs, typename... AlignedPtrs, ::cuda::std::size_t... Is>
[[nodiscard]] _CCCL_DEVICE_API auto
rebind_in_vecs(InVecs& in_vecs, ::cuda::std::index_sequence<Is...>, AlignedPtrs... aligned_ptrs)
{
  return ::cuda::std::tuple{
    _CUB::detail::transform::rebind_to_ptr(aligned_ptrs, ::cuda::std::get<Is>(in_vecs).data())...};
}

template <typename F>
struct vector_element_transform_op
{
  F& f;
  const int& k;

  template <typename... InVecs>
  _CCCL_DEVICE_API auto operator()(InVecs&... in_vec) const
  {
    // a rebound iterator may still produce Thrust's proxy references, which we unwrap like the prefetch kernel does
    return f(THRUST_NS_QUALIFIER::raw_reference_cast(in_vec[k])...);
  }
};

template <typename F>
struct values_transform_op
{
  F& f;

  template <typename... Values>
  [[nodiscard]] _CCCL_DEVICE_API auto operator()(Values... values) const
  {
    return f(values...);
  }
};

template <typename Predicate, typename F, typename RandomAccessIteratorOut>
struct predicated_values_transform_op
{
  Predicate& pred;
  F& f;
  RandomAccessIteratorOut& out;
  const int& idx;

  template <typename... Values>
  _CCCL_DEVICE_API void operator()(Values... values) const
  {
    if (pred(values...))
    {
      out[idx] = f(values...);
    }
  }
};

template <int ThreadsPerBlock,
          int UnrollFactor,
          int BulkCopyAlignment,
          int TilePadding,
          typename FullTile,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... Its>
_CCCL_DEVICE_API void ublkcp_process_tile(
  FullTile full_tile,
  int& num_elem_per_thread,
  const int& valid_items,
  const int& tile_size,
  char* const& smem_base,
  Predicate& pred,
  F& f,
  RandomAccessIteratorOut& out,
  aligned_unwrapped_ptr<Its>&... aligned_ptrs)
{
  _CUB::detail::transform::unrolled_for<UnrollFactor>(num_elem_per_thread, [&](int j) {
    // TODO(bgruber): fbusato suggests to hoist threadIdx.x out of the loop below
    const int idx = (j * ThreadsPerBlock) + threadIdx.x;
    if (full_tile || idx < valid_items)
    {
      const char* smem   = smem_base;
      auto fetch_operand = ublkcp_fetch_operand_op<BulkCopyAlignment, TilePadding>{smem, tile_size, idx};

      // need to expand into a tuple for guaranteed order of evaluation
      ::cuda::std::apply(predicated_values_transform_op<Predicate, F, RandomAccessIteratorOut>{pred, f, out, idx},
                         ::cuda::std::tuple<decltype(fetch_operand(aligned_ptrs))...>{fetch_operand(aligned_ptrs)...});
    }
  });
}

// TODO(bgruber): In C++20, we should just pass TransformPolicy by value.
// Note: we tried implementing work stealing, aka. cluster launch control, aka. UGETNEXTWORKID, (see PR:
// https://github.com/NVIDIA/cccl/pull/5099) and the slowdowns on some benchmarks outweighed the benefits on B200. So we
// didn't merge the changes. The problem was mostly a 25% increase in integer instructions, as shown by ncu.
template <int ThreadsPerBlock,
          int UnrollFactor,
          int StoreVecSize,
          typename Offset,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... Its>
_CCCL_DEVICE_API void transform_kernel_ublkcp(
  Offset num_items,
  int num_elem_per_thread,
  Predicate pred,
  F f,
  RandomAccessIteratorOut out,
  aligned_unwrapped_ptr<Its>... aligned_ptrs)
{
  _CCCL_IKET_RANGE_PUSH(Load);

  // constexpr int ThreadsPerBlock       = Policy.async_copy.ThreadsPerBlock;
  constexpr int bulk_copy_alignment = _CUB::detail::transform::bulk_copy_alignment(_CUB::detail::current_tuning_cc());

  // add padding after a tile in shared memory to make space for the next tile's head padding, and retain alignment
  constexpr int max_alignment = (::cuda::std::max) ({int{alignof(typename aligned_unwrapped_ptr<Its>::value_type)}...});
  constexpr int tile_padding  = (::cuda::std::max) (bulk_copy_alignment, max_alignment);

  // We could use an attribute to align the shared memory. This is unfortunately not respected by nvcc in all cases and
  // fails for example when compiling with -G or -rdc=true. See also NVBug 5093902, NVBug 5329745, and discussion in PR
  // #5122.
  //
  // Also, because extern (__shared__) variables are injected from inside a function (template) scope into the enclosing
  // namespace scope they must have the same type and (alignment) attributes for the same name. So we cannot specify a
  // different alignment based on the template parameters (i.e. the iterator value types). We could use multiple extern
  // __shared__ variables with different alignment and select the right one at compile time though. A variable template
  // won't work, see NVBug 5420296.
  //
  // However, due to CUDA runtime implementation details, the alignment of dynamic shared memory affects the required
  // *static* shared memory of *every* other kernel that is generated into the same TU (translation unit) as the
  // transform kernel here, which causes all kinds of headaches for downstream users. So lets avoid alignment
  // attributes. More internal information: https://github.com/NVIDIA/cccl_private/wiki/Dynamic-shared-memory-alignment.
  //
  // Because we put the barrier into the dynamic shared memory, we don't have any static shared memory, and the dynamic
  // shared memory starts right at the beginning of the shared memory window, which usually has a high alignment (>
  // 1KiB, depends on the GPU architecture). So we could just rely on this fact and don't specify an attribute to not
  // mess with other kernels. This is also what cutlass does. But it is not guaranteed by CUDA. So let's align manually
  // when we actually need it for correctness. That's when any value type's alignment is larger than 16. Hopper does
  // benefit from 128 byte alignment, which is granted by the alignment of the shared memory window. In case this ever
  // changes, it does not break the correctness and may entail up to 5% perf regression for TMA (the worst I have
  // measured for a 16 byte aligned SMEM destination). So no manual alignment is needed to respect bulk_copy_alignment.

  extern __shared__ char smem_with_barrier_base[]; // aligned to 16 bytes by default
  char* smem_with_barrier = smem_with_barrier_base;
  if constexpr (max_alignment > 16)
  {
    // manual alignment is necessary for correctness
    uint32_t smem32 = ::__cvta_generic_to_shared(smem_with_barrier);
    smem32          = ::cuda::round_up(smem32, tile_padding);
    asm("" : "+r"(smem32)); // avoid NVVM pulling the alignment code into the kernel, gains up to 8.7% some runs on H200
    smem_with_barrier = static_cast<char*>(::__cvta_shared_to_generic(smem32));
  }

  uint64_t& bar = *reinterpret_cast<uint64_t*>(smem_with_barrier);
  static_assert(tile_padding >= sizeof(uint64_t));
  char* smem_base = smem_with_barrier + tile_padding;
  _CCCL_ASSERT(::cuda::std::is_sufficiently_aligned<tile_padding>(smem_base), "");

  namespace ptx = ::cuda::ptx;

  const int tile_size   = ThreadsPerBlock * num_elem_per_thread;
  const Offset offset   = static_cast<Offset>(blockIdx.x) * tile_size;
  const int valid_items = (::cuda::std::min) (num_items - offset, static_cast<Offset>(tile_size));

#if __cccl_ptx_isa >= 920
  // TODO(bgruber): the .ignore_oob variant of UBLKCP only supports up to 15 ignore bytes. We should figure out if
  // it's beneficial on Hopper to reduce the alignment from 128 to 16 but use the .ignore_oob variant.
  if constexpr (bulk_copy_alignment == 16)
  {
    // .ignore_oob protects the first and last tiles from reading before/past the allocation. For all other tiles,
    // head_padding and tail_padding are always 0, so this degenerates to an ordinary full-tile bulk copy. This lets
    // every block, regardless of position in the grid, share the same single code path.
    if (cuda::device::__block_elect_one())
    {
      _CCCL_IKET_RANGE_PUSH(BarrierSetup);
      ptx::mbarrier_init(&bar, 1);
      _CCCL_IKET_RANGE_POP();

      char* smem                         = smem_base;
      ::cuda::std::uint32_t total_copied = 0;

      auto bulk_copy_tile = ublkcp_bulk_copy_tile_ignore_oob_op<bulk_copy_alignment, tile_padding, Offset>{
        offset, smem, valid_items, bar, total_copied, tile_size};

      // only elected thread waits, but other threads wait on the barrier fulfilled by the bulk copy later
      _CCCL_PDL_GRID_DEPENDENCY_SYNC();
      _CCCL_IKET_RANGE_PUSH(BulkCopy);
      // Order of evaluation is left-to-right
      (..., bulk_copy_tile(aligned_ptrs));
      _CCCL_IKET_RANGE_POP();

      _CCCL_IKET_RANGE_PUSH(ExpectTx);
      ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, ptx::space_shared, &bar, total_copied);
      _CCCL_IKET_RANGE_POP();

      // Triggering the next kernel launch here led to slowdowns in the non .ignore_oob path (see comments there), but
      // we can revisit this.
      // _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
    }
  }
  else
#endif // __cccl_ptx_isa >= 920
  {
    const bool inner_blocks = 0 < blockIdx.x && blockIdx.x + 2 < gridDim.x;
    if (inner_blocks)
    {
      // use one thread to set up the entire bulk copy
      if (::cuda::device::__block_elect_one())
      {
        _CCCL_IKET_RANGE_PUSH(BarrierSetup);
        ::cuda::ptx::mbarrier_init(&bar, 1);
        _CCCL_IKET_RANGE_POP();
        // an update to the CUDA memory model blesses skipping the following fence
        // ptx::fence_proxy_async(ptx::space_shared);

        char* smem                         = smem_base;
        ::cuda::std::uint32_t total_copied = 0;

        auto bulk_copy_tile = ublkcp_bulk_copy_tile_op<bulk_copy_alignment, tile_padding, Offset>{
          offset, smem, tile_size, total_copied, bar};

        // only elected thread waits, but other threads wait on the barrier fulfilled by the bulk copy later
        _CCCL_PDL_GRID_DEPENDENCY_SYNC();
        _CCCL_IKET_RANGE_PUSH(BulkCopy);
        // Order of evaluation is left-to-right
        (..., bulk_copy_tile(aligned_ptrs));
        _CCCL_IKET_RANGE_POP();

        _CCCL_IKET_RANGE_PUSH(ExpectTx);
        ::cuda::ptx::mbarrier_arrive_expect_tx(
          ::cuda::std::conditional_t<__cccl_ptx_isa >= 860, ptx::sem_relaxed_t, ptx::sem_release_t>{},
          ptx::scope_cta,
          ptx::space_shared,
          &bar,
          total_copied);
        _CCCL_IKET_RANGE_POP();

        // Triggering the next kernel launch here lets the SM ramp up the next kernel while we wait for the bulk copy.
        // Also, the uniform code path should reduce traffic to the CWD (only one thread in a block needs to trigger).
        // However, benchmarks showed up to 20% slowdown on B200 (among strong improvements in batch mode), so we
        // decided to omit PREEXIT here. See #5249 for details.
        // _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
      }
    }
    else
    {
      const bool elected = ::cuda::device::__block_elect_one();
      if (elected)
      {
        _CCCL_IKET_RANGE_PUSH(BarrierSetup);
        ::cuda::ptx::mbarrier_init(&bar, 1);
        _CCCL_IKET_RANGE_POP();
        // an update to the CUDA memory model blesses skipping the following fence
        // ptx::fence_proxy_async(ptx::space_shared);
      }

      // use all threads to copy the head and tail bytes, use the elected thread to start the bulk copy
      char* smem                         = smem_base;
      ::cuda::std::uint32_t total_copied = 0;

      auto bulk_copy_tile_fallback = ublkcp_bulk_copy_tile_fallback_op<bulk_copy_alignment, tile_padding, Offset>{
        offset, smem, valid_items, bar, elected, total_copied, tile_size};

      _CCCL_PDL_GRID_DEPENDENCY_SYNC();
      _CCCL_IKET_RANGE_PUSH(BulkCopy);
      // Order of evaluation is left-to-right
      (..., bulk_copy_tile_fallback(aligned_ptrs));
      _CCCL_IKET_RANGE_POP();

      if (elected)
      {
        _CCCL_IKET_RANGE_PUSH(ExpectTx);
        ::cuda::ptx::mbarrier_arrive_expect_tx(
          ::cuda::std::conditional_t<__cccl_ptx_isa >= 860, ptx::sem_relaxed_t, ptx::sem_release_t>{},
          ptx::scope_cta,
          ptx::space_shared,
          &bar,
          total_copied);
        _CCCL_IKET_RANGE_POP();
      }

      // _CCCL_PDL_TRIGGER_NEXT_LAUNCH(); // disabled, see comment on previous _CCCL_PDL_TRIGGER_NEXT_LAUNCH
    }
  }

  // move the whole index and iterator to the block/thread index, to reduce arithmetic in the loops below
  out += offset;

  // determine if we can vectorize storing. An output iterator that unwraps to a pointer is written through into
  // registers of the unwrapped type, which are then stored in vectors.
  using output_t         = contiguous_or_unwrapped_value_t<RandomAccessIteratorOut>;
  constexpr int out_size = int{size_of<output_t>};
  static_assert(
    StoreVecSize == 0
      || (::cuda::is_power_of_two(StoreVecSize) && (StoreVecSize == 1 || StoreVecSize * out_size <= 16)),
    "store_vec_size must be 0 (auto) or a power of two, and (unless 1 = scalar) store_vec_size * sizeof(output) <= 16");
  constexpr int store_vec_size =
    StoreVecSize == 0 ? _CUB::detail::transform::auto_ublkcp_store_vec_size(out_size) : StoreVecSize;
  // compile time eligibility for the vectorized store (STG.128):
  // 1. there are no predicates
  // 2. memory layout is contiguous
  // 3. semantically we can raw copy
  // 4. size is power-of-2 and <= 16 bytes
  constexpr bool vectorize_eligible =
    store_vec_size > 1
    && ::cuda::std::is_same_v<Predicate, ::cuda::always_true> && is_contiguous_or_can_unwrap<RandomAccessIteratorOut>
    && ::cuda::is_trivially_copyable_v<output_t> && ::cuda::is_power_of_two(out_size)
    && (... && ::cuda::is_power_of_two(int{sizeof(typename aligned_unwrapped_ptr<Its>::value_type)}));

  [[maybe_unused]] bool can_vectorize = false;
  if constexpr (vectorize_eligible)
  {
    can_vectorize =
      ::cuda::std::is_sufficiently_aligned<out_size * store_vec_size>(::cuda::__unwrap_iterator_adaptor(out))
      && (...
          && (aligned_ptrs.__head_padding_
                % (int{sizeof(typename aligned_unwrapped_ptr<Its>::value_type)} * store_vec_size)
              == 0));
  }

  // rebind unwrappable inputs to their tiles in shared memory. This only needs the addresses of the tiles, so doing it
  // before waiting hides the work behind the bulk copy.
  {
    char* smem          = smem_base;
    auto rebind_to_smem = ublkcp_rebind_to_smem_op<bulk_copy_alignment, tile_padding>{smem, tile_size};
    // Order of evaluation is left-to-right
    (..., rebind_to_smem(aligned_ptrs));
  }

  // all threads wait for bulk copy
  _CCCL_IKET_RANGE_PUSH(SyncAndBarrierWait);
  __syncthreads();
  while (!::cuda::ptx::mbarrier_try_wait_parity(&bar, 0))
  {
  }
  _CCCL_IKET_RANGE_POP(); // SyncAndBarrierWait
  _CCCL_IKET_RANGE_POP(); // Load

  _CCCL_IKET_RANGE_PUSH(ProcessAndStore);

  if constexpr (vectorize_eligible)
  {
    if (can_vectorize)
    {
      // store_vec_size: element count for vectorized store. default = 16 / sizeof(output). must be pow2
      // Shrinking store_vec_size narrows the store but also reduces register pressure
      using store_t      = decltype(_CUB::detail::transform::load_store_type<store_vec_size * out_size>());
      auto* out_vec      = reinterpret_cast<store_t*>(::cuda::__unwrap_iterator_adaptor(out));
      const int num_vecs = valid_items / store_vec_size;
      for (auto v = static_cast<int>(threadIdx.x); v < num_vecs; v += ThreadsPerBlock)
      {
        char* smem       = smem_base;
        auto load_in_vec = ublkcp_load_in_vec_op<bulk_copy_alignment, tile_padding, store_vec_size>{smem, tile_size, v};
        auto in_vecs_unwrapped = ::cuda::std::tuple{load_in_vec(aligned_ptrs)...};
        auto in_vecs           = _CUB::detail::transform::rebind_in_vecs(
          in_vecs_unwrapped, ::cuda::std::index_sequence_for<Its...>{}, aligned_ptrs...);

        // must fully unroll to make sure register index is static
        // spelling the array type directly as a template argument crashes nvcc 12.0 (cudafe++)
        using res_array_t = output_t[store_vec_size];
        ::cuda::__uninitialized<res_array_t, sizeof(output_t) * store_vec_size> res;
        if constexpr (::cuda::__iter_can_unwrap<RandomAccessIteratorOut>)
        {
          auto rebound_out = out;
          ::cuda::__rebind_iterator_adaptor(rebound_out, res.data());
          _CCCL_PRAGMA_UNROLL_FULL()
          for (int k = 0; k < store_vec_size; ++k)
          {
            rebound_out[k] = ::cuda::std::apply(vector_element_transform_op<F>{f, k}, in_vecs);
          }
        }
        else
        {
          _CCCL_PRAGMA_UNROLL_FULL()
          for (int k = 0; k < store_vec_size; ++k)
          {
            res[k] = ::cuda::std::apply(vector_element_transform_op<F>{f, k}, in_vecs);
          }
        }
        out_vec[v] = *reinterpret_cast<const store_t*>(res.data());
      }

      // use scalar stores for the tail when element count is not a multiple of store_vec_size
      // implies an always_true predicate, so we store unconditionally.
      for (int idx = (num_vecs * store_vec_size) + threadIdx.x; idx < valid_items; idx += ThreadsPerBlock)
      {
        const char* smem   = smem_base;
        auto fetch_operand = ublkcp_fetch_operand_op<bulk_copy_alignment, tile_padding>{smem, tile_size, idx};
        // spell the element types, so a single input that produces a tuple is not flattened
        out[idx] = ::cuda::std::apply(
          values_transform_op<F>{f},
          ::cuda::std::tuple<decltype(fetch_operand(aligned_ptrs))...>{fetch_operand(aligned_ptrs)...});
      }
      _CCCL_IKET_RANGE_POP(); // ProcessAndStore
      return;
    }
  }

  // fallback when we can't vectorize

  // explicitly calling the tile processing on literal true/false lets the compiler emit it twice
  if (tile_size == valid_items)
  {
    _CUB::detail::transform::ublkcp_process_tile<ThreadsPerBlock, UnrollFactor, bulk_copy_alignment, tile_padding>(
      ::cuda::std::true_type{}, num_elem_per_thread, valid_items, tile_size, smem_base, pred, f, out, aligned_ptrs...);
  }
  else
  {
    _CUB::detail::transform::ublkcp_process_tile<ThreadsPerBlock, UnrollFactor, bulk_copy_alignment, tile_padding>(
      ::cuda::std::false_type{}, num_elem_per_thread, valid_items, tile_size, smem_base, pred, f, out, aligned_ptrs...);
  }
  _CCCL_IKET_RANGE_POP(); // ProcessAndStore
}

template <typename It>
union kernel_arg
{
  aligned_unwrapped_ptr<It> aligned_ptr; // first member is trivial for contiguous iterators
  static_assert(aligned_unwrapped_ptr<It>::unwrappable || ::cuda::std::is_trivial_v<decltype(aligned_ptr)>);
  It iterator; // may not be trivially [default|copy]-constructible

  // Sometimes It is not trivially [default|copy]-constructible (e.g.
  // thrust::normal_iterator<thrust::device_pointer<T>>), so because of
  // https://eel.is/c++draft/class.union#general-note-3, kernel_args's special members are deleted. We work around it by
  // explicitly defining them.
  _CCCL_HOST_DEVICE_API kernel_arg() noexcept {}
  _CCCL_HOST_DEVICE_API ~kernel_arg() noexcept {}

  _CCCL_HOST_DEVICE_API kernel_arg(const kernel_arg& other)
  {
    // since we use kernel_arg only to pass data to the device, the contained data is semantically trivially copyable,
    // even if the type system is telling us otherwise.
    ::cuda::std::memcpy(reinterpret_cast<char*>(this), reinterpret_cast<const char*>(&other), sizeof(kernel_arg));
  }
};

template <typename It>
_CCCL_HOST_DEVICE_API auto make_iterator_kernel_arg(It it) -> kernel_arg<It>
{
  kernel_arg<It> arg;
  // since we switch the active member of the union, we must use placement new or construct_at. This also uses the copy
  // constructor of It, which works in more cases than assignment (e.g. thrust::transform_iterator with
  // non-copy-assignable functor, e.g. in merge sort tests)
  ::cuda::std::__construct_at(&arg.iterator, it);
  return arg;
}

template <typename It>
_CCCL_HOST_DEVICE_API auto make_aligned_base_ptr_kernel_arg(It ptr, unsigned alignment) -> kernel_arg<It>
{
  kernel_arg<It> arg;
  // aligned_ptr may contain an iterator, which may not be assignable, so we construct the active member (see
  // make_iterator_kernel_arg)
  ::cuda::std::__construct_at(&arg.aligned_ptr, ptr, alignment);
  return arg;
}

_CCCL_EXEC_CHECK_DISABLE
template <typename PolicySelector>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEVAL int get_threads_per_block_helper() noexcept
{
  constexpr TransformPolicy policy = _CUB::detail::current_policy<PolicySelector>();
  if constexpr (policy.algorithm == TransformAlgorithm::prefetch)
  {
    return policy.prefetch.threads_per_block;
  }
  else if constexpr (policy.algorithm == TransformAlgorithm::vectorized)
  {
    return policy.vectorized.threads_per_block;
  }
  else
  {
    return policy.async_copy.threads_per_block;
  }
}

// need a variable template to force constant evaluation of get_threads_per_block_helper(), otherwise nvcc will give us
// a "bad attribute argument substitution" error
template <typename PolicySelector>
inline constexpr int get_threads_per_block = _CUB::detail::transform::get_threads_per_block_helper<PolicySelector>();

// There is only one kernel for all algorithms, that dispatches based on the selected policy. It must be instantiated
// with the same arguments for each algorithm. Only the device compiler will then select the implementation. This
// saves some compile-time and binary size.
template <typename PolicySelector,
          typename Offset,
          typename Predicate,
          typename F,
          typename RandomAccessIteratorOut,
          typename... RandomAccessIteratorsIn>
#if _CCCL_HAS_CONCEPTS()
  requires transform_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
__launch_bounds__(get_threads_per_block<PolicySelector>) _CCCL_KERNEL_ATTRIBUTES void transform_kernel(
  const Offset num_items,
  const int num_elem_per_thread,
  [[maybe_unused]] const bool can_vectorize,
  const Predicate pred,
  const F f,
  const RandomAccessIteratorOut out,
  kernel_arg<RandomAccessIteratorsIn>... ins)
{
  _CCCL_ASSERT(blockDim.y == 1 && blockDim.z == 1, "transform_kernel only supports 1D blocks");

  static constexpr TransformPolicy policy = _CUB::detail::current_policy<PolicySelector>();

  if constexpr (policy.algorithm == TransformAlgorithm::prefetch)
  {
    _CUB::detail::transform::transform_kernel_prefetch<policy.prefetch.threads_per_block,
                                                       policy.prefetch.prefetch_byte_stride,
                                                       policy.prefetch.unroll_factor>(
      num_items,
      num_elem_per_thread,
      ::cuda::std::move(pred),
      ::cuda::std::move(f),
      ::cuda::std::move(out),
      ::cuda::std::move(ins.iterator)...);
  }
  else if constexpr (policy.algorithm == TransformAlgorithm::vectorized)
  {
    static_assert(::cuda::std::is_same_v<Predicate, ::cuda::always_true>,
                  "Cannot vectorize transform with a predicate");

    _CUB::detail::transform::transform_kernel_vectorized<
      /*policy*/ policy.vectorized.threads_per_block,
      policy.vectorized.items_per_thread,
      policy.vectorized.vec_size,
      policy.prefetch.prefetch_byte_stride,
      policy.prefetch.unroll_factor>(
      num_items,
      num_elem_per_thread,
      can_vectorize,
      ::cuda::std::move(f),
      ::cuda::std::move(out),
      ::cuda::std::move(ins.iterator)...);
  }
  else if constexpr (policy.algorithm == TransformAlgorithm::ldgsts)
  { // NOLINT(bugprone-branch-clone)
    // we cannot static_assert on nvc++, but custom tunings are unlikely there
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    static_assert(::cuda::std::__always_false_v<Offset>,
                  "TransformPolicy: algorithm must not be TransformAlgorithm::ldgsts when compiling for < sm_80");
#endif
    NV_IF_TARGET(
      NV_PROVIDES_SM_80,
      (_CUB::detail::transform::transform_kernel_ldgsts</*policy*/ policy.async_copy.threads_per_block,
                                                        policy.async_copy.unroll_factor>(
         num_items,
         num_elem_per_thread,
         ::cuda::std::move(pred),
         ::cuda::std::move(f),
         ::cuda::std::move(out),
         ::cuda::std::move(ins.aligned_ptr)...);));
  }
  else if constexpr (policy.algorithm == TransformAlgorithm::ublkcp)
  {
    // we cannot static_assert on nvc++, but custom tunings are unlikely there
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    static_assert(::cuda::std::__always_false_v<Offset>,
                  "TransformPolicy: algorithm must not be TransformAlgorithm::ublkcp when compiling for < sm_90");
#endif
    NV_IF_TARGET(
      NV_PROVIDES_SM_90,
      (_CUB::detail::transform::transform_kernel_ublkcp<policy.async_copy.threads_per_block,
                                                        policy.async_copy.unroll_factor,
                                                        policy.async_copy.store_vec_size>(
         num_items,
         num_elem_per_thread,
         ::cuda::std::move(pred),
         ::cuda::std::move(f),
         ::cuda::std::move(out),
         ::cuda::std::move(ins.aligned_ptr)...);));
  }
  else
  {
    static_assert(!sizeof(Offset), "Algorithm not implemented");
  }
}
} // namespace detail::transform

CUB_NAMESPACE_END

_CCCL_DIAG_POP
