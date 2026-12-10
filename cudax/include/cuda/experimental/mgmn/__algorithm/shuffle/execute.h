// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_EXECUTE_H
#define _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_EXECUTE_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif

#include <thrust/random.h>
#include <thrust/shuffle.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/__algorithm/copy.h>
#include <cuda/__algorithm/fill.h>
#include <cuda/__container/resizable_buffer.h>
#include <cuda/__launch/configuration.h>
#include <cuda/__launch/launch.h>
#include <cuda/__random/random_bijection.h>
#include <cuda/std/__random/philox_engine.h>
#include <cuda/__stream/get_stream.h>
#include <cuda/__utility/no_init.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/zip_view.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/remove_reference.h>
#include <cuda/std/limits>
#include <cuda/std/span>

#include <cuda/experimental/mgmn/__algorithm/common.h>
#include <cuda/experimental/mgmn/__algorithm/shuffle/kernels.h>

#include <vector>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__shuffle
{
_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

template <class _Resource>
struct _LocalShuffleAllocator
{
  using value_type _CCCL_NODEBUG = char;

  static constexpr ::cuda::std::size_t __allocation_alignment = 256;

  _Resource& __resource;
  ::cuda::stream_ref __stream;

  _CCCL_HOST_API char* allocate(::cuda::std::size_t __bytes)
  {
    return static_cast<char*>(__resource.allocate(__stream, __bytes, __allocation_alignment));
  }

  _CCCL_HOST_API void deallocate(char* __ptr, ::cuda::std::size_t __bytes)
  {
    __resource.deallocate(__stream, __ptr, __bytes, __allocation_alignment);
  }
};

template <class _Resource, class _Up>
using _BufferFor _CCCL_NODEBUG = typename _Resource::default_queries::template rebind<::cuda::__resizable_buffer, _Up>;

template <class _Comms, class _Envs, class _Inputs, class _Sizes, class _Outputs>
_CCCL_HOST_API void
__execute(_Comms&& __comms, _Envs&& __envs, _Inputs&& __inputs, _Sizes&& __sizes, _Outputs&& __outputs, _IndexT __seed)
{
  using _Env _CCCL_NODEBUG      = ::cuda::std::ranges::range_value_t<_Envs>;
  using _InputIt _CCCL_NODEBUG  = ::cuda::std::remove_cvref_t<::cuda::std::ranges::range_reference_t<_Inputs>>;
  using _Tp _CCCL_NODEBUG       = ::cuda::std::iter_value_t<_InputIt>;
  using _Resource _CCCL_NODEBUG = ::cuda::experimental::mgmn::__detail::__resource_type_for<_Env>;

  static_assert(::cuda::std::is_trivially_copyable_v<_Tp>, "Shuffle payloads must be trivially copyable");
  static_assert(::cuda::std::is_integral_v<::cuda::std::ranges::range_value_t<_Sizes>>,
                "Shuffle sizes must be integers");

  const auto __local_ranks = ::cuda::std::ranges::size(__comms);
  const _IndexT __ranks    = static_cast<_IndexT>(::cuda::std::ranges::begin(__comms)->size());

  if (__ranks == 1)
  {
    for (auto&& [__env, __input, __sz, __output] : ::cuda::std::ranges::views::zip(__envs, __inputs, __sizes, __outputs))
    {
      if constexpr (::cuda::std::is_signed_v<::cuda::std::remove_cvref_t<decltype(__sz)>>)
      {
        _CCCL_VERIFY(__sz >= 0, "Shuffle sizes must be nonnegative");
      }

      const auto __local_n = static_cast<_IndexT>(__sz);

      if (__local_n > 0)
      {
        const auto __stream = ::cuda::get_stream(__env);
        const ::cuda::__ensure_current_context __ctx{__stream};
        auto&& __resource = __resource_from_env(__env, __stream.__logical_device());
        _LocalShuffleAllocator<::cuda::std::remove_reference_t<decltype(__resource)>> __alloc{__resource, __stream};
        ::thrust::ranlux48 __local_rng{__seed};

        ::thrust::shuffle_copy(
          ::thrust::cuda::par_nosync(__alloc).on(__stream.get()), __input, __input + __local_n, __output, __local_rng);
      }
    }
    return;
  }

  struct _RankState
  {
    _BufferFor<_Resource, _IndexT> __sizes_buf;
    _BufferFor<_Resource, _IndexT> __prefix_buf;
    _BufferFor<_Resource, _IndexT> __counts_buf;
    _BufferFor<_Resource, _IndexT> __cursors_buf;
    _BufferFor<_Resource, _IndexT> __recv_counts_buf;
    _BufferFor<_Resource, _Tp> __send_buf;
    _BufferFor<_Resource, _Tp> __recv_buf;
    ::std::vector<::cuda::std::size_t> __send_counts;
    ::std::vector<::cuda::std::size_t> __send_offsets;
    ::std::vector<::cuda::std::size_t> __recv_counts;
    ::std::vector<::cuda::std::size_t> __recv_offsets;
    _IndexT __local_count{};
  };

  ::std::vector<_RankState> __states;

  __states.reserve(__local_ranks);

  // 1. Gather per-rank sizes to compute global prefix sums and total N.
  for (auto&& [__comm, __env, __sz] : ::cuda::std::ranges::views::zip(__comms, __envs, __sizes))
  {
    if constexpr (::cuda::std::is_signed_v<::cuda::std::remove_cvref_t<decltype(__sz)>>)
    {
      _CCCL_VERIFY(__sz >= 0, "Shuffle sizes must be nonnegative");
    }
    _CCCL_VERIFY(static_cast<_IndexT>(__sz) <= ::cuda::std::numeric_limits<::cuda::std::size_t>::max() / sizeof(_Tp),
                 "Shuffle allocation size overflow");

    const auto __local_n     = static_cast<_IndexT>(__sz);
    const auto __stream      = ::cuda::get_stream(__env);
    const auto& __resource   = __resource_from_env(__env, __stream.__logical_device());
    const auto& __buffer_env = __sanitize_buffer_env(__env);

    __states.push_back(_RankState{
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __ranks, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __ranks + 1, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __ranks, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __ranks, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __ranks, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _Tp>{__stream, __resource, __local_n, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _Tp>{__stream, __resource, __local_n, ::cuda::no_init, __buffer_env},
      ::std::vector<::cuda::std::size_t>(__ranks),
      ::std::vector<::cuda::std::size_t>(__ranks),
      ::std::vector<::cuda::std::size_t>(__ranks),
      ::std::vector<::cuda::std::size_t>(__ranks),
      __local_n});

    auto& __st = __states.back();

    ::cuda::copy_bytes(
      __stream,
      ::cuda::std::span<const _IndexT>{&__local_n, 1},
      ::cuda::std::span<_IndexT>{__st.__sizes_buf.data() + __comm.rank(), 1},
      ::cuda::copy_configuration{
        ::cuda::host_memory_location, __stream.device(), ::cuda::source_access_order::during_api_call});
  }

  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __st] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_gather(
        __guard, __st.__sizes_buf.data() + __comm.rank(), __st.__sizes_buf.data(), 1, __st.__sizes_buf.stream());
    }
  }

  ::std::vector<_IndexT> __host_sizes(__ranks);
  {
    const auto& __sizes_buf = __states.front().__sizes_buf;
    const auto __stream     = __sizes_buf.stream();

    ::cuda::copy_bytes(
      __stream,
      __sizes_buf,
      ::cuda::std::span{__host_sizes},
      ::cuda::copy_configuration{__stream.device(), ::cuda::host_memory_location, ::cuda::source_access_order::stream});
    __stream.sync();
  }
  for (auto& __st : __states)
  {
    __st.__sizes_buf.destroy();
  }

  ::std::vector<_IndexT> __prefix(__ranks + 1, 0);
  bool __is_uniform = (__ranks > 0 && __host_sizes[0] > 0);

  for (_IndexT __r = 0; __r < __ranks; ++__r)
  {
    _CCCL_VERIFY(__host_sizes[__r] <= ::cuda::std::numeric_limits<_IndexT>::max() - __prefix[__r],
                 "Shuffle global size overflow");
    __prefix[__r + 1] = __prefix[__r] + __host_sizes[__r];
    if (__host_sizes[__r] != __host_sizes[0])
    {
      __is_uniform = false;
    }
  }

  const _IndexT __total_n      = __prefix[__ranks];
  const _IndexT __uniform_size = __is_uniform ? __host_sizes[0] : 0;

  if (__total_n == 0)
  {
    return;
  }

  // Build identical global Feistel random_bijection on every rank from shared seed.
  ::cuda::std::philox4x64 __bijection_rng{__seed};
  const ::cuda::random_bijection<_IndexT> __bijection{__total_n, __bijection_rng};

  // 2. Pass 1: histogram destination ranks on each GPU.
  for (auto&& [__comm, __st] : ::cuda::std::ranges::views::zip(__comms, __states))
  {
    const auto __stream = __st.__counts_buf.stream();

    ::cuda::fill_bytes(__stream, __st.__counts_buf, 0);
    if (!__is_uniform)
    {
      ::cuda::copy_bytes(
        __stream,
        ::cuda::std::span<const _IndexT>{__prefix},
        __st.__prefix_buf,
        ::cuda::copy_configuration{
          ::cuda::host_memory_location, __stream.device(), ::cuda::source_access_order::during_api_call});
    }

    if (__st.__local_count > 0)
    {
      const auto __blocks = static_cast<unsigned>(
        ::cuda::std::min<_IndexT>(__max_blocks, (__st.__local_count - 1) / __threads_per_block + 1));
      const auto __dims =
        ::cuda::make_hierarchy(::cuda::grid_dims(__blocks), ::cuda::block_dims<__threads_per_block>());
      const auto __launch_histogram = [&](const auto&... __opts) -> void {
        ::cuda::launch(
          __stream,
          ::cuda::make_config(__dims, __opts...),
          _Histogram<(sizeof...(__opts) != 0), decltype(__bijection)>{
            __bijection,
            __prefix[__comm.rank()],
            __st.__local_count,
            __st.__prefix_buf.data(),
            __ranks,
            __uniform_size,
            __st.__counts_buf.data()});
      };

      // HistogramEven over lazy destination ranks needs global scratch and stops
      // privatizing in shared memory above 256 bins. Keep shared counters up to 1024 ranks.
      if (__ranks <= __max_smem_ranks)
      {
        __launch_histogram(::cuda::dynamic_shared_memory<_IndexT[]>(__ranks));
      }
      else
      {
        __launch_histogram();
      }
    }
  }

  // 3. Exchange send_counts via Alltoall so each rank knows recv_counts.
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __st] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_to_all(__guard, __st.__counts_buf.data(), __st.__recv_counts_buf.data(), 1, __st.__counts_buf.stream());
    }
  }

  // 4. Copy small count metadata to host, compute prefix sums, and upload cursors.
  ::std::vector<::std::vector<_IndexT>> __host_send_counts(__local_ranks);
  ::std::vector<::std::vector<_IndexT>> __host_recv_counts(__local_ranks);

  for (auto&& [__st, __send, __recv] :
       ::cuda::std::ranges::views::zip(__states, __host_send_counts, __host_recv_counts))
  {
    const auto __stream = __st.__counts_buf.stream();
    const ::cuda::copy_configuration __config{
      __stream.device(), ::cuda::host_memory_location, ::cuda::source_access_order::stream};

    __send.resize(__ranks);
    __recv.resize(__ranks);
    ::cuda::copy_bytes(__stream, __st.__counts_buf, ::cuda::std::span{__send}, __config);
    ::cuda::copy_bytes(__stream, __st.__recv_counts_buf, ::cuda::std::span{__recv}, __config);
  }
  for (auto& __st : __states)
  {
    __st.__counts_buf.stream().sync();
    __st.__counts_buf.destroy();
    __st.__recv_counts_buf.destroy();
  }

  for (::std::size_t __idx = 0; __idx < __local_ranks; ++__idx)
  {
    auto& __st = __states[__idx];
    ::std::vector<_IndexT> __send_offsets(__ranks);
    _IndexT __s_off = 0;
    _IndexT __r_off = 0;

    for (_IndexT __r = 0; __r < __ranks; ++__r)
    {
      __st.__send_counts[__r]  = static_cast<::cuda::std::size_t>(__host_send_counts[__idx][__r]);
      __st.__send_offsets[__r] = static_cast<::cuda::std::size_t>(__s_off);
      __send_offsets[__r]      = __s_off;
      __s_off += __host_send_counts[__idx][__r];

      __st.__recv_counts[__r]  = static_cast<::cuda::std::size_t>(__host_recv_counts[__idx][__r]);
      __st.__recv_offsets[__r] = static_cast<::cuda::std::size_t>(__r_off);
      __r_off += __host_recv_counts[__idx][__r];
    }
    _CCCL_ASSERT(__s_off == __st.__local_count && __r_off == __st.__local_count,
                 "Shuffle counts must preserve rank sizes");

    const auto __stream = __st.__cursors_buf.stream();

    ::cuda::copy_bytes(
      __stream,
      ::cuda::std::span<const _IndexT>{__send_offsets},
      __st.__cursors_buf,
      ::cuda::copy_configuration{
        ::cuda::host_memory_location, __stream.device(), ::cuda::source_access_order::during_api_call});
  }

  // 5. Pass 2: scatter local elements into send_buf grouped by destination rank.
  for (auto&& [__comm, __st, __input] : ::cuda::std::ranges::views::zip(__comms, __states, __inputs))
  {
    if (__st.__local_count > 0)
    {
      const auto __stream = __st.__send_buf.stream();
      const auto __blocks = static_cast<unsigned>(
        ::cuda::std::min<_IndexT>(__max_blocks, (__st.__local_count - 1) / __threads_per_block + 1));

      if (__ranks <= __max_smem_ranks)
      {
        const auto __cfg = ::cuda::make_config(
          ::cuda::grid_dims(__blocks),
          ::cuda::block_dims<__threads_per_block>(),
          ::cuda::dynamic_shared_memory<_IndexT[]>(__ranks));

        ::cuda::launch(
          __stream,
          __cfg,
          _ScatterShared<_InputIt, _Tp, decltype(__bijection)>{
            __input,
            __bijection,
            __prefix[__comm.rank()],
            __st.__local_count,
            __st.__prefix_buf.data(),
            __ranks,
            __uniform_size,
            __st.__cursors_buf.data(),
            __st.__send_buf.data()});
      }
      else
      {
        const auto __cfg = ::cuda::make_config(::cuda::grid_dims(__blocks), ::cuda::block_dims<__threads_per_block>());

        ::cuda::launch(
          __stream,
          __cfg,
          _ScatterGlobal<_InputIt, _Tp, decltype(__bijection)>{
            __input,
            __bijection,
            __prefix[__comm.rank()],
            __st.__local_count,
            __st.__prefix_buf.data(),
            __ranks,
            __uniform_size,
            __st.__cursors_buf.data(),
            __st.__send_buf.data()});
      }
    }

    // Deallocate on the same stream so Pass 2 can finish using the scratch.
    __st.__prefix_buf.destroy();
    __st.__cursors_buf.destroy();
  }

  // 6. Single Alltoallv of raw values (no destination metadata on the wire).
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __st] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_to_all_v(
        __guard,
        __st.__send_buf.data(),
        __st.__send_counts.data(),
        __st.__send_offsets.data(),
        __st.__recv_buf.data(),
        __st.__recv_counts.data(),
        __st.__recv_offsets.data(),
        __st.__send_buf.stream());
    }
  }

  // 7. Release send_buf immediately, then run one local thrust::shuffle_copy into output.
  for (auto&& [__comm, __st, __env, __output] : ::cuda::std::ranges::views::zip(__comms, __states, __envs, __outputs))
  {
    const auto __stream = __st.__recv_buf.stream();

    __st.__send_buf.destroy(__stream);

    if (__st.__local_count > 0)
    {
      const ::cuda::__ensure_current_context __ctx{__stream};
      auto&& __resource = ::cuda::experimental::mgmn::__detail::__resource_from_env(__env, __stream.__logical_device());
      _LocalShuffleAllocator<::cuda::std::remove_reference_t<decltype(__resource)>> __alloc{__resource, __stream};
      // SplitMix64 finalizer with its fixed increment; mix rank and seed separately.
      const auto __mix = [](_IndexT __value) noexcept -> _IndexT {
        __value += 0x9e3779b97f4a7c15ULL;
        __value = (__value ^ (__value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        __value = (__value ^ (__value >> 27)) * 0x94d049bb133111ebULL;
        return __value ^ (__value >> 31);
      };
      const _IndexT __rank_seed = __mix(__seed ^ __mix(static_cast<_IndexT>(__comm.rank())));
      ::thrust::ranlux48 __local_rng{__rank_seed};

      ::thrust::shuffle_copy(
        ::thrust::cuda::par_nosync(__alloc).on(__stream.get()),
        __st.__recv_buf.data(),
        __st.__recv_buf.data() + __st.__local_count,
        __output,
        __local_rng);
    }
  }
}

_CCCL_END_NAMESPACE_ARCH_DEPENDENT
} // namespace __detail::__shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_EXECUTE_H
