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

#include <cub/device/device_transform.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__algorithm/copy.h>
#include <cuda/__algorithm/fill.h>
#include <cuda/__container/resizable_buffer.h>
#include <cuda/__container/simple_vector.h>
#include <cuda/__iterator/permutation_iterator.h>
#include <cuda/__iterator/shuffle_iterator.h>
#include <cuda/__launch/configuration.h>
#include <cuda/__launch/launch.h>
#include <cuda/__random/random_bijection.h>
#include <cuda/__stream/get_stream.h>
#include <cuda/__utility/no_init.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__random/philox_engine.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/zip_view.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/limits>
#include <cuda/std/span>

#include <cuda/experimental/mgmn/__algorithm/common.h>
#include <cuda/experimental/mgmn/__algorithm/shuffle/kernels.h>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__shuffle
{
_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

template <class _Resource, class _Up>
using _BufferFor _CCCL_NODEBUG = typename _Resource::default_queries::template rebind<::cuda::__resizable_buffer, _Up>;

template <class _Env, class _InputIt, class _OutputIt>
_CCCL_HOST_API void
__local_shuffle_copy(const _Env& __env, _InputIt __input, _IndexT __local_n, _OutputIt __output, _IndexT __seed)
{
  if (__local_n == 0)
  {
    return;
  }

  const auto __stream = ::cuda::get_stream(__env);
  ::cuda::std::philox4x64 __local_rng{__seed};
  const auto __shuffled_it = ::cuda::make_permutation_iterator(
    __input, ::cuda::shuffle_iterator<_IndexT>{::cuda::random_bijection<_IndexT>{__local_n, __local_rng}});

  __CUDAX_MULTI_GPU_DISPATCH(
    __stream,
    CUB_NS_QUALIFIER::DeviceTransform::Transform,
    __shuffled_it,
    __output,
    __local_n,
    ::cuda::std::identity{},
    __env);
}

template <class _Envs, class _Inputs, class _Sizes, class _Outputs>
_CCCL_HOST_API void
__execute_single_rank(_Envs&& __envs, _Inputs&& __inputs, _Sizes&& __sizes, _Outputs&& __outputs, _IndexT __seed)
{
  using _Env _CCCL_NODEBUG      = ::cuda::std::ranges::range_value_t<_Envs>;
  using _InputIt _CCCL_NODEBUG  = ::cuda::std::remove_cvref_t<::cuda::std::ranges::range_reference_t<_Inputs>>;
  using _Tp _CCCL_NODEBUG       = ::cuda::std::iter_value_t<_InputIt>;
  using _Resource _CCCL_NODEBUG = ::cuda::experimental::mgmn::__detail::__resource_type_for<_Env>;

  for (auto&& [__env, __input, __sz, __output] : ::cuda::std::ranges::views::zip(__envs, __inputs, __sizes, __outputs))
  {
    if constexpr (::cuda::std::is_signed_v<::cuda::std::remove_cvref_t<decltype(__sz)>>)
    {
      _CCCL_VERIFY(__sz >= 0, "Shuffle sizes must be nonnegative");
    }

    const auto __local_n = static_cast<_IndexT>(__sz);

    if (__local_n == 0)
    {
      continue;
    }

    if constexpr (::cuda::std::is_same_v<_InputIt, ::cuda::std::remove_cvref_t<decltype(__output)>>)
    {
      if (__input == __output)
      {
        _CCCL_VERIFY(__local_n <= ::cuda::std::numeric_limits<::cuda::std::size_t>::max() / sizeof(_Tp),
                     "Shuffle allocation size overflow");

        const auto __stream = ::cuda::get_stream(__env);
        const auto& __resource =
          ::cuda::experimental::mgmn::__detail::__resource_from_env(__env, __stream.__logical_device());
        const auto& __buffer_env = ::cuda::experimental::mgmn::__detail::__sanitize_buffer_env(__env);
        _BufferFor<_Resource, _Tp> __staged{__stream, __resource, __local_n, ::cuda::no_init, __buffer_env};

        __CUDAX_MULTI_GPU_DISPATCH(
          __stream,
          CUB_NS_QUALIFIER::DeviceTransform::Transform,
          __input,
          __staged.data(),
          __local_n,
          ::cuda::std::identity{},
          __env);
        ::cuda::experimental::mgmn::__detail::__shuffle::__local_shuffle_copy(
          __env, __staged.data(), __local_n, __output, __seed);
        continue;
      }
    }

    ::cuda::experimental::mgmn::__detail::__shuffle::__local_shuffle_copy(
      __env, __input, __local_n, __output, __seed);
  }
}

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
    ::cuda::experimental::mgmn::__detail::__shuffle::__execute_single_rank(
      __envs, __inputs, __sizes, __outputs, __seed);
    return;
  }

  const _IndexT __meta_primary_offset = 0;
  const _IndexT __meta_recv_offset    = __ranks;
  const _IndexT __meta_prefix_offset  = 2 * __ranks;
  const _IndexT __meta_total_size     = 3 * __ranks + 1;

  struct _RankState
  {
    _BufferFor<_Resource, _IndexT> __meta_buf;
    _BufferFor<_Resource, _Tp> __send_buf;
    _BufferFor<_Resource, _Tp> __recv_buf;
    ::cuda::__simple_vector<::cuda::std::size_t> __send_counts;
    ::cuda::__simple_vector<::cuda::std::size_t> __send_offsets;
    ::cuda::__simple_vector<::cuda::std::size_t> __recv_counts;
    ::cuda::__simple_vector<::cuda::std::size_t> __recv_offsets;
    _IndexT __local_count{};
  };

  ::cuda::__simple_vector<_RankState> __states{__local_ranks, ::cuda::no_init};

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
    const auto& __resource =
      ::cuda::experimental::mgmn::__detail::__resource_from_env(__env, __stream.__logical_device());
    const auto& __buffer_env = ::cuda::experimental::mgmn::__detail::__sanitize_buffer_env(__env);
    const auto __ranks_sz    = static_cast<::cuda::std::size_t>(__ranks);

    auto& __st = __states.emplace_back(_RankState{
      _BufferFor<_Resource, _IndexT>{__stream, __resource, __meta_total_size, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _Tp>{__stream, __resource, __local_n, ::cuda::no_init, __buffer_env},
      _BufferFor<_Resource, _Tp>{__stream, __resource, __local_n, ::cuda::no_init, __buffer_env},
      ::cuda::__simple_vector<::cuda::std::size_t>{__ranks_sz, ::cuda::no_init},
      ::cuda::__simple_vector<::cuda::std::size_t>{__ranks_sz, ::cuda::no_init},
      ::cuda::__simple_vector<::cuda::std::size_t>{__ranks_sz, ::cuda::no_init},
      ::cuda::__simple_vector<::cuda::std::size_t>{__ranks_sz, ::cuda::no_init},
      __local_n});

    ::cuda::copy_bytes(
      __stream,
      ::cuda::std::span<const _IndexT>{&__local_n, /*__count=*/1},
      ::cuda::std::span<_IndexT>{__st.__meta_buf.data() + __comm.rank(), /*__count=*/1},
      ::cuda::copy_configuration{
        ::cuda::host_memory_location, __stream.device(), ::cuda::source_access_order::during_api_call});
  }

  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __st] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_gather(__guard,
                        __st.__meta_buf.data() + __comm.rank(),
                        __st.__meta_buf.data(),
                        /*__count=*/1,
                        __st.__meta_buf.stream());
    }
  }

  ::cuda::__simple_vector<_IndexT> __host_sizes{static_cast<::cuda::std::size_t>(__ranks), ::cuda::no_init};
  for (_IndexT __r = 0; __r < __ranks; ++__r)
  {
    __host_sizes.emplace_back();
  }
  {
    const auto& __meta_buf = __states[0].__meta_buf;
    const auto __stream    = __meta_buf.stream();

    ::cuda::copy_bytes(
      __stream,
      ::cuda::std::span<const _IndexT>{__meta_buf.data(), __ranks},
      ::cuda::std::span{__host_sizes},
      ::cuda::copy_configuration{__stream.device(), ::cuda::host_memory_location, ::cuda::source_access_order::stream});
    __stream.sync();
  }

  ::cuda::__simple_vector<_IndexT> __prefix{static_cast<::cuda::std::size_t>(__ranks + 1), ::cuda::no_init};
  __prefix.emplace_back(0);
  bool __is_uniform = (__ranks > 0 && __host_sizes[0] > 0);

  for (_IndexT __r = 0; __r < __ranks; ++__r)
  {
    _CCCL_VERIFY(__host_sizes[__r] <= ::cuda::std::numeric_limits<_IndexT>::max() - __prefix[__r],
                 "Shuffle global size overflow");
    __prefix.emplace_back(__prefix[__r] + __host_sizes[__r]);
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
    const auto __stream  = __st.__meta_buf.stream();
    auto* __counts_ptr   = __st.__meta_buf.data();
    auto* __prefix_ptr   = __st.__meta_buf.data() + __meta_prefix_offset;

    ::cuda::fill_bytes(__stream, ::cuda::std::span<_IndexT>{__counts_ptr, __ranks}, /*__value=*/0);
    if (!__is_uniform)
    {
      ::cuda::copy_bytes(
        __stream,
        ::cuda::std::span<const _IndexT>{__prefix},
        ::cuda::std::span<_IndexT>{__prefix_ptr, __ranks + 1},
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
            __prefix_ptr,
            __ranks,
            __uniform_size,
            __counts_ptr});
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
      __comm.all_to_all(__guard,
                        __st.__meta_buf.data(),
                        __st.__meta_buf.data() + __meta_recv_offset,
                        /*__count=*/1,
                        __st.__meta_buf.stream());
    }
  }

  // 4. Copy small count metadata to host, compute prefix sums, and upload cursors.
  const auto __ranks_sz            = static_cast<::cuda::std::size_t>(__ranks);
  const auto __total_count_entries = __local_ranks * __ranks_sz;
  ::cuda::__simple_vector<_IndexT> __host_send_counts{__total_count_entries, ::cuda::no_init};
  ::cuda::__simple_vector<_IndexT> __host_recv_counts{__total_count_entries, ::cuda::no_init};

  for (::cuda::std::size_t __i = 0; __i < __total_count_entries; ++__i)
  {
    __host_send_counts.emplace_back();
    __host_recv_counts.emplace_back();
  }

  for (::cuda::std::size_t __idx = 0; __idx < __local_ranks; ++__idx)
  {
    auto& __st          = __states[__idx];
    const auto __stream = __st.__meta_buf.stream();
    const ::cuda::copy_configuration __config{
      __stream.device(), ::cuda::host_memory_location, ::cuda::source_access_order::stream};
    const auto __base = __idx * __ranks_sz;

    ::cuda::copy_bytes(__stream,
                       ::cuda::std::span<const _IndexT>{__st.__meta_buf.data(), __ranks_sz},
                       ::cuda::std::span<_IndexT>{__host_send_counts.data() + __base, __ranks_sz},
                       __config);
    ::cuda::copy_bytes(__stream,
                       ::cuda::std::span<const _IndexT>{__st.__meta_buf.data() + __meta_recv_offset, __ranks_sz},
                       ::cuda::std::span<_IndexT>{__host_recv_counts.data() + __base, __ranks_sz},
                       __config);
  }
  for (auto& __st : __states)
  {
    __st.__meta_buf.stream().sync();
  }

  for (::cuda::std::size_t __idx = 0; __idx < __local_ranks; ++__idx)
  {
    auto& __st = __states[__idx];
    ::cuda::__simple_vector<_IndexT> __send_offsets{__ranks_sz, ::cuda::no_init};
    const auto __base = __idx * __ranks_sz;
    _IndexT __s_off   = 0;
    _IndexT __r_off   = 0;

    for (_IndexT __r = 0; __r < __ranks; ++__r)
    {
      const auto __send_c = __host_send_counts[__base + __r];
      const auto __recv_c = __host_recv_counts[__base + __r];

      __st.__send_counts.emplace_back(static_cast<::cuda::std::size_t>(__send_c));
      __st.__send_offsets.emplace_back(static_cast<::cuda::std::size_t>(__s_off));
      __send_offsets.emplace_back(__s_off);
      __s_off += __send_c;

      __st.__recv_counts.emplace_back(static_cast<::cuda::std::size_t>(__recv_c));
      __st.__recv_offsets.emplace_back(static_cast<::cuda::std::size_t>(__r_off));
      __r_off += __recv_c;
    }
    _CCCL_ASSERT(__s_off == __st.__local_count && __r_off == __st.__local_count,
                 "Shuffle counts must preserve rank sizes");

    const auto __stream = __st.__meta_buf.stream();

    ::cuda::copy_bytes(
      __stream,
      ::cuda::std::span<const _IndexT>{__send_offsets},
      ::cuda::std::span<_IndexT>{__st.__meta_buf.data(), __ranks},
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

      const auto __dims =
        ::cuda::make_hierarchy(::cuda::grid_dims(__blocks), ::cuda::block_dims<__threads_per_block>());
      const auto __launch_scatter = [&](const auto&... __opts) -> void {
        ::cuda::launch(
          __stream,
          ::cuda::make_config(__dims, __opts...),
          _Scatter<(sizeof...(__opts) != 0), _InputIt, _Tp, decltype(__bijection)>{
            __input,
            __bijection,
            __prefix[__comm.rank()],
            __st.__local_count,
            __st.__meta_buf.data() + __meta_prefix_offset,
            __ranks,
            __uniform_size,
            __st.__meta_buf.data() + __meta_primary_offset,
            __st.__send_buf.data()});
      };

      if (__ranks <= __max_smem_ranks)
      {
        __launch_scatter(::cuda::dynamic_shared_memory<_IndexT[]>(__ranks));
      }
      else
      {
        __launch_scatter();
      }
    }

    // Deallocate on the same stream so Pass 2 can finish using the scratch.
    __st.__meta_buf.destroy();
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

  // 7. Release send_buf immediately, then run one local shuffle into output.
  for (auto&& [__comm, __st, __env, __output] : ::cuda::std::ranges::views::zip(__comms, __states, __envs, __outputs))
  {
    const auto __stream = __st.__recv_buf.stream();

    __st.__send_buf.destroy(__stream);

    if (__st.__local_count == 0)
    {
      continue;
    }

    ::cuda::std::philox4x64 __rank_rng{__seed};

    __rank_rng.discard(static_cast<_IndexT>(__comm.rank()));
    ::cuda::experimental::mgmn::__detail::__shuffle::__local_shuffle_copy(
      __env, __st.__recv_buf.data(), __st.__local_count, __output, __rank_rng());
  }
}

_CCCL_END_NAMESPACE_ARCH_DEPENDENT
} // namespace __detail::__shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_EXECUTE_H
