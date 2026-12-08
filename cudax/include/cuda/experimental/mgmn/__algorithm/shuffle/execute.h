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

#include <cub/device/device_scan.cuh>
#include <cub/device/device_transform.cuh>

#include <thrust/random.h>
#include <thrust/shuffle.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/__algorithm/copy.h>
#include <cuda/__algorithm/fill.h>
#include <cuda/__container/resizable_buffer.h>
#include <cuda/__container/simple_vector.h>
#include <cuda/__launch/configuration.h>
#include <cuda/__launch/launch.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/zip_view.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/is_trivially_copy_assignable.h>
#include <cuda/std/__type_traits/is_trivially_copy_constructible.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/is_trivially_move_assignable.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/limits>
#include <cuda/std/span>

#include <cuda/experimental/mgmn/__algorithm/common.h>
#include <cuda/experimental/mgmn/__algorithm/shuffle/kernels.h>

#include <vector>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN
namespace __detail::__hashgraph_shuffle
{
template <class _Resource>
struct _LocalShuffleAllocator
{
  using value_type = char;
  _Resource& __resource_;
  ::cuda::stream_ref __stream_;

  _CCCL_HOST_API char* allocate(::cuda::std::size_t __bytes)
  {
    return static_cast<char*>(__resource_.allocate(__stream_, __bytes, 256));
  }

  _CCCL_HOST_API void deallocate(char* __ptr, ::cuda::std::size_t __bytes)
  {
    __resource_.deallocate(__stream_, __ptr, __bytes, 256);
  }
};

template <class _Buffer>
[[nodiscard]] _CCCL_HOST_API ::std::vector<typename _Buffer::value_type> __copy_metadata_to_host(const _Buffer& __buffer)
{
  using _Tp _CCCL_NODEBUG = typename _Buffer::value_type;
  ::std::vector<_Tp> __host(__buffer.size());

  // The caller synchronizes the stream before reading or releasing the host buffer.
  ::cuda::copy_bytes(
    __buffer.stream(),
    __buffer,
    ::cuda::std::span<_Tp>{__host},
    ::cuda::copy_configuration{
      __buffer.stream().device(), ::cuda::host_memory_location, ::cuda::source_access_order::stream});
  return __host;
}

template <class _Kernel, class... _Args>
_CCCL_HOST_API void __launch(::cuda::stream_ref __stream, _IndexT __count, _Kernel __kernel, _Args... __args)
{
  if (__count != 0)
  {
    constexpr _IndexT __max_blocks = 4096;
    const auto __blocks =
      static_cast<unsigned>(::cuda::std::min(__max_blocks, (__count - 1) / __threads_per_block + 1));
    const auto __config = ::cuda::make_config(::cuda::grid_dims(__blocks), ::cuda::block_dims<__threads_per_block>());

    ::cuda::launch(__stream, __config, __kernel, __args...);
  }
}

template <class _Tp, class _Env>
struct _RankState
{
  using _Resource _CCCL_NODEBUG = ::cuda::experimental::mgmn::__detail::__resource_type_for<_Env>;
  template <class _Up>
  using _Buffer _CCCL_NODEBUG = typename _Resource::default_queries::template rebind<::cuda::__resizable_buffer, _Up>;

  template <class _Up>
  [[nodiscard]] _CCCL_HOST_API static _Buffer<_Up> __make(_IndexT __size, const _Env& __env)
  {
    const auto __stream = ::cuda::get_stream(__env);

    return _Buffer<_Up>{
      __stream,
      ::cuda::experimental::mgmn::__detail::__resource_from_env(__env, __stream.__logical_device()),
      __size,
      ::cuda::no_init,
      ::cuda::experimental::mgmn::__detail::__sanitize_buffer_env(__env)};
  }

  _Buffer<_IndexT> __sizes_;
  _Buffer<_IndexT> __coarse_;
  _Buffer<_IndexT> __global_coarse_;
  _Buffer<_IndexT> __splits_;
  _Buffer<_IndexT> __counts_;
  _Buffer<_IndexT> __offsets_;
  _Buffer<_IndexT> __cursors_;
  _Buffer<_IndexT> __destinations_;
  _Buffer<_IndexT> __recv_counts_;
  _Buffer<_Record<_Tp>> __input_;
  _Buffer<_Record<_Tp>> __packed_;
  _Buffer<_Record<_Tp>> __work_buffer_1_;
  _Buffer<_Record<_Tp>> __work_buffer_2_;
  ::std::vector<::cuda::std::size_t> __send_counts_;
  ::std::vector<::cuda::std::size_t> __send_offsets_;
  ::std::vector<::cuda::std::size_t> __receive_counts_;
  ::std::vector<::cuda::std::size_t> __receive_offsets_;
  ::std::vector<_IndexT> __host_splits_;

  _CCCL_HOST_API _RankState(_IndexT __count, _IndexT __ranks, _IndexT __coarse_bins, const _Env& __env)
      : __sizes_{__make<_IndexT>(__ranks, __env)}
      , __coarse_{__make<_IndexT>(__coarse_bins, __env)}
      , __global_coarse_{__make<_IndexT>(__coarse_bins, __env)}
      , __splits_{__make<_IndexT>(__ranks + 1, __env)}
      , __counts_{__make<_IndexT>(__ranks + 1, __env)}
      , __offsets_{__make<_IndexT>(__ranks + 1, __env)}
      , __cursors_{__make<_IndexT>(__ranks + 1, __env)}
      , __destinations_{__make<_IndexT>(__count, __env)}
      , __recv_counts_{__make<_IndexT>(__ranks, __env)}
      , __input_{__make<_Record<_Tp>>(__count, __env)}
      , __packed_{__make<_Record<_Tp>>(__count, __env)}
      , __work_buffer_1_{__make<_Record<_Tp>>(0, __env)}
      , __work_buffer_2_{__make<_Record<_Tp>>(0, __env)}
      , __send_counts_(__ranks)
      , __send_offsets_(__ranks)
      , __receive_counts_(__ranks)
      , __receive_offsets_(__ranks)
      , __host_splits_(__ranks + 1)
  {}

  template <class _Bin>
  _CCCL_HOST_API void
  __build(const _Buffer<_Record<_Tp>>& __source,
          _Buffer<_Record<_Tp>>& __destination,
          _IndexT __bins,
          _Bin __bin,
          const _Env& __env)
  {
    const auto __stream = __input_.stream();

    __counts_.resize_discard(__stream, __bins + 1, ::cuda::no_init);
    __offsets_.resize_discard(__stream, __bins + 1, ::cuda::no_init);
    __cursors_.resize_discard(__stream, __bins + 1, ::cuda::no_init);
    __destinations_.resize_discard(__stream, __source.size(), ::cuda::no_init);
    ::cuda::fill_bytes(__stream, ::cuda::std::span{__counts_.data(), __counts_.size()}, 0);
    ::cuda::fill_bytes(__stream, ::cuda::std::span{__cursors_.data(), __cursors_.size()}, 0);
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__launch(
      __stream,
      __source.size(),
      __count<_Tp, _Bin>,
      __source.data(),
      __source.size(),
      __bin,
      __bins,
      __counts_.data(),
      __destinations_.data());
    __CUDAX_MULTI_GPU_DISPATCH(
      __stream, CUB_NS_QUALIFIER::DeviceScan::ExclusiveSum, __counts_.data(), __offsets_.data(), __bins + 1, __env);
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__launch(
      __stream,
      __source.size(),
      __pack<_Tp>,
      __source.data(),
      __destination.data(),
      __source.size(),
      __destinations_.data(),
      __offsets_.data(),
      __cursors_.data(),
      __bins);
  }
};

_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

template <class _Tp, bool _ByValue>
struct _ExtractValue
{
  using _Result _CCCL_NODEBUG = ::cuda::std::conditional_t<_ByValue, _Tp, const _Tp&>;

  [[nodiscard]] _CCCL_HOST_DEVICE_API _Result operator()(const _Record<_Tp>& __record) const noexcept
  {
    return __record.__value_;
  }
};

// Extract from owned records into a disjoint output range, including for public in-place shuffle.
template <class _Tp, class _OutputIt>
_CCCL_HOST_API void
__extract_values(::cuda::stream_ref __stream, const _Record<_Tp>* __records, _OutputIt __result, _IndexT __count)
{
  if (__count == 0)
  {
    return;
  }

  if constexpr (::cuda::std::is_same_v<_OutputIt, _Tp*> && ::cuda::std::is_trivially_copy_constructible_v<_Tp>
                && ::cuda::std::is_trivially_copy_assignable_v<_Tp> && ::cuda::std::is_trivially_move_assignable_v<_Tp>)
  {
    const _ExtractValue<_Tp, true> __project{};
    __CUDAX_MULTI_GPU_DISPATCH(
      __stream, CUB_NS_QUALIFIER::DeviceTransform::Transform, __records, __result, __count, __project, __stream);
  }
  else
  {
    // Preserve const-lvalue assignment from global memory for proxy references and payloads with restricted copies.
    const _ExtractValue<_Tp, false> __project{};
    __CUDAX_MULTI_GPU_DISPATCH(
      __stream,
      CUB_NS_QUALIFIER::DeviceTransform::TransformStableArgumentAddresses,
      __records,
      __result,
      __count,
      __project,
      __stream);
  }
}

template <class _CommRange, class _EnvRange, class _InputRange, class _SizeRange, class _OutputRange>
_CCCL_HOST_API void __execute(
  _CommRange&& __comms,
  _EnvRange&& __envs,
  _InputRange&& __inputs,
  _SizeRange&& __sizes,
  _OutputRange&& __outputs,
  _IndexT __seed)
{
  using _Tp _CCCL_NODEBUG =
    ::cuda::std::iter_value_t<::cuda::std::remove_cvref_t<::cuda::std::ranges::range_reference_t<_InputRange>>>;
  using _Env _CCCL_NODEBUG   = ::cuda::std::ranges::range_value_t<_EnvRange>;
  using _State _CCCL_NODEBUG = _RankState<_Tp, _Env>;
  using _SizeAccessibility _CCCL_NODEBUG =
    typename _State::_Resource::default_queries::template rebind<::cuda::mr::__memory_accessibility_from_properties>;

  static_assert(::cuda::std::is_trivially_copyable_v<_Tp>, "Shuffle payloads must be trivially copyable");
  static_assert(::cuda::std::is_integral_v<::cuda::std::ranges::range_value_t<_SizeRange>>,
                "Shuffle sizes must be integers");

  constexpr _IndexT __coarse_bins_per_rank   = 1024;
  constexpr _IndexT __buckets_per_item       = 2;
  constexpr _IndexT __max_buckets            = ::cuda::std::numeric_limits<::cuda::std::uint32_t>::max();
  const auto __num_local                     = ::cuda::std::ranges::size(__comms);

  if (__num_local == 0)
  {
    return;
  }

  const _IndexT __ranks       = ::cuda::std::ranges::begin(__comms)->size();
  const _IndexT __coarse_bins = __ranks * __coarse_bins_per_rank;
  ::cuda::__simple_vector<_State> __states{__num_local, ::cuda::no_init};

  for (auto&& [__env, __n] : ::cuda::std::ranges::views::zip(__envs, __sizes))
  {
    if constexpr (::cuda::std::is_signed_v<::cuda::std::remove_cvref_t<decltype(__n)>>)
    {
      _CCCL_VERIFY(__n >= 0, "Shuffle sizes must be nonnegative");
    }
    _CCCL_VERIFY(
      static_cast<_IndexT>(__n) <= ::cuda::std::numeric_limits<::cuda::std::size_t>::max() / sizeof(_Record<_Tp>),
      "Shuffle allocation size overflow");

    auto& __state = __states.emplace_back(static_cast<_IndexT>(__n), __ranks, __coarse_bins, __env);

    ::cuda::__fill_n<_IndexT, _SizeAccessibility::value>(
      __state.__sizes_.stream(), __state.__sizes_.data(), __state.__sizes_.size(), static_cast<_IndexT>(__n));
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_gather(
        __guard, __state.__sizes_.data() + __comm.rank(), __state.__sizes_.data(), 1, __state.__sizes_.stream());
    }
  }

  const auto& __original_size_buffer = __states[0].__sizes_;
  const auto __original_sizes =
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__copy_metadata_to_host(__original_size_buffer);

  __original_size_buffer.stream().sync();

  ::std::vector<_IndexT> __desired(__ranks + 1);

  for (_IndexT __r = 0; __r < __ranks; ++__r)
  {
    _CCCL_VERIFY(__original_sizes[__r] <= ::cuda::std::numeric_limits<_IndexT>::max() - __desired[__r],
                 "Shuffle global size overflow");
    __desired[__r + 1] = __desired[__r] + __original_sizes[__r];
  }

  const auto __total = __desired[__ranks];

  if (__total == 0)
  {
    return;
  }

  // Saturate before multiplying; the hash keys are 32-bit.
  const auto __buckets = __total > __max_buckets / __buckets_per_item ? __max_buckets : __total * __buckets_per_item;
  const auto __coarse_width = (__buckets - 1) / __coarse_bins + 1;

  for (auto&& [__comm, __state, __input] : ::cuda::std::ranges::views::zip(__comms, __states, __inputs))
  {
    ::cuda::fill_bytes(
      __state.__coarse_.stream(), ::cuda::std::span{__state.__coarse_.data(), __state.__coarse_.size()}, 0);
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__launch(
      __state.__input_.stream(),
      __state.__input_.size(),
      __generate<::cuda::std::remove_cvref_t<decltype(__input)>, _Tp>,
      __input,
      __state.__input_.data(),
      __state.__input_.size(),
      __desired[__comm.rank()],
      __seed,
      __buckets,
      __coarse_width,
      __state.__coarse_.data());
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_reduce(
        __guard,
        __state.__coarse_.data(),
        __state.__global_coarse_.data(),
        __coarse_bins,
        ::cuda::std::plus<>{},
        __state.__coarse_.stream());
    }
  }
  for (auto&& [__comm, __state, __env] : ::cuda::std::ranges::views::zip(__comms, __states, __envs))
  {
    const auto __histogram =
      ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__copy_metadata_to_host(__state.__global_coarse_);

    __state.__global_coarse_.stream().sync();

    ::std::vector<_IndexT> __prefix(__coarse_bins + 1);

    for (_IndexT __i = 0; __i < __coarse_bins; ++__i)
    {
      __prefix[__i + 1] = __prefix[__i] + __histogram[__i];
    }

    auto& __splits = __state.__host_splits_;
    _IndexT __bin  = 0;

    for (_IndexT __r = 1; __r < __ranks; ++__r)
    {
      const auto __target = (__total / __ranks) * __r + ::cuda::std::min(__r, __total % __ranks);

      while (__bin < __coarse_bins && __prefix[__bin] < __target)
      {
        ++__bin;
      }
      __splits[__r] = __bin > __buckets / __coarse_width ? __buckets : __bin * __coarse_width;
    }
    __splits[__ranks] = __buckets;
    ::cuda::copy_bytes(__state.__splits_.stream(),
                       __splits,
                       __state.__splits_,
                       ::cuda::copy_configuration{::cuda::host_memory_location, __state.__splits_.stream().device()});
    __state.__build(__state.__input_, __state.__packed_, __ranks, _Owner{__state.__splits_.data(), __ranks}, __env);
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_to_all(__guard, __state.__counts_.data(), __state.__recv_counts_.data(), 1, __state.__counts_.stream());
    }
  }
  for (auto& __state : __states)
  {
    const auto __send =
      ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__copy_metadata_to_host(__state.__counts_);

    __state.__counts_.stream().sync();

    const auto __recv =
      ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__copy_metadata_to_host(__state.__recv_counts_);

    __state.__recv_counts_.stream().sync();

    _IndexT __received = 0;
    _IndexT __sent     = 0;

    for (_IndexT __r = 0; __r < __ranks; ++__r)
    {
      __state.__send_offsets_[__r]    = __sent;
      __state.__receive_offsets_[__r] = __received;
      __state.__send_counts_[__r]     = __send[__r];
      __state.__receive_counts_[__r]  = __recv[__r];
      __sent += __send[__r];
      __received += __recv[__r];
    }
    _CCCL_VERIFY(__received <= ::cuda::std::numeric_limits<::cuda::std::size_t>::max() / sizeof(_Record<_Tp>),
                 "Shuffle receive allocation size overflow");

    const auto __stream = __state.__input_.stream();

    __state.__work_buffer_1_.resize_discard(__stream, __received, ::cuda::no_init);
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      auto& __received = __state.__work_buffer_1_;

      __comm.all_to_all_v(
        __guard,
        __state.__packed_.data(),
        __state.__send_counts_.data(),
        __state.__send_offsets_.data(),
        __received.data(),
        __state.__receive_counts_.data(),
        __state.__receive_offsets_.data(),
        __state.__input_.stream());
    }
  }
  for (auto&& [__comm, __state, __env] : ::cuda::std::ranges::views::zip(__comms, __states, __envs))
  {
    const auto __stream = __state.__input_.stream();
    auto& __received    = __state.__work_buffer_1_;
    auto& __ordered     = __state.__work_buffer_2_;

    // The owner packing metadata has no consumers after the first exchange.
    __state.__packed_.destroy(__stream);
    __state.__counts_.destroy(__stream);
    __state.__offsets_.destroy(__stream);
    __state.__cursors_.destroy(__stream);
    __state.__destinations_.destroy(__stream);

    if (__received.size() > 1)
    {
      __ordered.resize_discard(__stream, __received.size(), ::cuda::no_init);
      const ::cuda::__ensure_current_context __context{__stream};
      auto&& __resource = ::cuda::experimental::mgmn::__detail::__resource_from_env(__env, __stream.__logical_device());
      _LocalShuffleAllocator<::cuda::std::remove_reference_t<decltype(__resource)>> __alloc{__resource, __stream};
      const auto __rank_seed = __mix64(__seed ^ __mix64(static_cast<_IndexT>(__comm.rank())));
      ::thrust::ranlux48 __rng(__rank_seed);
      ::thrust::shuffle_copy(
        ::thrust::cuda::par_nosync(__alloc).on(__stream.get()),
        __received.data(),
        __received.data() + __received.size(),
        __ordered.data(),
        __rng);
      __received.swap(__ordered);
      __ordered.destroy(__stream);
    }
    // Announce received lengths before restoring the requested output layout.
    ::cuda::__fill_n<_IndexT, _SizeAccessibility::value>(
      __state.__sizes_.stream(),
      __state.__sizes_.data(),
      __state.__sizes_.size(),
      static_cast<_IndexT>(__received.size()));
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      __comm.all_gather(
        __guard, __state.__sizes_.data() + __comm.rank(), __state.__sizes_.data(), 1, __state.__sizes_.stream());
    }
  }

  const auto& __current_size_buffer = __states[0].__sizes_;
  const auto __current_sizes =
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__copy_metadata_to_host(__current_size_buffer);

  __current_size_buffer.stream().sync();

  ::std::vector<_IndexT> __current(__ranks + 1);

  for (_IndexT __r = 0; __r < __ranks; ++__r)
  {
    __current[__r + 1] = __current[__r] + __current_sizes[__r];
  }
  _CCCL_VERIFY(__current[__ranks] == __total, "HashGraph shuffle lost records");
  for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
  {
    const auto __rank = __comm.rank();

    for (_IndexT __peer = 0; __peer < __ranks; ++__peer)
    {
      const auto __send_begin = ::cuda::std::max(__current[__rank], __desired[__peer]);
      const auto __send_end   = ::cuda::std::min(__current[__rank + 1], __desired[__peer + 1]);
      const auto __recv_begin = ::cuda::std::max(__current[__peer], __desired[__rank]);
      const auto __recv_end   = ::cuda::std::min(__current[__peer + 1], __desired[__rank + 1]);

      __state.__send_counts_[__peer]     = __send_end > __send_begin ? __send_end - __send_begin : 0;
      __state.__receive_counts_[__peer]  = __recv_end > __recv_begin ? __recv_end - __recv_begin : 0;
      __state.__send_offsets_[__peer]    = __send_end > __send_begin ? __send_begin - __current[__rank] : 0;
      __state.__receive_offsets_[__peer] = __recv_end > __recv_begin ? __recv_begin - __desired[__rank] : 0;
    }
  }
  {
    auto&& __guard = ::cuda::std::ranges::begin(__comms)->group_guard();

    for (auto&& [__comm, __state] : ::cuda::std::ranges::views::zip(__comms, __states))
    {
      const auto& __ordered = __state.__work_buffer_1_;

      // The caller's input is not overwritten while it is an in-flight send buffer.
      __comm.all_to_all_v(
        __guard,
        __ordered.data(),
        __state.__send_counts_.data(),
        __state.__send_offsets_.data(),
        __state.__input_.data(),
        __state.__receive_counts_.data(),
        __state.__receive_offsets_.data(),
        __state.__input_.stream());
    }
  }
  for (auto&& [__state, __output] : ::cuda::std::ranges::views::zip(__states, __outputs))
  {
    ::cuda::experimental::mgmn::__detail::__hashgraph_shuffle::__extract_values(
      __state.__input_.stream(), __state.__input_.data(), __output, __state.__input_.size());
  }
}

_CCCL_END_NAMESPACE_ARCH_DEPENDENT
} // namespace __detail::__hashgraph_shuffle
_CCCL_END_NAMESPACE_CUDA_MGMN
// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___ALGORITHM_SHUFFLE_EXECUTE_H
