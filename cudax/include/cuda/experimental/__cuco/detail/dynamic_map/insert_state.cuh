//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_INSERT_STATE_CUH
#define _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_INSERT_STATE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cub/device/device_for.cuh>
#  include <cub/util_namespace.cuh>

#  include <cuda/__algorithm/copy.h>
#  include <cuda/__algorithm/fill.h>
#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__cmath/clamp.h>
#  include <cuda/__container/buffer.h>
#  include <cuda/__driver/driver_api.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/__iterator/constant_iterator.h>
#  include <cuda/__launch/configuration.h>
#  include <cuda/__launch/launch.h>
#  include <cuda/__runtime/api_wrapper.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/__utility/in_range.h>
#  include <cuda/__utility/no_init.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__exception/exception_macros.h>
#  include <cuda/std/__exception/throw_error.h>
#  include <cuda/std/__functional/identity.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__numeric/saturating_mul.h>
#  include <cuda/std/__numeric/saturating_sub.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/array>
#  include <cuda/std/atomic>
#  include <cuda/std/cstdint>
#  include <cuda/std/span>

#  include <cuda/experimental/__cuco/detail/open_addressing/functors.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/kernels.cuh>
#  include <cuda/experimental/__cuco/detail/open_addressing/slot_storage_ref.cuh>
#  include <cuda/experimental/__cuco/detail/utility/cuda.cuh>

#  include <random>

#  include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::cuco::__dynamic_map
{
//! @brief Load, in percent, that an insert call returns with at most.
inline constexpr ::cuda::std::size_t __soft_load_percent = 80;

//! @brief Load, in percent, that no kernel launch takes the table above.
inline constexpr ::cuda::std::size_t __hard_load_percent = 90;

//! @brief Smallest capacity, in slots, of a map.
inline constexpr ::cuda::std::size_t __min_capacity = 1024;

//! @brief A table that has no room for this many rows, or for the rest of the call, grows before the next launch.
inline constexpr ::cuda::std::size_t __min_chunk_rows = ::cuda::std::size_t{1} << 18;

//! @brief Smallest share of new keys that the size of the next chunk is planned with.
inline constexpr double __min_new_key_share = 1.0 / 64;

//! @brief Number of times in a row the same rows may run again because a stripe was full.
inline constexpr int __max_overflow_repeats = 4;

//! @brief Returns `floor(__value * __numerator / __denominator)` without an intermediate overflow.
//!
//! @param[in] __value Value to scale
//! @param[in] __numerator Numerator, at most `__denominator`
//! @param[in] __denominator Denominator, greater than 0 and small enough that its square fits
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t
__scale_down(::cuda::std::size_t __value, ::cuda::std::size_t __numerator, ::cuda::std::size_t __denominator) noexcept
{
  _CCCL_ASSERT(__denominator > 0 && __numerator <= __denominator, "the scale must be a fraction of at most 1");
  _CCCL_ASSERT(__denominator <= ::cuda::std::numeric_limits<::cuda::std::uint32_t>::max(),
               "the square of the denominator must fit");
  const auto __quotient  = __value / __denominator;
  const auto __remainder = __value % __denominator;
  return (__quotient * __numerator) + ((__remainder * __numerator) / __denominator);
}

//! @brief Returns the number of keys a table of `__num_slots` slots holds at most when an insert call returns.
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t __soft_limit(::cuda::std::size_t __num_slots) noexcept
{
  return __scale_down(__num_slots, __soft_load_percent, 100);
}

//! @brief Returns the number of keys that no kernel launch takes a table of `__num_slots` slots above.
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t __hard_limit(::cuda::std::size_t __num_slots) noexcept
{
  return __scale_down(__num_slots, __hard_load_percent, 100);
}

//! @brief Returns the number of keys below which a full stripe of a table of `__num_slots` slots is answered by a new
//! seed instead of a growth: half the soft limit.
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t __reseed_limit(::cuda::std::size_t __num_slots) noexcept
{
  return __scale_down(__num_slots, __soft_load_percent, 200);
}

//! @brief Returns the smallest slot count whose soft limit is at least `__num_keys`, or the largest `size_t` if that
//! does not fit.
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t __slots_for(::cuda::std::size_t __num_keys) noexcept
{
  constexpr auto __max   = ::cuda::std::numeric_limits<::cuda::std::size_t>::max();
  const auto __quotient  = __num_keys / __soft_load_percent;
  const auto __remainder = __num_keys % __soft_load_percent;
  if (__quotient > (__max - 100) / 100)
  {
    return __max;
  }
  return (__quotient * 100) + ::cuda::ceil_div(__remainder * 100, __soft_load_percent);
}

//! @brief Returns twice a slot count, or the largest `size_t` if that does not fit.
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t __twice(::cuda::std::size_t __num_slots) noexcept
{
  return ::cuda::std::saturating_mul(__num_slots, ::cuda::std::size_t{2});
}

//! @brief Number of new keys a table has room for.
struct __key_room
{
  ::cuda::std::size_t __soft_; //!< Up to the soft limit
  ::cuda::std::size_t __hard_; //!< Up to the hard limit
};

//! @brief Returns the room of a table of `__num_slots` slots that holds `__size` keys; 0 where it is above the limit.
[[nodiscard]] _CCCL_HOST_API constexpr __key_room
__room_in(::cuda::std::size_t __num_slots, ::cuda::std::size_t __size) noexcept
{
  return {::cuda::std::saturating_sub(__soft_limit(__num_slots), __size),
          ::cuda::std::saturating_sub(__hard_limit(__num_slots), __size)};
}

//! @brief Number of rows of the next kernel launch: `min(rows left, hard, ceil(max(soft, hard / 4) / share))`.
//!
//! The chunk is planned to bring `max(soft, hard / 4)` new keys and can never bring more than `hard`.
//!
//! @param[in] __rows_left Rows of the call that are not inserted yet, at least 1
//! @param[in] __room Room of the table, with a hard room of at least 1
//! @param[in] __new_key_share Expected share of new keys among the rows, in `[__min_new_key_share, 1]`
//! @return The number of rows, at least 1
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::size_t
__chunk_rows(::cuda::std::size_t __rows_left, __key_room __room, double __new_key_share) noexcept
{
  _CCCL_ASSERT(__rows_left > 0 && __room.__hard_ > 0, "a chunk needs a row and room for it");
  _CCCL_ASSERT(::cuda::in_range(__new_key_share, __min_new_key_share, 1.0),
               "the share of new keys is outside of its range");
  const auto __most = ::cuda::std::min(__rows_left, __room.__hard_);
  const auto __planned_new =
    ::cuda::std::max(static_cast<double>(__room.__soft_), static_cast<double>(__room.__hard_) / 4);
  const auto __wanted = __planned_new / __new_key_share;
  if (__wanted >= static_cast<double>(__most))
  {
    return __most;
  }
  // The ceiling by hand: `cuda::std::ceil` is not `constexpr`.
  const auto __floor = static_cast<::cuda::std::size_t>(__wanted);
  return static_cast<double>(__floor) < __wanted ? __floor + 1 : __floor;
}

//! @brief Returns the share of new keys among the `__num_rows` rows of a chunk, limited to
//! `[__min_new_key_share, 1]`.
[[nodiscard]] _CCCL_HOST_API constexpr double
__measured_new_key_share(::cuda::std::size_t __num_new, ::cuda::std::size_t __num_rows) noexcept
{
  _CCCL_ASSERT(__num_rows > 0, "a chunk has at least one row");
  const auto __share = static_cast<double>(__num_new) / static_cast<double>(__num_rows);
  return ::cuda::clamp(__share, __min_new_key_share, 1.0);
}

//! @brief Mixes a 64-bit value (the SplitMix64 output function).
[[nodiscard]] _CCCL_HOST_API constexpr ::cuda::std::uint64_t __splitmix64(::cuda::std::uint64_t __value) noexcept
{
  __value += 0x9E3779B97F4A7C15ull;
  __value = (__value ^ (__value >> 30)) * 0xBF58476D1CE4E5B9ull;
  __value = (__value ^ (__value >> 27)) * 0x94D049BB133111EBull;
  return __value ^ (__value >> 31);
}

//! @brief Returns 64 bits that differ from process to process.
[[nodiscard]] _CCCL_HOST_API inline ::cuda::std::uint64_t __process_seed()
{
  ::std::random_device __device;
  const ::cuda::std::uint64_t __high{__device()};
  const ::cuda::std::uint64_t __low{__device()};
  return (__high << 32) | __low;
}

//! @brief Draws a hash seed that no other call in this process and, with high probability, no other process got.
[[nodiscard]] _CCCL_HOST_API inline ::cuda::std::uint64_t __next_seed()
{
  static const ::cuda::std::uint64_t __process_value = __process_seed();
  static ::cuda::std::atomic<::cuda::std::uint64_t> __counter{0};
  return __splitmix64(__process_value + __counter.fetch_add(1, ::cuda::std::memory_order_relaxed));
}

//! @brief Returns the number of blocks of a launch in which groups of `__group_size` threads handle `__num` elements.
[[nodiscard]] _CCCL_HOST_API inline unsigned __grid_blocks(::cuda::std::size_t __num, int __group_size) noexcept
{
  const auto __grid_size = detail::__grid_size(__num, __group_size);
  _CCCL_ASSERT(__grid_size <= ::cuda::std::numeric_limits<unsigned>::max(),
               "the elements need more blocks than one kernel launch has");
  return static_cast<unsigned>(__grid_size);
}

//! @brief Queues the counted insert kernel for `[__first, __first + __num_rows)`.
//!
//! @tparam _InputIt Device accessible random access iterator whose value type is convertible to `_Ref::value_type`
//! @tparam _Ref Device ref whose `insert` decides the flavor
//!
//! @param[in] __stream Stream the kernel is queued on
//! @param[in] __first Beginning of the rows
//! @param[in] __num_rows Number of rows, at least 1
//! @param[in,out] __num_inserted Device counter the kernel adds the number of rows to whose `insert` returned `true`
//! @param[in] __ref Device ref to insert through
//!
//! @throws cuda_error if the kernel fails to launch
template <class _InputIt, class _Ref>
_CCCL_HOST_API void __launch_insert(
  ::cuda::stream_ref __stream,
  _InputIt __first,
  ::cuda::std::size_t __num_rows,
  typename _Ref::size_type* __num_inserted,
  _Ref __ref)
{
  using __stencil_type _CCCL_NODEBUG = ::cuda::constant_iterator<bool>;
  using __kernel_type _CCCL_NODEBUG =
    void (*)(_InputIt, ::cuda::std::size_t, __stencil_type, ::cuda::std::identity, typename _Ref::size_type*, _Ref);
  const __kernel_type __kernel = __open_addressing::__insert_if_n<_Ref::cg_size, detail::__default_block_size>;
  ::cuda::launch(
    __stream,
    ::cuda::make_config(::cuda::grid_dims(__grid_blocks(__num_rows, _Ref::cg_size)),
                        ::cuda::block_dims<detail::__default_block_size>()),
    __kernel,
    __first,
    __num_rows,
    __stencil_type{true},
    ::cuda::std::identity{},
    __num_inserted,
    __ref);
}

//! @brief Queues the contains kernel: `__output_begin[i]` becomes whether `__first[i]` is stored.
//!
//! @tparam _InputIt Device accessible random access iterator of keys
//! @tparam _OutputIt Device accessible random access iterator assignable from `bool`
//! @tparam _Ref Device ref
//!
//! @param[in] __stream Stream the kernel is queued on
//! @param[in] __first Beginning of the keys
//! @param[in] __num_keys Number of keys
//! @param[out] __output_begin Beginning of the output
//! @param[in] __ref Device ref to look up through
//!
//! @throws cuda_error if the kernel fails to launch
template <class _InputIt, class _OutputIt, class _Ref>
_CCCL_HOST_API void __launch_contains(
  ::cuda::stream_ref __stream, _InputIt __first, ::cuda::std::size_t __num_keys, _OutputIt __output_begin, _Ref __ref)
{
  if (__num_keys == 0)
  {
    return;
  }
  using __stencil_type _CCCL_NODEBUG = ::cuda::constant_iterator<bool>;
  if constexpr (_Ref::cg_size == 1)
  {
    const __open_addressing::__contains_if_fn<_InputIt, __stencil_type, ::cuda::std::identity, _OutputIt, _Ref> __op{
      __first, __stencil_type{true}, ::cuda::std::identity{}, __output_begin, __ref};
    _CCCL_TRY_RUNTIME_API(CUB_NS_QUALIFIER::DeviceFor::Bulk, "cuco: failed to query keys", __num_keys, __op, __stream);
  }
  else
  {
    const auto& __kernel = __open_addressing::__contains_if_n<
      _Ref::cg_size,
      detail::__default_block_size,
      _InputIt,
      __stencil_type,
      ::cuda::std::identity,
      _OutputIt,
      _Ref>;
    ::cuda::launch(
      __stream,
      ::cuda::make_config(::cuda::grid_dims(__grid_blocks(__num_keys, _Ref::cg_size)),
                          ::cuda::block_dims<detail::__default_block_size>()),
      __kernel,
      __first,
      __num_keys,
      __stencil_type{true},
      ::cuda::std::identity{},
      __output_begin,
      __ref);
  }
}

//! @brief Queues the kernel that inserts every filled slot of `__old_slots` into `__destination`.
//!
//! @tparam _Slot Slot type, a pair of key and mapped value
//! @tparam _Ref Device ref over the new layout; its `insert` decides the flavor
//!
//! @param[in] __stream Stream the kernel is queued on
//! @param[in] __old_slots The slots to read, at least one
//! @param[in] __destination Device ref the filled slots are inserted through
//! @param[in] __empty_key_sentinel Key of an empty slot
//!
//! @throws cuda_error if the kernel fails to launch
template <class _Slot, class _Ref>
_CCCL_HOST_API void __launch_rehash(
  ::cuda::stream_ref __stream,
  ::cuda::std::span<_Slot> __old_slots,
  _Ref __destination,
  typename _Ref::key_type __empty_key_sentinel)
{
  using __storage_ref_type _CCCL_NODEBUG = __open_addressing::__slot_storage_ref<_Slot, 1>;
  using __predicate_type _CCCL_NODEBUG   = __open_addressing::__slot_is_filled<true, typename _Ref::key_type>;
  const auto& __kernel =
    __open_addressing::__rehash<detail::__default_block_size, __storage_ref_type, _Ref, __predicate_type>;
  ::cuda::launch(
    __stream,
    ::cuda::make_config(::cuda::grid_dims(__grid_blocks(__old_slots.size(), 1)),
                        ::cuda::block_dims<detail::__default_block_size>()),
    __kernel,
    __storage_ref_type{__old_slots.data(), __old_slots.size()},
    __destination,
    __predicate_type{__empty_key_sentinel, __empty_key_sentinel});
}

//! @brief What one launch of the counted insert kernel reports.
struct __launch_result
{
  ::cuda::std::size_t __num_new_; //!< Number of rows that inserted a new key
  bool __overflow_; //!< Whether a row found its stripe full
};

//! @brief Host state of a `dynamic_map` and the insert loop that works on it.
//!
//! The loop cuts a call into chunks that cannot take the table above the hard load limit, counts the new keys of
//! every chunk on the device, and grows the table when the count passes the soft limit, when there is no room for a
//! useful chunk, or when a stripe of the table was full. It takes the load limits from `capacity()` of the map and
//! works through its private members `__launch`, `__grow` and `__reseed`.
//!
//! @tparam _MemoryResource Memory resource the device counters are allocated from
template <class _MemoryResource>
class __insert_state
{
public:
  using __size_type _CCCL_NODEBUG = ::cuda::std::size_t;

private:
  __size_type __size_     = 0;
  double __new_key_share_ = 1.0;
  bool __reseed_helps_    = true;
  bool __broken_          = false;
  // Two words on the device: the number of new keys of a launch and whether a stripe was full.
  ::cuda::device_buffer<__size_type> __counters_;

  //! @brief Calls `__map.__grow(__stream, __need)`.
  template <class _Map>
  _CCCL_HOST_API static void __grow(_Map& __map, ::cuda::stream_ref __stream, __size_type __need)
  {
    __map.__grow(__stream, __need);
    _CCCL_ASSERT(__soft_limit(__map.capacity()) >= __need, "the growth step did not make room for the keys");
  }

public:
  //! @brief Allocates the device counters. They are zeroed before every use, not here.
  //!
  //! @param[in] __stream Stream used for the allocation; it must outlive this object
  //! @param[in] __mr Memory resource to allocate from
  _CCCL_HOST_API __insert_state(::cuda::stream_ref __stream, const _MemoryResource& __mr)
      : __counters_{__stream, __mr, 2, ::cuda::no_init}
  {}

  __insert_state(const __insert_state&)                           = delete;
  __insert_state& operator=(const __insert_state&)                = delete;
  _CCCL_HIDE_FROM_ABI __insert_state(__insert_state&&)            = default;
  _CCCL_HIDE_FROM_ABI __insert_state& operator=(__insert_state&&) = default;

  // A non-defaulted destructor keeps owning storage destruction host-only under NVCC.
  _CCCL_HOST_API ~__insert_state() {} // NOLINT(modernize-use-equals-default)

  //! @brief Returns the number of keys in the map. It is exact after every insert call, also after one that threw,
  //! as long as the map is usable.
  [[nodiscard]] _CCCL_HOST_API __size_type size() const noexcept
  {
    return __size_;
  }

  //! @brief Records that a device operation failed after it may have written slots. Every later insert call throws.
  _CCCL_HOST_API void __mark_broken() noexcept
  {
    __broken_ = true;
  }

  //! @brief Returns the device word a ref sets to 1 when a stripe is full.
  [[nodiscard]] _CCCL_HOST_API __size_type* __overflow_word() noexcept
  {
    return __counters_.data() + 1;
  }

  //! @brief Queues the zeroing of both device counters.
  //!
  //! @throws cuda_error if the operation fails
  _CCCL_HOST_API void __reset_counters(::cuda::stream_ref __stream)
  {
    ::cuda::fill_bytes(__stream, __counters_, ::cuda::std::uint8_t{0});
  }

  //! @brief Copies the device counters to the host as they are after all work queued on `__stream`.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @throws cuda_error if the copy or the synchronization fails
  [[nodiscard]] _CCCL_HOST_API __launch_result __read_counters(::cuda::stream_ref __stream) const
  {
    ::cuda::std::array<__size_type, 2> __host{};
#  if _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::copy_configuration __config{};
    __config.src_access_order = ::cuda::source_access_order::stream;
    ::cuda::copy_bytes(__stream, __counters_, ::cuda::std::span<__size_type>{__host}, __config);
#  else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv !_CCCL_CTK_AT_LEAST(13, 0) vvv
    ::cuda::__driver::__memcpyAsync(__host.data(), __counters_.data(), sizeof(__host), __stream.get());
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
    __stream.sync();
    return {__host[0], __host[1] != 0};
  }

  //! @brief Inserts one chunk through `__ref` and reports what happened.
  //!
  //! Zeroes the device counters, launches the counted insert kernel and reads the counters back.
  //!
  //! @note This function synchronizes the given stream.
  //!
  //! @tparam _InputIt Device accessible random access iterator whose value type is convertible to `_Ref::value_type`
  //! @tparam _Ref Device ref with the `__checked` flavor, built with `__overflow_word()`
  //!
  //! @param[in] __stream Stream used for the launch
  //! @param[in] __first Beginning of the rows
  //! @param[in] __num_rows Number of rows, at least 1
  //! @param[in] __ref Device ref to insert through
  //! @return The number of new keys and whether a stripe was full
  //!
  //! @throws cuda_error if a device operation fails
  template <class _InputIt, class _Ref>
  [[nodiscard]] _CCCL_HOST_API __launch_result
  __launch_counted(::cuda::stream_ref __stream, _InputIt __first, __size_type __num_rows, _Ref __ref)
  {
    static_assert(::cuda::std::is_same_v<typename _Ref::size_type, __size_type>,
                  "The size type of the ref must be cuda::std::size_t");
    __reset_counters(__stream);
    __launch_insert(__stream, __first, __num_rows, __counters_.data(), __ref);
    return __read_counters(__stream);
  }

  //! @brief Inserts `[__first, __last)` into `__map`, growing it as needed.
  //!
  //! A chunk that finds a stripe of the table full is answered by a re-seed or by a doubling, and its rows run again:
  //! the next launch starts with the same row and takes at most as many rows.
  //!
  //! @note This function synchronizes the given stream unless the range is empty.
  //! @note If an allocation fails, the exception of the memory resource leaves the call and the map stays usable,
  //! except in the growth after a chunk that only restores the soft limit: if that growth throws, whatever the
  //! exception, and the map is still usable, the rows are stored all the same, the call can return with `size()`
  //! above the soft limit, and the next chunk or call grows or throws.
  //!
  //! @tparam _Map The `dynamic_map` that owns this state
  //! @tparam _InputIt Device accessible random access iterator whose value type is convertible to the slot type
  //!
  //! @param[in,out] __map Map that owns this state
  //! @param[in] __stream Stream used for all device work
  //! @param[in] __first Beginning of the rows
  //! @param[in] __last End of the rows
  //!
  //! @throws std::runtime_error if the same rows found a stripe full `__max_overflow_repeats + 1` times in a row, or
  //! if an earlier call left the map unusable
  //! @throws cuda_error if a device operation fails. If it may have written slots, the map is unusable afterwards and
  //! work of the call may still be queued on `__stream`
  //!
  //! Unless the map is unusable, the rows inserted before an exception stay inserted, `size()` is exact, and the
  //! device work of the call is complete when the exception leaves.
  template <class _Map, class _InputIt>
  _CCCL_HOST_API void insert(_Map& __map, ::cuda::stream_ref __stream, _InputIt __first, _InputIt __last)
  {
    if (__broken_)
    {
      _CCCL_THROW_STD(runtime_error, "cuco: the dynamic_map is unusable after a failed device operation");
    }
    auto __rows_left = static_cast<__size_type>(::cuda::std::distance(__first, __last));
    // A series of repeats: the launches in a row that found a stripe full, and whether a re-seed has answered one of
    // them. The series ends with the first launch that finds no stripe full.
    int __repeats   = 0;
    bool __reseeded = false;
    // Number of rows of the last launch of the series. The launch that runs them again takes at most as many.
    __size_type __repeat_rows = 0;
    // Whether device work is queued that no launch has synchronized yet.
    bool __pending = false;
    while (__rows_left > 0)
    {
      const auto __room     = __room_in(__map.capacity(), __size_);
      const auto __min_rows = ::cuda::std::min(__rows_left, __min_chunk_rows);
      if (__room.__hard_ < __min_rows)
      {
        if (__pending)
        {
          // A growth is queued and this one may throw: no exception leaves this function with device work queued.
          __stream.sync();
        }
        __grow(__map, __stream, __size_ + __min_rows);
        __pending = true;
        continue;
      }

      // Rows that run again take no further rows with them: a chunk cut for the room after a growth would be longer
      // and could fill a stripe again, although the rows that met the full stripe fit.
      const auto __planned_rows = __chunk_rows(__rows_left, __room, __new_key_share_);
      const auto __num_rows     = __repeats > 0 ? ::cuda::std::min(__planned_rows, __repeat_rows) : __planned_rows;
      __launch_result __result{};
      _CCCL_TRY
      {
        __result = __map.__launch(__stream, __first, __num_rows);
      }
      _CCCL_CATCH_ALL
      {
        // The kernel may have written slots that are not counted.
        __broken_ = true;
        _CCCL_RETHROW;
      }
      __pending = false;
      __size_ += __result.__num_new_;

      if (__result.__overflow_)
      {
        // The rows of this chunk run again: those that are stored are found.
        if (++__repeats > __max_overflow_repeats)
        {
          _CCCL_THROW_STD(runtime_error, "cuco: a stripe of the dynamic_map is full and growing it did not help");
        }
        __repeat_rows = __num_rows;
        if (__reseed_helps_ && !__reseeded && __size_ < __reseed_limit(__map.capacity()))
        {
          // A full stripe in a table this empty means the keys are not spread: try another seed, once.
          __map.__reseed(__stream);
          __reseeded = true;
        }
        else
        {
          if (__reseeded)
          {
            // The new seed did not cure it, so the hash ignores part of the key.
            __reseed_helps_ = false;
          }
          __grow(__map, __stream, __soft_limit(__map.capacity()) + 1);
        }
        __pending = true;
        continue;
      }

      __repeats  = 0;
      __reseeded = false;
      __first += __num_rows;
      __rows_left -= __num_rows;
      __new_key_share_ = __measured_new_key_share(__result.__num_new_, __num_rows);
      if (__size_ > __soft_limit(__map.capacity()))
      {
        // This growth only restores the soft limit. If it throws and the map is still usable, the rows are stored all
        // the same and the next chunk or call grows or throws.
        _CCCL_TRY
        {
          __grow(__map, __stream, __size_);
          __pending = true;
        }
        _CCCL_CATCH_ALL
        {
          if (__broken_)
          {
            _CCCL_RETHROW;
          }
        }
      }
    }
    if (__pending)
    {
      __stream.sync();
    }
  }
};
} // namespace cuda::experimental::cuco::__dynamic_map

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC)
#endif // _CUDAX___CUCO_DETAIL_DYNAMIC_MAP_INSERT_STATE_CUH
