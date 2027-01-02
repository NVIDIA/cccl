// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/launch>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_set.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_set_ref.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <cooperative_groups.h>
#include <testing.cuh>

#include "test_common.cuh"

using key_types = c2h::type_list<cuda::std::uint8_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;

template <class Key>
using probing = cudax::cuco::linear_probing<1, cuda::hash<Key>>;

template <class Key>
inline constexpr auto static_capacity = cudax::cuco::make_valid_capacity<probing<Key>, 1>(cuda::std::size_t{256});

// A static slot count lets a kernel size its shared-memory storage from `capacity_v`.
template <class Key, cuda::thread_scope Scope>
using static_ref =
  cudax::cuco::fixed_capacity_set_ref<Key, Scope, cuda::std::equal_to<Key>, probing<Key>, 1, static_capacity<Key>>;

// Slots aligned to max(sizeof(key_type), 4) bytes as the ref requires, which also rounds the
// storage size up to whole 32-bit words.
template <class Ref>
struct slot_array
{
  alignas(cuda::std::max(sizeof(typename Ref::key_type), cuda::std::size_t{4}))
    typename Ref::value_type slots[Ref::capacity_v];
};

// Builds a set in shared memory with `initialize`, then inserts and looks up one key per thread.
template <class Ref>
struct exercise_shared_memory_set
{
  _CCCL_DEVICE_API void operator()(int* results) const
  {
    using key_type = typename Ref::key_type;
    __shared__ slot_array<Ref> storage;
    const auto block = cooperative_groups::this_thread_block();
    Ref ref{cudax::cuco::empty_key{static_cast<key_type>(-1)}, {}, {}, typename Ref::storage_span_type{storage.slots}};
    ref.initialize(block);

    const auto key = static_cast<key_type>(block.thread_rank());
    bool success   = !ref.contains(key);
    // Inserts and lookups must not overlap.
    block.sync();
    success = ref.insert(key) && success;
    block.sync();
    success = ref.contains(key) && success;
    block.sync();
    // `initialize` also clears a populated set.
    ref.initialize(block);
    success                      = !ref.contains(key) && success;
    results[block.thread_rank()] = static_cast<int>(success);
  }
};

C2H_TEST("fixed_capacity_set_ref initialize in shared memory", "[container][ref][shared_memory]", key_types)
{
  using ref_type           = static_ref<c2h::get<0, TestType>, cuda::thread_scope_block>;
  constexpr int block_size = 64;
  test_context context;
  auto results = cuda::make_buffer<int>(context.stream, context.mr, block_size, 0);
  cuda::launch(context.stream,
               cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<block_size>()),
               exercise_shared_memory_set<ref_type>{},
               results.data());
  REQUIRE(context.all_equal(results.data(), block_size, 1));
}

// Copies a set into shared memory, then queries one key per thread in the block-scope copy.
struct exercise_shared_memory_copy
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref, int* found, int* copy_is_independent) const
  {
    using key_type = typename Ref::key_type;
    __shared__ slot_array<Ref> storage;
    const auto block = cooperative_groups::this_thread_block();
    auto copy = ref.template make_copy<cuda::thread_scope_block>(block, typename Ref::storage_span_type{storage.slots});
    static_assert(cuda::std::is_same_v<decltype(copy), static_ref<key_type, cuda::thread_scope_block>>);

    found[block.thread_rank()] = static_cast<int>(copy.contains(static_cast<key_type>(block.thread_rank())));
    block.sync();
    if (block.thread_rank() == 0)
    {
      // A key inserted into the copy must not appear in the source. The copy keeps the erased key
      // sentinel of the source.
      const auto key         = static_cast<key_type>(block.size());
      copy_is_independent[0] = static_cast<int>(
        copy.insert(key) && copy.contains(key) && !ref.contains(key)
        && copy.erased_key_sentinel() == ref.erased_key_sentinel());
    }
  }
};

C2H_TEST("fixed_capacity_set_ref make_copy into shared memory", "[container][ref][shared_memory]", key_types)
{
  using key_type = c2h::get<0, TestType>;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    static_capacity<key_type>,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    probing<key_type>>;
  constexpr int num_keys   = 64;
  constexpr int block_size = 2 * num_keys;
  test_context context;
  set_type set{context.stream,
               context.mr,
               cudax::cuco::empty_key{static_cast<key_type>(-1)},
               cudax::cuco::erased_key{static_cast<key_type>(-2)}};
  auto found               = cuda::make_buffer<int>(context.stream, context.mr, block_size, -1);
  auto copy_is_independent = cuda::make_buffer<int>(context.stream, context.mr, 1, 0);
  const auto copy_matches  = [&](int num_present) {
    cuda::launch(
      context.stream,
      cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<block_size>()),
      exercise_shared_memory_copy{},
      set.ref(),
      found.data(),
      copy_is_independent.data());
    return context.matches(found.data(), block_size, num_present)
        && context.all_equal(copy_is_independent.data(), 1, 1);
  };

  REQUIRE(copy_matches(0));
  const auto first = cuda::counting_iterator<key_type>{0};
  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);
  REQUIRE(copy_matches(num_keys));
}

// Initializes a set in global memory, inserts the first `num_keys` thread ranks, then queries one
// key per thread in a copy of the same scope.
struct exercise_initialize_and_copy
{
  template <class Ref>
  _CCCL_DEVICE_API void operator()(Ref ref, typename Ref::storage_span_type copy_slots, int num_keys, int* found) const
  {
    const auto block = cooperative_groups::this_thread_block();
    const auto key   = static_cast<typename Ref::key_type>(block.thread_rank());
    ref.initialize(block);
    if (static_cast<int>(block.thread_rank()) < num_keys)
    {
      ref.insert(key);
    }
    block.sync();
    const auto copy = ref.make_copy(block, copy_slots);
    static_assert(cuda::std::is_same_v<decltype(copy), const Ref>);
    found[block.thread_rank()] = static_cast<int>(copy.contains(key));
  }
};

C2H_TEST("fixed_capacity_set_ref initialize and make_copy with dynamic extent", "[container][ref]", key_types)
{
  using key_type = c2h::get<0, TestType>;
  using ref_type = cudax::cuco::
    fixed_capacity_set_ref<key_type, cuda::thread_scope_device, cuda::std::equal_to<key_type>, probing<key_type>, 2>;
  constexpr int num_keys   = 64;
  constexpr int block_size = 2 * num_keys;
  const auto capacity      = cudax::cuco::make_valid_capacity<probing<key_type>, 2>(cuda::std::size_t{256});
  test_context context;
  // Stale keys show that `initialize` and `make_copy` overwrite the slots.
  auto slots      = cuda::make_buffer<key_type>(context.stream, context.mr, capacity, key_type{0});
  auto copy_slots = cuda::make_buffer<key_type>(context.stream, context.mr, capacity, key_type{0});
  auto found      = cuda::make_buffer<int>(context.stream, context.mr, block_size, -1);
  const ref_type ref{cudax::cuco::empty_key{static_cast<key_type>(-1)}, {}, {}, {slots.data(), capacity}};
  cuda::launch(
    context.stream,
    cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<block_size>()),
    exercise_initialize_and_copy{},
    ref,
    typename ref_type::storage_span_type{copy_slots.data(), capacity},
    num_keys,
    found.data());
  REQUIRE(context.matches(found.data(), block_size, num_keys));
}
