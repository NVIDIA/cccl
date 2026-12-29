//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/** @file
 *
 * @brief Buddy allocator implementation
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/min.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/algorithm>
#include <cuda/std/__host_stdlib/cstdio>
#include <cuda/std/cassert>
#include <cuda/std/optional>

#include <cuda/experimental/__stf/allocators/block_allocator.cuh>
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/backend_ctx.cuh>
#include <cuda/experimental/__stf/internal/stf_places_extended_exports.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/pretty_print.cuh>

#ifdef UNITTESTED_FILE
#  include <cuda/std/__host_stdlib/memory>

#  include <cuda/experimental/__stf/stream/stream_ctx.cuh>
#endif // UNITTESTED_FILE

#include <mutex>
#include <unordered_map>
#include <vector>

namespace cuda::experimental::stf
{
namespace reserved
{
/**
 * @brief Buddy allocator for one data place
 *
 * It does not manipulate memory at all, but returns offsets within some memory space of size "size"
 *
 * We (currently) assume that the size is a power of 2
 */
class buddy_allocator_metadata
{
  /**
   * @brief Describes an available piece of memory
   */
  struct avail_block
  {
    // Copy prereqs
    _CCCL_HOST_API avail_block(size_t index_, event_list prereqs_)
        : index(index_)
        , prereqs(::cuda::experimental::stf::mv(prereqs_))
    {}

    size_t index = 0; // location of the block
    event_list prereqs; // dependencies to use that block
  };

public:
  _CCCL_HOST_API buddy_allocator_metadata(size_t size, event_list init_prereqs)
      : free_lists_(int_log2(next_power_of_two(size)) + 1)
  {
    _CCCL_ASSERT(size && (size & (size - 1)) == 0,
                 "Allocation requests for this allocator must pass a size that is a power of two.");
    // Initially, the whole memory is free, but depends on init_prereqs
    free_lists_.back().emplace_back(0, ::cuda::experimental::stf::mv(init_prereqs));
  }

  _CCCL_HOST_API ::std::ptrdiff_t allocate(size_t size, event_list& prereqs)
  {
    size               = next_power_of_two(size);
    const size_t level = int_log2(size);
    if (level >= free_lists_.size())
    {
      fprintf(stderr, "Level %zu > max level %zu\n", level, free_lists_.size() - 1);
      return -1;
    }

    const ::std::ptrdiff_t alloc_index = find_free_block(level, prereqs);
    if (alloc_index == -1)
    {
      fprintf(stderr, "No free block available for size %zu\n", size);
      return -1;
    }

    return alloc_index;
  }

  _CCCL_HOST_API void
  deallocate(const backend_ctx_untyped& ctx, ::std::ptrdiff_t index, size_t size, event_list& prereqs)
  {
    size         = next_power_of_two(size);
    size_t level = int_log2(size);

    // Deallocated blocks will depend on these, and we will merge the
    // previous dependencies when merging buddies
    event_list block_prereqs(prereqs);
    const size_t max_level = free_lists_.size() - 1;
    while (level < max_level)
    {
      const size_t buddy_index = get_buddy_index(index, level);
      auto& buddy_list         = free_lists_[level];
      auto it = ::std::find_if(buddy_list.begin(), buddy_list.end(), [buddy_index](const avail_block& block) {
        return block.index == buddy_index;
      });

      if (it == buddy_list.end())
      {
        // No buddy available to merge, stop here
        break;
      }
      // Merge with buddy
      block_prereqs.merge(it->prereqs);

      buddy_list.erase(it);
      index = (::cuda::std::min) (index, ::std::ptrdiff_t(buddy_index));
      level++;
    }

    // Splitting copies the parent's prerequisites to each free buddy. Repeated
    // splits and merges would otherwise retain the entire history of the block.
    if (block_prereqs.size() > 16)
    {
      block_prereqs.optimize(ctx);
    }
    free_lists_[level].emplace_back(index, mv(block_prereqs));
  }

  _CCCL_HOST_API void deinit(event_list& prereqs)
  {
    for (auto& level : free_lists_)
    {
      for (auto& block : level)
      {
        prereqs.merge(block.prereqs);
        block.prereqs.clear();
      }
    }
  }

  _CCCL_HOST_API void debug_print() const
  {
    size_t power = 1;
    for (size_t i = 0; i < free_lists_.size(); ++i, power *= 2)
    {
      if (!free_lists_[i].empty())
      {
        fprintf(stderr, "Level %zu : %s bytes : ", i, ::cuda::experimental::stf::pretty_print_bytes(power).c_str());
        for (const auto& b : free_lists_[i])
        {
          fprintf(stderr, "[%zu, %zu[ ", b.index, b.index + power);
        }
        fprintf(stderr, "\n");
      }
    }
  }

private:
  _CCCL_HOST_API static size_t next_power_of_two(size_t size)
  {
    static_assert(sizeof(size_t) <= 8, "You must be from the future. Review and adjust this code.");
    if (size == 0)
    {
      return 1;
    }
    --size;
    size |= size >> 1;
    size |= size >> 2;
    size |= size >> 4;
    size |= size >> 8;
    size |= size >> 16;
    if constexpr (sizeof(size_t) == 8)
    {
      size |= size >> 32;
    }
    return size + 1;
  }

  _CCCL_HOST_API static size_t int_log2(size_t n)
  {
    assert(n > 0);

    size_t log = 0;
    while (n >>= 1)
    { // Right shift until n becomes 0
      log++;
    }
    return log;
  }

  _CCCL_HOST_API ::std::ptrdiff_t find_free_block(size_t level, event_list& prereqs)
  {
    for (size_t current_level : ::cuda::experimental::stf::each(level, free_lists_.size()))
    {
      if (free_lists_[current_level].empty())
      {
        continue;
      }
      auto& b                  = free_lists_[current_level].back();
      const size_t block_index = b.index;
      event_list b_prereqs     = ::cuda::experimental::stf::mv(b.prereqs);
      free_lists_[current_level].pop_back();

      // Dependencies to reuse that block
      prereqs.merge(b_prereqs);

      // If we are not at the requested level, split blocks
      while (current_level > level)
      {
        current_level--;
        const size_t buddy_index = block_index + (1ull << current_level);
        // split blocks depend on the previous dependencies of the whole unsplit block
        free_lists_[current_level].emplace_back(buddy_index, b_prereqs);
      }
      return static_cast<::std::ptrdiff_t>(block_index);
    }

    return -1; // No block available
  }

  _CCCL_HOST_API size_t get_buddy_index(size_t index, size_t level)
  {
    assert(level <= 63);
    return index ^ (1ull << level); // XOR to find the buddy block
  }

  ::std::vector<::std::vector<avail_block>> free_lists_;
};
} // end namespace reserved

/**
 * @brief Buddy allocator policy which relies on a root allocator to create
 * large buffers which are then suballocated with a buddy allocation algorithm
 */
class buddy_allocator : public block_allocator_interface
{
public:
  _CCCL_HIDE_FROM_ABI buddy_allocator() = default;
  _CCCL_HOST_API buddy_allocator(block_allocator_untyped root_allocator_)
      : root_allocator(::cuda::experimental::stf::mv(root_allocator_))
  {}

private:
  // Per data place buffer and its corresponding metadata
  struct per_place
  {
    // Serializes the lazy creation of this place's backing buffer and all
    // operations on its buddy metadata. Taken without `mtx` held, so the root
    // allocation of one place does not stall allocations on other places.
    ::std::mutex place_mtx;
    void* base         = nullptr;
    size_t buffer_size = 0;
    // Engaged under `place_mtx` once the backing buffer exists
    ::cuda::std::optional<reserved::buddy_allocator_metadata> metadata;
  };

  // The entry of a place, created empty on first use. A single allocator
  // instance is shared by all logical data in a context. Task acquire() only
  // holds per-logical-data mutexes, so submitters with distinct logical data
  // get here concurrently. `mtx` covers the map lookup and insertion only; an
  // unordered_map never invalidates references on insertion, so the entry
  // stays valid once `mtx` is released.
  _CCCL_HOST_API per_place& place_of(const data_place& memory_node)
  {
    const ::std::scoped_lock guard(mtx);
    return map.try_emplace(memory_node).first->second;
  }

public:
  _CCCL_HOST_API void*
  allocate(backend_ctx_untyped& ctx, const data_place& memory_node, ::std::ptrdiff_t& s, event_list& prereqs) override
  {
    per_place& m = place_of(memory_node);
    const ::std::scoped_lock guard(m.place_mtx);
    if (!m.metadata)
    {
      // There is currently no buffer associated to this place, create one lazily
      ::std::ptrdiff_t sz = 128 * 1024 * 1024; // TODO
      auto& a             = root_allocator ? root_allocator : ctx.get_uncached_allocator();
      m.base              = a.allocate(ctx, memory_node, sz, prereqs);
      m.buffer_size       = static_cast<size_t>(sz);
      m.metadata.emplace(m.buffer_size, prereqs);
    }

    const ::std::ptrdiff_t offset = m.metadata->allocate(s, prereqs);
    assert(offset != -1);
    return static_cast<char*>(m.base) + offset;
  }

  _CCCL_HOST_API void deallocate(
    backend_ctx_untyped& ctx, const data_place& memory_node, event_list& prereqs, void* ptr, size_t sz) override
  {
    per_place& m = place_of(memory_node);
    const ::std::scoped_lock guard(m.place_mtx);
    // The pointer came from allocate(), so the place has its buffer
    assert(m.metadata);
    const size_t offset = static_cast<char*>(ptr) - static_cast<char*>(m.base);

    m.metadata->deallocate(ctx, static_cast<::std::ptrdiff_t>(offset), sz, prereqs);
  }

  _CCCL_HOST_API event_list deinit(backend_ctx_untyped& ctx) override
  {
    // deinit runs at context finalize, and requires that no allocation or
    // deallocation is in flight: the places are destroyed when it returns.
    // Swap the map out under the lock so the buffer deallocations run outside
    // it -- same janitor idiom as block_data_pool_set::deinit_pools.
    decltype(map) janitor;
    {
      const ::std::scoped_lock guard(mtx);
      map.swap(janitor);
    }
    event_list result;
    // For every place in the map
    for (auto& [memory_node, pp] : janitor)
    {
      if (!pp.metadata)
      {
        continue; // the root allocation of this place failed, there is no buffer
      }

      event_list local_prereqs;

      // Deinitialize the metadata of the buddy allocator for this place
      pp.metadata->deinit(local_prereqs);

      // Deallocate the underlying buffer for this buddy allocator
      auto& a = root_allocator ? root_allocator : ctx.get_uncached_allocator();
      a.deallocate(ctx, memory_node, local_prereqs, pp.base, pp.buffer_size);

      result.merge(local_prereqs);
    }
    return result;
  }

  _CCCL_HOST_API bool allocation_is_stream_ordered(backend_ctx_untyped& ctx) const override
  {
    return (root_allocator ? root_allocator : ctx.get_uncached_allocator()).allocation_is_stream_ordered(ctx);
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "buddy allocator";
  }

private:
  ::std::unordered_map<data_place, per_place, hash<data_place>> map;

  block_allocator_untyped root_allocator;

  // Protects the lookups and insertions in `map` against concurrent task
  // submission from multiple host threads. The buffer and the buddy free lists
  // of a place are protected by its own `per_place::place_mtx`.
  ::std::mutex mtx;
};

#ifdef UNITTESTED_FILE

UNITTEST("buddy allocator meta data")
{
  // NOLINTNEXTLINE(misc-const-correctness) -- a const object needs a user-provided default constructor
  event_list prereqs; // starts empty

  reserved::buddy_allocator_metadata allocator(1024, prereqs);

  // ::std::cout << "Initial state:" << ::'\n';
  // allocator.debug_print();

  event_list dummy;

  const ::std::ptrdiff_t ptr1 = allocator.allocate(200, dummy); // Allocate 200 bytes
  // ::std::cout << "\nAfter allocating 200 bytes:" << ::'\n';
  // allocator.debug_print();

  const ::std::ptrdiff_t ptr2 = allocator.allocate(300, dummy); // Allocate 300 bytes
  // ::std::cout << "\nAfter allocating 300 bytes:" << ::'\n';
  // allocator.debug_print();

  stream_ctx ctx;
  allocator.deallocate(ctx, ptr1, 200, dummy); // Free the 200 bytes
  // ::std::cout << "\nAfter freeing 200 bytes:" << ::'\n';
  // allocator.debug_print();

  allocator.deallocate(ctx, ptr2, 300, dummy); // Free the 300 bytes
  ctx.finalize();
  // ::std::cout << "\nAfter freeing 300 bytes:" << ::'\n';
  // allocator.debug_print();
};

UNITTEST("merged buddies retain both blocks' prerequisites")
{
  reserved::buddy_allocator_metadata allocator(1024, {});
  event_list initial;
  const auto left  = allocator.allocate(512, initial);
  const auto right = allocator.allocate(512, initial);

  const event a = ::std::make_shared<event_impl>();
  const event b = ::std::make_shared<event_impl>();
  event_list first(a);
  event_list second(b);
  stream_ctx ctx;
  allocator.deallocate(ctx, left, 512, first);
  allocator.deallocate(ctx, right, 512, second);
  ctx.finalize();

  event_list merged;
  const auto offset = allocator.allocate(1024, merged);
  EXPECT(offset == 0);
  EXPECT(merged.size() == 2);
  EXPECT((::std::find(merged.begin(), merged.end(), a) != merged.end()));
  EXPECT((::std::find(merged.begin(), merged.end(), b) != merged.end()));
};

UNITTEST("repeated buddy splits compact prior events on the same stream")
{
  stream_ctx ctx;
  const auto stream = ctx.pick_stream();
  reserved::buddy_allocator_metadata allocator(1024, {});
  event_list latest;
  for (int i = 0; i < 64; ++i)
  {
    event_list deps;
    const auto offset = allocator.allocate(512, deps);
    EXPECT(offset == 0);
    latest = ctx.stream_to_event_list(stream, "done");
    allocator.deallocate(ctx, offset, 512, latest);
  }

  event_list merged;
  allocator.deinit(merged);
  ctx.finalize();
  EXPECT(merged.size() <= 16);
  EXPECT((::std::find(merged.begin(), merged.end(), *latest.begin()) != merged.end()));
};

#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf
