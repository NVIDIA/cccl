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
 * @brief Methods to adapt allocators to rely on a third-party allocator
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/type_traits>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/exception>
#include <cuda/std/__host_stdlib/memory>

#include <cuda/experimental/__stf/allocators/block_allocator.cuh>
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/ctx_resource.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <string>
#include <vector>

namespace cuda::experimental::stf
{
/**
 * @brief Allocator which defers allocations to the CUDA asynchronous memory
 * allocations APIs (cudaMallocAsync, cudaFreeAsync)
 *
 * This can be used as an alternative in CUDA graphs to avoid creating CUDA
 * graphs with a large memory footprints. Allocations will be done in the same
 * stream as the one used to launch the graph, and will be destroyed in that
 * stream when the graph has been launched.
 */
class stream_adapter
{
  /**
   * @brief Description of an allocated buffer
   */
  struct raw_buffer
  {
    raw_buffer(void* ptr_, size_t sz_, data_place memory_node_)
        : ptr(ptr_)
        , sz(sz_)
        , memory_node(memory_node_)
    {}

    void* ptr;
    size_t sz;
    data_place memory_node;
  };

  /**
   * @brief Store the state of the allocator such as the buffers to free
   */
  struct adapter_allocator_state
  {
    adapter_allocator_state(cudaStream_t stream_)
        : stream(stream_)
    {}

    // Resources to release
    ::std::vector<raw_buffer> to_free;

    // stream used to allocate data
    cudaStream_t stream;
  };

  /**
   * @brief allocator interface created within the stream_adapter
   */
  class adapter_allocator : public block_allocator_interface
  {
  public:
    adapter_allocator(::std::shared_ptr<adapter_allocator_state> state_)
        : state(mv(state_))
    {}

    // these are events from a graph_ctx
    void* allocate(
      backend_ctx_untyped&, const data_place& memory_node, ::std::ptrdiff_t& s, event_list& /* prereqs */) override
    {
      // prereqs are unchanged - use raw allocation with the adapter's stream
      EXPECT(!memory_node.is_composite());
      return memory_node.allocate(s, state->stream);
    }

    void deallocate(backend_ctx_untyped&,
                    const data_place& memory_node,
                    event_list& /* prereqs */,
                    void* ptr,
                    [[maybe_unused]] size_t sz) override
    {
      // Do not deallocate buffers, this is done later when we call clear()
      state->to_free.emplace_back(ptr, sz, memory_node);
      // Prereqs are unchanged
    }

    event_list deinit(backend_ctx_untyped&) override
    {
      // no op
      return event_list();
    }

    ::std::string to_string() const override
    {
      return "stream_adapter";
    }

  private:
    // To keep track of allocated resources
    ::std::shared_ptr<adapter_allocator_state> state;
  };

  /**
   * @brief Buffers of the adapter that a context frees when it releases its resources
   *
   * Stream-ordered buffers are freed on the stream of the adapter. The others form a blocking
   * resource: the context has drained its work before release() runs.
   */
  class deferred_free_resource : public ctx_resource
  {
  public:
    deferred_free_resource(::std::vector<raw_buffer> buffers, cudaStream_t stream, bool blocking)
        : buffers_(mv(buffers))
        , stream_(stream)
        , blocking_(blocking)
    {}

    bool release_is_blocking() const noexcept override
    {
      return blocking_;
    }

    void release(cudaStream_t) noexcept override
    {
      // Every buffer is freed even if an earlier one failed. release() cannot throw, so each
      // failure is notified; the buffer whose release failed is leaked, as in clear().
      for (const auto& b : buffers_)
      {
        ON_THROW(notify)
        {
          b.memory_node.deallocate(b.ptr, b.sz, stream_);
        };
      }
      buffers_.clear();
    }

  private:
    ::std::vector<raw_buffer> buffers_;
    cudaStream_t stream_;
    bool blocking_;
  };

public:
  template <typename context_t>
  stream_adapter(context_t& ctx, cudaStream_t stream /*, block_allocator_untyped root_allocator_*/)
      : adapter_state(::std::make_shared<adapter_allocator_state>(stream))
      , alloc(block_allocator<adapter_allocator>(ctx, adapter_state))
  {}

  // Delete copy constructor and copy assignment operator
  stream_adapter(const stream_adapter&)            = delete;
  stream_adapter& operator=(const stream_adapter&) = delete;

  // This is movable, but we don't need to call clear anymore after moving
  stream_adapter(stream_adapter&& other) noexcept
      : adapter_state(mv(other.adapter_state))
      , alloc(mv(other.alloc))
      , cleared_or_moved(other.cleared_or_moved)
  {
    // No need to clear this now that it was moved
    other.cleared_or_moved = true;
  }

  stream_adapter& operator=(stream_adapter&& other) noexcept
  {
    if (this != &other)
    {
      adapter_state    = mv(other.adapter_state);
      alloc            = mv(other.alloc);
      cleared_or_moved = other.cleared_or_moved;

      // Mark the moved-from object as "moved"
      other.cleared_or_moved = true;
    }
    return *this;
  }

  // Destructor
  ~stream_adapter()
  {
    static_assert(::cuda::std::is_move_constructible_v<stream_adapter>, "stream_adapter must be move constructible");
    static_assert(::cuda::std::is_move_assignable_v<stream_adapter>, "stream_adapter must be move assignable");

    _CCCL_ASSERT(cleared_or_moved, "clear() was not called.");
  }

  /**
   * @brief Free resources allocated by the stream_adapter object
   *
   * Every buffer is deallocated even if an earlier step failed; the first failure is rethrown once
   * the adapter is cleared.
   */
  void clear()
  {
    _CCCL_ASSERT(adapter_state, "Invalid state");
    _CCCL_ASSERT(!cleared_or_moved, "clear() was already called, or the object was moved.");

    const cudaStream_t stream = adapter_state->stream;

    ::std::exception_ptr err;
    // Buffers that are not stream-ordered need the stream drained before they are freed; once
    // is enough. If that synchronize fails, completion of the work that may still reference them
    // is unknown, so those buffers are leaked rather than freed under running work; the
    // stream-ordered ones are still released, since the stream orders their release itself.
    bool synchronized = false;
    bool drained      = false;
    for (const auto& b : adapter_state->to_free)
    {
      if (b.memory_node.allocation_is_stream_ordered())
      {
        err |= [&] {
          b.memory_node.deallocate(b.ptr, b.sz, stream);
        };
        continue;
      }
      if (!synchronized)
      {
        synchronized = true;
        err |= [&] {
          cuda_try<cudaStreamSynchronize>(stream);
          drained = true;
        };
      }
      if (drained)
      {
        err |= [&] {
          b.memory_node.deallocate(b.ptr, b.sz, stream);
        };
      }
    }
    adapter_state->to_free.clear();
    cleared_or_moved = true;
    if (err)
    {
      ::std::rethrow_exception(err);
    }
  }

  /**
   * @brief Hand the buffers waiting to be freed to a context, as resources of that context
   *
   * This replaces clear() when the adapter serves a context that must not block. The buffers that
   * are stream-ordered become an ordinary resource: they are freed on the stream of the adapter
   * when the context releases its resources. The others (e.g. host memory) may only be freed once
   * the work that uses them has completed: they become a blocking resource (see
   * ctx_resource::release_is_blocking), which the context releases itself if it may block, or
   * hands to the context it depends on.
   */
  template <typename context_t>
  void release_as_resources(context_t& ctx)
  {
    _CCCL_ASSERT(adapter_state, "Invalid state");
    _CCCL_ASSERT(!cleared_or_moved, "clear() was already called, or the object was moved.");

    ::std::vector<raw_buffer> stream_ordered;
    ::std::vector<raw_buffer> blocking;
    for (auto& b : adapter_state->to_free)
    {
      (b.memory_node.allocation_is_stream_ordered() ? stream_ordered : blocking).push_back(mv(b));
    }
    adapter_state->to_free.clear();
    // From here on the context owns the buffers, or they are leaked if it refuses them: either
    // way there is nothing left for clear() to free.
    cleared_or_moved = true;

    const cudaStream_t stream = adapter_state->stream;
    if (!stream_ordered.empty())
    {
      ctx.add_resource(::std::make_shared<deferred_free_resource>(mv(stream_ordered), stream, false));
    }
    if (!blocking.empty())
    {
      ctx.add_resource(::std::make_shared<deferred_free_resource>(mv(blocking), stream, true));
    }
  }

  /// @brief True once clear() or release_as_resources() ran, or the object was moved from
  bool released() const
  {
    return cleared_or_moved;
  }

  /**
   * @brief Get the underlying block allocator so that we can set the
   * allocator of a context, or a logical data
   */
  auto& allocator()
  {
    return alloc;
  }

private:
  ::std::shared_ptr<adapter_allocator_state> adapter_state;

  // Note this is using a PIMPL idiom so it's movable
  block_allocator_untyped alloc;

  // We need to call clear() before destroying the object, unless it was moved
  bool cleared_or_moved = false;
};
} // end namespace cuda::experimental::stf
