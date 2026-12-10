//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! \file
//! \brief Type-erased resources associated to contexts

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__cstddef/types.h>

#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>

#include <algorithm>
#include <iterator>
#include <memory>
#include <mutex>
#include <vector>

#include <cuda_runtime.h> // IWYU pragma: keep

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

namespace cuda::experimental::stf
{
//! Generic container for a resource that needs to be retained until a context has consumed them
class ctx_resource
{
public:
  ctx_resource()          = default;
  virtual ~ctx_resource() = default;

  // Non-copyable
  ctx_resource(const ctx_resource&)            = delete;
  ctx_resource& operator=(const ctx_resource&) = delete;

  //! Release asynchronously (only called if can_release_in_callback() returns false)
  virtual void release(cudaStream_t) noexcept
  { /* Default implementation does nothing */
  }
  //! Returns true if this resource can be released in a host callback without using the stream
  //! Resources that return true will be batched together into a single callback to avoid
  //! the overhead of creating individual host callbacks for each resource release
  virtual bool can_release_in_callback() const noexcept
  {
    return false;
  }
  //! Returns true if release(cudaStream_t) may only run once the work submitted on the stream has
  //! completed, e.g. because it gives back memory that this work uses and that no stream orders
  //! (unregistering host memory). Such a resource is "blocking": the set drains the stream once
  //! before releasing the blocking resources it holds. A context whose finalize() is asynchronous
  //! refuses them (see backend_ctx_untyped::allows_blocking_resources).
  virtual bool release_is_blocking() const noexcept
  {
    return false;
  }

  //! Release synchronously on the host (only called if can_release_in_callback() returns true)
  //! This will be called from within a batched host callback to minimize callback overhead
  virtual void release_in_callback() noexcept
  { /* Default implementation does nothing */
  }
};

class ctx_resource_set
{
public:
  ctx_resource_set() = default;

  // Non-copyable
  ctx_resource_set(const ctx_resource_set&)            = delete;
  ctx_resource_set& operator=(const ctx_resource_set&) = delete;

  // Move is fine
  ctx_resource_set(ctx_resource_set&&)            = default;
  ctx_resource_set& operator=(ctx_resource_set&&) = default;

  //! Store a resource until it is released
  //!
  //! Called during task submission (e.g. from parallel_for / host_launch on the
  //! graph backend), which may run concurrently on several host threads sharing
  //! one context. The backing vector would otherwise be corrupted by concurrent
  //! push_back (lost/duplicated resources -> later double-free or leak), so the
  //! mutation is serialized. The mutex lives behind a unique_ptr only to keep
  //! this type movable (it is returned by value from export_resources()).
  void add(::std::shared_ptr<ctx_resource> r)
  {
    const ::std::lock_guard<::std::mutex> guard(*mtx);
    resources.push_back(mv(r));
  }

  //! Whether the set holds no resource
  bool empty() const noexcept
  {
    return resources.empty();
  }

  //! Release all resources asynchronously
  void release(cudaStream_t stream)
  {
    const ::std::lock_guard<::std::mutex> guard(*mtx);
    _CCCL_ASSERT(!resources_released, "Resources have already been released on this context");

    // Resources released on the stream
    release_if(stream, [](const auto& r) {
      return !r->can_release_in_callback() && !r->release_is_blocking();
    });

    // Blocking resources need the work submitted on the stream to be complete: drain it once,
    // then release them. A failed synchronize is fatal: the caller (release_ctx_resources) aborts.
    if (::std::any_of(resources.begin(), resources.end(), is_blocking))
    {
      cuda_try<cudaStreamSynchronize>(stream);
      release_if(stream, is_blocking);
    }

    if (!resources.empty())
    {
      // Transfer ownership of callback resources to the callback. Held in a
      // unique_ptr until the callback is successfully enqueued so a throw from
      // cudaStreamAddCallback does not leak the list.
      auto callback_list = ::std::make_unique<::std::vector<::std::shared_ptr<ctx_resource>>>(mv(resources));

      // Add a single host callback using lambda that will release all callback resources
      auto release_lambda = [](cudaStream_t /*stream*/, cudaError_t /*status*/, void* userData) -> void {
        // The CUDA runtime calls this back, so an exception must not leave it.
        sump::abort->*[&] {
          auto* resources = static_cast<decltype(callback_list.get())>(userData);

          for (auto& resource : *resources)
          {
            resource->release_in_callback();
          }

          delete resources;
        };
      };

      cuda_try<cudaStreamAddCallback>(stream, release_lambda, callback_list.get(), 0);
      callback_list.release();
    }

    // Mark as released to prevent double release
    resources_released = true;
  }

  //! Export all resources by moving them to a new ctx_resource_set
  //! The current set will be left empty after this operation
  ctx_resource_set export_resources()
  {
    _CCCL_ASSERT(!resources_released, "Cannot export resources that have already been released");

    ctx_resource_set exported;
    exported.resources          = mv(resources);
    exported.resources_released = resources_released;

    // Reset current state
    resources.clear();
    resources_released = false;

    return exported;
  }

  //! Export the blocking resources only (see ctx_resource::release_is_blocking), leaving the
  //! others in place. A context that must not block hands them to the context it depends on.
  ctx_resource_set export_blocking_resources()
  {
    _CCCL_ASSERT(!resources_released, "Cannot export resources that have already been released");
    ctx_resource_set exported;
    const auto first_blocking = ::std::partition(resources.begin(), resources.end(), [](const auto& r) {
      return !is_blocking(r);
    });
    exported.resources.assign(::std::make_move_iterator(first_blocking), ::std::make_move_iterator(resources.end()));
    resources.erase(first_blocking, resources.end());
    return exported;
  }

  //! Import all resources from another ctx_resource_set
  //! The other set will be left empty after this operation
  void import_resources(ctx_resource_set&& other)
  {
    _CCCL_ASSERT(!resources_released, "Cannot import resources to a set that has already been released");
    _CCCL_ASSERT(!other.resources_released, "Cannot import resources that have already been released");

    // Move all resources from the other set to this set
    resources.insert(resources.end(),
                     ::std::make_move_iterator(other.resources.begin()),
                     ::std::make_move_iterator(other.resources.end()));

    // Clear the other set
    other.resources.clear();
  }

private:
  static bool is_blocking(const ::std::shared_ptr<ctx_resource>& r)
  {
    return r->release_is_blocking();
  }

  //! Release on \p stream the resources that satisfy \p pred, and remove them from the set.
  //!
  //! The release of a resource is noexcept. A released resource is removed by pulling the last
  //! element into its slot.
  template <typename Pred>
  void release_if(cudaStream_t stream, Pred&& pred)
  {
    for (size_t i = 0; i < resources.size();)
    {
      if (!pred(resources[i]))
      {
        ++i;
        continue;
      }
      resources[i]->release(stream);
      resources[i] = mv(resources.back());
      resources.pop_back();
    }
  }

  ::std::vector<::std::shared_ptr<ctx_resource>> resources;
  bool resources_released = false; // Safety flag to prevent double release

  // Serializes add() against concurrent submitters and against release()'s
  // compaction. Behind a unique_ptr so the class stays movable (std::mutex is
  // not). export/import run at finalize time, from a single caller, and do not
  // take it.
  ::std::unique_ptr<::std::mutex> mtx = ::std::make_unique<::std::mutex>();
};
namespace reserved
{
//! \brief A `ctx_resource` that owns a heap-allocated payload referenced by a CUDA callback.
//!
//! The payload outlives the call that enqueues the callback, so it cannot live on the stack, and
//! it may be referenced by a graph node that is replayed more than once, so the callback itself
//! must not free it. The context frees it once, when it releases its resources.
//!
//! Ownership transfer is two-phase, and both phases matter:
//!
//!  1. The constructor takes a NON-OWNING pointer. The caller keeps its `unique_ptr` until
//!     `ctx_resource_set::add()` has actually taken the resource, and only then releases it.
//!     `add()` can throw from its `push_back`, and on that path no graph node exists yet, so the
//!     caller is still the right owner and frees correctly.
//!  2. After registration succeeds the context is responsible, and frees exactly once from the
//!     stream-ordered release callback.
//!
//! The destructor deliberately does not free. The payload must
//! outlive any asynchronous work referencing it, and only the stream-ordered release callback
//! knows when that work has finished -- a destructor cannot. A context abandoned without
//! `finalize()` therefore leaks the payload rather than freeing it out from under a graph node
//! that is still pending. `mix_stream_and_graph.cu` does exactly that: it submits a graph_ctx
//! and lets it go out of scope without syncing, and freeing here segfaults when the host node
//! later runs.
template <typename Payload>
class callback_args_resource : public ctx_resource
{
public:
  //! Non-owning until the caller releases its own pointer; see the two-phase note above.
  explicit callback_args_resource(Payload* payload) noexcept
      : payload_(payload)
  {}

  bool can_release_in_callback() const noexcept override
  {
    return true;
  }

  void release_in_callback() noexcept override
  {
    delete payload_;
    payload_ = nullptr;
  }

private:
  //! Raw and intentionally never freed by the destructor; see the note above.
  Payload* payload_ = nullptr;
};
} // end namespace reserved
} // end namespace cuda::experimental::stf
