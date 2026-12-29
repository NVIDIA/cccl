//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! \file
//! \brief Stackable context and logical data to nest contexts

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/variant>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__host_stdlib/cstdio>
#include <cuda/std/__host_stdlib/mutex>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/source_location>

#include <cuda/experimental/__places/places.cuh>
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/constants.cuh>
#include <cuda/experimental/__stf/internal/cuda_kernel_scope.cuh>
#include <cuda/experimental/__stf/internal/frozen_logical_data.cuh>
#include <cuda/experimental/__stf/internal/logical_data.cuh>
#include <cuda/experimental/__stf/internal/scalar_interface.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/internal/task_dep.cuh>
#include <cuda/experimental/__stf/internal/void_interface.cuh>
#include <cuda/experimental/__stf/stackable/stackable_node_hierarchy.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/dimensions.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/nvtx.cuh>

#include <algorithm>
#include <atomic>
#include <memory>
#include <shared_mutex>
#include <stack>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef UNITTESTED_FILE
#  include <cuda/std/__exception/terminate.h>

#  include <cuda/experimental/__stf/internal/slice.cuh>
#  include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#endif // UNITTESTED_FILE

#include "cuda/experimental/__stf/stackable/conditional_nodes.cuh"
#include "cuda/experimental/__stf/stackable/stackable_ctx_impl.cuh" // IWYU pragma: export
#include "cuda/experimental/__stf/stackable/stackable_task_dep.cuh"
#include "cuda/experimental/__stf/utility/source_location.cuh"

//! \brief Stackable Context Design Overview
//!
//! The stackable context allows nesting CUDA STF contexts to create hierarchical task graphs.
//! This enables complex workflows where tasks can be organized in a tree-like structure.
//!
//! Key concepts:
//! - **Context Stack**: Nested contexts form a stack where each level can have its own task graph
//! - **Data Movement**: Logical data can be imported ("pushed") between context levels automatically
//!
//! Usage pattern:
//! ```
//! stackable_ctx sctx;
//! auto data = sctx.logical_data(...);
//!
//! sctx.push();  // Enter nested context
//! data.push(access_mode::rw);  // Import data into nested context
//! // ... work with data in nested context ...
//! sctx.pop();   // Exit nested context, execute graph
//! ```
//!
//! A first read in a graph scope imports a single instance for reading.
//! A later write promotes the active implicit imports to read/write before
//! launch. Explicit read imports and shared reads cannot be promoted.
//! An explicit read fixes the scope and its descendants. It fails if this
//! scope already imported the data for writing. set_read_only() applies to
//! every scope, including the one that owns the data.
//! A first write-only access still imports without fetching the old value.
//! Subsequent reads consume the new value and leave that import write-only.

namespace cuda::experimental::stf
{
/**
 * @brief Check whether a granted access mode permits a requested access mode.
 *
 * When data is imported into a nested context with a given mode (granted),
 * this checks if a subsequent operation requesting a different mode is valid.
 * For example, data imported as read-only cannot be written.
 */
_CCCL_HOST_API inline bool access_mode_is_mutating(access_mode m)
{
  return m == access_mode::write || m == access_mode::rw || m == access_mode::reduce
      || m == access_mode::reduce_no_init;
}

_CCCL_HOST_API inline bool access_mode_permits(access_mode granted, access_mode requested)
{
  return !::cuda::experimental::stf::access_mode_is_mutating(requested)
      || ::cuda::experimental::stf::access_mode_is_mutating(granted);
}

//! Logical data type used in a stackable_ctx context type.
//!
//! It behaves like a logical_data with additional API to import it across
//! nested contexts (push/pop between context levels).
template <typename T>
class stackable_logical_data
{
public:
  /// @brief Alias for `T` - matches logical_data<T> convention
  using element_type = T;

  _CCCL_HIDE_FROM_ABI stackable_logical_data() = default;

  _CCCL_HIDE_FROM_ABI stackable_logical_data(const stackable_logical_data&)                = default;
  _CCCL_HIDE_FROM_ABI stackable_logical_data& operator=(const stackable_logical_data&)     = default;
  _CCCL_HIDE_FROM_ABI stackable_logical_data(stackable_logical_data&&) noexcept            = default;
  _CCCL_HIDE_FROM_ABI stackable_logical_data& operator=(stackable_logical_data&&) noexcept = default;

  /* Create a logical data in the stackable ctx : in order to make it possible
   * to export all the way down to the root context, we create the logical data
   * in the root, and import them. */
  _CCCL_HOST_API
  stackable_logical_data(stackable_ctx sctx, int ctx_offset, bool ld_from_shape, logical_data<T> ld, bool can_export)
      : owner_(::std::make_shared<owner>(::std::make_shared<state>(::cuda::experimental::stf::mv(sctx))))
  {
    static_assert(::cuda::std::is_move_constructible_v<stackable_logical_data>);
    static_assert(::cuda::std::is_move_assignable_v<stackable_logical_data>);

    // TODO pass this offset directly rather than a boolean for more flexibility ? (e.g. creating a ctx of depth 2,
    // export at depth 1, not 0 ...)
    const int data_root_offset        = can_export ? owner_->payload->sctx.get_root_offset() : ctx_offset;
    owner_->payload->data_root_offset = data_root_offset;

    if (static_cast<size_t>(data_root_offset) >= owner_->payload->data_nodes.size())
    {
      owner_->payload->grow_data_nodes(static_cast<size_t>(data_root_offset) + 1);
    }
    _CCCL_ASSERT(!owner_->payload->data_nodes[static_cast<size_t>(data_root_offset)].has_value(), "");

    owner_->payload->data_nodes[static_cast<size_t>(data_root_offset)].emplace(::cuda::experimental::stf::mv(ld));

    if (ctx_offset != data_root_offset)
    {
      ::std::stack<int> path;
      owner_->payload->__import_path(ctx_offset, path);
      while (!path.empty())
      {
        push_at(path.top(),
                ld_from_shape ? access_mode::write : access_mode::rw,
                ::cuda::experimental::stf::data_place::invalid());
        path.pop();
      }
    }
  }

  _CCCL_HOST_API int get_data_root_offset() const
  {
    return data().data_root_offset;
  }

  // Returns a *copy* of the logical_data handle (not a reference into
  // data_nodes). The data_nodes vector can be reallocated by a concurrent
  // push_at()/grow_data_nodes() running on another host thread that shares
  // this logical data, so a reference into the vector would dangle as soon as
  // the shared lock below is released. The handle itself is a cheap shared_ptr
  // wrapper and stays valid regardless of vector growth.
  _CCCL_HOST_API logical_data<T> get_ld(int offset) const
  {
    auto lock = data().acquire_shared_lock();
    _CCCL_ASSERT(offset >= 0 && data().was_imported(offset), "Failed to find imported data");
    return data().get_data_node(offset).ld;
  }

  _CCCL_HOST_API int get_unique_id() const
  {
    return get_ld(get_data_root_offset()).get_unique_id();
  }

  _CCCL_HOST_API void
  push(int ctx_offset, access_mode m, data_place where = ::cuda::experimental::stf::data_place::invalid()) const
  {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto& self      = *const_cast<stackable_logical_data*>(this);
    auto __ctx_lock = self.sctx().acquire_shared_lock();
    auto lock       = self.mut_data().acquire_exclusive_lock();
    data().__check_read_only(m);
    if (m == access_mode::read && ctx_offset == get_data_root_offset())
    {
      // There is no incoming freeze at the data root. Its scope covers the
      // entire lifetime of the datum, including all descendant imports.
      self.mut_data().__root_read_only_ = true;
      return;
    }
    self.push_at(ctx_offset, m, ::cuda::experimental::stf::mv(where));
  }

  _CCCL_HOST_API void push(access_mode m, data_place where = ::cuda::experimental::stf::data_place::invalid()) const
  {
    push(data().sctx.get_head_offset(), m, ::cuda::experimental::stf::mv(where));
  }

  _CCCL_HOST_API stackable_ctx& sctx()
  {
    return mut_data().sctx;
  }

  _CCCL_HOST_API const stackable_ctx& sctx() const
  {
    return data().sctx;
  }

  // Helpers — return lazy stackable_task_dep descriptors.
  _CCCL_HOST_API auto read() const
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(*this, access_mode::read);
  }

  _CCCL_HOST_API auto read(data_place dp) const
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(
      *this, access_mode::read, ::cuda::experimental::stf::mv(dp));
  }

  _CCCL_HOST_API auto write()
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(*this, access_mode::write);
  }

  _CCCL_HOST_API auto write(data_place dp)
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(
      *this, access_mode::write, ::cuda::experimental::stf::mv(dp));
  }

  _CCCL_HOST_API auto rw()
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(*this, access_mode::rw);
  }

  _CCCL_HOST_API auto rw(data_place dp)
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(
      *this, access_mode::rw, ::cuda::experimental::stf::mv(dp));
  }

  template <typename Op>
  _CCCL_HOST_API auto reduce(Op)
  {
    return stackable_task_dep<T, Op, true>(*this, access_mode::reduce);
  }

  template <typename Op>
  _CCCL_HOST_API auto reduce(Op, data_place dp)
  {
    return stackable_task_dep<T, Op, true>(*this, access_mode::reduce, ::cuda::experimental::stf::mv(dp));
  }

  template <typename Op>
  _CCCL_HOST_API auto reduce(Op, no_init)
  {
    return stackable_task_dep<T, Op, false>(*this, access_mode::reduce_no_init);
  }

  template <typename Op>
  _CCCL_HOST_API auto reduce(Op, no_init, data_place dp)
  {
    return stackable_task_dep<T, Op, false>(*this, access_mode::reduce_no_init, ::cuda::experimental::stf::mv(dp));
  }

  _CCCL_HOST_API auto dep_with_mode(access_mode m)
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(*this, m);
  }

  _CCCL_HOST_API auto dep_with_mode(access_mode m, data_place dp)
  {
    return stackable_task_dep<T, ::cuda::std::monostate, false>(*this, m, ::cuda::experimental::stf::mv(dp));
  }

  _CCCL_HOST_API auto shape() const
  {
    return get_ld(get_data_root_offset()).shape();
  }

  _CCCL_HOST_API auto& set_symbol(::std::string symbol)
  {
    auto& st      = mut_data();
    auto ctx_lock = st.sctx.acquire_exclusive_lock();
    st.symbol     = symbol;
    traverse_data_nodes(st, [symbol](state& s, int offset) {
      s.get_data_node(offset).ld.set_symbol(symbol);
    });
    return *this;
  }

  _CCCL_HOST_API void set_write_back(bool flag)
  {
    const auto& st = data();
    _CCCL_ASSERT(st.data_root_offset >= 0, "invalid value");
    _CCCL_ASSERT(!st.data_nodes.empty(), "invalid value");
    mut_data().get_data_node(st.data_root_offset).ld.set_write_back(flag);
  }

  //! Restrict subsequent tasks and explicit pushes through every copy of
  //! this handle. Clearing the flag does not widen existing fixed imports.
  _CCCL_HOST_API void set_read_only(bool flag = true)
  {
    auto lock            = mut_data().acquire_exclusive_lock();
    mut_data().read_only = flag;
  }

  _CCCL_HOST_API bool is_read_only() const
  {
    auto lock = data().acquire_shared_lock();
    return data().__read_only();
  }

  _CCCL_HOST_API auto get_symbol() const
  {
    return data().symbol;
  }

  // Test whether it is valid to access this stackable_logical_data with a
  // given access mode, and automatically push data at the proper context depth
  // if necessary.
  //
  // Returns true if the task_dep needs an update
  _CCCL_HOST_API bool validate_access(
    int ctx_offset,
    const stackable_ctx& sctx_ref,
    access_mode m,
    const data_place& dplace_hint = ::cuda::experimental::stf::data_place::invalid()) const
  {
    const auto tree_lock = sctx_ref.acquire_shared_lock();
    const auto lock      = ::std::unique_lock<::std::shared_mutex>(data().mutex);
    return __access_locked(ctx_offset, sctx_ref, m, dplace_hint, false);
  }

private:
  friend class stackable_ctx;

  _CCCL_HOST_API ::std::shared_mutex& __access_mutex() const
  {
    return data().mutex;
  }

  // The batch owns the datum lock across both phases.
  _CCCL_HOST_API bool __access_locked(
    int ctx_offset, const stackable_ctx& sctx_ref, access_mode m, const data_place& dplace_hint, bool check_only) const
  {
    auto& self = *const_cast<stackable_logical_data*>(this); // NOLINT(cppcoreguidelines-pro-type-const-cast)
    _CCCL_ASSERT(m != access_mode::none && m != access_mode::relaxed, "Unsupported access mode in nested context");

    if (!dplace_hint.is_invalid() && dplace_hint.is_replicated() && m != access_mode::read)
    {
      _CCCL_THROW(::std::invalid_argument, "replicated data places only support read access");
    }
    data().__check_read_only(m);

    if (data().was_imported(ctx_offset))
    {
      // A parent reader can share a frozen read, just like a sibling import.
      if (data().is_frozen(ctx_offset))
      {
        if (::cuda::experimental::stf::access_mode_is_mutating(m))
        {
          _CCCL_THROW(::std::logic_error, "cannot write while a nested context holds the data");
        }
        if (data().get_frozen_mode(ctx_offset) != access_mode::read)
        {
          _CCCL_THROW(::std::logic_error, "cannot read while a nested context holds a writable import");
        }
        if (!check_only)
        {
          self.mut_data().get_data_node(ctx_offset).__promotable_ = false;
        }
      }
      if (get_data_root_offset() == ctx_offset)
      {
        return false;
      }
      if (::cuda::experimental::stf::access_mode_is_mutating(m))
      {
        self.__ensure_writable(ctx_offset, check_only);
      }

      if (!check_only)
      {
        self.mark_access_at(ctx_offset, m);
      }
      return true;
    }

    ::std::stack<int> path;
    const int current = data().__import_path(ctx_offset, path);

    // A fixed read at the nearest binding also applies to missing levels,
    // including placements that would normally require an eager rw import.
    const bool __fixed = m == access_mode::read && data().__fixed_read(current);
    const auto __place = sctx_ref.get_ctx(ctx_offset).default_exec_place().affine_data_place();
    const bool __lazy =
      m == access_mode::read && !__fixed && !__place.is_replicated()
      && (dplace_hint.is_invalid() || !dplace_hint.is_replicated()) && sctx_ref.get_ctx(ctx_offset).is_graph_ctx();
    const access_mode push_mode =
      (__fixed || __lazy)
        ? access_mode::read
        : ((m == access_mode::write || m == access_mode::reduce) ? access_mode::write : access_mode::rw);

    if (check_only)
    {
      // Only the first edge leaves an existing binding. All subsequent
      // lenders are new, with no previous grant or other borrower.
      self.__prepare_borrow(current, push_mode, true);
      return true;
    }

    // Read-only imports of a dependency at a concrete replicated place use
    // that place, so the push imports every member instance (member walk in
    // push_at) instead of rebuilding the replicas in the nested context.
    const bool replicated_hint =
      push_mode == access_mode::read && !dplace_hint.is_invalid() && dplace_hint.is_replicated()
      && !::cuda::experimental::places::replicated_is_deferred(dplace_hint);
    const auto where = replicated_hint ? dplace_hint : __place;

    while (!path.empty())
    {
      self.push_at(path.top(), push_mode, where, __lazy);
      path.pop();
    }

    self.mark_access_at(ctx_offset, m);
    return true;
  }

  template <typename, typename, bool>
  friend class stackable_task_dep;

  class state : public stackable_logical_data_impl_state_base
  {
  public:
    _CCCL_HOST_API explicit state(stackable_ctx _sctx)
        : sctx(::cuda::experimental::stf::mv(_sctx))
    {}

    _CCCL_HOST_API void pop_before_finalize(int ctx_offset) override
    {
      const int parent_offset = sctx.get_parent_offset(ctx_offset);
      _CCCL_ASSERT(parent_offset >= 0, "");

      _CCCL_ASSERT(data_nodes[static_cast<size_t>(parent_offset)].has_value(), "");
      auto& parent_dnode = data_nodes[static_cast<size_t>(parent_offset)].value();

      if (data_nodes[static_cast<size_t>(ctx_offset)].has_value())
      {
        const auto& node = get_data_node(ctx_offset);
        if (get_frozen_mode(parent_offset) == access_mode::rw && node.saw_read && !node.saw_mutation)
        {
          static ::std::atomic<int> warning_count{0};
          if (warning_count.fetch_add(1, ::std::memory_order_relaxed) < 100)
          {
            fprintf(stderr,
                    "Warning : no write access on data pushed with a write mode (may be suboptimal) (symbol %s)\n",
                    symbol.empty() ? "(no symbol)" : symbol.c_str());
            if (warning_count.load(::std::memory_order_relaxed) == 100)
            {
              fprintf(stderr, "Warning: Suppressing further write mode warnings (reached limit of 100)\n");
            }
          }
        }

        _CCCL_ASSERT(!data_nodes[static_cast<size_t>(ctx_offset)].value().frozen_ld.has_value(), "internal error");
        data_nodes[static_cast<size_t>(ctx_offset)].reset();
      }

      _CCCL_ASSERT(parent_dnode.frozen_ld.has_value(), "internal error");
      parent_dnode.get_cnt--;

      sctx.get_node(ctx_offset)->ctx.get_dot()->ctx_add_output_id(parent_dnode.frozen_ld.value().unfreeze_fake_task_id());
    }

    _CCCL_HOST_API void pop_after_finalize(int parent_offset, const event_list& finalize_prereqs) override
    {
      const nvtx_range r("stackable_logical_data::pop_after_finalize");

      _CCCL_ASSERT(parent_offset >= 0, "");
      _CCCL_ASSERT(data_nodes[static_cast<size_t>(parent_offset)].has_value(), "");
      auto& dnode = data_nodes[static_cast<size_t>(parent_offset)].value();

      _CCCL_ASSERT(dnode.frozen_ld.has_value(), "internal error");

      dnode.unfreeze_prereqs.merge(finalize_prereqs);

      _CCCL_ASSERT(dnode.get_cnt >= 0, "get_cnt should never be negative");
      if (dnode.get_cnt == 0)
      {
        dnode.frozen_ld.value().unfreeze(dnode.unfreeze_prereqs);
        dnode.frozen_ld.reset();
      }
    }

    struct data_node
    {
      _CCCL_HOST_API explicit data_node(logical_data<T> ld)
          : ld(::cuda::experimental::stf::mv(ld))
      {}

      logical_data<T> ld;
      ::cuda::std::optional<frozen_logical_data<T>> frozen_ld;
      event_list unfreeze_prereqs;
      // A second holder permanently closes promotion for this freeze, even if it pops first.
      bool __promotable_ = false;
      int get_cnt        = 0;
      // The pop warning summarizes separate tasks. Combining access modes
      // with operator| is only valid for aliases within a single task.
      bool saw_read     = false;
      bool saw_mutation = false;
    };

    _CCCL_HOST_API auto& get_data_node(int offset)
    {
      _CCCL_ASSERT(offset >= 0, "invalid value");
      const auto idx = static_cast<size_t>(offset);
      _CCCL_ASSERT(data_nodes[idx].has_value(), "invalid value");
      return data_nodes[idx].value();
    }

    _CCCL_HOST_API const auto& get_data_node(int offset) const
    {
      _CCCL_ASSERT(offset >= 0, "invalid value");
      const auto idx = static_cast<size_t>(offset);
      _CCCL_ASSERT(data_nodes[idx].has_value(), "invalid value");
      return data_nodes[idx].value();
    }

    _CCCL_HOST_API void grow_data_nodes(size_t target_size,
                                        size_t factor_numerator   = node_hierarchy::default_growth_numerator,
                                        size_t factor_denominator = node_hierarchy::default_growth_denominator)
    {
      if (target_size <= data_nodes.size())
      {
        return;
      }

      const size_t new_size =
        (::cuda::std::max) (target_size, data_nodes.size() * factor_numerator / factor_denominator);
      data_nodes.resize(new_size);
    }

    _CCCL_HOST_API bool was_imported(int offset) const
    {
      if (offset < 0)
      {
        return false;
      }

      const auto idx = static_cast<size_t>(offset);
      return idx < data_nodes.size() && data_nodes[idx].has_value();
    }

    _CCCL_HOST_API bool __read_only() const
    {
      return read_only || __root_read_only_;
    }

    // Check before reusing an existing grant or creating any intermediate imports.
    _CCCL_HOST_API void __check_read_only(access_mode m) const
    {
      if (__read_only() && m != access_mode::read)
      {
        _CCCL_THROW(::std::logic_error, "read-only data cannot be modified");
      }
    }

    // Return the nearest binding and the missing levels in import order.
    _CCCL_HOST_API int __import_path(int offset, ::std::stack<int>& path) const
    {
      while (!was_imported(offset))
      {
        if (offset < 0)
        {
          _CCCL_THROW(::std::invalid_argument, "logical data is outside its home scope");
        }
        path.push(offset);
        offset = sctx.get_parent_offset(offset);
      }
      return offset;
    }

    _CCCL_HOST_API bool __fixed_read(int offset) const
    {
      if (__read_only())
      {
        return true;
      }
      if (offset == data_root_offset)
      {
        return false;
      }
      const int parent = sctx.get_parent_offset(offset);
      return !get_data_node(parent).__promotable_ && get_frozen_mode(parent) == access_mode::read;
    }

    _CCCL_HOST_API void mark_access(int offset, access_mode m)
    {
      auto& node        = get_data_node(offset);
      node.saw_read     = node.saw_read || m == access_mode::read;
      node.saw_mutation = node.saw_mutation || ::cuda::experimental::stf::access_mode_is_mutating(m);
    }

    _CCCL_HOST_API bool is_frozen(int offset) const
    {
      _CCCL_ASSERT(offset >= 0, "");
      _CCCL_ASSERT(data_nodes[static_cast<size_t>(offset)].has_value(), "");
      return data_nodes[static_cast<size_t>(offset)].value().frozen_ld.has_value();
    }

    _CCCL_HOST_API access_mode get_frozen_mode(int offset) const
    {
      _CCCL_ASSERT(is_frozen(offset), "");
      return data_nodes[static_cast<size_t>(offset)].value().frozen_ld.value().get_access_mode();
    }

    _CCCL_HOST_API ::std::shared_lock<::std::shared_mutex> acquire_shared_lock() const
    {
      return ::std::shared_lock<::std::shared_mutex>(mutex);
    }

    _CCCL_HOST_API ::std::unique_lock<::std::shared_mutex> acquire_exclusive_lock()
    {
      return ::std::unique_lock<::std::shared_mutex>(mutex);
    }

  private:
    friend class stackable_logical_data;

    stackable_ctx sctx;
    ::std::vector<::cuda::std::optional<data_node>> data_nodes;
    int data_root_offset = -1;
    ::std::string symbol;
    bool read_only         = false;
    bool __root_read_only_ = false;

    mutable ::std::shared_mutex mutex;
  };

  //! Runs when the last shell copy dies; pins `state` in child graph nodes.
  struct owner
  {
    ::std::shared_ptr<state> payload;

    _CCCL_HOST_API explicit owner(::std::shared_ptr<state> st)
        : payload(::cuda::experimental::stf::mv(st))
    {}

    _CCCL_HOST_API ~owner()
    {
      if (payload)
      {
        adopt_into_context(payload);
      }
    }

    owner(const owner&)            = delete;
    owner& operator=(const owner&) = delete;
    owner(owner&&)                 = delete;
    owner& operator=(owner&&)      = delete;
  };

  _CCCL_HOST_API const state& data() const
  {
    _CCCL_ASSERT(owner_ && owner_->payload, "stackable_logical_data used after move or default construction");
    return *owner_->payload;
  }

  _CCCL_HOST_API state& mut_data()
  {
    _CCCL_ASSERT(owner_ && owner_->payload, "stackable_logical_data used after move or default construction");
    return *owner_->payload;
  }

  _CCCL_HOST_API static void adopt_into_context(const ::std::shared_ptr<state>& st)
  {
    if (!st)
    {
      return;
    }

    auto ctx_lock = st->sctx.acquire_exclusive_lock();

    const int data_root_offset = st->data_root_offset;
    _CCCL_ASSERT(data_root_offset >= 0, "");
    _CCCL_ASSERT(st->data_nodes[static_cast<size_t>(data_root_offset)].has_value(), "");

    // Do NOT destroy data_nodes here: the root data_node may still hold a
    // frozen_ld that children depend on for pop_after_finalize to unfreeze.
    // Pin the shared state in imported child nodes so it outlives this handle
    // until every child context has finished its pop sequence.
    const auto& root_children = st->sctx.get_children_offsets(data_root_offset);
    for (auto c : root_children)
    {
      if (st->was_imported(c))
      {
        st->sctx.get_node(c)->retain_data(st);
      }
    }
  }

  template <typename Func>
  _CCCL_HOST_API static void traverse_data_nodes(state& st, Func&& func)
  {
    ::std::stack<int> node_stack;
    node_stack.push(st.data_root_offset);

    while (!node_stack.empty())
    {
      const int offset = node_stack.top();
      node_stack.pop();

      func(st, offset);

      const auto& children = st.sctx.get_children_offsets(offset);
      for (auto it = children.rbegin(); it != children.rend(); ++it)
      {
        if (st.was_imported(*it))
        {
          node_stack.push(*it);
        }
      }
    }
  }

  _CCCL_HOST_API void mark_access_at(int offset, access_mode m)
  {
    // Access history only diagnoses unused write grants at pop.
    if (!data().__read_only())
    {
      mut_data().mark_access(offset, m);
    }
  }

  // Check the entire chain before changing it. On the way back down append
  // the missing writer waits at the entry of each affected child graph.
  _CCCL_HOST_API void __ensure_writable(int __child, bool check_only = false)
  {
    auto& __st = mut_data();
    if (__child == __st.data_root_offset)
    {
      return;
    }
    const int __parent = __st.sctx.get_parent_offset(__child);
    auto& __lender     = __st.get_data_node(__parent);
    auto& __frozen     = __lender.frozen_ld.value();
    if (__frozen.get_access_mode() != access_mode::read)
    {
      return;
    }
    if (!__lender.__promotable_ || __lender.get_cnt != 1)
    {
      _CCCL_THROW(::std::logic_error, "cannot promote an explicit or shared read import");
    }

    __ensure_writable(__parent, check_only);
    if (check_only)
    {
      return;
    }
    __st.sctx.get_node(__child)->__merge_prereqs(__frozen.__promote_read());
    __st.mark_access(__child, access_mode::rw);
    __lender.__promotable_ = false;
  }

  _CCCL_HOST_API void __prepare_borrow(int parent_offset, access_mode m, bool check_only)
  {
    auto& from_data_node = mut_data().get_data_node(parent_offset);
    if (::cuda::experimental::stf::access_mode_is_mutating(m))
    {
      if (from_data_node.frozen_ld.has_value())
      {
        _CCCL_THROW(::std::logic_error, "cannot write a shared or read-only import");
      }
      __ensure_writable(parent_offset, check_only);
    }
    else if (from_data_node.frozen_ld.has_value())
    {
      const access_mode existing_frozen_mode = from_data_node.frozen_ld.value().get_access_mode();

      if (existing_frozen_mode != access_mode::read || m != access_mode::read || from_data_node.get_cnt == 0)
      {
        _CCCL_THROW(::std::logic_error,
                    ::std::string("incompatible access mode: existing frozen mode ")
                      .append(access_mode_string(existing_frozen_mode))
                      .append(" conflicts with requested mode ")
                      .append(access_mode_string(m)));
      }
    }
  }

  _CCCL_HOST_API void push_at(int ctx_offset,
                              access_mode m,
                              data_place where = ::cuda::experimental::stf::data_place::invalid(),
                              bool __lazy      = false)
  {
    auto& st                = mut_data();
    const int parent_offset = st.sctx.get_parent_offset(ctx_offset);

    if (parent_offset < 0)
    {
      _CCCL_ASSERT(st.was_imported(ctx_offset), "Root context must already have data");
      return;
    }

    _CCCL_ASSERT(ctx_offset >= 0, "");
    if (static_cast<size_t>(ctx_offset) >= st.data_nodes.size())
    {
      st.grow_data_nodes(static_cast<size_t>(ctx_offset) + 1);
    }

    if (st.data_nodes[static_cast<size_t>(ctx_offset)].has_value())
    {
      if (::cuda::experimental::stf::access_mode_is_mutating(m))
      {
        __ensure_writable(ctx_offset);
      }
      else if (m == access_mode::read && ctx_offset != st.data_root_offset)
      {
        // A read task can consume a value written in this scope. An explicit
        // read push instead promises that the entire import is read-only.
        if (st.get_frozen_mode(parent_offset) != access_mode::read)
        {
          _CCCL_THROW(::std::logic_error, "cannot declare a writable import read-only");
        }
        st.get_data_node(parent_offset).__promotable_ = false;
      }
      return;
    }

    if (!st.was_imported(parent_offset))
    {
      // An explicit push can skip levels. Import them from the nearest
      // binding in order, preserving a fixed read above the gap.
      ::std::stack<int> path;
      const int current = st.__import_path(parent_offset, path);
      const access_mode parent_mode =
        m == access_mode::read && st.__fixed_read(current)
          ? access_mode::read
          : ((m == access_mode::write || m == access_mode::reduce) ? access_mode::write : access_mode::rw);
      while (!path.empty())
      {
        push_at(path.top(), parent_mode, where);
        path.pop();
      }
    }

    _CCCL_ASSERT(st.data_nodes[static_cast<size_t>(parent_offset)].has_value(), "parent data should be available here");

    auto& to_node  = st.sctx.get_node(ctx_offset);
    auto& to_ctx   = to_node->ctx;
    auto& from_ctx = st.sctx.get_node(parent_offset)->ctx;

    auto& from_data_node = st.data_nodes[static_cast<size_t>(parent_offset)].value();

    __prepare_borrow(parent_offset, m, false);

    if (where.is_invalid())
    {
      where = from_ctx.default_exec_place().affine_data_place();
    }

    // A replicated place can only drive a read import (the member walk
    // below); a write-capable import or the deferred form falls back to a
    // single-instance import at the first member / the default place.
    if (where.is_replicated()
        && (m != access_mode::read || ::cuda::experimental::places::replicated_is_deferred(where)))
    {
      where = ::cuda::experimental::places::replicated_is_deferred(where)
              ? from_ctx.default_exec_place().affine_data_place()
              : where.member(0);
    }

    _CCCL_ASSERT(!where.is_invalid(), "Invalid data place");

    if (!from_data_node.frozen_ld.has_value())
    {
      from_data_node.frozen_ld     = from_ctx.freeze(from_data_node.ld, m, where, false /* not a user freeze */);
      from_data_node.get_cnt       = 0;
      from_data_node.__promotable_ = __lazy;
    }
    else
    {
      from_data_node.__promotable_ = false;
    }

    _CCCL_ASSERT(from_data_node.frozen_ld.has_value(), "");
    auto& frozen_ld = from_data_node.frozen_ld.value();

    // A replicated place seeds the import from its first member and adopts the other
    // members below; every other place imports itself and nothing else.
    data_place seed                     = where.is_replicated() ? where.member(0) : where;
    ::std::pair<T, event_list> seed_res = frozen_ld.get(seed);
    logical_data<T> ld                  = to_ctx.logical_data(seed_res.first, seed);
    to_node->__merge_prereqs(::cuda::experimental::stf::mv(seed_res.second));

    if (where.is_replicated())
    {
      // Member walk: import EVERY member instance of the replicated place
      // from the frozen parent data (populating them at the parent level
      // where transfers are unrestricted), and adopt them as valid shared
      // copies in the nested context. A read at the replicated place then
      // resolves in the nested context without issuing any copy -- in
      // particular no memcpy node lands in a conditional body graph.
      // The read-only guarantee comes from the normalization above.
      const size_t nmembers = where.instance_count();
      ::std::vector<data_place> done;
      done.reserve(nmembers);
      done.push_back(::cuda::experimental::stf::mv(seed));
      for (size_t r = 1; r < nmembers; r++)
      {
        data_place member = where.member(r);
        if (::std::find(done.begin(), done.end(), member) != done.end())
        {
          continue; // equal members share one instance
        }
        ::std::pair<T, event_list> res = frozen_ld.get(member);
        ld.adopt_shared_instance(::cuda::experimental::stf::mv(res.first), member);
        done.push_back(::cuda::experimental::stf::mv(member));
        to_node->__merge_prereqs(::cuda::experimental::stf::mv(res.second));
      }
    }

    from_data_node.get_cnt++;

    if (!st.symbol.empty())
    {
      ld.set_symbol(st.symbol);
    }

    to_ctx.get_dot()->ctx_add_input_id(frozen_ld.freeze_fake_task_id());

    to_node->track_pushed_data(owner_->payload);

    st.data_nodes[static_cast<size_t>(ctx_offset)].emplace(::cuda::experimental::stf::mv(ld));
  }

  // Aliased across shell copies; `owner` runs orphan adoption in its destructor.
  ::std::shared_ptr<owner> owner_;
};

_CCCL_HOST_API inline stackable_logical_data<void_interface> stackable_ctx::token()
{
  const int head = pimpl->get_head_offset();
  return stackable_logical_data<void_interface>(*this, head, true, get_root_ctx().token(), true);
}

//! Task dependency specification for a stackable logical data.
//!
//! This is a lazy descriptor that stores the data, access mode, and data place.
//! The actual task_dep is only created when resolve() is called with the correct
//! context offset, ensuring it always references the right logical data level.
template <typename T, typename reduce_op, bool initialize>
class stackable_task_dep
{
public:
  using data_t                    = T;
  using dep_type                  = T;
  using op_and_init               = ::std::pair<reduce_op, ::std::bool_constant<initialize>>;
  using op_type                   = reduce_op;
  static constexpr bool does_work = !::cuda::std::is_same_v<reduce_op, ::cuda::std::monostate>;

  _CCCL_HOST_API stackable_task_dep(stackable_logical_data<T> _d,
                                    access_mode _mode,
                                    data_place _dplace = ::cuda::experimental::stf::data_place::affine())
      : d(::cuda::experimental::stf::mv(_d))
      , mode(_mode)
      , dplace(::cuda::experimental::stf::mv(_dplace))
  {}

  // Implicit conversion to task_dep for interop with non-stackable contexts.
  // Resolves at the current thread's head offset.
  _CCCL_HOST_API operator task_dep<T, reduce_op, initialize>() const
  {
    auto& sctx = d.sctx();
    int offset = sctx.get_head_offset();
    d.validate_access(offset, sctx, mode, dplace);
    return resolve(offset);
  }

  _CCCL_HOST_API const stackable_logical_data<T>& get_d() const
  {
    return d;
  }

  _CCCL_HOST_API access_mode get_access_mode() const
  {
    return mode;
  }

  _CCCL_HOST_API const data_place& get_dplace() const
  {
    return dplace;
  }

  // Create a concrete task_dep from the logical data at the given context offset.
  // Callers must ensure validate_access has already been called for this offset.
  _CCCL_HOST_API task_dep<T, reduce_op, initialize> resolve(int context_offset) const
  {
    auto context_ld = d.get_ld(context_offset);
    return task_dep<T, reduce_op, initialize>(context_ld, mode, dplace);
  }

private:
  stackable_logical_data<T> d;
  access_mode mode;
  data_place dplace;
};

//! \brief Handle to a cudaGraphExec_t produced by stackable_ctx::pop_prologue().
//!
//! Returned by stackable_ctx::pop_prologue(), this handle exposes the graph
//! built from the nested context and lets the user launch it repeatedly before
//! committing the pop via pop_epilogue(). The underlying cudaGraphExec_t is
//! instantiated lazily on the first exec()/launch() call.
//!
//! All public methods assert that the handle is still valid: copying is
//! allowed but a copy does not prolong validity. Every outstanding handle
//! (original or copy) becomes invalid the moment pop_epilogue() runs.
//!
//! Usage:
//! \code
//! stackable_ctx ctx;
//! ctx.push();
//! // ... build graph ...
//! auto h = ctx.pop_prologue();
//! for (int i = 0; i < N; ++i) h.launch();
//! ctx.pop_epilogue();
//! \endcode
class launchable_graph_handle
{
public:
  _CCCL_HIDE_FROM_ABI launchable_graph_handle() = default;

  //! \brief Underlying executable graph. Aborts if the handle is invalid.
  //!
  //! On the first call, lazily instantiates the graph (cache lookup +
  //! cudaGraphInstantiate if not cached) and orders `stream()` behind the
  //! nested context's freeze/get events (dep A) so that callers can legally
  //! drive the graph manually via `cudaGraphLaunch(exec(), stream())`.
  //! Subsequent calls (and any calls after a prior `launch()`) skip both
  //! steps.
  //!
  //! Note: unlike `graph()`, calling `exec()` *does* force instantiation.
  //! Callers that only want to embed the graph as a child node in another
  //! graph should use `graph()` and avoid `exec()` entirely.
  _CCCL_HOST_API cudaGraphExec_t exec() const
  {
    _CCCL_VERIFY(!token_.expired(), "launchable_graph_handle::exec() called after pop_epilogue()");
    const auto shared_exec = ctx_.prepare_handle_for_exec(node_offset_);
    _CCCL_ASSERT(shared_exec, "invalid executable graph");
    return *shared_exec;
  }

  //! \brief Support stream the graph was prepared against. Aborts if invalid.
  //!
  //! Does NOT perform any stream synchronization - it is purely observational.
  //! If you plan to drive the graph manually, call `exec()` first (it will
  //! lazily sync), or use `launch()` which does both in one step.
  _CCCL_HOST_API cudaStream_t stream() const
  {
    _CCCL_VERIFY(!token_.expired(), "launchable_graph_handle::stream() called after pop_epilogue()");
    return support_stream_;
  }

  //! \brief Launch the graph once on the support stream.
  //!
  //! On the first call, waits for the nested context's freeze/get events
  //! (dep A). Subsequent calls skip the sync and issue the launch directly.
  _CCCL_HOST_API void launch()
  {
    _CCCL_VERIFY(!token_.expired(), "launchable_graph_handle::launch() called after pop_epilogue()");
    ctx_.launch_prepared_graph(node_offset_, support_stream_);
  }

  //! \brief Underlying (non-executable) CUDA graph topology.
  //!
  //! Returns the finalized `cudaGraph_t` built from the nested context, for
  //! callers who want to embed it as a child node into another graph via
  //! `cudaGraphAddChildGraphNode` instead of launching the pre-instantiated
  //! executable graph returned by `exec()`.
  //!
  //! The graph is owned by the stackable_ctx and stays valid only until
  //! `pop_epilogue()` is called. If you need it to outlive the epilogue,
  //! clone it with `cudaGraphClone`.
  //!
  //! Unlike `exec()`, this accessor does NOT trigger `cudaGraphInstantiate`.
  //! Callers that only need the graph topology (embedding as a child graph,
  //! inspecting nodes, etc.) pay no instantiation cost as long as neither
  //! `exec()` nor `launch()` is ever called on this handle.
  //!
  //! On the first call, `graph()` does perform the same lazy dep-A sync as
  //! `exec()` / `launch()` (it orders `stream()` behind the nested
  //! context's freeze events). This makes `handle.stream()` a valid event
  //! source for ordering an outer launch stream: record an event on
  //! `stream()` and wait on it from your launch stream before launching
  //! the outer graph that embeds this child.
  //!
  //! Ordering caveat: `pop_epilogue()` only synchronizes the support stream
  //! (dep A); it does NOT wait on whatever stream you launch the embedding
  //! outer graph on. You are therefore responsible for ensuring the embedded
  //! work has completed (e.g. via `cudaStreamSynchronize` on your launch
  //! stream) before calling `pop_epilogue()`, otherwise the unfreeze of the
  //! pushed data will race the child graph.
  _CCCL_HOST_API cudaGraph_t graph() const
  {
    _CCCL_VERIFY(!token_.expired(), "launchable_graph_handle::graph() called after pop_epilogue()");
    ctx_.prepare_handle_for_graph(node_offset_);
    return graph_;
  }

  //! \brief True iff the owning stackable_ctx has not yet run pop_epilogue().
  _CCCL_HOST_API bool valid() const
  {
    return !token_.expired();
  }

  _CCCL_HOST_API explicit operator bool() const
  {
    return valid();
  }

private:
  friend class stackable_ctx;

  // Kept alive by the stackable_ctx::impl while the pop is pending. We hold
  // a weak_ptr so that pop_epilogue() can invalidate every outstanding
  // handle simply by dropping its shared_ptr.
  ::std::weak_ptr<int> token_;
  // Copy of the ctx - shares its impl via shared_ptr. Keeps impl alive even
  // if the original stackable_ctx goes out of scope between prologue and
  // epilogue.
  stackable_ctx ctx_;
  int node_offset_             = -1;
  cudaGraph_t graph_           = nullptr;
  cudaStream_t support_stream_ = nullptr;
};

_CCCL_HOST_API inline launchable_graph_handle stackable_ctx::pop_prologue()
{
  const auto r = pimpl->pop_prologue_impl();

  launchable_graph_handle h;
  h.token_          = r.token;
  h.ctx_            = *this;
  h.node_offset_    = r.node_offset;
  h.graph_          = r.graph;
  h.support_stream_ = r.support_stream;
  return h;
}

//! \brief RAII wrapper for automatic push/pop management (lock_guard style)
//!
//! This class provides automatic scope management for nested contexts,
//! following the same semantics as std::lock_guard.
//! The constructor calls push() and the destructor calls pop().
//!
//! Usage (direct constructor style):
//! \code
//! {
//!   stackable_ctx::graph_scope_guard scope{ctx};
//!   // nested context operations...
//! }
//! \endcode
//!
//! Usage (factory method style):
//! \code
//! {
//!   auto scope = ctx.graph_scope();
//!   // nested context operations...
//! }
//! \endcode
class stackable_ctx::graph_scope_guard
{
public:
  using context_type = stackable_ctx;

  _CCCL_HOST_API explicit graph_scope_guard(stackable_ctx& ctx,
                                            ::cuda::std::source_location loc = ::cuda::std::source_location::current())
      : ctx_(ctx)
  {
    ctx_.push(loc);
  }

  // pop() completes the level's teardown whatever its steps report; a destructor cannot pass the
  // first failure on, so the policy is to report it and end the program.
  _CCCL_HOST_API ~graph_scope_guard()
  {
    ctx_.pop(sump::abort);
  }

  graph_scope_guard(const graph_scope_guard&)            = delete;
  graph_scope_guard& operator=(const graph_scope_guard&) = delete;
  graph_scope_guard(graph_scope_guard&&)                 = delete;
  graph_scope_guard& operator=(graph_scope_guard&&)      = delete;

private:
  stackable_ctx& ctx_;
};

_CCCL_HOST_API inline stackable_ctx::graph_scope_guard stackable_ctx::graph_scope(::cuda::std::source_location loc)
{
  return graph_scope_guard(*this, loc);
}

//! \brief RAII wrapper for a re-launchable pop scope.
//!
//! On construction, calls `ctx.push()`. The caller builds the nested graph
//! body, then uses `launch()` (or `exec()` / `stream()` / `graph()`) as many
//! times as desired; the first such call triggers `ctx.pop_prologue()`. The
//! destructor (or an explicit `release()`) runs `ctx.pop_epilogue()` and
//! invalidates the handle.
//!
//! Usage:
//! \code
//! stackable_ctx ctx;
//! {
//!   stackable_ctx::launchable_graph_scope scope{ctx};
//!   // ... build graph contents as if inside ctx.push()/ctx.pop() ...
//!   for (int i = 0; i < N; ++i) scope.launch();
//! } // pop_epilogue() runs automatically here
//! \endcode
class stackable_ctx::launchable_graph_scope
{
public:
  using context_type = stackable_ctx;

  _CCCL_HOST_API explicit launchable_graph_scope(
    stackable_ctx& ctx, ::cuda::std::source_location loc = ::cuda::std::source_location::current())
      : ctx_(ctx)
  {
    ctx_.push(loc);
    // pop_prologue() runs lazily on the first launch()/exec()/stream()/graph(),
    // or on release() if none of those were called.
  }

  _CCCL_HOST_API ~launchable_graph_scope() noexcept
  {
    release();
  }

  launchable_graph_scope(const launchable_graph_scope&)            = delete;
  launchable_graph_scope& operator=(const launchable_graph_scope&) = delete;
  launchable_graph_scope(launchable_graph_scope&&)                 = delete;
  launchable_graph_scope& operator=(launchable_graph_scope&&)      = delete;

  //! \brief Launch the graph once. The first call triggers pop_prologue().
  _CCCL_HOST_API void launch()
  {
    ensure_prepared_();
    handle_.launch();
  }

  //! \brief Expose the executable graph. Triggers pop_prologue() on demand.
  _CCCL_HOST_API cudaGraphExec_t exec()
  {
    ensure_prepared_();
    return handle_.exec();
  }

  //! \brief Expose the support stream. Triggers pop_prologue() on demand.
  _CCCL_HOST_API cudaStream_t stream()
  {
    ensure_prepared_();
    return handle_.stream();
  }

  //! \brief Expose the underlying CUDA graph (for embedding into another
  //! graph via cudaGraphAddChildGraphNode). Triggers pop_prologue() on
  //! demand.
  _CCCL_HOST_API cudaGraph_t graph()
  {
    ensure_prepared_();
    return handle_.graph();
  }

  //! \brief Explicitly commit the pop (idempotent).
  //!
  //! Runs pop_prologue() (if not already done) and pop_epilogue(). After
  //! release(), further calls to launch()/exec()/stream()/graph() are invalid.
  //!
  //! Tearing the graph node down is not something a caller could retry or recover from, so
  //! a failure here terminates.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  _CCCL_HOST_API void release() noexcept
  {
    if (released_)
    {
      return;
    }

    // If no one ever called launch()/exec()/stream()/graph(): we still ran push()
    // in the constructor, so we must match it with a prologue+epilogue
    // pair to tear the node down cleanly. finalize_after_launch handles
    // the no-launch case correctly. This function is noexcept and runs from the destructor, so
    // a failure in either step is reported and the program ends.
    sump::abort->*[&] {
      ensure_prepared_();
    };
    ctx_.pop_epilogue(sump::abort);
    released_ = true;
  }

private:
  _CCCL_HOST_API void ensure_prepared_()
  {
    _CCCL_VERIFY(!released_, "launchable_graph_scope used after release()");
    if (!handle_)
    {
      handle_ = ctx_.pop_prologue();
    }
  }

  stackable_ctx& ctx_;
  launchable_graph_handle handle_;
  bool released_ = false;
};

//! \brief Shared-ownership, storable handle for a re-launchable popped graph.
//!
//! Returned by `stackable_ctx::pop_prologue_shared()`. Copies share a single
//! underlying state; when the last copy is destroyed (or the last copy is
//! explicitly `reset()`), `pop_epilogue()` runs on the originating context.
//!
//! Unlike `launchable_graph_scope`, this type is copyable and movable, so it
//! can be stored as a data member, placed in containers, or returned from a
//! factory -- making it a natural fit for a classic "build once, launch many
//! times, release later" cache.
//!
//! Example -- build once, store as a data member, launch repeatedly:
//! \code
//! class SimEngine {
//! public:
//!   void build(size_t N, double alpha) {
//!     ctx_.push();
//!     auto lx = ctx_.logical_data(shape_of<slice<double>>(N));
//!     ctx_.parallel_for(lx.shape(), lx.write())->*[] __device__(size_t i, auto x) {
//!       x(i) = 1.0;
//!     };
//!     ctx_.parallel_for(lx.shape(), lx.rw())->*[=] __device__(size_t i, auto x) {
//!       x(i) += alpha;
//!     };
//!     step_graph_ = ctx_.pop_prologue_shared();
//!   }
//!
//!   void step() { step_graph_.launch(); }
//!
//! private:
//!   stackable_ctx ctx_;
//!   stackable_ctx::launchable_graph step_graph_;
//! };
//! \endcode
//!
//! Example -- cache keyed by shape:
//! \code
//! std::unordered_map<size_t, stackable_ctx::launchable_graph> cache;
//! if (auto it = cache.find(N); it == cache.end()) {
//!   ctx.push();
//!   // ... build graph ...
//!   cache.emplace(N, ctx.pop_prologue_shared());
//! }
//! cache[N].launch();
//! \endcode
//!
//! Example -- embed into a larger graph instead of launching:
//! \code
//! auto sub = ctx.pop_prologue_shared();
//! cudaGraph_t outer = nullptr;
//! cudaGraphCreate(&outer, 0);
//! cudaGraphNode_t child{};
//! // graph() does NOT instantiate; sub.stream() is a valid event source.
//! cudaGraphAddChildGraphNode(&child, outer, nullptr, 0, sub.graph());
//! \endcode
class stackable_ctx::launchable_graph
{
public:
  _CCCL_HIDE_FROM_ABI launchable_graph()                                       = default;
  _CCCL_HIDE_FROM_ABI launchable_graph(const launchable_graph&)                = default;
  _CCCL_HIDE_FROM_ABI launchable_graph(launchable_graph&&) noexcept            = default;
  _CCCL_HIDE_FROM_ABI launchable_graph& operator=(const launchable_graph&)     = default;
  _CCCL_HIDE_FROM_ABI launchable_graph& operator=(launchable_graph&&) noexcept = default;
  _CCCL_HIDE_FROM_ABI ~launchable_graph()                                      = default;

  //! \brief Launch the graph once on its support stream.
  _CCCL_HOST_API void launch()
  {
    _CCCL_VERIFY(state_, "launchable_graph::launch() called on an empty/moved-from handle");
    state_->handle.launch();
  }

  //! \brief Underlying executable graph. Triggers lazy instantiation + dep-A
  //! sync on the first call (same contract as `launchable_graph_handle::exec()`).
  _CCCL_HOST_API cudaGraphExec_t exec() const
  {
    _CCCL_VERIFY(state_, "launchable_graph::exec() called on an empty/moved-from handle");
    return state_->handle.exec();
  }

  //! \brief Support stream the graph was prepared against. Purely observational.
  _CCCL_HOST_API cudaStream_t stream() const
  {
    _CCCL_VERIFY(state_, "launchable_graph::stream() called on an empty/moved-from handle");
    return state_->handle.stream();
  }

  //! \brief Underlying cudaGraph_t topology (for embedding as a child graph).
  //! Triggers lazy dep-A sync but does NOT call `cudaGraphInstantiate`.
  _CCCL_HOST_API cudaGraph_t graph() const
  {
    _CCCL_VERIFY(state_, "launchable_graph::graph() called on an empty/moved-from handle");
    return state_->handle.graph();
  }

  //! \brief True iff this copy still holds a shared reference and the
  //! underlying pop has not been epilogued (e.g. manually via
  //! `ctx.pop_epilogue()`).
  _CCCL_HOST_API bool valid() const noexcept
  {
    return state_ && state_->handle.valid();
  }

  _CCCL_HOST_API explicit operator bool() const noexcept
  {
    return valid();
  }

  //! \brief Number of live shared copies referring to the same graph. Debug
  //! introspection only. Returns 0 for a default-constructed / moved-from
  //! instance.
  _CCCL_HOST_API long use_count() const noexcept
  {
    return state_ ? state_.use_count() : 0;
  }

  //! \brief Drop this shared reference eagerly. When this was the last copy,
  //! `pop_epilogue()` runs now instead of at destruction time. Idempotent.
  _CCCL_HOST_API void reset() noexcept
  {
    state_.reset();
  }

private:
  friend class stackable_ctx;

  struct state
  {
    // Keep the ctx impl alive regardless of the originating stackable_ctx's
    // lifetime - a shared launchable_graph copy can outlive the variable that
    // created it.
    stackable_ctx ctx;
    launchable_graph_handle handle;

    _CCCL_HOST_API state(stackable_ctx c, launchable_graph_handle h)
        : ctx(::cuda::experimental::stf::mv(c))
        , handle(::cuda::experimental::stf::mv(h))
    {}

    // As in release(), a failing pop_epilogue() is not recoverable: it is reported and the
    // program ends.
    _CCCL_HOST_API ~state()
    {
      // Guard against users who manually called pop_epilogue() on the ctx
      // while shared copies were still alive: the handle's token is expired
      // and pop_epilogue has already run, so we must not call it again.
      if (handle.valid())
      {
        ctx.pop_epilogue(sump::abort);
      }
    }

    state(const state&)            = delete;
    state& operator=(const state&) = delete;
  };

  ::std::shared_ptr<state> state_;
};

_CCCL_HOST_API inline stackable_ctx::launchable_graph stackable_ctx::pop_prologue_shared()
{
  // pop_prologue() already performs the validity / state checks.
  auto handle = pop_prologue();

  launchable_graph g;
  g.state_ = ::std::make_shared<launchable_graph::state>(*this, ::cuda::experimental::stf::mv(handle));
  return g;
}

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
//! \brief RAII guard for while loop contexts with conditional graphs
//!
//! This guard automatically creates a while loop context using push_while() on construction
//! and calls pop() on destruction. It provides access to the conditional handle created.
class stackable_ctx::while_graph_scope_guard
{
public:
  using context_type = stackable_ctx;

  _CCCL_HOST_API explicit while_graph_scope_guard(
    stackable_ctx& ctx,
    unsigned int default_launch_value = 0,
    unsigned int flags                = cudaGraphCondAssignDefault,
    ::cuda::std::source_location loc  = ::cuda::std::source_location::current())
      : ctx_(ctx)
  {
    ctx_.push_while(&conditional_handle_, default_launch_value, flags, loc);
  }

  // As with graph_scope_guard: a destructor can only report the first failure and end the program.
  _CCCL_HOST_API ~while_graph_scope_guard()
  {
    ctx_.pop(sump::abort);
  }

  _CCCL_HOST_API cudaGraphConditionalHandle cond_handle() const
  {
    return conditional_handle_;
  }

  template <typename... Deps>
  class condition_update_scope
  {
  public:
    _CCCL_HOST_API condition_update_scope(stackable_ctx& ctx, cudaGraphConditionalHandle handle, Deps... deps)
        : ctx_(ctx)
        , handle_(handle)
        , tdeps(::cuda::experimental::stf::mv(deps)...)
    {}

    template <typename T>
    using data_t_of = typename T::data_t;

    // cuda_kernel drops void_interface (token) instances from the arguments
    // it applies to the wrapper functor (task_dep_vector::non_void_instance),
    // so the wrapper below receives only the non-void instances. Like the
    // parallel_for kernels and their deps_tup_t (see parallel_for_scope.cuh),
    // the kernel takes those instances bundled in a single tuple, which the
    // device side unpacks onto the condition function.
    using filtered_data_t = reserved::remove_void_interface_from_pack_t<data_t_of<Deps>...>;

    // The tuple that crosses the kernel boundary is the cuda::std rebind of
    // filtered_data_t (see condition_update_kernel for why).
    template <typename Tuple>
    struct to_cuda_tuple;

    template <typename... Ts>
    struct to_cuda_tuple<::std::tuple<Ts...>>
    {
      using type _CCCL_NODEBUG = ::cuda::std::tuple<Ts...>;
    };

    using kernel_tuple_t = typename to_cuda_tuple<filtered_data_t>::type;

    template <typename CondFunc>
    _CCCL_HOST_API void operator->*(CondFunc&& cond_func)
    {
      ::std::apply(
        [this](auto&&... deps) {
          return this->ctx_.cuda_kernel(deps...).set_symbol("condition_update");
        },
        tdeps)
          ->*[cond_func = ::cuda::experimental::stf::mv(cond_func), h = handle_](auto... args) {
                return cuda_kernel_desc{
                  reserved::condition_update_kernel<::cuda::std::decay_t<CondFunc>, kernel_tuple_t>,
                  1,
                  1,
                  0,
                  h,
                  cond_func,
                  kernel_tuple_t{::cuda::experimental::stf::mv(args)...},
                };
              };
    }

  private:
    stackable_ctx& ctx_;
    cudaGraphConditionalHandle handle_;
    ::std::tuple<::cuda::std::decay_t<Deps>...> tdeps;
  };

  //! \brief Helper for updating while loop condition using a device lambda
  //!
  //! The lambda should return true to continue the loop, false to exit.
  template <typename... Args>
  _CCCL_HOST_API auto update_cond(Args&&... args)
  {
    return condition_update_scope(ctx_, cond_handle(), args...);
  }

  while_graph_scope_guard(const while_graph_scope_guard&)            = delete;
  while_graph_scope_guard& operator=(const while_graph_scope_guard&) = delete;
  while_graph_scope_guard(while_graph_scope_guard&&)                 = delete;
  while_graph_scope_guard& operator=(while_graph_scope_guard&&)      = delete;

private:
  stackable_ctx& ctx_;
  cudaGraphConditionalHandle conditional_handle_{};
};

_CCCL_HOST_API inline stackable_ctx::while_graph_scope_guard stackable_ctx::while_graph_scope(
  unsigned int default_launch_value, unsigned int flags, ::cuda::std::source_location loc)
{
  return while_graph_scope_guard(*this, default_launch_value, flags, loc);
}

//! \brief RAII guard for repeat loops with automatic counter management
//!
//! This class provides RAII semantics for repeat loops, automatically managing
//! the counter and conditional logic. The loop body is executed in the scope
//! between construction and destruction.
//!
//! It encapsulates the common pattern of creating a counter-based while loop
//! in CUDA STF and automatically handles:
//! - Creating and initializing a loop counter
//! - Setting up the while graph scope
//! - Decrementing the counter and controlling the loop continuation
//!
//! Example usage:
//! ```cpp
//! stackable_ctx ctx;
//! auto data = ctx.logical_data(...);
//!
//! {
//!   auto guard = ctx.repeat_graph_scope(10);
//!   // Tasks added here will run 10 times
//!   ctx.parallel_for(data.shape(), data.rw())->*[] __device__(size_t i, auto d) {
//!     d(i) += 1.0;
//!   };
//! } // Automatic scope cleanup
//! ```
class repeat_graph_scope_guard
{
public:
  template <typename CounterType>
  _CCCL_HOST_API static void init_counter_value(stackable_ctx& ctx, CounterType counter, size_t count)
  {
    ctx.parallel_for(box(1), counter.write())->*[count] __device__(size_t, auto counter) {
      *counter = count;
    };
  }

  template <typename CounterType>
  _CCCL_HOST_API static void
  setup_condition_update(stackable_ctx::while_graph_scope_guard& while_guard, CounterType counter)
  {
    while_guard.update_cond(counter.read())->*[] __device__(auto counter) {
      (*counter)--;
      return (*counter > 0);
    };
  }

  _CCCL_HOST_API explicit repeat_graph_scope_guard(
    stackable_ctx& ctx,
    size_t count,
    unsigned int default_launch_value = 1,
    unsigned int flags                = cudaGraphCondAssignDefault,
    ::cuda::std::source_location loc  = ::cuda::std::source_location::current())
      : ctx_(ctx)
  {
    const auto counter_shape = shape_of<scalar_view<size_t>>();
    counter_                 = ctx_.logical_data(counter_shape);

    init_counter_value(ctx_, counter_, count);

    while_guard_.emplace(ctx_, default_launch_value, flags, loc);

    setup_condition_update(*while_guard_, counter_);
  }

  repeat_graph_scope_guard(const repeat_graph_scope_guard&)            = delete;
  repeat_graph_scope_guard& operator=(const repeat_graph_scope_guard&) = delete;
  repeat_graph_scope_guard(repeat_graph_scope_guard&&)                 = delete;
  repeat_graph_scope_guard& operator=(repeat_graph_scope_guard&&)      = delete;

private:
  stackable_ctx& ctx_;
  // counter_ must be declared before while_guard_ so that while_guard_ is
  // destroyed first (reverse declaration order).  Its destructor calls
  // ctx_.pop() which may still reference counter data.
  stackable_logical_data<scalar_view<size_t>> counter_;
  ::cuda::std::optional<stackable_ctx::while_graph_scope_guard> while_guard_;
};

_CCCL_HOST_API inline auto stackable_ctx::repeat_graph_scope(
  size_t count, unsigned int default_launch_value, unsigned int flags, ::cuda::std::source_location loc)
{
  return repeat_graph_scope_guard(*this, count, default_launch_value, flags, loc);
}
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)

#ifdef UNITTESTED_FILE
#  ifdef __CUDACC__
namespace reserved
{
template <typename T>
__global__ static void kernel_set(T* addr, T val) // NOLINT(cccl-hide-from-abi)
{
  ::printf("SETTING ADDR %p at %d\n", addr, val);
  *addr = val;
}

template <typename T>
__global__ static void kernel_add(T* addr, T val) // NOLINT(cccl-hide-from-abi)
{
  *addr += val;
}

template <typename T>
__global__ static void kernel_check_value(T* addr, T val) // NOLINT(cccl-hide-from-abi)
{
  ::printf("CHECK %d EXPECTED %d\n", *addr, val);
  if (*addr != val)
  {
    ::cuda::std::terminate();
  }
}
} // namespace reserved

UNITTEST("stackable host_launch")
{
  stackable_ctx ctx;
  // Finalized by a guard, for pedantry's sake. SCOPE(success), since finalize() may throw: a failing
  // step leaves the context alone and its own exception propagates.
  SCOPE(success)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));
  ctx.push();
  lA.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
  ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
    ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 42);
  };
  ctx.host_launch(lA.read())->*[](auto a) {
    _CCCL_ASSERT(a(0) == 42, "invalid value");
  };
  ctx.pop();
};

UNITTEST("graph_scope basic RAII")
{
  stackable_ctx ctx;
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));

  // Test basic RAII behavior - scope automatically calls push/pop
  {
    const auto scope = ctx.graph_scope(); // push() called here
    lA.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
    ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 42);
    };
    // pop() called automatically when scope goes out of scope
  }

  ctx.finalize();
};

UNITTEST("graph_scope direct constructor style")
{
  stackable_ctx ctx;
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));

  // Test direct constructor style (like std::lock_guard)
  {
    const stackable_ctx::graph_scope_guard scope{ctx}; // Direct constructor, push() called here
    lA.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
    ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 24);
    };
    // pop() called automatically when scope goes out of scope
  }

  ctx.finalize();
};

UNITTEST("graph_scope nested scopes")
{
  stackable_ctx ctx;
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));
  auto lB = ctx.logical_data(shape_of<slice<int>>(1024));

  // Test nested scopes work correctly using direct constructor style
  {
    const stackable_ctx::graph_scope_guard outer_scope{ctx}; // outer push()
    lA.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
    ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 10);
    };

    {
      const stackable_ctx::graph_scope_guard inner_scope{ctx}; // inner push() (nested)
      lB.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
      ctx.task(lB.write())->*[](cudaStream_t stream, auto b) {
        ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(b.data_handle(), 20);
      };
      // inner pop() called automatically here
    }

    // Verify outer scope still works after inner scope closed
    ctx.task(lA.read())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_check_value<<<1, 1, 0, stream>>>(a.data_handle(), 10);
    };
    // outer pop() called automatically here
  }

  ctx.finalize();
};

UNITTEST("graph_scope multiple sequential scopes")
{
  stackable_ctx ctx;
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));

  // Test multiple sequential scopes
  {
    const auto scope1 = ctx.graph_scope();
    lA.push(access_mode::write, ::cuda::experimental::stf::data_place::current_device());
    ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 100);
    };
  } // pop() for scope1

  {
    const auto scope2 = ctx.graph_scope();
    ctx.task(lA.rw())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_add<<<1, 1, 0, stream>>>(a.data_handle(), 23);
    };
  } // pop() for scope2

  {
    const auto scope3 = ctx.graph_scope();
    ctx.task(lA.read())->*[](cudaStream_t stream, auto a) {
      ::cuda::experimental::stf::reserved::kernel_check_value<<<1, 1, 0, stream>>>(a.data_handle(), 123);
    };
  } // pop() for scope3

  ctx.finalize();
};

_CCCL_HOST_API inline void test_graph_scope_with_tmp()
{
  stackable_ctx ctx;
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));

  ctx.task(lA.write())->*[](cudaStream_t stream, auto a) {
    ::cuda::experimental::stf::reserved::kernel_set<<<1, 1, 0, stream>>>(a.data_handle(), 42);
  };

  {
    const auto scope = ctx.graph_scope();

    // Create temporary data in nested context
    auto temp = ctx.logical_data(shape_of<slice<int>>(1024));

    ctx.parallel_for(lA.shape(), temp.write(), lA.read())->*[] __device__(size_t i, auto temp, auto a) {
      // Copy data and modify
      temp(i) = a(i) * 2;
    };

    ctx.parallel_for(lA.shape(), lA.write(), temp.read())->*[] __device__(size_t i, auto a, auto temp) {
      // Copy back
      a(i) = temp(i) + 1;
    };

    // temp automatically cleaned up when scope ends
  }

  ctx.finalize();
}

UNITTEST("graph_scope with temporary data")
{
  ::cuda::experimental::stf::test_graph_scope_with_tmp();
};

_CCCL_HOST_API inline void test_graph_scope()
{
  stackable_ctx ctx;

  // Initialize array similar to stackable2.cu
  int array[1024];
  for (size_t i = 0; i < 1024; i++)
  {
    array[i] = static_cast<int>(1 + (i * i));
  }

  auto lA = ctx.logical_data(array).set_symbol("A");

  // Test iterative pattern: {tmp = a, a++; tmp*=2; a+=tmp} using graph_scope RAII
  for (size_t iter = 0; iter < 3; iter++) // Use fewer iterations for faster testing
  {
    const auto graph = ctx.graph_scope(); // RAII: automatic push/pop

    auto tmp = ctx.logical_data(lA.shape()).set_symbol("tmp");

    ctx.parallel_for(tmp.shape(), tmp.write(), lA.read())->*[] __device__(size_t i, auto tmp, auto a) {
      tmp(i) = a(i);
    };

    ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
      a(i) += 1;
    };

    ctx.parallel_for(tmp.shape(), tmp.rw())->*[] __device__(size_t i, auto tmp) {
      tmp(i) *= 2;
    };

    ctx.parallel_for(lA.shape(), tmp.read(), lA.rw())->*[] __device__(size_t i, auto tmp, auto a) {
      a(i) += tmp(i);
    };

    // ctx.pop() is called automatically when 'graph' goes out of scope
  }

  ctx.finalize();
}

UNITTEST("graph_scope iterative pattern")
{
  ::cuda::experimental::stf::test_graph_scope();
};

UNITTEST("stackable task on exec_place::host()")
{
  stackable_ctx ctx;
  // Finalized by a guard, for pedantry's sake. SCOPE(success), since finalize() may throw: a failing
  // step leaves the context alone and its own exception propagates.
  SCOPE(success)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));
  ctx.task(::cuda::experimental::stf::exec_place::host(), lA.write())->*[](cudaStream_t stream, auto) {
    // A throw here unwinds through operator->*'s fail path, which is exception-safe (end() is
    // nothrow).
    ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(stream);
  };
};

UNITTEST("stackable task with set_symbol and set_exec_place")
{
  stackable_ctx ctx;
  // Finalized by a guard, for pedantry's sake. SCOPE(success), since finalize() may throw: a failing
  // step leaves the context alone and its own exception propagates.
  SCOPE(success)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<int>>(1024));
  ctx.task(lA.write()).set_symbol("task").set_exec_place(::cuda::experimental::stf::exec_place::host())
      ->*[](cudaStream_t stream, auto) {
            // Same as the previous test: the host-task dispatch path is exception-safe.
            ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(stream);
          };
};

_CCCL_HOST_API inline void test_pop_prologue_repeated_launch()
{
  constexpr int N = 16;

  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  auto handle = ctx.pop_prologue();

  // pop_prologue() finalizes the graph but does NOT instantiate or launch it;
  // instantiation happens lazily on the first handle.launch(), so the graph
  // actually runs exactly N times (once per handle.launch()).
  for (int k = 0; k < N; ++k)
  {
    handle.launch();
  }

  ctx.pop_epilogue();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == N, "pop_prologue: relaunched graph did not accumulate correctly");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue + repeated launch accumulates N times")
{
  ::cuda::experimental::stf::test_pop_prologue_repeated_launch();
};

_CCCL_HOST_API inline void test_pop_prologue_manual_exec_launch()
{
  // Same setup as test_pop_prologue_repeated_launch, but drive the graph
  // manually via cudaGraphLaunch(handle.exec(), handle.stream()) as the
  // *first* launch. exec() is responsible for lazily performing the
  // prereq sync; stream() is purely observational.
  constexpr int N = 8;

  stackable_ctx ctx;

  int array[512];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  const auto handle = ctx.pop_prologue();

  // Manual launches only: never call handle.launch(). exec() must be the
  // one to lazily sync the support stream behind the freeze events.
  cudaGraphExec_t ex = handle.exec();
  cudaStream_t s     = handle.stream();
  for (int k = 0; k < N; ++k)
  {
    ::cuda::experimental::stf::cuda_try<cudaGraphLaunch>(ex, s);
  }

  ctx.pop_epilogue();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == N, "pop_prologue: manual cudaGraphLaunch did not accumulate correctly");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue + manual cudaGraphLaunch via exec()/stream()")
{
  ::cuda::experimental::stf::test_pop_prologue_manual_exec_launch();
};

_CCCL_HOST_API inline void test_pop_prologue_zero_launches()
{
  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 7;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  // Prologue then epilogue without a single launch() call: the graph is
  // instantiated, prereqs are synced, resources are released, and data is
  // unfrozen. Device memory is unchanged since no launch ran.
  const auto handle = ctx.pop_prologue();
  (void) handle;
  ctx.pop_epilogue();

  // After pop_epilogue the context is usable again for the next pop.
  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 100;
  };
  ctx.pop();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == 107, "post-epilogue ctx is not reusable");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue + pop_epilogue with zero launches")
{
  ::cuda::experimental::stf::test_pop_prologue_zero_launches();
};

_CCCL_HOST_API inline void test_pop_prologue_handle_invalidation()
{
  stackable_ctx ctx;

  int array[4];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  auto handle = ctx.pop_prologue();
  _CCCL_ASSERT(handle.valid(), "handle must be valid between prologue and epilogue");
  handle.launch();
  _CCCL_ASSERT(handle.valid(), "handle must still be valid after launch");
  ctx.pop_epilogue();
  _CCCL_ASSERT(!handle.valid(), "handle must be invalidated by pop_epilogue");

  // Copy of the handle must share the same weak_ptr and therefore the same
  // invalidation.
  const auto copy = handle;
  _CCCL_ASSERT(!copy.valid(), "copied handle must also be invalid after pop_epilogue");

  ctx.finalize();
}

UNITTEST("pop_prologue invalidates handle after pop_epilogue")
{
  ::cuda::experimental::stf::test_pop_prologue_handle_invalidation();
};

_CCCL_HOST_API inline void test_pop_prologue_graph_child_embed()
{
  // Exercise launchable_graph_handle::graph(): embed the popped graph as a
  // child node in an outer, user-built graph instead of launching it through
  // the handle. graph() does NOT instantiate an exec graph; it only performs
  // the lazy dep-A sync so that handle.stream() becomes a valid event source
  // for ordering the outer launch.
  //
  // Ordering caveat exercised here: pop_epilogue() only synchronizes the
  // support stream (dep A), NOT the caller's outer launch stream. The caller
  // is therefore responsible for ensuring the embedded work has completed
  // before pop_epilogue() runs, otherwise the unfreeze would race the child
  // graph. We make that explicit with the cudaStreamSynchronize() below.
  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  const auto handle = ctx.pop_prologue();

  // graph() returns the finalized cudaGraph_t without instantiating an exec
  // graph, and performs the lazy dep-A sync on handle.stream().
  cudaGraph_t body = handle.graph();

  // Build an outer graph that embeds `body` as a child node.
  const cudaGraph_t outer = ::cuda::experimental::stf::cuda_try<cudaGraphCreate>(0);
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaGraphDestroy>(outer);
  };
  ::std::ignore = ::cuda::experimental::stf::cuda_try<cudaGraphAddChildGraphNode>(outer, nullptr, 0, body);

  const cudaGraphExec_t outer_exec = ::cuda::experimental::stf::cuda_try<cudaGraphInstantiateWithFlags>(outer, 0);
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaGraphExecDestroy>(outer_exec);
  };

  // Order the outer launch behind the nested context's freeze/get events:
  // record an event on handle.stream() (where graph() injected dep A) and make
  // our launch stream wait on it before launching the embedded child.
  const cudaStream_t launch_stream = ::cuda::experimental::stf::cuda_try<cudaStreamCreate>();
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaStreamDestroy>(launch_stream);
  };
  // cudaEventCreate is an overload set; the flags form is the same call with the default flags.
  const cudaEvent_t dep_a = ::cuda::experimental::stf::cuda_try<cudaEventCreateWithFlags>(cudaEventDefault);
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaEventDestroy>(dep_a);
  };
  ::cuda::experimental::stf::cuda_try<cudaEventRecord>(dep_a, handle.stream());
  ::cuda::experimental::stf::cuda_try<cudaStreamWaitEvent>(launch_stream, dep_a, 0);

  ::cuda::experimental::stf::cuda_try<cudaGraphLaunch>(outer_exec, launch_stream);

  // The embedded child must finish before pop_epilogue() unfreezes the data.
  ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(launch_stream);

  ctx.pop_epilogue();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == 1, "pop_prologue: graph() child-embed did not run the body exactly once");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue graph() embedded as a child graph node")
{
  ::cuda::experimental::stf::test_pop_prologue_graph_child_embed();
};

_CCCL_HOST_API inline void test_launchable_graph_scope_raii()
{
  constexpr int N = 5;

  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  {
    stackable_ctx::launchable_graph_scope scope{ctx};
    lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
    ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
      a(i) += 2;
    };

    for (int k = 0; k < N; ++k)
    {
      scope.launch();
    }
    // pop_epilogue() runs here via the destructor
  }

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == 2 * N, "launchable_graph_scope: relaunched graph did not accumulate correctly");
    }
  };

  ctx.finalize();
}

UNITTEST("launchable_graph_scope RAII")
{
  ::cuda::experimental::stf::test_launchable_graph_scope_raii();
};

_CCCL_HOST_API inline void test_pop_prologue_shared_basic()
{
  constexpr int N = 5;

  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  {
    auto g = ctx.pop_prologue_shared();
    _CCCL_ASSERT(g.valid(), "fresh launchable_graph must be valid");
    _CCCL_ASSERT(g.use_count() == 1, "single owner at creation");
    for (int k = 0; k < N; ++k)
    {
      g.launch();
    }
    // g goes out of scope here -> pop_epilogue runs
  }

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == N, "pop_prologue_shared: relaunched graph did not accumulate correctly");
    }
  };

  // The ctx must be usable again after the shared owner released it.
  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 7;
  };
  ctx.pop();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == N + 7, "stackable_ctx must be reusable after shared launchable_graph released");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue_shared last copy triggers pop_epilogue")
{
  ::cuda::experimental::stf::test_pop_prologue_shared_basic();
};

_CCCL_HOST_API inline void test_pop_prologue_shared_copies()
{
  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  auto g1 = ctx.pop_prologue_shared();
  auto g2 = g1; // shared copy
  _CCCL_ASSERT(g1.use_count() == 2, "two shared owners");
  _CCCL_ASSERT(g2.valid(), "copy must be valid");

  g1.launch();
  g2.launch();

  // Drop one copy; the other must still drive the graph.
  g1.reset();
  _CCCL_ASSERT(!g1.valid(), "reset copy becomes invalid");
  _CCCL_ASSERT(g2.valid(), "surviving copy remains valid");
  _CCCL_ASSERT(g2.use_count() == 1, "use_count drops to one after reset");
  g2.launch();

  // Final reset fires pop_epilogue exactly once.
  g2.reset();
  _CCCL_ASSERT(!g2.valid(), "last copy is invalid after reset");

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == 3, "pop_prologue_shared: expected 3 accumulations (2 before reset + 1 after)");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue_shared multiple copies share a single graph")
{
  ::cuda::experimental::stf::test_pop_prologue_shared_copies();
};

_CCCL_HOST_API inline void test_pop_prologue_shared_stored_in_container()
{
  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  // Build a graph inside a helper lambda and stash the resulting shared
  // handle in a std::vector that outlives the lambda scope - simulates the
  // "factory returns a shared graph to caller" pattern.
  ::std::vector<stackable_ctx::launchable_graph> cache;
  const auto build_one = [&] {
    ctx.push();
    lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
    ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
      a(i) += 1;
    };
    cache.push_back(ctx.pop_prologue_shared());
  };
  build_one();
  _CCCL_ASSERT(!cache.empty() && cache.front().valid(), "stored handle must remain valid after helper returns");

  for (int k = 0; k < 4; ++k)
  {
    cache.front().launch();
  }

  // Tear down via container clear; this drops the last shared copy and runs
  // pop_epilogue.
  cache.clear();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == 4, "pop_prologue_shared: container-stored graph did not accumulate 4 launches");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue_shared storable across scopes / in containers")
{
  ::cuda::experimental::stf::test_pop_prologue_shared_stored_in_container();
};

_CCCL_HOST_API inline void test_pop_prologue_shared_manual_epilogue_meh()
{
  // If the user manually calls ctx.pop_epilogue() after creating shared
  // copies, outstanding copies must become invalid and the shared state
  // destructor must skip the (already done) epilogue.
  stackable_ctx ctx;

  int array[4];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  lA.push(access_mode::rw, ::cuda::experimental::stf::data_place::current_device());
  ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
    a(i) += 1;
  };

  auto g1       = ctx.pop_prologue_shared();
  const auto g2 = g1;
  g1.launch();

  ctx.pop_epilogue();
  _CCCL_ASSERT(!g1.valid(), "shared copy must observe manual pop_epilogue");
  _CCCL_ASSERT(!g2.valid(), "second shared copy must observe manual pop_epilogue");
  // Letting g1, g2 fall out of scope must not double-epilogue.

  ctx.finalize();
}

UNITTEST("pop_prologue_shared tolerates manual pop_epilogue")
{
  ::cuda::experimental::stf::test_pop_prologue_shared_manual_epilogue_meh();
};

#    if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION)
_CCCL_HOST_API inline void test_pop_prologue_with_while_graph_scope_meh()
{
  constexpr int N              = 3; // re-launch the whole while-graph 3 times
  constexpr size_t inner_iters = 4; // each launch runs the body 4 times

  stackable_ctx ctx;

  int array[1024];
  for (auto& v : array)
  {
    v = 0;
  }
  auto lA = ctx.logical_data(array).set_symbol("A");

  ctx.push();
  {
    const auto rg = ctx.repeat_graph_scope(inner_iters);
    ctx.parallel_for(lA.shape(), lA.rw())->*[] __device__(size_t i, auto a) {
      a(i) += 1;
    };
  }

  auto handle = ctx.pop_prologue();
  for (int k = 0; k < N; ++k)
  {
    handle.launch();
  }
  ctx.pop_epilogue();

  ctx.host_launch(lA.read())->*[](auto a) {
    for (size_t i = 0; i < a.size(); ++i)
    {
      _CCCL_ASSERT(a(i) == int(N * inner_iters),
                   "pop_prologue + while-loop: re-launched graph body did not run the expected number of times");
    }
  };

  ctx.finalize();
}

UNITTEST("pop_prologue with while_graph_scope re-launched multiple times")
{
  ::cuda::experimental::stf::test_pop_prologue_with_while_graph_scope_meh();
};
#    endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION)

#  endif // __CUDACC__
#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf
