//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! \file
//! \brief Implementation of the stackable_ctx class

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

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
#include <cuda/std/__host_stdlib/exception>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/__host_stdlib/mutex>
#include <cuda/std/source_location>

#include <cuda/experimental/__stf/graph/internal/event_types.cuh>
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/async_resources_handle.cuh>
#include <cuda/experimental/__stf/internal/constants.cuh>
#include <cuda/experimental/__stf/internal/data_interface.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/task_dep.cuh>
#include <cuda/experimental/__stf/internal/void_interface.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <stack>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda/experimental/__stf/allocators/adapters.cuh"
#include "cuda/experimental/__stf/internal/context.cuh"
#include "cuda/experimental/__stf/internal/task.cuh"
#include "cuda/experimental/__stf/stackable/conditional_nodes.cuh"
#include "cuda/experimental/__stf/stackable/stackable_node_hierarchy.cuh"
#include "cuda/experimental/__stf/stackable/stackable_task_dep.cuh"
#include "cuda/experimental/__stf/utility/exception_policy.cuh"
#include "cuda/experimental/__stf/utility/hash.cuh"
#include "cuda/experimental/__stf/utility/source_location.cuh"

namespace cuda::experimental::stf
{
template <typename T>
class stackable_logical_data;

// Forward declaration - defined in stackable_ctx.cuh so that it can be used
// as the return type of stackable_ctx::pop_prologue().
class launchable_graph_handle;

//! \brief Base class with a virtual pop method to enable type erasure
//!
//! This is used to implement the automatic call to pop() on logical data when
//! a context node is popped, as we need to keep a vector of logical data that
//! were imported without knowing their type.
//!
class stackable_logical_data_impl_state_base
{
public:
  virtual ~stackable_logical_data_impl_state_base()                                      = default;
  virtual void pop_before_finalize(int ctx_offset)                                       = 0;
  virtual void pop_after_finalize(int parent_offset, const event_list& finalize_prereqs) = 0;
};

//! \brief This class defines a context that behaves as a context which can have nested subcontexts (implemented as
//! local CUDA graphs)
class stackable_ctx
{
  // The dep wrappers (including add_deps captures) outlive this short-lived batch.
  // Use the original argument order for imports and a canonical order for locks.
  struct __access_batch
  {
    struct entry
    {
      int id;
      access_mode mode;
      data_place place;
      ::std::shared_mutex* mutex;
      ::std::function<void(const entry&, const stackable_ctx&, int, bool)> visit;
    };

    ::std::vector<entry> entries;

    template <typename T>
    void add(const stackable_ctx& ctx, const stackable_logical_data<T>& d, access_mode mode, const data_place& place)
    {
      if (d.sctx().pimpl != ctx.pimpl)
      {
        _CCCL_THROW(::std::invalid_argument, "logical data belongs to a different stackable context");
      }
      const int id = d.get_unique_id();
      for (auto& e : entries)
      {
        if (e.id == id)
        {
          if (e.mutex != &d.__access_mutex())
          {
            _CCCL_THROW(::std::invalid_argument, "distinct stackable states refer to the same logical data");
          }
          if (((!place.is_invalid() && place.is_replicated()) || (!e.place.is_invalid() && e.place.is_replicated()))
              && (place.is_invalid() || e.place.is_invalid() || e.place != place))
          {
            _CCCL_THROW(::std::invalid_argument, "conflicting replicated placements");
          }
          e.mode |= mode;
          return;
        }
      }
      entries.push_back({
        id,
        mode,
        place,
        &d.__access_mutex(),
        [&d](const entry& e, const stackable_ctx& c, int offset, bool check_only) {
          d.__access_locked(offset, c, e.mode, e.place, check_only);
        },
      });
    }

    template <typename Arg>
    void collect(const stackable_ctx& ctx, const Arg& arg)
    {
      if constexpr (reserved::is_stackable_task_dep_v<::cuda::std::decay_t<Arg>>)
      {
        add(ctx, arg.get_d(), arg.get_access_mode(), arg.get_dplace());
      }
    }

    access_mode combined(int id) const
    {
      const auto it = ::std::find_if(entries.begin(), entries.end(), [id](const entry& e) {
        return e.id == id;
      });
      _CCCL_ASSERT(it != entries.end(), "missing dependency");
      return it->mode;
    }

    void apply(const stackable_ctx& ctx, int offset) const
    {
      // One datum checks its entire chain before changing it. For multiple
      // data, keep all checks valid until the last import has been applied.
      if (entries.size() == 1)
      {
        const auto& e = entries.front();
        const ::std::unique_lock<::std::shared_mutex> lock(*e.mutex);
        e.visit(e, ctx, offset, false);
        return;
      }

      ::std::vector<::std::unique_lock<::std::shared_mutex>> locks;
      locks.reserve(entries.size());
      for (const auto& e : entries)
      {
        locks.emplace_back(*e.mutex, ::std::defer_lock);
      }
      ::std::sort(locks.begin(), locks.end(), [](const auto& a, const auto& b) {
        return ::std::less<::std::shared_mutex*>{}(a.mutex(), b.mutex());
      });
      for (auto& lock : locks)
      {
        lock.lock();
      }
      for (const auto& e : entries)
      {
        e.visit(e, ctx, offset, true);
      }
      for (const auto& e : entries)
      {
        e.visit(e, ctx, offset, false);
      }
    }
  };

public:
  template <typename T>
  using logical_data_t = ::cuda::experimental::stf::stackable_logical_data<T>;

  //! @brief Defers task creation until all dependencies are known.
  //!
  //! In a regular context, task() immediately creates the underlying task and
  //! add_deps() appends to it -- access modes are already resolved.
  //!
  //! In a stackable context, we cannot create the task immediately because
  //! add_deps() may later introduce additional dependencies on the same logical
  //! data with a different access mode (e.g. read initially, then write via
  //! add_deps). The data must be imported (pushed/frozen) with the *combined*
  //! mode (rw in that example). In particular, importing a write argument
  //! first could discard the value needed by a read argument of the same task.
  //!
  //! deferred_task_builder therefore collects all dependencies first, combines
  //! access modes per logical data, validates and auto-pushes with the correct
  //! combined mode, and only then creates the real task via the underlying
  //! context. The task is concretized lazily on the first call to operator->*
  //! (when the task body is provided) or set_symbol.
  template <typename... Deps>
  class deferred_task_builder
  {
  public:
    // Safe to store a reference: the builder is a short-lived temporary used
    // in a single expression (e.g. ctx.task(deps)->*lambda) and is never
    // persisted beyond the statement that created it.
    stackable_ctx& sctx_;
    int offset_;

    exec_place exec_place_;
    ::std::tuple<Deps...> task_deps_tuple_;

    // Type-erased metadata for additional dependencies added via add_deps()
    struct additional_dep_info
    {
      int logical_data_id;
      ::std::function<void(__access_batch&, const stackable_ctx&)> collect_op;
      ::std::function<task_dep_untyped(int, access_mode)> resolve_op;
    };
    ::std::vector<additional_dep_info> additional_deps_;

    // Store the concrete task (base class), set by concretize_deferred_task
    ::cuda::std::optional<::cuda::experimental::stf::task> concrete_task_;

    // Optional symbol to be applied to the underlying task when concretized
    ::cuda::std::optional<::std::string> symbol_;

    template <typename ExecPlace>
    deferred_task_builder(stackable_ctx& sctx, int offset, ExecPlace&& exec_place, Deps&&... deps)
        : sctx_(sctx)
        , offset_(offset)
        , exec_place_(::cuda::std::move(exec_place))
        , task_deps_tuple_(::cuda::std::forward<Deps>(deps)...)
    {
      static_assert((reserved::is_stackable_task_dep_v<::cuda::std::decay_t<Deps>> && ...),
                    "All dependency arguments must be stackable task dependencies");
    }

    // Add more dependencies via add_deps
    template <typename... MoreDeps>
    auto& add_deps(MoreDeps&&... deps)
    {
      auto store_dep = [this](const auto& dep) {
        static_assert(reserved::is_stackable_task_dep_v<::cuda::std::decay_t<decltype(dep)>>,
                      "add_deps in stackable context only accepts stackable task dependencies");

        additional_dep_info info;
        info.logical_data_id = dep.get_d().get_unique_id();
        const auto mode      = dep.get_access_mode();

        auto logical_data = dep.get_d();
        auto dep_dplace   = dep.get_dplace();
        info.collect_op   = [logical_data, dep_dplace, mode](__access_batch& batch, const stackable_ctx& ctx) {
          batch.add(ctx, logical_data, mode, dep_dplace);
        };

        info.resolve_op = [logical_data, dep_dplace](int offset, access_mode merged) -> task_dep_untyped {
          return task_dep_untyped(logical_data.get_ld(offset), merged, dep_dplace);
        };

        additional_deps_.push_back(::cuda::std::move(info));
      };
      (store_dep(deps), ...);
      return *this;
    }

  private:
    // Concretize the deferred task: combine access modes, validate/push, resolve deps, create the task.
    template <typename TaskAction>
    auto concretize_deferred_task(TaskAction&& action)
    {
      return ::std::apply(
        [this, &action](auto&&... initial_args) {
          auto task = [&]() {
            // Hold the context-tree shared lock across validation, auto-push and
            // task creation, as parallel_for()/launch()/cuda_kernel()/host_launch()
            // do. task() itself only holds it while reading the head offset, so
            // without this lock a concurrent push() on another thread may grow the
            // node vector and invalidate the node references taken by push_at(),
            // and a concurrent pop() may release a shared freeze that push_at() is
            // reusing. The lock is released before the task body runs, like the
            // other entry points, which return their scope object before the body
            // is applied.
            auto tree_lock = sctx_.pimpl->acquire_shared_lock();

            __access_batch batch;
            batch.entries.reserve(sizeof...(initial_args) + additional_deps_.size());
            (batch.collect(sctx_, initial_args), ...);
            for (const auto& info : additional_deps_)
            {
              info.collect_op(batch, sctx_);
            }
            batch.apply(sctx_, offset_);

            // Resolve dependencies after releasing the datum locks.
            auto& ctx = sctx_.get_ctx(offset_);

            auto task_deps = ::std::apply(
              [this](auto&&... deps) {
                return ::std::make_tuple(deps.resolve(offset_)...);
              },
              task_deps_tuple_);

            auto new_task = ::std::apply(
              [&ctx, exec_place = exec_place_](auto&&... deps) {
                return ctx.task(exec_place, deps...);
              },
              task_deps);

            // Resolve additional dependencies from add_deps calls.
            for (const auto& info : additional_deps_)
            {
              new_task.add_deps(info.resolve_op(offset_, batch.combined(info.logical_data_id)));
            }

            return new_task;
          }();

          if (symbol_.has_value())
          {
            task.set_symbol(*symbol_);
          }

          concrete_task_ = task.get_base_task();
          return action(task);
        },
        task_deps_tuple_);
    }

  public:
    // Execute with lambda - concretize the deferred task and execute
    template <typename F>
    auto operator->*(F&& f)
    {
      return concretize_deferred_task([&f](auto& task) {
        return task->*::cuda::std::forward<F>(f);
      });
    }

    // Start the task - concretize the deferred task and start
    auto& start()
    {
      concretize_deferred_task([](auto& task) {
        task.start();
        return 0; // dummy return for consistency
      });
      return *this;
    }

    // Set symbol for the task - store for later application when concretized
    auto& set_symbol(::std::string s) &
    {
      symbol_ = ::cuda::std::move(s);
      return *this;
    }

    auto&& set_symbol(::std::string s) &&
    {
      symbol_ = ::cuda::std::move(s);
      return ::cuda::std::move(*this);
    }

    // Set exec_place for the task
    template <typename ExecPlace>
    auto& set_exec_place(ExecPlace&& ep) &
    {
      exec_place_ = ::cuda::std::forward<ExecPlace>(ep);
      return *this;
    }

    template <typename ExecPlace>
    auto&& set_exec_place(ExecPlace&& ep) &&
    {
      exec_place_ = ::cuda::std::forward<ExecPlace>(ep);
      return ::cuda::std::move(*this);
    }

    // Add get method for compatibility with test code
    template <typename T>
    auto get(size_t index) const
    {
      _CCCL_ASSERT(concrete_task_.has_value(), "get() called before task was concretized via ->* or start()");
      return concrete_task_->template get<T>(index);
    }
  };

  class impl
  {
    friend class stackable_ctx;

  private:
    /*
     * Base class for all nested context types
     */
    class ctx_node_base
    {
    public:
      ctx_node_base(cudaStream_t support_stream = nullptr, ::std::shared_ptr<stream_adapter> alloc_adapters = nullptr)
          : support_stream(mv(support_stream))
          , alloc_adapters(mv(alloc_adapters))
      {}

      virtual ~ctx_node_base() = default;

      // Virtual methods for context-specific behavior
      virtual event_list finalize() = 0;

      virtual cudaGraph_t get_graph() const
      {
        return nullptr;
      }

      ctx_node_base(ctx_node_base&&)            = delete;
      ctx_node_base& operator=(ctx_node_base&&) = delete;

      // To avoid prematurely destroying data created in a nested context, we
      // need to hold a reference to them. Since we do not store types the
      // reference are kept in a type-erased manner.
      //
      // This happens for example in this case where we want to defer the release
      // of the resources of "a" until we call pop() because this is when we would
      // have submitted the CUDA graph where "a" is used. Destroying it earlier
      // would mean we destroy that memory before the graph is even launched.
      //
      // ctx.push()
      // {
      //    auto a = ctx.logical_data(...);
      //    ... use a ...
      // }
      // ctx.pop()
      void retain_data(::std::shared_ptr<stackable_logical_data_impl_state_base> data_impl)
      {
        // This keeps a reference to the shared_ptr until retained_data is destroyed
        retained_data.push_back(mv(data_impl));
      }

      // Siblings can import or promote different data through this same node.
      // Their per-datum locks are independent and the context tree is locked
      // shared. Serialize just the appends here. Pop takes the tree lock
      // exclusively before consuming either collection.
      void __merge_prereqs(event_list&& __events)
      {
        ::std::lock_guard<::std::mutex> __guard(__import_mutex_);
        ctx_prereqs.merge(mv(__events));
      }

      void track_pushed_data(::std::shared_ptr<stackable_logical_data_impl_state_base> data_impl)
      {
        _CCCL_ASSERT(data_impl, "invalid value");
        ::std::lock_guard<::std::mutex> __guard(__import_mutex_);
        pushed_data.push_back(mv(data_impl));
      }

      ctx_node_base* parent_ctx_node = nullptr;
      context ctx;
      cudaStream_t support_stream;
      // A wrapper to forward allocations from a node to its parent node (none is used at the root level)
      ::std::shared_ptr<stream_adapter> alloc_adapters;

      // This keeps track of the logical data that were pushed in this ctx node
      ::std::vector<::std::shared_ptr<stackable_logical_data_impl_state_base>> pushed_data;

      // Where was the push() called ?
      ::cuda::std::source_location callsite;

      // The async resource handle used in this context
      ::cuda::std::optional<async_resources_handle> async_handle;

      // Collection of events to start the context (based on the freeze
      // operations to get data imported into the context)
      event_list ctx_prereqs;

    private:
      ::std::mutex __import_mutex_;

    protected:
      // If we want to keep the state of some logical data implementations until this node is popped
      ::std::vector<::std::shared_ptr<stackable_logical_data_impl_state_base>> retained_data;
    };

    /*
     * Stream context node - uses regular stream context finalization
     */
    class stream_ctx_node : public ctx_node_base
    {
    public:
      // Default constructor that creates a stream context
      stream_ctx_node()
      {
        ctx = stream_ctx();
      }

      event_list finalize() override
      {
        // This is blocking so there is no dependency in event_list
        ctx.finalize();
        return event_list{};
      }
    };

    /*
     * Graph context node - uses explicit graph management
     */
    class graph_ctx_node : public ctx_node_base
    {
    public:
      // Constructor for graph contexts with optional conditional support via config
      graph_ctx_node(ctx_node_base* parent_node,
                     async_resources_handle handle,
                     const ::cuda::std::source_location& loc,
                     [[maybe_unused]] const push_while_config& config = push_while_config{})
      {
        // Graph context nodes create and set up the internal CUDA graph
        _CCCL_ASSERT(parent_node != nullptr, "Graph context must have a valid parent");

        cudaGraph_t parent_graph = parent_node->ctx.graph();

        /* The parent is either a stream_ctx, or a graph itself. If this is a graph, we either add a new child graph, or
         * a conditional node. */

        if (parent_graph)
        {
          nested_graph = true;
#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
          if (config.conditional_handle != nullptr)
          {
            // We will add a conditional node to an existing graph, we do not create a new graph.
            graph = parent_graph;
          }
          else
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
          {
            cudaGraph_t dummy_graph = cuda_try<cudaGraphCreate>(0);

            // dummy_graph is intentionally destroyed below. Until that destroy
            // succeeds, we own it; this guard releases it if any of the following
            // calls throws. The handle itself carries the ownership bit -- we null
            // it after the intentional destroy to disarm.
            SCOPE(fail)
            {
              if (dummy_graph != nullptr)
              {
                sump::notify->*[&] {
                  cuda_try<cudaGraphDestroy>(dummy_graph);
                };
              }
            };

            // The dependencies to this child graph will be added later.
            // NOTE: cudaGraphAddChildGraphNode adds `n` into parent_graph. If the
            // constructor throws after this point, `n` remains as an orphaned child
            // node inside parent_graph. Removing it cleanly would require
            // cudaGraphDestroyNode plus careful dependency rewiring; we accept the
            // orphan because parent_graph's lifetime extends well beyond this scope
            // and the orphan is harmless until parent_graph is destroyed.
            const cudaGraphNode_t n = cuda_try<cudaGraphAddChildGraphNode>(parent_graph, nullptr, 0, dummy_graph);

            // cudaGraphAddChildGraphNode clones dummy_graph into the parent
            cuda_try(cudaGraphDestroy(dummy_graph));
            dummy_graph = nullptr;

            // Get the graph described by the child, not the graph that was
            // cloned into the child graph node so that changes are reflected
            // in it.
            graph       = cuda_try<cudaGraphChildGraphNodeGetGraph>(n);
            input_node  = n;
            output_node = n;
          }
        }
        else
        {
          graph = cuda_try<cudaGraphCreate>(0);
        }

        // We own `graph` (the raw cudaGraph_t member) only when we freshly allocated
        // it above (the non-nested case). In the nested case, `graph` is either
        // parent_graph itself or a child graph inside parent_graph, both owned by
        // parent_graph -- destroying it would be incorrect. The graph_ctx built
        // below (`gctx`) takes ownership when constructed successfully (see
        // graph_ctx's ctor doc: "User code is not supposed to destroy the graph
        // later."), so we disarm this guard right after that point.
        bool graph_owned_by_us = !nested_graph;
        SCOPE(fail)
        {
          if (graph_owned_by_us)
          {
            sump::notify->*[&] {
              cuda_try<cudaGraphDestroy>(graph);
            };
          }
        };

        // This is the graph which will be used by our STF context. If we need
        // to use a conditional node later, will will change that value.
        cudaGraph_t sub_graph = graph;

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
        if (config.conditional_handle != nullptr)
        {
          // Create the conditional handle and store it in the provided pointer.
          // NOTE: on a thrown cuda_try below, *config.conditional_handle is left
          // pointing at a handle whose backing graph will be destroyed by the
          // SCOPE(fail) above. CUDA has no destroy API for conditional handles
          // (they are tied to their graph), so the handle simply becomes invalid
          // and the caller must not use it after catching the exception.
          cuda_try(cudaGraphConditionalHandleCreate(
            config.conditional_handle, graph, config.default_launch_value, config.flags));

          // Create conditional node parameters
          cudaGraphNodeParams cParams = {};
          cParams.type                = cudaGraphNodeTypeConditional;
          cParams.conditional.handle  = *config.conditional_handle;
          cParams.conditional.type    = config.conditional_type;
          cParams.conditional.size    = 1;

          // Add conditional node to parent graph. The node lives inside `graph`;
          // if construction fails later, the SCOPE(fail) above destroys `graph`
          // and the node is cleaned up implicitly.
#  if _CCCL_CTK_AT_LEAST(13, 0)
          const cudaGraphNode_t conditionalNode = cuda_try<cudaGraphAddNode>(graph, nullptr, nullptr, 0, &cParams);
#  else
          const cudaGraphNode_t conditionalNode = cuda_try<cudaGraphAddNode>(graph, nullptr, 0, &cParams);
#  endif

          // Get the body graph from the conditional node
          sub_graph = cParams.conditional.phGraph_out[0];

          // XXX if we ever reexecute that graph again, the conditional handle
          // will have been set to false when we get out of the loop, so we
          // reset it here, until CUDA provides a way to do that automatically
          // (if ever possible)
          cudaKernelNodeParams kconfig;
          kconfig.gridDim        = 1;
          kconfig.blockDim       = 1;
          kconfig.extra          = nullptr;
          kconfig.func           = (void*) reserved::condition_reset<true>;
          void* kconfig_args[1]  = {const_cast<void*>(static_cast<const void*>(config.conditional_handle))};
          kconfig.kernelParams   = kconfig_args;
          kconfig.sharedMemBytes = 0;

          const cudaGraphNode_t reset_node = cuda_try<cudaGraphAddKernelNode>(graph, &conditionalNode, 1, &kconfig);

          input_node  = conditionalNode;
          output_node = reset_node;
        }
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)

        auto& parent_ctx = parent_node->ctx;

        // Get a stream from previous context
        if (nested_graph)
        {
          // Reuse the support stream of the parent ctx node
          support_stream = parent_node->support_stream;
        }
        else
        {
          support_stream = parent_ctx.pick_stream();
        }

        auto gctx = graph_ctx(sub_graph, support_stream, handle);
        // graph_ctx's ctor took ownership of sub_graph (and, in the non-nested
        // non-conditional case, of `graph` since sub_graph == graph). From here on,
        // gctx's destructor handles cleanup, including if any of the following lines
        // throws before `ctx = gctx`.
        graph_owned_by_us = false;

        // Set up context properties
        gctx.set_parent_ctx(parent_ctx);
        // A scope does not block: resources whose release must wait for the graph to complete are
        // handed to the parent (at the pop), which accepts them or not.
        gctx.forward_blocking_resources(parent_ctx.allows_blocking_resources());
        gctx.get_dot()->set_ctx_symbol("graph[" + ::std::string(loc.file_name()) + ":" + ::std::to_string(loc.line())
                                       + "(" + loc.function_name() + ")]");

        // Create stream adapter and update allocator
        // Note that nested contexts use their own allocator as well, but use the same support stream...
        alloc_adapters = ::std::make_shared<stream_adapter>(gctx, support_stream);
        gctx.update_uncached_allocator(alloc_adapters->allocator());

        // Set the context and save async handle
        ctx             = gctx;
        parent_ctx_node = parent_node;
        async_handle    = mv(handle);
      }

      event_list finalize() override
      {
        // Use finalize_as_graph pattern for explicit graph management
        _CCCL_ASSERT(ctx.is_graph_ctx(), "graph_ctx_node must contain a graph context");

        // This was either a new graph (with a stream_ctx parent) or a nested
        // graph ctx node. If this was a nested context, we do not need to
        // instantiate and launch, but we need to enforce dependencies by
        // adding input deps
        if (nested_graph)
        {
          return finalize_nested();
        }

        // Non-nested path: split into the four phases so that
        // stackable_ctx::pop_prologue / pop_epilogue can drive them
        // independently. The regular single-shot pop() keeps using this
        // sequence verbatim.
        prepare_graph();
        ensure_instantiated();
        launch_once(support_stream);
        return finalize_after_launch();
      }

      // Phase 1: close the capture / finalize the nested graph. After this
      // call, `graph` is a valid, finalized `cudaGraph_t` that can be
      // consumed either for child-graph embedding (via handle::graph()) or
      // for instantiation into an exec graph (via ensure_instantiated()).
      // Cheap: no cudaGraphInstantiate is performed here.
      void prepare_graph()
      {
        _CCCL_ASSERT(ctx.is_graph_ctx(), "graph_ctx_node must contain a graph context");
        _CCCL_ASSERT(!nested_graph, "prepare_graph requires a top-level graph context");
        _CCCL_ASSERT(!graph_prepared_, "prepare_graph called twice on the same node");

        ctx.to_graph_ctx().finalize_as_graph();
        graph_prepared_ = true;

        // Honour CUDASTF_DUMP_GRAPHS (same env var as graph_ctx::instantiate)
        // and the stackable-specific CUDASTF_DEBUG_STACKABLE_DOT. Done here
        // (not in ensure_instantiated) so the dump reflects the topology
        // even for callers that only consume graph() and never instantiate.
        static const bool dump_graphs =
          (getenv("CUDASTF_DUMP_GRAPHS") != nullptr) || (getenv("CUDASTF_DEBUG_STACKABLE_DOT") != nullptr);
        if (dump_graphs)
        {
          static ::std::atomic<int> debug_graph_cnt{0};
          ::std::string filename = "instantiated_graph" + ::std::to_string(debug_graph_cnt++) + ".dot";
          cuda_try(cudaGraphDebugDotPrint(graph, filename.c_str(), cudaGraphDebugDotFlags(0)));
          ::std::cout << "Debug: Stackable graph DOT output written to " << filename << '\n';
        }
      }

      // Phase 2: cache query + instantiation + stats. After this call,
      // `exec_graph_` holds the executable graph that `launch_once` will
      // dispatch. Idempotent: subsequent calls are no-ops.
      //
      // Only triggered by callers that actually need an exec graph
      // (handle::launch() or handle::exec()). Callers that only consume
      // graph() (e.g. embedding as a child-graph node) never pay this cost.
      void ensure_instantiated()
      {
        _CCCL_ASSERT(graph_prepared_, "ensure_instantiated called before prepare_graph");

        if (exec_graph_)
        {
          return;
        }

        size_t nnodes;
        size_t nedges;
        cuda_try(cudaGraphGetNodes(graph, nullptr, &nnodes));
#if _CCCL_CTK_AT_LEAST(13, 0)
        cuda_try(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &nedges));
#else
        cuda_try(cudaGraphGetEdges(graph, nullptr, nullptr, &nedges));
#endif

        auto [cached_exec, cache_hit] = ctx.async_resources().cached_graphs_query(nnodes, nedges, graph);
        exec_graph_                   = mv(cached_exec);

        auto* cache_stat = ctx.graph_get_cache_stat();
        if (cache_stat)
        {
          cache_stat->nnodes = nnodes;
          cache_stat->nedges = nedges;
          if (cache_hit)
          {
            cache_stat->update_cnt++;
          }
          else
          {
            cache_stat->instantiate_cnt++;
          }
        }
      }

      // Idempotently order `support_stream` behind the prereq events that
      // were recorded in the parent context (the "Dep A" sync). Called
      // lazily by the first of {launch_once, handle::exec(),
      // finalize_after_launch}; subsequent calls are no-ops.
      //
      // Note: only `support_stream` is ever synced here. If a user wants to
      // drive the exec graph on a *different* stream, they must order that
      // stream themselves (the public API does not expose the prereq events).
      void ensure_prereqs_synced()
      {
        _CCCL_ASSERT(graph_prepared_, "ensure_prereqs_synced called before prepare_graph");
        if (!synced_)
        {
          ctx_prereqs.sync_with_stream(ctx.get_backend(), support_stream);
          synced_ = true;
        }
      }

      // Launch the executable graph on `stream`. On the first call we
      // sync `ctx_prereqs` into the target stream so the launch waits for
      // the freeze/get operations in the parent context (dep A).
      void launch_once(cudaStream_t stream)
      {
        _CCCL_ASSERT(exec_graph_, "launch_once called before ensure_instantiated");
        _CCCL_ASSERT(stream == support_stream, "launch_once only supports the node's support stream");
        ensure_prereqs_synced();
        cuda_try(cudaGraphLaunch(*exec_graph_, stream));
      }

      // Release resources and build the finalize_prereqs event list that the
      // parent context uses to unfreeze data in pop_after_finalize.
      event_list finalize_after_launch()
      {
        _CCCL_ASSERT(!nested_graph, "finalize_after_launch requires a top-level graph context");
        _CCCL_ASSERT(graph_prepared_, "finalize_after_launch called before prepare_graph");

        // Belt-and-suspenders: only meaningful in the zero-launch path.
        //
        // If launch() or exec() ran at least once, `synced_` is already true
        // and this is a no-op. If neither ran (pop_prologue immediately
        // followed by pop_epilogue with no handle use), `support_stream` has
        // not been ordered behind the parent context's freeze events yet, so
        // we must sync here before release_resources(support_stream) runs
        // the unfreeze / finalize work on it. Otherwise the unfreeze would
        // race with the frozen-get events from the parent.
        ensure_prereqs_synced();

        // The buffers of the scope allocator that are waiting to be freed become resources of
        // this context.
        if (alloc_adapters && !alloc_adapters->released())
        {
          alloc_adapters->release_as_resources(ctx);
        }

        // Resources that can only be released once the graph has completed go to the parent,
        // whose completion depends on this graph; the others are released behind the launch.
        parent_ctx_node->ctx.import_blocking_resources_from(ctx);

        // Release context resources after graph execution
        ctx.release_resources(support_stream);

        // Create an event that depends on the completion of previous operations in the stream
        auto& parent_ctx = parent_ctx_node->ctx;
        return parent_ctx.stream_to_event_list(support_stream, "finalized");
      }

      bool is_nested() const
      {
        return nested_graph;
      }

      const ::std::shared_ptr<cudaGraphExec_t>& exec_graph_shared() const
      {
        return exec_graph_;
      }

      cudaGraph_t get_graph() const override
      {
        return graph;
      }

      // The parent's dependency on this nested node, built from host objects only. When
      // finalize_nested() fails part-way the child node is already in the parent graph, so the
      // parent can still be ordered behind it, whatever else went wrong.
      event_list nested_output_event() const
      {
        _CCCL_ASSERT(nested_graph, "nested_output_event is for nested graph nodes");
        auto& parent_ctx = parent_ctx_node->ctx;
        return event_list(reserved::graph_event(output_node, parent_ctx.stage(), parent_ctx.graph()));
      }

    private:
      // Nested graph finalization path - kept separate from the split
      // prologue/launch/epilogue helpers to keep the non-nested path clean.
      event_list finalize_nested()
      {
        ctx.to_graph_ctx().finalize_as_graph();

        auto& parent_ctx = parent_ctx_node->ctx;

        // Record body graph complexity for stats (nested graphs are not
        // independently cached, so instantiate/update counts stay at 0).
        cudaGraph_t body = ctx.to_graph_ctx().get_graph();

        auto* cache_stat = ctx.graph_get_cache_stat();
        if (cache_stat)
        {
          cuda_try(cudaGraphGetNodes(body, nullptr, &cache_stat->nnodes));
#if _CCCL_CTK_AT_LEAST(13, 0)
          cuda_try(cudaGraphGetEdges(body, nullptr, nullptr, nullptr, &cache_stat->nedges));
#else
          cuda_try(cudaGraphGetEdges(body, nullptr, nullptr, &cache_stat->nedges));
#endif
        }

        static const bool dump_nested =
          (getenv("CUDASTF_DUMP_GRAPHS") != nullptr) || (getenv("CUDASTF_DEBUG_STACKABLE_DOT") != nullptr);
        if (dump_nested)
        {
          static ::std::atomic<int> nested_cnt{0};
          ::std::string filename = "nested_graph" + ::std::to_string(nested_cnt++) + ".dot";
          cuda_try(cudaGraphDebugDotPrint(body, filename.c_str(), cudaGraphDebugDotFlags(0)));
        }

        cudaGraph_t support_graph = parent_ctx.graph();
        size_t graph_stage        = parent_ctx.stage();

        // The memory of the scope allocator must stay valid until the graph has been launched:
        // the buffers waiting to be freed become resources of this context, which follow the
        // others to the parent.
        if (alloc_adapters && !alloc_adapters->released())
        {
          alloc_adapters->release_as_resources(ctx);
        }

        // Transfer resources from nested context to parent context
        // This works because the completion of the parent context depends on the completion of the nested context
        parent_ctx.import_resources_from(ctx);

        // Add dependencies from the get operations to the graph node that
        // corresponds to the child graph or conditional node
        ::std::vector<cudaGraphNode_t> ctx_ready_nodes =
          reserved::join_with_graph_nodes(parent_ctx.get_backend(), ctx_prereqs, graph_stage);
        if (!ctx_ready_nodes.empty())
        {
          // Create a vector of input_node repeated for each dependency
          ::std::vector<cudaGraphNode_t> to_nodes(ctx_ready_nodes.size(), input_node);
#if _CCCL_CTK_AT_LEAST(13, 0)
          cuda_try(cudaGraphAddDependencies(
            support_graph, ctx_ready_nodes.data(), to_nodes.data(), nullptr, ctx_ready_nodes.size()));
#else // _CCCL_CTK_AT_LEAST(13, 0)
          cuda_try(
            cudaGraphAddDependencies(support_graph, ctx_ready_nodes.data(), to_nodes.data(), ctx_ready_nodes.size()));
#endif // _CCCL_CTK_AT_LEAST(13, 0)
        }

        auto output_node_event = reserved::graph_event(output_node, graph_stage, support_graph);

        return event_list(mv(output_node_event));
      }

      cudaGraph_t graph = nullptr; // Graph containing conditional node (if conditional) or the entire graph otherwise
      bool nested_graph = false;
      // If we have a nested graph input and output node correspond to the nodes on which to enforce input or output
      // deps (they can be the same)
      cudaGraphNode_t input_node  = nullptr;
      cudaGraphNode_t output_node = nullptr;

      // Non-nested-only: executable graph populated by ensure_instantiated()
      // (called lazily from launch_once / handle::exec) and dispatched by
      // launch_once(). Shared with the graph cache.
      ::std::shared_ptr<cudaGraphExec_t> exec_graph_;

      // Tracks whether the underlying cudaGraph_t has been finalized (phase
      // 1 of the split pop): required before ensure_instantiated(),
      // ensure_prereqs_synced(), or launch_once() can run.
      bool graph_prepared_ = false;

      // Tracks whether ctx_prereqs has been injected into a launch stream
      // (dep A): guarantees we only sync once across many launches, and
      // that finalize_after_launch can sync even if no launch happened.
      bool synced_ = false;
    };

    // Grow the sparse context node vector to accommodate at least target_size entries.
    void grow_context_nodes(int target_size)
    {
      if (target_size < int(nodes.size()))
      {
        return;
      }

      size_t new_size = (::cuda::std::max) (static_cast<size_t>(target_size),
                                            nodes.size() * node_hierarchy::default_growth_numerator
                                              / node_hierarchy::default_growth_denominator);
      nodes.resize(new_size);
    }

  public:
    impl()
    {
      // Stats are disabled by default, unless a non null value is passed to this env variable
      const char* display_graph_stats_str = getenv("CUDASTF_DISPLAY_GRAPH_STATS");
      display_graph_stats                 = (display_graph_stats_str && atoi(display_graph_stats_str) != 0);

      // Create the root node
      push(::cuda::std::source_location::current(), true /* is_root */);
    }

    ~impl()
    {
      print_cache_stats_summary();
    }

    // Delete copy constructor and copy assignment operator
    impl(const impl&)            = delete;
    impl& operator=(const impl&) = delete;

    // Non movable
    impl(impl&&) noexcept            = delete;
    impl& operator=(impl&&) noexcept = delete;

    /**
     * @brief Helper to get async handle from pool or create new one
     */
    template <typename ContextType>
    async_resources_handle get_async_handle(const ContextType& parent_ctx)
    {
      auto& handle_stack = async_handles[parent_ctx.default_exec_place()];
      if (handle_stack.empty())
      {
        return async_resources_handle{}; // Create new one when pool is empty
      }
      else
      {
        auto handle = mv(handle_stack.top());
        handle_stack.pop();
        return handle;
      }
    }

    /**
     * @brief Create a new nested level
     *
     * head_offset is the offset of thread's current top context (-1 if none)
     */
    void push(const ::cuda::std::source_location& loc,
              bool is_root                                     = false,
              [[maybe_unused]] const push_while_config& config = push_while_config{})
    {
      auto lock = acquire_exclusive_lock();

      // Forbid push() while a pop_prologue is still waiting for its
      // matching pop_epilogue - the head offset is in an "in flight" state
      // and mutating the stack would leave launchable_graph_handles
      // pointing at the wrong node.
      _CCCL_VERIFY(is_root || !pending_epilogue_token_,
                   "push() cannot be called between pop_prologue() and pop_epilogue()");

      // If we are creating the root context, we do not try to get some
      // uninitialized thread-local value.
      int head_offset = is_root ? -1 : get_head_offset();

      // Select the offset of the new node
      int node_offset = node_tree.get_avail_entry();

      // Grow nodes if needed
      if (int(nodes.size()) <= node_offset)
      {
        grow_context_nodes(node_offset + 1);
      }

      // Ensure the node offset was unused
      _CCCL_ASSERT(!nodes[node_offset], "inconsistent state");

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
      if (config.conditional_handle != nullptr)
      {
        _CCCL_ASSERT(head_offset != -1, "push_while cannot be used as root context - use push() for root");
      }
#endif

      if (head_offset == -1)
      {
        // If there is no current context, this is the root context and we use a stream_ctx
        // Create stream context node
        nodes[node_offset] = ::std::make_unique<stream_ctx_node>();

        // root of the context
        root_offset = node_offset;
      }
      else
      {
        // Keep track of parenthood
        node_tree.set_parent(head_offset, node_offset);

        // Create graph context node
        auto& parent_node = nodes[head_offset];
        auto& parent_ctx  = parent_node->ctx;
        auto handle       = get_async_handle(parent_ctx);

        // Create graph context node with optional conditional support
        nodes[node_offset] = ::std::make_unique<graph_ctx_node>(parent_node.get(), mv(handle), loc, config);
      }

      // Handle stats and update head
      if (display_graph_stats)
      {
        auto& new_node    = *nodes[node_offset];
        new_node.callsite = loc;
      }

      // Update the current context head
      set_head_offset(node_offset);
    }

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
    void push_while(cudaGraphConditionalHandle* phandle_out,
                    unsigned int default_launch_value      = 0,
                    unsigned int flags                     = cudaGraphCondAssignDefault,
                    const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
    {
      _CCCL_ASSERT(phandle_out != nullptr, "push_while requires non-null conditional handle output parameter");

      // Create config object and call push.
      push_while_config config(phandle_out, cudaGraphCondTypeWhile, default_launch_value, flags);
      push(loc, false, config);
    }
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)

    // This method assumes that the mutex is already acquired in exclusive mode
    void _pop_prologue()
    {
      int head_offset = get_head_offset();

      _CCCL_ASSERT(nodes.size() > 0, "Calling pop while no context was pushed");
      _CCCL_ASSERT(nodes[head_offset], "invalid state");

      auto& current_node = nodes[head_offset];

      // Automatically pop data if needed. This will destroy the logical data
      // created within the context that is being destroyed. Unless using "non
      // exportable data" this logical data was created as an alias of an
      // another logical data that was frozen in the parent context. The
      // unfreeze operation is delayed after finalizing the context, in the
      // pop_after_finalize stage.
      for (auto& d_impl : current_node->pushed_data)
      {
        _CCCL_ASSERT(d_impl, "invalid value");
        d_impl->pop_before_finalize(head_offset);
      }
    }

    // This method assumes that the mutex is already acquired in exclusive mode
    // The event_list correspond to the prereqs after we have finalized (eg.
    // launch a graph in a stream, or the child node)
    // The second half of every pop. Completes the transition whatever its steps report, so the
    // parent context is left consistent (data unfrozen, node gone, head moved); a failure along the
    // way lands in `err` for the caller to act on. See the error-handling contract on
    // stackable_ctx::pop().
    void _pop_epilogue(event_list& finalize_prereqs, ::std::exception_ptr& err)
    {
      int head_offset = get_head_offset();

      auto& current_node = nodes[head_offset];
      auto& current_ctx  = current_node->ctx;

      // Make the async resource handle reusable on this execution place
      auto& handle_stack = async_handles[current_ctx.default_exec_place()];
      handle_stack.push(mv(current_node->async_handle.value()));

      if (display_graph_stats)
      {
        // When a graph context is finalized, a CUDA graph is created, we here
        // retrieve some information about it, and relate it to the location in
        // sources of the context push() call.
        executable_graph_cache_stat* stat = current_ctx.graph_get_cache_stat();
        _CCCL_ASSERT(stat, "");

        const auto& loc = current_node->callsite;
        stats_map[loc][::std::make_pair(stat->nnodes, stat->nedges)] += *stat;
      }

      int parent_offset = node_tree.get_parent(head_offset);
      _CCCL_ASSERT(parent_offset != -1, "internal error: no parent ctx");

      auto& parent_node = nodes[parent_offset];
      auto& parent_ctx  = parent_node->ctx;

      // Now that the context has been finalized, we can unfreeze data (unless
      // another sibling context has pushed it too)
      for (auto& d_impl : current_node->pushed_data)
      {
        _CCCL_ASSERT(d_impl, "invalid value");
        // Every pushed data gets unfrozen even if one of them fails to.
        err |= [&] {
          d_impl->pop_after_finalize(parent_offset, finalize_prereqs);
        };
      }

      // Composite (localized) allocations cached by the popped context must
      // not be destroyed with it: ~localized_array unmaps VMM backing with
      // synchronous driver calls that no event can defer, and the body graph
      // launched by finalize() may still be running. Hand the cache over to
      // the parent, gated on the body's completion events: entries are then
      // reused or released once the parent has synchronized with the nested
      // work (the dangling-event registration below guarantees the parent's
      // fence/finalize waits on the body graph).
      err |= [&] {
        parent_ctx.get_backend().get_composite_cache().import_from(
          mv(current_ctx.get_backend().get_composite_cache()), finalize_prereqs);
      };

      // Forward the body graph's completion event into the parent context.
      //
      // Without this, a graph_scope used purely for token ordering (no
      // pushed_data) would leak the events recorded after the body
      // cudaGraphLaunch on `support_stream`: the loop above only chains
      // `finalize_prereqs` through pushed_data, so when pushed_data is
      // empty the parent never learns it should wait on `support_stream`.
      // The parent's eventual fence/finalize then synchronizes its own
      // (essentially empty) submitted_stream while the body graph is
      // still running. Registering as a dangling event funnels into
      // `insert_fence`, which any subsequent task or `finalize()` will
      // pick up.
      if (!finalize_prereqs.empty())
      {
        auto& parent_backend = parent_ctx.get_backend();
        if (parent_backend.track_dangling_events())
        {
          parent_backend.get_state().add_dangling_events(parent_backend, finalize_prereqs);
        }
      }

      // The buffers of the scope allocator became resources of the context when it was
      // finalized. If that step did not run (an earlier failure), deal with them here. A nested
      // graph is part of the parent graph, which has not run yet: its buffers go to the parent
      // context, as they do when the finalization succeeds. Otherwise free them: clear()
      // completes and then reports, like this function.
      const auto* gnode              = dynamic_cast<const graph_ctx_node*>(current_node.get());
      const bool is_nested_graph_ctx = gnode && gnode->is_nested();
      if (current_node->alloc_adapters && !current_node->alloc_adapters->released())
      {
        err |= [&] {
          if (is_nested_graph_ctx)
          {
            current_node->alloc_adapters->release_as_resources(parent_ctx);
          }
          else
          {
            current_node->alloc_adapters->clear();
          }
        };
      }

      // Likewise for the other resources of a nested graph (the unpinning of host buffers for
      // instance): if its finalization failed before they went to the parent, they go there now,
      // or the destruction of the node below would drop them unreleased. The set is empty once
      // they have been imported, so this does nothing when the finalization succeeded.
      if (is_nested_graph_ctx)
      {
        err |= [&] {
          parent_ctx.import_resources_from(current_ctx);
        };
      }

      // Destroy the current node
      nodes[head_offset].reset();

      // Since we have destroyed the node in the tree of contexts, we can put
      // it offsets back in the list of available offsets so that it can be
      // reused.
      node_tree.discard_node(head_offset);

      // The parent becomes the current context of the thread
      set_head_offset(parent_offset);
    }

    /**
     * @brief Terminate the current nested level and get back to the previous one
     */
    template <typename Policy>
    void pop(Policy policy)
    {
      auto lock = acquire_exclusive_lock();

      _CCCL_VERIFY(!pending_epilogue_token_,
                   "pop() cannot be called between pop_prologue() and pop_epilogue(); "
                   "call pop_epilogue() to finish the re-launchable pop");

      _pop_prologue();

      int head_offset    = get_head_offset();
      auto& current_node = *nodes[head_offset];

      // The node's finalize() is where asynchronous errors from the nested work surface (at its
      // synchronize). The pop completes regardless, and the policy decides at the end, so the
      // caller gets the error together with a consistent context rather than a half-popped one.
      ::std::exception_ptr err;
      event_list finalize_prereqs;
      err |= [&] {
        finalize_prereqs = current_node.finalize();
      };
      if (err)
      {
        // Without the finalize events the parent cannot be ordered behind the nested work. For a
        // nested node the child is already in the parent graph, so its output event can still be
        // built from host objects; for a top-level node replace ordering by completion and wait
        // for the support stream. If that fails too, the device is gone and nothing is left to
        // race with.
        if (auto* gnode = dynamic_cast<graph_ctx_node*>(&current_node))
        {
          if (gnode->is_nested())
          {
            err |= [&] {
              finalize_prereqs = gnode->nested_output_event();
            };
          }
          else
          {
            err |= [&] {
              cuda_try<cudaStreamSynchronize>(gnode->support_stream);
            };
          }
        }
      }
      _pop_epilogue(finalize_prereqs, err);
      if (err)
      {
        policy->*[&] {
          ::std::rethrow_exception(err);
        };
      }
    }

    // Result of pop_prologue_impl() used by stackable_ctx::pop_prologue() to
    // build a launchable_graph_handle.
    struct pop_prologue_result
    {
      ::std::shared_ptr<int> token;
      cudaGraph_t graph;
      cudaStream_t support_stream;
      int node_offset;
    };

    /**
     * @brief First phase of a two-phase pop: runs _pop_prologue() and
     * prepare_graph() so the caller can obtain the finalized graph and launch
     * it one or more times before calling pop_epilogue_impl(). The
     * cudaGraphExec_t is instantiated lazily on the first exec()/launch(), not
     * here.
     *
     * Only legal on a non-nested graph_ctx_node (top-level graph whose
     * parent is the stream_ctx root).
     */
    pop_prologue_result pop_prologue_impl()
    {
      auto lock = acquire_exclusive_lock();

      _CCCL_VERIFY(!pending_epilogue_token_,
                   "pop_prologue() called while a previous pop_prologue() is still pending pop_epilogue()");

      int head_offset         = get_head_offset();
      auto& current_node_base = *nodes[head_offset];
      auto* gnode             = dynamic_cast<graph_ctx_node*>(&current_node_base);
      _CCCL_VERIFY(gnode != nullptr, "pop_prologue() requires a graph context (not the stream_ctx root)");
      _CCCL_VERIFY(!gnode->is_nested(),
                   "pop_prologue() requires a top-level graph context; use pop() for nested pushes");

      _pop_prologue();
      // Phase 1 only: finalize the cudaGraph_t. Instantiation into an exec
      // graph is deferred until handle::launch() or handle::exec() is
      // called, so callers that only consume handle::graph() (e.g. to
      // embed as a child graph) avoid the instantiation cost.
      gnode->prepare_graph();

      pending_epilogue_token_       = ::std::make_shared<int>(0);
      pending_epilogue_node_offset_ = head_offset;

      return pop_prologue_result{pending_epilogue_token_, gnode->get_graph(), gnode->support_stream, head_offset};
    }

    /**
     * @brief Second phase of a two-phase pop: finalises resources and runs
     * _pop_epilogue() to actually destroy the node. Invalidates every
     * launchable_graph_handle that was produced by the matching
     * pop_prologue().
     */
    template <typename Policy>
    void pop_epilogue_impl(Policy policy)
    {
      auto lock = acquire_exclusive_lock();

      int node_offset       = pending_epilogue_node_offset_;
      graph_ctx_node* gnode = pending_graph_node_();

      // finalize_after_launch() synchronizes the support stream, releases the nested resources and
      // records the completion event. It is where asynchronous errors from the launched graph
      // surface. The epilogue completes regardless: the node is destroyed, the data unfrozen,
      // every handle invalidated, and only then does the policy act on the first failure.
      ::std::exception_ptr err;
      event_list finalize_prereqs;
      err |= [&] {
        finalize_prereqs = gnode->finalize_after_launch();
      };
      if (err)
      {
        // The failure may have been the event record after a successful synchronize, in which
        // case the launched graph may still be running. Replace ordering by completion: wait for
        // the support stream before the parent unfreezes anything. If that fails too, the device
        // is gone and there is nothing left to race with.
        err |= [&] {
          cuda_try<cudaStreamSynchronize>(gnode->support_stream);
        };
      }

      // Head must still be the prepared node for _pop_epilogue to find the
      // right children / parent.
      _CCCL_ASSERT(get_head_offset() == node_offset, "pop_epilogue called from wrong thread or head was changed");

      _pop_epilogue(finalize_prereqs, err);

      // Drop the shared token - every outstanding launchable_graph_handle
      // holds only a weak_ptr, so this invalidates them atomically.
      pending_epilogue_token_.reset();
      pending_epilogue_node_offset_ = -1;
      if (err)
      {
        policy->*[&] {
          ::std::rethrow_exception(err);
        };
      }
    }

    /**
     * @brief Dispatch one launch of the executable graph prepared by
     * pop_prologue_impl(). Called from launchable_graph_handle::launch().
     *
     * Triggers cache lookup + instantiation on first call (idempotent
     * afterwards). The prereq sync into `stream` is performed by
     * `launch_once` on its first invocation.
     */
    void launch_prepared_graph(int node_offset, cudaStream_t stream)
    {
      auto lock = acquire_exclusive_lock();

      graph_ctx_node* gnode = verified_prepared_graph_node_(
        node_offset,
        "launchable_graph_handle::launch() called after pop_epilogue()",
        "launchable_graph_handle::launch() called on a stale handle");

      gnode->ensure_instantiated();
      gnode->launch_once(stream);
    }

    /**
     * @brief Lazily instantiate the graph (cache query + cudaGraphInstantiate
     * if not cached) and sync the support_stream behind the parent's freeze
     * events, then return the shared executable graph. Called from
     * `launchable_graph_handle::exec()`.
     *
     * Idempotent: subsequent calls skip both steps. The returned shared_ptr
     * stays valid until `pop_epilogue()`.
     */
    ::std::shared_ptr<cudaGraphExec_t> prepare_handle_for_exec(int node_offset)
    {
      auto lock = acquire_exclusive_lock();

      graph_ctx_node* gnode = verified_prepared_graph_node_(
        node_offset,
        "launchable_graph_handle::exec() called after pop_epilogue()",
        "launchable_graph_handle::exec() called on a stale handle");

      gnode->ensure_instantiated();
      gnode->ensure_prereqs_synced();
      return gnode->exec_graph_shared();
    }

    /**
     * @brief Lazily sync the support stream behind the parent's freeze
     * events without instantiating the exec graph. Called from
     * `launchable_graph_handle::graph()` so that a caller embedding the
     * nested graph as a child node can treat `handle.stream()` as a ready
     * event source for dep-A ordering.
     *
     * Idempotent. Does NOT trigger `cudaGraphInstantiate`.
     */
    void prepare_handle_for_graph(int node_offset)
    {
      auto lock = acquire_exclusive_lock();

      graph_ctx_node* gnode = verified_prepared_graph_node_(
        node_offset,
        "launchable_graph_handle::graph() called after pop_epilogue()",
        "launchable_graph_handle::graph() called on a stale handle");

      gnode->ensure_prereqs_synced();
    }

    // Offset of the root context
    int get_root_offset() const
    {
      return root_offset;
    }

    context& get_root_ctx()
    {
      _CCCL_ASSERT(root_offset != -1, "invalid state");
      _CCCL_ASSERT(nodes[root_offset], "invalid state");
      return nodes[root_offset]->ctx;
    }

    const context& get_root_ctx() const
    {
      _CCCL_ASSERT(root_offset != -1, "invalid state");
      _CCCL_ASSERT(nodes[root_offset], "invalid state");
      return nodes[root_offset]->ctx;
    }

    ::std::unique_ptr<ctx_node_base>& get_node(int offset)
    {
      _CCCL_ASSERT(offset != -1, "invalid value");
      _CCCL_ASSERT(offset < int(nodes.size()), "invalid value");
      _CCCL_ASSERT(nodes[offset], "invalid value");
      return nodes[offset];
    }

    const ::std::unique_ptr<ctx_node_base>& get_node(int offset) const
    {
      _CCCL_ASSERT(offset != -1, "invalid value");
      _CCCL_ASSERT(offset < int(nodes.size()), "invalid value");
      _CCCL_ASSERT(nodes[offset], "invalid value");
      return nodes[offset];
    }

    context& get_ctx(int offset)
    {
      return get_node(offset)->ctx;
    }

    const context& get_ctx(int offset) const
    {
      return get_node(offset)->ctx;
    }

    /* Get the offset of the top context for the current thread */
    int get_head_offset() const
    {
      auto it = head_map.find(::std::this_thread::get_id());
      if (it == head_map.end())
      {
        _CCCL_THROW(::std::logic_error, "the calling thread has no active stackable context (no head offset is set)");
      }
      return it->second;
    }

    /** True if the current thread has a head offset set (has entered the context). */
    bool has_head_set() const
    {
      return head_map.find(::std::this_thread::get_id()) != head_map.end();
    }

    // Record the offset of the current context in the calling thread
    void set_head_offset(int offset)
    {
      head_map[::std::this_thread::get_id()] = offset;
    }

    int get_parent_offset(int offset) const
    {
      _CCCL_ASSERT(offset != -1, "invalid node offset for parent lookup");
      return node_tree.get_parent(offset);
    }

    const auto& get_children_offsets(int parent) const
    {
      _CCCL_ASSERT(parent != -1, "invalid parent offset for children lookup");
      return node_tree.get_children(parent);
    }

  private:
    graph_ctx_node* pending_graph_node_()
    {
      _CCCL_VERIFY(pending_epilogue_token_, "pop_epilogue() called without a matching pop_prologue()");
      _CCCL_VERIFY(pending_epilogue_node_offset_ >= 0, "internal error: pending epilogue but no node offset");

      auto* gnode = dynamic_cast<graph_ctx_node*>(nodes[pending_epilogue_node_offset_].get());
      _CCCL_ASSERT(gnode != nullptr, "internal error: pending epilogue node is not a graph ctx node");
      return gnode;
    }

    graph_ctx_node*
    verified_prepared_graph_node_(int node_offset, const char* after_epilogue_msg, const char* stale_handle_msg)
    {
      _CCCL_VERIFY(pending_epilogue_token_, after_epilogue_msg);
      _CCCL_VERIFY(node_offset == pending_epilogue_node_offset_, stale_handle_msg);
      _CCCL_VERIFY(pending_epilogue_node_offset_ >= 0, "internal error: pending epilogue but no node offset");

      auto* gnode = dynamic_cast<graph_ctx_node*>(nodes[node_offset].get());
      _CCCL_ASSERT(gnode != nullptr, "internal error: prepared graph node is not a graph ctx node");
      return gnode;
    }

    void print_cache_stats_summary() const
    {
      if (!display_graph_stats || stats_map.size() == 0)
      {
        return;
      }

      fprintf(stderr, "Executable Graph Cache Statistics Summary\n");
      fprintf(stderr, "=========================================\n");

      // Convert unordered map to ordered map for sorting by filename and line number
      using location_key_t = ::std::tuple<::std::string, int, ::std::string>; // (filename, line, function)
      ::std::map<location_key_t, stored_type_t> sorted_stats_map;

      for (const auto& [location, stat_map] : stats_map)
      {
        sorted_stats_map[{location.file_name(), location.line(), location.function_name()}] = stat_map;
      }

      for (const auto& [loc_key, stat_map] : sorted_stats_map)
      {
        const auto& [filename, line, function] = loc_key;

        fprintf(stderr, "Call-Site: %s:%d (%s)\n", filename.c_str(), line, function.c_str());

        // Convert unordered map to vector and sort by (nodes, edges)
        ::std::vector<::std::pair<::std::pair<size_t, size_t>, executable_graph_cache_stat>> sorted_stats(
          stat_map.begin(), stat_map.end());

        ::std::sort(sorted_stats.begin(), sorted_stats.end(), [](const auto& a, const auto& b) {
          return (a.first.first < b.first.first) || // Sort by nodes
                 (a.first.first == b.first.first && a.first.second < b.first.second); // Then by edges
        });

        fprintf(stderr, "  Nodes  Edges  InstantiateCnt  UpdateCnt\n");
        fprintf(stderr, "  --------------------------------------\n");

        for (const auto& [key, stat] : sorted_stats)
        {
          fprintf(stderr, "  %5zu  %5zu  %13zu  %9zu\n", key.first, key.second, stat.instantiate_cnt, stat.update_cnt);
        }
        fprintf(stderr, "\n");
      }
    }

    // Actual state for each node (which organization is dictated by node_tree)
    ::std::vector<::std::unique_ptr<ctx_node_base>> nodes;

    // Hierarchy of the context nodes
    node_hierarchy node_tree;

    int root_offset = -1;

    // When non-null, a pop_prologue() is in flight and the matching node is
    // at `pending_epilogue_node_offset_`. Every launchable_graph_handle
    // holds a weak_ptr to this token; reset by pop_epilogue() to invalidate
    // all outstanding handles at once.
    ::std::shared_ptr<int> pending_epilogue_token_;
    int pending_epilogue_node_offset_ = -1;

    ::std::unordered_map<::std::thread::id, int> head_map;

    // Handles to retain some asynchronous states. This saves previously
    // instantiated graphs, or stream pools for example. We have a stack of
    // handles per execution place.
    ::std::map<exec_place, ::std::stack<async_resources_handle>> async_handles;

    bool display_graph_stats;

    // Create a map indexed by source locations, the value stored are a map of stats indexed per (nnodes,nedges) pairs
    using stored_type_t =
      ::std::unordered_map<::std::pair<size_t, size_t>, executable_graph_cache_stat, hash<::std::pair<size_t, size_t>>>;
    ::std::unordered_map<::cuda::std::source_location,
                         stored_type_t,
                         reserved::source_location_hash,
                         reserved::source_location_equal>
      stats_map;

  public:
    /* RAII wrappers to get the lock either in read-only or write mode */
    ::std::shared_lock<::std::shared_mutex> acquire_shared_lock() const
    {
      return ::std::shared_lock<::std::shared_mutex>(mutex);
    }

    ::std::unique_lock<::std::shared_mutex> acquire_exclusive_lock()
    {
      return ::std::unique_lock<::std::shared_mutex>(mutex);
    }

  private:
    mutable ::std::shared_mutex mutex;
  };

  stackable_ctx()
      : pimpl(::std::make_shared<impl>())
  {}

  auto& get_node(size_t offset)
  {
    return pimpl->get_node(offset);
  }

  int get_parent_offset(int offset) const
  {
    return pimpl->get_parent_offset(offset);
  }

  const auto& get_children_offsets(int parent) const
  {
    return pimpl->get_children_offsets(parent);
  }

  context& get_root_ctx()
  {
    return pimpl->get_root_ctx();
  }

  const context& get_root_ctx() const
  {
    return pimpl->get_root_ctx();
  }

  int get_root_offset() const
  {
    return pimpl->get_root_offset();
  }

  context& get_ctx(int offset)
  {
    return pimpl->get_ctx(offset);
  }

  const context& get_ctx(int offset) const
  {
    return pimpl->get_ctx(offset);
  }

  int get_head_offset() const
  {
    auto lock = pimpl->acquire_shared_lock();
    return pimpl->get_head_offset();
  }

  /** True if the current thread has a head offset set (has entered the context). */
  bool has_head_set() const
  {
    auto lock = pimpl->acquire_shared_lock();
    return pimpl->has_head_set();
  }

  void set_head_offset(int offset)
  {
    auto lock = pimpl->acquire_exclusive_lock();
    pimpl->set_head_offset(offset);
  }

  /**
   * @brief Allocate `size` bytes on `where` through an allocator of the current (innermost) scope
   *
   * At the root this is `context::allocate` on the root context. Inside a
   * pushed scope the memory belongs to the scope: it is allocated on the
   * scope's support stream, outside the capture, so no allocation node enters
   * the scope's graph; it is usable by every task recorded in the scope and it
   * is released when the scope is popped. This is what a library uses for the
   * temporaries it creates while recording into a scope.
   *
   * `cached` selects the scope's current or uncached allocator as in
   * `context::allocate`. While a scope records, nothing has executed yet, so a
   * freed block is still in use: the scope's uncached allocator defers every
   * release to the pop, whereas a recycling allocator hands the block to the
   * next request at once, with no ordering between the two users. Use
   * `cached = false` for temporaries freed while the scope records.
   */
  void* allocate(size_t size, bool cached = false, const data_place& where = data_place::current_device())
  {
    return get_ctx(get_head_offset()).allocate(size, cached, where);
  }

  //! Return a block obtained from `allocate()` to the current scope's allocator (same `cached` and `where`)
  void deallocate(void* ptr, size_t size, bool cached = false, const data_place& where = data_place::current_device())
  {
    get_ctx(get_head_offset()).deallocate(ptr, size, cached, where);
  }

  void push(const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
  {
    pimpl->push(loc);
  }

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
  void push_while(cudaGraphConditionalHandle* phandle_out,
                  unsigned int default_launch_value      = 0,
                  unsigned int flags                     = cudaGraphCondAssignDefault,
                  const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
  {
    pimpl->push_while(phandle_out, default_launch_value, flags, loc);
  }
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)

  //! \brief Terminate the current nested level and get back to the previous one.
  //!
  //! Error-handling contract, shared by pop(), pop_epilogue() and the RAII scopes: a function that
  //! *begins* a level (push(), pop_prologue()) may throw and leaves nothing behind; a function that
  //! *ends* one completes the transition whatever its steps report (data is unfrozen, the node is
  //! destroyed, the head moves back to the parent) and then rethrows the first failure, so the
  //! caller receives the error together with a consistent context. Asynchronous device errors
  //! surface here, at the synchronize inside the nested finalize, which is why this is the
  //! function most worth catching around.
  //!
  //! `policy` decides what happens to that first failure once the level is gone: the default,
  //! `fwd`, propagates it with its type intact; `abort` reports and ends the program, which
  //! is what the RAII scopes pass since they call pop() from a destructor; `notify` reports and
  //! lets the program continue. See exception_policy.cuh for the full set. `policy` is a sink:
  //! a raw reaction is spelled `subst([] {})` or `thrown(callable)`, since the action handed to the
  //! sink returns void.
  template <typename Policy = sump::fwd_t>
  void pop(Policy policy = {})
  {
    static_assert(sump::__is_exception_sink_v<Policy>,
                  "pop(policy): the policy must be a sink; spell a raw reaction as subst([] {}) or thrown(callable)");
    pimpl->pop(policy);
  }

  //! \brief First phase of a re-launchable pop.
  //!
  //! Runs the same prologue as pop() and finalizes the nested cudaGraph_t, but
  //! does NOT instantiate the cudaGraphExec_t, does NOT launch the graph, and
  //! does NOT release resources. Instantiation (cache lookup +
  //! cudaGraphInstantiate) is deferred to the first launchable_graph_handle
  //! exec()/launch() call, so callers that only consume handle.graph() never
  //! pay the instantiation cost. Returns a launchable_graph_handle the caller
  //! can use to launch the graph one or more times. pop_epilogue() must be
  //! called exactly once afterwards to release resources and destroy the node.
  //!
  //! Only legal when the head context is a top-level graph (parent is the
  //! stream_ctx root). Aborts otherwise.
  //!
  //! Defined out-of-line in stackable_ctx.cuh since the return type
  //! (launchable_graph_handle) is only declared there.
  inline launchable_graph_handle pop_prologue();

  //! \brief Second phase of a re-launchable pop.
  //!
  //! Releases resources, unfreezes any data that was pushed into the nested
  //! context, and destroys the node. Invalidates every launchable_graph_handle
  //! that was produced by the matching pop_prologue(). Completes even if a step
  //! fails, then hands the first failure to `policy`; see the contract on pop().
  template <typename Policy = sump::fwd_t>
  void pop_epilogue(Policy policy = {})
  {
    static_assert(sump::__is_exception_sink_v<Policy>,
                  "pop_epilogue(policy): the policy must be a sink; spell a raw reaction as subst([] {}) or "
                  "thrown(callable)");
    pimpl->pop_epilogue_impl(policy);
  }

private:
  // launchable_graph_handle drives the prepared graph through these thin
  // forwarders rather than reaching into `pimpl` directly. This mirrors the
  // pop_prologue()/pop_epilogue() surface and keeps the impl access in one
  // place. The handle is befriended so it can call them.
  friend class launchable_graph_handle;

  void launch_prepared_graph(int node_offset, cudaStream_t stream) const
  {
    pimpl->launch_prepared_graph(node_offset, stream);
  }

  ::std::shared_ptr<cudaGraphExec_t> prepare_handle_for_exec(int node_offset) const
  {
    return pimpl->prepare_handle_for_exec(node_offset);
  }

  void prepare_handle_for_graph(int node_offset) const
  {
    pimpl->prepare_handle_for_graph(node_offset);
  }

public:
  // RAII guard classes are defined as standalone types after the stackable_ctx
  // class (in stackable_ctx.cuh) so that the class body stays focused on core
  // logic.  The using-declarations below preserve the stackable_ctx::guard
  // nested-name syntax for backward compatibility.
  class graph_scope_guard;
  class launchable_graph_scope;
  class launchable_graph;
#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
  class while_graph_scope_guard;
#endif

  //! \brief Shared-ownership flavor of pop_prologue().
  //!
  //! Runs pop_prologue() and wraps the resulting launchable_graph_handle into
  //! a copyable / storable `launchable_graph` whose destructor runs
  //! pop_epilogue() when the last shared copy dies. Use this when you want to
  //! build a graph, stash it as a data member / in a container / return it
  //! across function boundaries, and launch it many times before releasing.
  //!
  //! Defined out-of-line in stackable_ctx.cuh since the return type is only
  //! declared there.
  inline launchable_graph pop_prologue_shared();

  [[nodiscard]] graph_scope_guard
  graph_scope(::cuda::std::source_location loc = ::cuda::std::source_location::current());

#if _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
  [[nodiscard]] while_graph_scope_guard while_graph_scope(
    unsigned int default_launch_value = 1,
    unsigned int flags                = cudaGraphCondAssignDefault,
    ::cuda::std::source_location loc  = ::cuda::std::source_location::current());

  [[nodiscard]] auto repeat_graph_scope(
    size_t count,
    unsigned int default_launch_value = 1,
    unsigned int flags                = cudaGraphCondAssignDefault,
    ::cuda::std::source_location loc  = ::cuda::std::source_location::current());
#endif // _CCCL_CTK_AT_LEAST(12, 4) && !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)

  template <typename T>
  auto logical_data(shape_of<T> s)
  {
    auto lock = pimpl->acquire_shared_lock();

    int head = pimpl->get_head_offset();
    return stackable_logical_data(*this, head, true, get_root_ctx().logical_data(mv(s)), true);
  }

  template <typename T, typename... Sizes>
  auto logical_data(size_t elements, Sizes... more_sizes)
  {
    auto lock = pimpl->acquire_shared_lock();

    int head = pimpl->get_head_offset();
    return stackable_logical_data(
      *this, head, true, get_root_ctx().template logical_data<T>(elements, more_sizes...), true);
  }

  template <typename T>
  auto logical_data_no_export(shape_of<T> s)
  {
    auto lock = pimpl->acquire_shared_lock();

    int head = pimpl->get_head_offset();
    return stackable_logical_data(*this, head, true, get_ctx(head).logical_data(mv(s)), false);
  }

  template <typename T, typename... Sizes>
  auto logical_data_no_export(size_t elements, Sizes... more_sizes)
  {
    auto lock = pimpl->acquire_shared_lock();

    int head = pimpl->get_head_offset();
    return stackable_logical_data(
      *this, head, true, get_ctx(head).template logical_data<T>(elements, more_sizes...), false);
  }

  stackable_logical_data<void_interface> token();

  template <typename... Pack>
  auto logical_data(Pack&&... pack)
  {
    auto lock = pimpl->acquire_shared_lock();

    int head           = pimpl->get_head_offset();
    auto underlying_ld = get_ctx(head).logical_data(::cuda::std::forward<Pack>(pack)...);
    using T            = typename decltype(underlying_ld)::element_type;
    return stackable_logical_data<T>(*this, head, false, mv(underlying_ld), true);
  }

  // Validate access modes and auto-push data to the correct context depth.
  // When the same logical data appears multiple times in a task's deps, access
  // modes are combined before pushing so that the data is imported with the
  // correct mode (e.g. read + write => rw).
  template <typename... Pack>
  void validate_and_push([[maybe_unused]] int offset, const Pack&... pack) const
  {
    __access_batch batch;
    batch.entries.reserve(sizeof...(pack));
    (batch.collect(*this, pack), ...);
    batch.apply(*this, offset);
  }

public:
  template <typename ExecPlace,
            typename... Deps,
            ::cuda::std::enable_if_t<::cuda::std::is_base_of_v<exec_place, ::cuda::std::decay_t<ExecPlace>>, int> = 0>
  auto task(ExecPlace&& e_place, Deps&&... deps)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    return deferred_task_builder{*this, offset, ::cuda::std::move(e_place), ::cuda::std::forward<Deps>(deps)...};
  }

  // Note we here duplicate the code above to avoid locking issues (and not create a 3 line common impl)
  template <typename... Deps>
  auto task(Deps&&... deps)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    auto e_place     = get_ctx(offset).default_exec_place();
    return deferred_task_builder{*this, offset, ::cuda::std::move(e_place), ::cuda::std::forward<Deps>(deps)...};
  }

#if !defined(CUDASTF_DISABLE_CODE_GENERATION) && defined(__CUDACC__)
  template <typename... Pack>
  auto parallel_for(Pack&&... pack)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    return get_ctx(offset).parallel_for(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }

  template <typename... Pack>
  auto launch(Pack&&... pack)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    return get_ctx(offset).launch(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }

  template <typename... Pack>
  auto cuda_kernel(Pack&&... pack)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    return get_ctx(offset).cuda_kernel(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }

  template <typename... Pack>
  auto cuda_kernel_chain(Pack&&... pack)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    return get_ctx(offset).cuda_kernel_chain(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }
#endif

  template <typename... Pack>
  auto host_launch(Pack&&... pack)
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    return get_ctx(offset).host_launch(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }

  auto fence()
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    if (offset != get_root_offset())
    {
      _CCCL_THROW(::std::logic_error, "fence() is not supported in nested contexts");
    }

    return get_ctx(offset).fence();
  }

  template <typename T>
  auto wait(::cuda::experimental::stf::stackable_logical_data<T>& ldata)
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    if (offset != get_root_offset())
    {
      _CCCL_THROW(::std::logic_error, "wait() is not supported in nested contexts");
    }

    // get_ld() returns a logical_data handle by value (a copy), so bind it to a
    // named local: context::wait() takes a non-const lvalue reference and cannot
    // bind to the temporary directly.
    auto ld = ldata.get_ld(offset);
    return get_ctx(offset).wait(ld);
  }

  auto get_dot()
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).get_dot();
  }

  template <typename... Pack>
  void push_affinity(Pack&&... pack) const
  {
    const auto lock  = pimpl->acquire_shared_lock();
    const int offset = pimpl->get_head_offset();
    validate_and_push(offset, pack...);
    get_ctx(offset).push_affinity(reserved::resolve_dep(offset, ::cuda::std::forward<Pack>(pack))...);
  }

  void pop_affinity() const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    get_ctx(offset).pop_affinity();
  }

  auto& current_affinity() const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).current_affinity();
  }

  const exec_place& current_exec_place() const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).current_exec_place();
  }

  auto& async_resources() const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).async_resources();
  }

  auto dot_section(::std::string symbol) const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).dot_section(mv(symbol));
  }

  size_t task_count() const
  {
    auto lock = pimpl->acquire_shared_lock();

    int offset = get_head_offset();
    return get_ctx(offset).task_count();
  }

  void finalize()
  {
    auto lock = pimpl->acquire_shared_lock();

    _CCCL_ASSERT(pimpl->get_head_offset() == pimpl->get_root_offset(),
                 "Can only finalize if there is no pending contexts");

    get_root_ctx().finalize();
  }

  ::std::shared_lock<::std::shared_mutex> acquire_shared_lock() const
  {
    return pimpl->acquire_shared_lock();
  }

  ::std::unique_lock<::std::shared_mutex> acquire_exclusive_lock()
  {
    return pimpl->acquire_exclusive_lock();
  }

public:
  ::std::shared_ptr<impl> pimpl;
};
} // end namespace cuda::experimental::stf
