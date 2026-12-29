//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief Implementation of the host_launch construct
 *
 */

#pragma once

#include <cuda/__cccl_config>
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

#include <cuda/experimental/__stf/internal/backend_ctx.cuh>
#include <cuda/experimental/__stf/internal/ctx_resource.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/instance_id.cuh>
#include <cuda/experimental/__stf/internal/logical_data.cuh>
#include <cuda/experimental/__stf/internal/task_dep.cuh>
#include <cuda/experimental/__stf/internal/task_statistics.cuh>
#include <cuda/experimental/__stf/internal/thread_hierarchy.cuh>
#include <cuda/experimental/__stf/internal/void_interface.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>

#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuda::experimental::stf
{
class graph_ctx;
class stream_ctx;

/**
 * @brief Opaque handle passed to untyped host_launch callbacks.
 *
 * Provides indexed access to dependency data and optional user data.
 * For dependencies added with `add_deps()`, use a callback taking
 * `cuda::experimental::stf::host_launch_deps&` and retrieve each instance
 * by its index in the order the dependencies were added.
 */
class host_launch_deps
{
public:
  host_launch_deps()                                   = default;
  host_launch_deps(const host_launch_deps&)            = delete;
  host_launch_deps& operator=(const host_launch_deps&) = delete;
  host_launch_deps(host_launch_deps&&)                 = default;
  host_launch_deps& operator=(host_launch_deps&&)      = default;

  // If user data was attached with a custom destructor, invoke it before freeing the buffer
  ~host_launch_deps()
  {
    if (dtor_ && !user_data_buf_.empty())
    {
      dtor_(user_data_buf_.data());
    }
  }

  /// Retrieve the concrete data instance for dependency at @p index
  template <typename T>
  decltype(auto) get(size_t index)
  {
    _CCCL_ASSERT(index < lds_.size(), "host_launch_deps: index out of range");
    return lds_[index].template instance<T>(ids_[index]);
  }

  size_t size() const
  {
    return lds_.size();
  }

  /// Returns a pointer to the opaque user data blob, or nullptr if none was set
  void* user_data()
  {
    return user_data_buf_.empty() ? nullptr : user_data_buf_.data();
  }

  const void* user_data() const
  {
    return user_data_buf_.empty() ? nullptr : user_data_buf_.data();
  }

  size_t user_data_size() const
  {
    return user_data_buf_.size();
  }

private:
  template <typename, bool, typename...>
  friend class reserved::host_launch_scope;

  ::std::vector<logical_data_untyped> lds_;
  ::std::vector<instance_id_t> ids_;
  ::std::vector<char> user_data_buf_; // byte-copied snapshot of the user data attached to the scope
  void (*dtor_)(void*) = nullptr; // optional destructor for user_data_buf_ contents
};

namespace reserved
{
/**
 * @brief Result of `host_launch` (below)
 *
 * @tparam Deps Types of dependencies
 *
 * @see `host_launch`
 */
template <typename Ctx, bool called_from_launch, typename... Deps>
class host_launch_scope
{
public:
  host_launch_scope(Ctx& ctx, task_dep<Deps>... deps)
      : ctx(ctx)
      , deps(mv(deps)...)
  {}

  ~host_launch_scope()
  {
    if (user_data_dtor_ && !user_data_buf_.empty())
    {
      user_data_dtor_(user_data_buf_.data());
    }
  }

  host_launch_scope(const host_launch_scope&)            = delete;
  host_launch_scope& operator=(const host_launch_scope&) = delete;

  // move-constructible. nvcc infers __host__ __device__ for special members that are defaulted on
  // their first declaration, and neither an explicit annotation nor defaulting out of class
  // overrides that. A host_launch_scope holds host-only state (a std::string, host containers) and
  // only ever lives on the host, so this one is exempted from the execution space check. The
  // destructor above needs no exemption: written out, it is a host function like any other.
  _CCCL_EXEC_CHECK_DISABLE
  host_launch_scope(host_launch_scope&&) = default;

  /**
   * @brief Sets the symbol for this object.
   *
   * This method moves the provided string into the internal symbol member and returns a reference to the current
   * object, allowing for method chaining.
   *
   * @param s The string to set as the symbol.
   * @return A reference to the current object.
   */
  auto& set_symbol(::std::string s)
  {
    symbol = mv(s);
    return *this;
  }

  /**
   * @brief Add an untyped dependency after construction.
   *
   * This allows C/Python bindings to build dependencies incrementally
   * without requiring compile-time type information.
   */
  auto& add_deps(task_dep_untyped dep)
  {
    deps.push_back(mv(dep));
    return *this;
  }

  /**
   * @brief Copy user-provided data into this scope.
   *
   * The data is later moved into the `host_launch_deps` handle that is
   * passed to untyped callbacks.  An optional destructor is called on
   * the copied buffer when the `host_launch_deps` is destroyed.
   */
  auto& set_user_data(const void* data, size_t sz, void (*dtor)(void*) = nullptr)
  {
    auto* p = static_cast<const char*>(data);
    user_data_buf_.assign(p, p + sz);
    user_data_dtor_ = dtor;
    return *this;
  }

  /**
   * @brief Takes a lambda function and executes it on the host in a graph callback node.
   *
   * Two dispatch paths are supported:
   *   - **Typed** (existing): `Fun` is invocable with the typed dep instances.
   *   - **Untyped** (new): `Fun` accepts a single `host_launch_deps&`.
   *     Note: dynamically added dependencies (with `add_deps`) are especially useful in C/Python bindings.
   *
   * @tparam Fun type of lambda function
   * @param f Lambda function to execute
   */
  template <typename Fun>
  void operator->*(Fun&& f)
  {
    // The untyped dispatch path is used by C/Python bindings where deps
    // are added dynamically via add_deps() (Deps... is empty).  We use
    // std::conjunction so that is_invocable is only instantiated when
    // Deps is empty — nvcc eagerly instantiates generic-lambda bodies
    // during is_invocable_v checks, which would cause hard errors for
    // typed lambdas like [](auto da){ da.data_handle(); }.
    constexpr bool fun_invocable_untyped =
      ::cuda::std::conjunction_v<::std::bool_constant<sizeof...(Deps) == 0>,
                                 ::cuda::std::is_invocable<Fun, host_launch_deps&>>;

    auto& dot        = *ctx.get_dot();
    auto& statistics = reserved::task_statistics::instance();

    auto t = ctx.task(exec_place::host());
    t.add_deps(deps);
    if (!symbol.empty())
    {
      t.set_symbol(symbol);
    }

    cudaEvent_t start_event = nullptr, end_event = nullptr;

    // The timing events are released on every path. A failing destroy leaks that event and is
    // reported; the guard is noexcept, so it cannot become a second exception. One policy per
    // release, so a failure on the first does not skip the second.
    SCOPE(exit)
    {
      if (start_event)
      {
        sump::notify->*[&] {
          cuda_try<cudaEventDestroy>(start_event);
        };
      }
      if (end_event)
      {
        sump::notify->*[&] {
          cuda_try<cudaEventDestroy>(end_event);
        };
      }
    };

    const bool record_time = t.schedule_task() || statistics.is_calibrating_to_file();

    t.start();

    // If things go well, end the task with time measurements.
    SCOPE(success)
    {
      t.end_uncleared();
      if constexpr (::cuda::std::is_same_v<Ctx, stream_ctx>)
      {
        if (start_event && end_event)
        {
          statistics.record_task_timing(t, start_event, end_event, t.get_stream(), dot);
        }
      }
      t.clear();
    };

    // And if they don't, just end the task.
    SCOPE(fail)
    {
      t.end();
    };

    if constexpr (::cuda::std::is_same_v<Ctx, stream_ctx>)
    {
      if (record_time)
      {
        // cudaEventCreate is an overload set (cuda_runtime.h adds a flags overload),
        // so cuda_try<cudaEventCreate> cannot name it; use the non-overloaded
        // cudaEventCreateWithFlags with the default flags (equivalent to cudaEventCreate).
        start_event = cuda_try<cudaEventCreateWithFlags>(cudaEventDefault);
        end_event   = cuda_try<cudaEventCreateWithFlags>(cudaEventDefault);
        cuda_try<cudaEventRecord>(start_event, t.get_stream());
      }
    }

    if constexpr (fun_invocable_untyped)
    {
      // --- Untyped dispatch path ---
      auto resolved =
        ::std::make_unique<::std::pair<Fun, host_launch_deps>>(::cuda::std::forward<Fun>(f), host_launch_deps{});

      auto& hld = resolved->second;

      const size_t ndeps = deps.size();
      hld.lds_.resize(ndeps);
      hld.ids_.resize(ndeps);
      for (size_t i = 0; i < ndeps; ++i)
      {
        hld.lds_[i] = deps[i].get_data();
        hld.ids_[i] = t.find_data_instance_id(hld.lds_[i]);
      }
      hld.user_data_buf_ = mv(user_data_buf_);
      hld.dtor_          = user_data_dtor_;
      user_data_dtor_    = nullptr;

      auto callback = [](void* raw) {
        // The CUDA runtime calls this back, so an exception thrown by the user code must not
        // leave it.
        sump::abort->*[&] {
          auto* w = static_cast<decltype(resolved.get())>(raw);
          SCOPE(exit)
          {
            if constexpr (!::cuda::std::is_same_v<Ctx, graph_ctx>)
            {
              delete w;
            }
          };
          w->first(w->second);
        };
      };

      if constexpr (::cuda::std::is_same_v<Ctx, graph_ctx>)
      {
        // Register *before* the node references the args, so there is no window in which a
        // live graph node points at a freed payload. The resource is non-owning until the
        // release() below runs, so a throw from add_resource() leaves this unique_ptr as the
        // owner and it frees correctly -- no node exists yet on that path.
        using wrapper_type = ::cuda::std::remove_reference_t<decltype(*resolved)>;
        auto* args         = resolved.get();
        ctx.add_resource(::std::make_shared<callback_args_resource<wrapper_type>>(args));
        // Registration succeeded, so the context is the owner now. Release here rather than
        // after the branch: if cudaGraphAddHostNode below throws, this unique_ptr must no
        // longer own the payload, or it would free what the registered resource also frees.
        resolved.release();
        cudaHostNodeParams params = {.fn = callback, .userData = args};
        auto lock                 = t.lock_ctx_graph();
        t.get_node()              = cuda_try<cudaGraphAddHostNode>(t.get_ctx_graph(), nullptr, 0, &params);
      }
      else
      {
        // For a stream the callback owns the args once the launch succeeds.
        cuda_try<cudaLaunchHostFunc>(t.get_stream(), callback, resolved.get());
      }
      // No-op on the graph path (released above). On the stream path the callback owns the
      // args once the launch succeeded; the enqueue is asynchronous, so on a throw above the
      // callback has not run and this unique_ptr is still the sole owner.
      resolved.release();
    }
    else
    {
      // Prefer the full signature when both are callable. Resolve only the
      // instances that the typed host callback will actually receive.
      using full_payload =
        ::cuda::std::conditional_t<called_from_launch, ::std::tuple<thread_hierarchy<>, Deps...>, ::std::tuple<Deps...>>;
      constexpr bool pass_all = reserved::is_applicable_v<Fun, full_payload>;
      auto instances          = [&]() {
        if constexpr (pass_all)
        {
          return deps.instance(t);
        }
        else
        {
          return reserved::non_void_task_deps<Deps...>(t);
        }
      };
      auto payload = [&]() {
        if constexpr (called_from_launch)
        {
          return tuple_prepend(thread_hierarchy<>(), instances());
        }
        else
        {
          return instances();
        }
      }();
      static_assert(reserved::is_applicable_v<Fun, decltype(payload)>,
                    "Incorrect lambda function signature in host_launch.");
      auto wrapper = ::std::make_unique<::std::pair<Fun, decltype(payload)>>(::cuda::std::forward<Fun>(f), mv(payload));

      auto callback = [](void* untyped_wrapper) {
        sump::abort->*[&] {
          auto w = static_cast<decltype(wrapper.get())>(untyped_wrapper);
          SCOPE(exit)
          {
            if constexpr (!::cuda::std::is_same_v<Ctx, graph_ctx>)
            {
              delete w;
            }
          };

          if constexpr (!pass_all && ::cuda::std::is_same_v<Ctx, graph_ctx>)
          {
            // Filtering used to produce a fresh tuple on each replay. Keep
            // the stored views intact even if the callback moves from them.
            ::std::apply(::cuda::std::forward<Fun>(w->first), decltype(payload)(w->second));
          }
          else
          {
            ::std::apply(::cuda::std::forward<Fun>(w->first), mv(w->second));
          }
        };
      };

      if constexpr (::cuda::std::is_same_v<Ctx, graph_ctx>)
      {
        // Register *before* the node references the args, so there is no window in which a
        // live graph node points at a freed payload. The resource is non-owning until the
        // release() below runs, so a throw from add_resource() leaves this unique_ptr as the
        // owner and it frees correctly -- no node exists yet on that path.
        using wrapper_type = ::cuda::std::remove_reference_t<decltype(*wrapper)>;
        auto* args         = wrapper.get();
        ctx.add_resource(::std::make_shared<callback_args_resource<wrapper_type>>(args));
        // Registration succeeded, so the context is the owner now. Release here rather than
        // after the branch: if cudaGraphAddHostNode below throws, this unique_ptr must no
        // longer own the payload, or it would free what the registered resource also frees.
        // No-op on the graph path (released above); owns the stream path until launch succeeded.
        wrapper.release();
        cudaHostNodeParams params = {.fn = callback, .userData = args};
        auto lock                 = t.lock_ctx_graph();
        t.get_node()              = cuda_try<cudaGraphAddHostNode>(t.get_ctx_graph(), nullptr, 0, &params);
      }
      else
      {
        cuda_try<cudaLaunchHostFunc>(t.get_stream(), callback, wrapper.get());
      }
      // Empty already on the graph path (ownership moved into the resource); this releases
      // only on the stream path, where the callback owns the args once the launch succeeded.
      wrapper.release();
    }
  }

private:
  ::std::string symbol;
  Ctx& ctx;
  task_dep_vector<Deps...> deps;
  ::std::vector<char> user_data_buf_;
  void (*user_data_dtor_)(void*) = nullptr;
};
} // end namespace reserved
} // end namespace cuda::experimental::stf
