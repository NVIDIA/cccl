//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/** @file
 *
 * @brief Main include file for the CUDASTF library.
 */

#pragma once

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__exception/throw_error.h>
#include <cuda/std/__fwd/variant.h>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/std/variant>

#include <cuda/experimental/__places/exec/cuda_stream.cuh> // IWYU pragma: keep
#include <cuda/experimental/__stf/allocators/block_allocator.cuh>
#include <cuda/experimental/__stf/allocators/buddy_allocator.cuh>
#include <cuda/experimental/__stf/allocators/pooled_allocator.cuh>
#include <cuda/experimental/__stf/graph/graph_ctx.cuh>
#include <cuda/experimental/__stf/graph/graph_task.cuh>
#include <cuda/experimental/__stf/internal/async_resources_handle.cuh>
#include <cuda/experimental/__stf/internal/backend_ctx.cuh>
#include <cuda/experimental/__stf/internal/constants.cuh>
#include <cuda/experimental/__stf/internal/ctx_resource.cuh>
#include <cuda/experimental/__stf/internal/cuda_kernel_scope.cuh>
#include <cuda/experimental/__stf/internal/dot.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/executable_graph_cache.cuh>
#include <cuda/experimental/__stf/internal/execution_policy.cuh>
#include <cuda/experimental/__stf/internal/frozen_logical_data.cuh>
#include <cuda/experimental/__stf/internal/host_launch_scope.cuh>
#include <cuda/experimental/__stf/internal/inner_shape.cuh>
#include <cuda/experimental/__stf/internal/launch.cuh>
#include <cuda/experimental/__stf/internal/logical_data.cuh>
#include <cuda/experimental/__stf/internal/parallel_for_scope.cuh>
#include <cuda/experimental/__stf/internal/repeat.cuh>
#include <cuda/experimental/__stf/internal/scalar_interface.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/internal/task_dep.cuh>
#include <cuda/experimental/__stf/internal/void_interface.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>
#include <cuda/experimental/__stf/stream/stream_task.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/dimensions.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef UNITTESTED_FILE
#  include <cuda/experimental/__stf/internal/data_interface.cuh>
#  include <cuda/experimental/__stf/internal/slice.cuh>
#  include <cuda/experimental/__stf/internal/stf_places_extended_exports.cuh>
#  include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#  include <cuda/experimental/__stf/utility/exception_policy.cuh>

#  include <tuple>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
/**
 * @brief Invokes the provided callable on the value of the given variant.
 *
 * This function applies the callable `f` to the current value stored in
 * the `std::variant` object `v`. The callable is forwarded as an rvalue
 * reference. This is applicable to both non-const and const variants.
 *
 * @tparam Ts... Types of the variant's possible stored types.
 * @tparam F Type of the callable (function, lambda, or functor).
 *
 * @param v A `std::variant` object containing one of the types `Ts...`.
 * @param f The callable to invoke on the value stored in the variant.
 *
 * @return The result of the callable invocation on the variant's value.
 *
 * @overload
 */
template <typename... Ts, typename F>
_CCCL_HOST_API decltype(auto) operator->*(::cuda::std::variant<Ts...>& v, F&& f)
{
  // Hand-rolled dispatch rather than cuda::std::visit: visit is host-device, and returning the
  // callable's result through its frames drags implicitly-generated move constructors into
  // device code, where their std::string members cannot go (nvcc #20011 on CTK 12.0/13.0).
  // This function is host-only, so everything stays on the host.
  static_assert(sizeof...(Ts) == 2, "this dispatch is written for the binary payload variants");
  if (v.index() == 0)
  {
    return ::cuda::std::forward<F>(f)(::cuda::std::get<0>(v));
  }
  return ::cuda::std::forward<F>(f)(::cuda::std::get<1>(v));
}

/**
 * @overload
 */
template <typename... Ts, typename F>
_CCCL_HOST_API decltype(auto) operator->*(const ::cuda::std::variant<Ts...>& v, F&& f)
{
  static_assert(sizeof...(Ts) == 2, "this dispatch is written for the binary payload variants");
  if (v.index() == 0)
  {
    return ::cuda::std::forward<F>(f)(::cuda::std::get<0>(v));
  }
  return ::cuda::std::forward<F>(f)(::cuda::std::get<1>(v));
}
#endif // !_CCCL_DOXYGEN_INVOKED

/**
 * @brief Generic context implementation
 *
 */
class context
{
public:
  template <typename T>
  using logical_data_t = ::cuda::experimental::stf::logical_data<T>;

private:
  template <typename T1, typename T2>
  class unified_scope
  {
  public:
    _CCCL_HOST_API unified_scope(T1 arg)
        : payload(::cuda::experimental::stf::mv(arg))
    {}
    _CCCL_HOST_API unified_scope(T2 arg)
        : payload(::cuda::experimental::stf::mv(arg))
    {}

    /// Get the string attached to the task for debugging purposes
    _CCCL_HOST_API const ::std::string& get_symbol() const
    {
      return payload->*[&](auto& self) {
        return self.get_symbol();
      };
    }

    _CCCL_HOST_API auto&& set_exec_place(exec_place e_place) &
    {
      payload->*[&](auto& self) {
        self.set_exec_place(::cuda::experimental::stf::mv(e_place));
      };
      return *this;
    }

    _CCCL_HOST_API auto&& set_exec_place(exec_place e_place) &&
    {
      payload->*[&](auto& self) {
        self.set_exec_place(::cuda::experimental::stf::mv(e_place));
      };
      return ::cuda::experimental::stf::mv(*this);
    }

    _CCCL_HOST_API auto& set_symbol(::std::string s) &
    {
      payload->*[&](auto& self) {
        self.set_symbol(::cuda::experimental::stf::mv(s));
      };
      return *this;
    }

    _CCCL_HOST_API auto&& set_symbol(::std::string s) &&
    {
      payload->*[&](auto& self) {
        self.set_symbol(::cuda::experimental::stf::mv(s));
      };
      return ::cuda::experimental::stf::mv(*this);
    }

    template <typename Fun>
    _CCCL_HOST_API void operator->*(Fun&& f)
    {
      payload->*[&](auto& self) {
        self->*::cuda::std::forward<Fun>(f);
      };
    }

    // Attach opaque user data to the scope; an optional destructor is called when the scope is destroyed
    _CCCL_HOST_API auto& set_user_data(const void* data, size_t sz, void (*dtor)(void*) = nullptr)
    {
      payload->*[&](auto& self) {
        self.set_user_data(data, sz, dtor);
      };
      return *this;
    }

    template <typename... Args>
    _CCCL_HOST_API auto& add_deps(Args&&... args)
    {
      payload->*[&](auto& self) {
        self.add_deps(::cuda::std::forward<Args>(args)...);
      };
      return *this;
    }

    template <typename... Args>
    _CCCL_HOST_API auto& add_kernel_desc(Args&&... args)
    {
      payload->*[&](auto& self) {
        self.add_kernel_desc(::cuda::std::forward<Args>(args)...);
      };
      return *this;
    }

    template <typename T>
    _CCCL_HOST_API decltype(auto) get(size_t submitted_index) const
    {
      return payload->*[&](auto& self) {
        return self.template get<T>(submitted_index);
      };
    }

    _CCCL_HOST_API auto& start()
    {
      payload->*[&](auto& self) {
        self.start();
      };
      return *this;
    }

    _CCCL_HOST_API auto& end()
    {
      payload->*[&](auto& self) {
        self.end();
      };
      return *this;
    }

  private:
    ::cuda::std::variant<T1, T2> payload;
  };

public:
  /// Builder types returned by `cuda_kernel()` / `host_launch()` with no dependencies; exposed so the STF C API
  /// and other code can name them without `decltype` on `context` (which would otherwise pull in private
  /// `unified_scope`).
  using cuda_kernel_builder =
    unified_scope<reserved::cuda_kernel_scope<stream_ctx, false>, reserved::cuda_kernel_scope<graph_ctx, false>>;
  using host_launch_builder =
    unified_scope<reserved::host_launch_scope<stream_ctx, false>, reserved::host_launch_scope<graph_ctx, false>>;

  /*
   * A task that can be either a stream task or a graph task.
   */
  template <typename... Deps>
  class unified_task
  {
  public:
    _CCCL_HOST_API unified_task(stream_task<Deps...> task)
        : payload(::cuda::experimental::stf::mv(task))
    {}
    _CCCL_HOST_API unified_task(graph_task<Deps...> task)
        : payload(::cuda::experimental::stf::mv(task))
    {}

    _CCCL_HOST_API auto& set_symbol(::std::string s) &
    {
      payload->*[&](auto& self) {
        self.set_symbol(::cuda::experimental::stf::mv(s));
      };
      return *this;
    }

    _CCCL_HOST_API auto&& set_symbol(::std::string s) &&
    {
      payload->*[&](auto& self) {
        self.set_symbol(::cuda::experimental::stf::mv(s));
      };
      return ::cuda::experimental::stf::mv(*this);
    }

    _CCCL_HOST_API auto&& set_exec_place(exec_place e_place) &
    {
      payload->*[&](auto& self) {
        self.set_exec_place(::cuda::experimental::stf::mv(e_place));
      };
      return *this;
    }

    _CCCL_HOST_API auto&& set_exec_place(exec_place e_place) &&
    {
      payload->*[&](auto& self) {
        self.set_exec_place(::cuda::experimental::stf::mv(e_place));
      };
      return ::cuda::experimental::stf::mv(*this);
    }

    _CCCL_HOST_API auto& start()
    {
      payload->*[&](auto& self) {
        self.start();
      };
      return *this;
    }

    _CCCL_HOST_API auto& end()
    {
      payload->*[&](auto& self) {
        self.end();
      };
      return *this;
    }

    _CCCL_HOST_API void enable_capture()
    {
      payload->*[&](auto& self) {
        self.enable_capture();
      };
    }

    /**
     * @brief Add dependencies to this task.
     *
     * @tparam Args
     * @param args
     * @return stream_or_graph_dynamic_task&
     */
    template <typename... Args>
    _CCCL_HOST_API unified_task& add_deps(Args&&... args)
    {
      payload->*[&](auto& self) {
        self.add_deps(::cuda::std::forward<Args>(args)...);
      };
      return *this;
    }

    /**
     * @brief retrieve the data instance associated to an
     * index in a task.
     *
     * @tparam T
     * @param submitted_index
     * @return slice<T>
     */
    template <typename T>
    _CCCL_HOST_API decltype(auto) get(size_t submitted_index) const
    {
      return payload->*[&](auto& self) -> decltype(auto) {
        return self.template get<T>(submitted_index);
      };
    }

    template <typename Fun>
    _CCCL_HOST_API void operator->*(Fun&& f)
    {
      payload->*[&](auto& self) {
        self->*f;
      };
    }

    _CCCL_HOST_API cudaStream_t get_stream() const
    {
      return payload->*[&](auto& self) {
        return self.get_stream();
      };
    }

    /** Return the task's child CUDA graph for explicit node insertion. Only
     * valid for tasks running in a graph context that have NOT enabled stream
     * capture; aborts for stream-context tasks. Mutually exclusive with the
     * capture path (get_stream()): use one mechanism or the other. */
    _CCCL_HOST_API cudaGraph_t get_graph()
    {
      return payload->*[&](auto& self) -> cudaGraph_t {
        using task_t = ::cuda::std::decay_t<decltype(self)>;
        if constexpr (::cuda::std::is_same_v<task_t, graph_task<Deps...>>)
        {
          return self.get_graph();
        }
        else
        {
          _CCCL_VERIFY(false, "get_graph() is only valid for tasks in a graph context");
          return nullptr;
        }
      };
    }

    /** When the task's exec place is a grid (size > 1), get the stream for the place at \p place_index
     * (linear index). Returns nullptr for graph_task (no per-place streams), for non-grid exec places, or
     * when \p place_index is out of range. */
    _CCCL_HOST_API cudaStream_t get_stream(size_t place_index) const
    {
      return payload->*[&](auto& self) -> cudaStream_t {
        if constexpr (::cuda::std::is_same_v<stream_task<Deps...>, ::cuda::std::decay_t<decltype(self)>>)
        {
          // Per-place streams only exist for grid exec places. stream_task::get_stream(size_t) indexes the
          // stream grid without bounds checking, so guard the linear index here before forwarding.
          const exec_place& e = self.get_exec_place();
          if (e.size() <= 1 || place_index >= e.size())
          {
            return nullptr;
          }
          return self.get_stream(place_index);
        }
        else
        {
          (void) place_index;
          return nullptr;
        }
      };
    }

    /** When the task's exec place is a grid (size > 1), write its shape to \p out_dims and return true; else return
     * false. */
    _CCCL_HOST_API bool get_grid_dims(dim4* out_dims) const
    {
      if (out_dims == nullptr)
      {
        return false;
      }
      return payload->*[&](auto& self) -> bool {
        const exec_place& e = self.get_exec_place();
        if (e.size() <= 1)
        {
          return false;
        }
        *out_dims = e.get_dims();
        return true;
      };
    }

    // Get the underlying task base class - both stream_task and graph_task inherit from task. This is convenient when
    // we do not need the "typed" task, for example when using the "low-level" add_deps method.
    _CCCL_HOST_API ::cuda::experimental::stf::task& get_base_task()
    {
      return payload->*[](auto& self) -> ::cuda::experimental::stf::task& {
        return self.get_base_task();
      };
    }

    _CCCL_HOST_API const ::cuda::experimental::stf::task& get_base_task() const
    {
      return payload->*[](auto& self) -> const ::cuda::experimental::stf::task& {
        return self.get_base_task();
      };
    }

  private:
    ::cuda::std::variant<stream_task<Deps...>, graph_task<Deps...>> payload;
  };

  /**
   * @brief Default constructor for the context class.
   */
  _CCCL_HIDE_FROM_ABI context() = default;

  /**
   * @brief Constructs a stream context with a CUDA stream and an optional asynchronous resource handle.
   *
   * @param stream The CUDA stream to be used in the context.
   * @param handle Optional asynchronous resource handle.
   */
  _CCCL_HOST_API context(cudaStream_t stream, async_resources_handle handle = async_resources_handle(nullptr))
      : payload(stream_ctx(stream, handle))
  {
    // The default choice is stream_ctx, otherwise we should assign a graph_ctx with the appropriate parameters
  }

  /**
   * @brief Constructs a stream context with an asynchronous resource handle.
   *
   * @param handle The asynchronous resource handle.
   */
  _CCCL_HOST_API context(async_resources_handle handle)
      : payload(stream_ctx(handle))
  {
    // The default choice is stream_ctx, otherwise we should assign a graph_ctx with the appropriate parameters
  }

  /**
   * @brief Constructs a context from a stream context.
   *
   * @param ctx The context to be assigned.
   */
  _CCCL_HOST_API context(stream_ctx ctx)
      : payload(::cuda::experimental::stf::mv(ctx))
  {}

  /**
   * @brief Constructs a context from a graph context.
   *
   * @param ctx The context to be assigned.
   */
  _CCCL_HOST_API context(graph_ctx ctx)
      : payload(::cuda::experimental::stf::mv(ctx))
  {}

  /**
   * @brief Assigns a specific context type to the context.
   *
   * @tparam Ctx The type of the context to be assigned.
   * @param ctx The context to be assigned.
   * @return Reference to the updated context.
   */
  template <typename Ctx>
  _CCCL_HOST_API context& operator=(Ctx ctx)
  {
    payload = ::cuda::experimental::stf::mv(ctx);
    return *this;
  }

  /**
   * @brief Converts the context to a string representation.
   *
   * @return A string representation of the context.
   */
  _CCCL_HOST_API ::std::string to_string() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.to_string();
    };
  }

  /**
   * @brief Returns an event list which depends on the completion of work in the stream
   */
  _CCCL_HOST_API auto stream_to_event_list(cudaStream_t stream, ::std::string str) const
  {
    return payload->*[&](auto& self) {
      return self.stream_to_event_list(stream, ::cuda::experimental::stf::mv(str));
    };
  }

  _CCCL_HOST_API void set_graph_cache_policy(::std::function<bool()> policy)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&](auto& self) {
      self.set_graph_cache_policy(::cuda::experimental::stf::mv(policy));
    };
  }

  _CCCL_HOST_API auto get_graph_cache_policy() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.get_graph_cache_policy();
    };
  }

  _CCCL_HOST_API executable_graph_cache_stat* graph_get_cache_stat()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.graph_get_cache_stat();
    };
  }

  _CCCL_HOST_API cudaGraph_t graph() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.graph();
    };
  }

  _CCCL_HOST_API size_t stage() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.stage();
    };
  }

  /**
   * @brief Returns the number of tasks created since the context was created or since the last fence (if any)
   */
  _CCCL_HOST_API size_t task_count() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.task_count();
    };
  }

  /**
   * @brief Creates logical data with specified sizes.
   *
   * @tparam T The type of the logical data.
   * @tparam Sizes The sizes of the logical data dimensions.
   * @param elements The number of elements.
   * @param othersizes The sizes of other dimensions.
   */
  template <typename T, typename... Sizes>
  _CCCL_HOST_API auto logical_data(size_t elements, Sizes... othersizes)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.template logical_data<T>(elements, othersizes...);
    };
  }

  /**
   * @brief Creates logical data with specified parameters.
   *
   * @tparam P0 The type of the first parameter.
   * @tparam Ps The types of the other parameters.
   * @param p0 The first parameter.
   * @param ps The other parameters.
   */
  template <typename P0, typename... Ps>
  _CCCL_HOST_API auto logical_data(P0&& p0, Ps&&... ps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    using T0 = ::cuda::std::remove_reference_t<P0>;
    if constexpr (::cuda::std::is_integral_v<T0>)
    {
      // Assume we create an array with the given length, so forward to the previous function.
      return logical_data<T0>(size_t(p0), ::cuda::std::forward<Ps>(ps)...);
    }
    else
    {
      // Forward all parameters to the homonym function in the context.
      return payload->*[&](auto& self) {
        return self.logical_data(::cuda::std::forward<P0>(p0), ::cuda::std::forward<Ps>(ps)...);
      };
    }
  }

  _CCCL_HOST_API auto token()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.token();
    };
  }

  template <typename T>
  _CCCL_HOST_API frozen_logical_data<T>
  freeze(::cuda::experimental::stf::logical_data<T> d,
         access_mode m    = access_mode::read,
         data_place where = ::cuda::experimental::stf::data_place::invalid(),
         bool user_freeze = true)
  {
    return payload->*[&](auto& self) {
      return self.freeze(::cuda::experimental::stf::mv(d), m, ::cuda::experimental::stf::mv(where), user_freeze);
    };
  }

  _CCCL_HOST_API frozen_logical_data_untyped freeze(
    ::cuda::experimental::stf::logical_data_untyped d,
    access_mode m    = access_mode::read,
    data_place where = ::cuda::experimental::stf::data_place::invalid(),
    bool user_freeze = true)
  {
    return payload->*[&](auto& self) {
      return self.freeze(::cuda::experimental::stf::mv(d), m, ::cuda::experimental::stf::mv(where), user_freeze);
    };
  }

  /**
   * @brief Creates logical data from a pointer and size.
   *
   * @tparam T The type of the logical data.
   * @param p The pointer to the data.
   * @param n The number of elements.
   * @param dplace The data place of the logical data (default is host).
   * @return The created logical data.
   */
  template <typename T>
  _CCCL_HOST_API auto logical_data(T* p, size_t n, data_place dplace = ::cuda::experimental::stf::data_place::host())
  {
    _CCCL_ASSERT(!dplace.is_invalid(), "");
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.logical_data(::cuda::experimental::stf::make_slice(p, n), ::cuda::experimental::stf::mv(dplace));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API unified_task<Deps...> task(exec_place e_place, task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    // Workaround: For some obscure reason `mv(deps)...` fails to compile
    return payload->*[&](auto& self) {
      return unified_task<Deps...>(self.task(::cuda::experimental::stf::mv(e_place), ::cuda::std::move(deps)...));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API unified_task<Deps...> task(task_dep<Deps>... deps)
  {
    return task(default_exec_place(), ::cuda::experimental::stf::mv(deps)...);
  }

#if !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()
  /*
   * parallel_for : apply an operation over a shaped index space
   */
  template <typename exec_place_t,
            typename S,
            typename... Deps,
            typename = ::cuda::std::enable_if_t<::cuda::std::is_base_of_v<exec_place, exec_place_t>>>
  _CCCL_HOST_API auto parallel_for(exec_place_t e_place, S shape, Deps... deps)
  {
    if constexpr (::cuda::std::is_integral_v<S>)
    {
      return parallel_for(::cuda::experimental::stf::mv(e_place), box(shape), ::cuda::experimental::stf::mv(deps)...);
    }
    else
    {
      EXPECT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized.");
      using result_t = unified_scope<reserved::parallel_for_scope<stream_ctx, exec_place_t, S, null_partition, Deps...>,
                                     reserved::parallel_for_scope<graph_ctx, exec_place_t, S, null_partition, Deps...>>;
      return payload->*[&](auto& self) {
        return result_t(
          self.parallel_for(::cuda::experimental::stf::mv(e_place), ::cuda::experimental::stf::mv(shape), deps...));
      };
    }
  }

  template <typename partitioner_t,
            typename exec_place_t,
            typename S,
            typename... Deps,
            typename = ::cuda::std::enable_if_t<::cuda::std::is_base_of_v<exec_place, exec_place_t>>>
  _CCCL_HOST_API auto parallel_for(partitioner_t p, exec_place_t e_place, S shape, Deps... deps)
  {
    EXPECT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized.");
    using result_t = unified_scope<reserved::parallel_for_scope<stream_ctx, exec_place_t, S, partitioner_t, Deps...>,
                                   reserved::parallel_for_scope<graph_ctx, exec_place_t, S, partitioner_t, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.parallel_for(
        ::cuda::experimental::stf::mv(p),
        ::cuda::experimental::stf::mv(e_place),
        ::cuda::experimental::stf::mv(shape),
        deps...));
    };
  }

  template <typename S, typename... Deps>
  _CCCL_HOST_API auto parallel_for(S shape, Deps... deps)
  {
    return parallel_for(
      default_exec_place(), ::cuda::experimental::stf::mv(shape), ::cuda::experimental::stf::mv(deps)...);
  }
#endif // !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()

  template <typename... Deps>
  _CCCL_HOST_API auto host_launch(task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    using result_t = unified_scope<reserved::host_launch_scope<stream_ctx, false, Deps...>,
                                   reserved::host_launch_scope<graph_ctx, false, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.host_launch(deps...));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API auto cuda_kernel(task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    // false : we expect a single kernel descriptor in the lambda function return type
    using result_t = unified_scope<reserved::cuda_kernel_scope<stream_ctx, false, Deps...>,
                                   reserved::cuda_kernel_scope<graph_ctx, false, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.cuda_kernel(deps...));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API auto cuda_kernel(exec_place e_place, task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    // false : we expect a single kernel descriptor in the lambda function return type
    using result_t = unified_scope<reserved::cuda_kernel_scope<stream_ctx, false, Deps...>,
                                   reserved::cuda_kernel_scope<graph_ctx, false, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.cuda_kernel(e_place, deps...));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API auto cuda_kernel_chain(task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    // true : we expect a vector of cuda kernel descriptors in the lambda function return type
    using result_t = unified_scope<reserved::cuda_kernel_scope<stream_ctx, true, Deps...>,
                                   reserved::cuda_kernel_scope<graph_ctx, true, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.cuda_kernel_chain(deps...));
    };
  }

  template <typename... Deps>
  _CCCL_HOST_API auto cuda_kernel_chain(exec_place e_place, task_dep<Deps>... deps)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    // true : we expect a vector of cuda kernel descriptors in the lambda function return type
    using result_t = unified_scope<reserved::cuda_kernel_scope<stream_ctx, true, Deps...>,
                                   reserved::cuda_kernel_scope<graph_ctx, true, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(self.cuda_kernel_chain(e_place, deps...));
    };
  }

#if !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()
  template <typename thread_hierarchy_spec_t, typename... Deps>
  _CCCL_HOST_API auto launch(thread_hierarchy_spec_t spec, exec_place e_place, task_dep<Deps>... deps)
  {
    using result_t = unified_scope<reserved::launch_scope<stream_ctx, thread_hierarchy_spec_t, Deps...>,
                                   reserved::launch_scope<graph_ctx, thread_hierarchy_spec_t, Deps...>>;
    return payload->*[&](auto& self) {
      return result_t(
        self.launch(::cuda::experimental::stf::mv(spec), ::cuda::experimental::stf::mv(e_place), deps...));
    };
  }

  // /* Default execution policy, explicit place */
  // default depth to avoid breaking all codes (XXX temporary)
  template <typename... Deps>
  _CCCL_HOST_API auto launch(exec_place e_place, task_dep<Deps>... deps)
  {
    return launch(::cuda::experimental::stf::par(::cuda::experimental::stf::par()),
                  ::cuda::experimental::stf::mv(e_place),
                  deps...);
  }

  // /* Default execution policy, on automatically selected device */
  template <typename... Deps>
  _CCCL_HOST_API auto launch(task_dep<Deps>... deps)
  {
    return launch(default_exec_place(), ::cuda::experimental::stf::mv(deps)...);
  }

  template <auto... spec, typename... Deps>
  _CCCL_HOST_API auto launch(thread_hierarchy_spec<spec...> ths, task_dep<Deps>... deps)
  {
    return launch(::cuda::experimental::stf::mv(ths), default_exec_place(), ::cuda::experimental::stf::mv(deps)...);
  }
#endif // !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()

  _CCCL_HOST_API auto repeat(size_t count)
  {
    using result_t = unified_scope<reserved::repeat_scope<stream_ctx>, reserved::repeat_scope<graph_ctx>>;
    return payload->*[&](auto& self) {
      return result_t(self.repeat(count));
    };
  }

  _CCCL_HOST_API auto repeat(::std::function<bool()> condition)
  {
    using result_t = unified_scope<reserved::repeat_scope<stream_ctx>, reserved::repeat_scope<graph_ctx>>;
    return payload->*[&](auto& self) {
      return result_t(self.repeat(::cuda::experimental::stf::mv(condition)));
    };
  }

  _CCCL_HOST_API cudaStream_t fence()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.fence();
    };
  }

  _CCCL_HOST_API void finalize()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[](auto& self) {
      self.finalize();
    };
  }

  //! Add a resource to be managed by this context
  _CCCL_HOST_API void add_resource(::std::shared_ptr<ctx_resource> resource)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&resource](auto& self) {
      self.add_resource(::cuda::experimental::stf::mv(resource));
    };
  }

  //! Release context resources using the provided stream.
  //! Normally called automatically during finalize(); when using finalize_as_graph()
  //! for replayable graphs, call once the graph will no longer be used.
  _CCCL_HOST_API void release_resources(cudaStream_t stream)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[stream](auto& self) {
      self.release_resources(stream);
    };
  }

  //! Whether this context may hold resources whose release must wait for its work to complete
  _CCCL_HOST_API bool allows_blocking_resources() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](auto& self) {
      return self.allows_blocking_resources();
    };
  }

  //! Declare that the blocking resources of this context are exported to another context
  _CCCL_HOST_API void forward_blocking_resources(bool allowed_by_receiver)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[allowed_by_receiver](auto& self) {
      self.forward_blocking_resources(allowed_by_receiver);
    };
  }

  //! Take the blocking resources of \p other (e.g. a scope that must not block) and merge them
  //! into this context; the other resources stay in \p other.
  _CCCL_HOST_API void import_blocking_resources_from(context& other)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    auto blocking = other.payload->*[](auto& self) {
      return self.export_blocking_resources();
    };
    import_resources(::cuda::std::move(blocking));
  }

  //! Take all resources from \p other (e.g. a nested context) and merge them into this context.
  //! \p other will have no resources after this call.
  _CCCL_HOST_API void import_resources_from(context& other)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    import_resources(other.export_resources());
  }

private:
  _CCCL_HOST_API ctx_resource_set export_resources()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](auto& self) {
      return self.export_resources();
    };
  }

  _CCCL_HOST_API void import_resources(ctx_resource_set&& other)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&other](auto& self) {
      self.import_resources(::cuda::std::move(other));
    };
  }

public:
  _CCCL_HOST_API void submit()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[](auto& self) {
      self.submit();
    };
  }

  _CCCL_HOST_API void set_allocator(block_allocator_untyped custom_allocator)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&](auto& self) {
      self.set_allocator(::cuda::experimental::stf::mv(custom_allocator));
    };
  }

  //! Allocate `size` bytes on `where` through one of the context's allocators
  //! (see `backend_ctx_untyped::allocate`)
  _CCCL_HOST_API void* allocate(
    size_t size, bool cached = false, const data_place& where = ::cuda::experimental::stf::data_place::current_device())
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.allocate(size, cached, where);
    };
  }

  //! Return a block obtained from `allocate()` (see `backend_ctx_untyped::deallocate`)
  _CCCL_HOST_API void deallocate(
    void* ptr,
    size_t size,
    bool cached             = false,
    const data_place& where = ::cuda::experimental::stf::data_place::current_device())
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&](auto& self) {
      self.deallocate(ptr, size, cached, where);
    };
  }

  _CCCL_HOST_API void attach_allocator(block_allocator_untyped custom_allocator)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&](auto& self) {
      self.attach_allocator(::cuda::experimental::stf::mv(custom_allocator));
    };
  }

  _CCCL_HOST_API void update_uncached_allocator(block_allocator_untyped custom)
  {
    payload->*[&](auto& self) {
      self.update_uncached_allocator(::cuda::experimental::stf::mv(custom));
    };
  }

  _CCCL_HOST_API void change_stage()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[](auto& self) {
      self.change_stage();
    };
  }

  _CCCL_HOST_API ::std::shared_ptr<reserved::per_ctx_dot> get_dot()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](auto& self) {
      return self.get_dot();
    };
  }

  // Forwards to the active backend. For a token (logical_data<void_interface>)
  // the backend wait() returns void and only blocks on the token's
  // dependencies, so `auto` deduces void here as well.
  template <typename T>
  _CCCL_HOST_API auto wait(::cuda::experimental::stf::logical_data<T>& ldata)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&ldata](auto& self) {
      return self.wait(ldata);
    };
  }

  template <typename parent_ctx_t>
  _CCCL_HOST_API void set_parent_ctx(parent_ctx_t& parent_ctx)
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    ::cuda::experimental::stf::reserved::per_ctx_dot::set_parent_ctx(parent_ctx.get_dot(), get_dot());
    payload->*[&](auto& self) {
      self.set_parent_ctx(parent_ctx.get_dot());
    };
  }

  _CCCL_HOST_API void enable_logical_data_stats()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    payload->*[&](auto& self) {
      self.enable_logical_data_stats();
    };
  }

  /**
   * @brief RAII-style description of a new section in the DOT file identified by its symbol
   */
  _CCCL_HOST_API auto dot_section(::std::string symbol) const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.dot_section(::cuda::experimental::stf::mv(symbol));
    };
  }

  /* Indicates whether the underlying context is a graph context, so that we
   * may specialize code to deal with the specific constraints of CUDA graphs. */
  _CCCL_HOST_API bool is_graph_ctx() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[&](auto& self) {
      return self.is_graph_ctx();
    };
  }

  _CCCL_HOST_API async_resources_handle& async_resources() const
  {
    // if (payload.index() == 0) {
    //     return ::cuda::std::get<0>(payload).async_resources();
    // }
    // EXPECT(payload.index() == 1, "Uninitialized context.");
    // return ::cuda::std::get<1>(payload).async_resources();
    return payload->*[&](auto& self) -> async_resources_handle& {
      return self.async_resources();
    };
  }

  // Shortcuts to manipulate the current affinity stored in the async_resources_handle of the ctx
  _CCCL_HOST_API void push_affinity(::std::vector<::std::shared_ptr<exec_place>> p) const
  {
    async_resources().push_affinity(::cuda::experimental::stf::mv(p));
  }
  _CCCL_HOST_API void push_affinity(::std::shared_ptr<exec_place> p) const
  {
    async_resources().push_affinity(::cuda::experimental::stf::mv(p));
  }
  _CCCL_HOST_API void pop_affinity() const
  {
    async_resources().pop_affinity();
  }
  _CCCL_HOST_API const ::std::vector<::std::shared_ptr<exec_place>>& current_affinity() const
  {
    return async_resources().current_affinity();
  }
  _CCCL_HOST_API const exec_place& current_exec_place() const
  {
    _CCCL_ASSERT(!current_affinity().empty(), "current_exec_place no affinity set");
    return *(current_affinity()[0]);
  }

  _CCCL_HOST_API bool has_affinity() const
  {
    return async_resources().has_affinity();
  }

  /**
   * @brief Determines the default execution place for a given context, which
   * corresponds to the execution place when no place is provided.
   *
   * @return execution place used by constructs where the place is implicit.
   *
   * By default, we select the current device, unless an affinity was set in the
   * context, in which case we take the first execution place in the current
   * places.
   */
  _CCCL_HOST_API exec_place default_exec_place() const
  {
    return has_affinity() ? current_exec_place() : ::cuda::experimental::stf::exec_place::current_device();
  }

  _CCCL_HOST_API graph_ctx to_graph_ctx() const
  {
    // Check if payload holds graph_ctx (index == 1)
    if (auto ctx = ::cuda::std::get_if<graph_ctx>(&payload))
    {
      return *ctx;
    }
    _CCCL_THROW_STD(runtime_error, "Payload does not hold graph_ctx");
  }

  /**
   * @brief Get a CUDA stream from the stream pool associated to the context
   *
   * This helper is intended to avoid creating CUDA streams manually. Using
   * this stream after the context has been finalized is an undefined
   * behaviour.
   */
  _CCCL_HOST_API cudaStream_t pick_stream()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](auto& self) {
      return self.pick_stream();
    };
  }

  /**
   * @brief Get a reference to the underlying untyped backend context
   *
   * @return Reference to the backend_ctx_untyped base class from the variant payload
   */
  _CCCL_HOST_API backend_ctx_untyped& get_backend()
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](auto& ctx) -> backend_ctx_untyped& {
      return static_cast<backend_ctx_untyped&>(ctx);
    };
  }

  _CCCL_HOST_API const backend_ctx_untyped& get_backend() const
  {
    _CCCL_ASSERT(payload.index() != ::cuda::std::variant_npos, "Context is not initialized");
    return payload->*[](const auto& ctx) -> const backend_ctx_untyped& {
      return static_cast<const backend_ctx_untyped&>(ctx);
    };
  }

  ::cuda::std::variant<stream_ctx, graph_ctx> payload;
};

#ifdef UNITTESTED_FILE
UNITTEST("context")
{
  context ctx;
  ctx.fence();
  ctx.submit();
  ctx.finalize();
};

UNITTEST("context from existing contexts")
{
  const stream_ctx ctx;
  context unified_ctx = ctx;
  unified_ctx.finalize();
};

UNITTEST("context to make generic code")
{
  auto f = [](context ctx) {
    ctx.fence();
  };

  stream_ctx ctx1;
  f(ctx1);
  ctx1.finalize();

  graph_ctx ctx2;
  f(ctx2);
  ctx2.finalize();
};

UNITTEST("context to make select backend at runtime")
{
  const bool test = true;
  context ctx     = test ? context(graph_ctx()) : context(stream_ctx());
  ctx.finalize();
};

UNITTEST("context to make select backend at runtime (2)")
{
  // stream_ctx by default
  context ctx;
  const bool test = true;
  if (test)
  {
    ctx = graph_ctx();
  }
  ctx.finalize();
};

UNITTEST("context is_graph_ctx")
{
  context ctx;
  EXPECT(!ctx.is_graph_ctx());
  ctx.finalize();

  context ctx2 = graph_ctx();
  EXPECT(ctx2.is_graph_ctx());
  ctx2.finalize();
};

namespace reserved
{
//! Test-only resource that records, via the flag it is given, that the context released it.
//! Shared by the context-resource unit tests below. Kept out of the enclosing namespace since
//! it exists only for those tests.
struct dummy_released_resource : ctx_resource
{
  bool* released_ = nullptr;
  _CCCL_HOST_API explicit dummy_released_resource(bool* released)
      : released_(released)
  {}
  _CCCL_HOST_API bool can_release_in_callback() const noexcept override
  {
    return true;
  }
  _CCCL_HOST_API void release_in_callback() noexcept override
  {
    if (released_)
    {
      *released_ = true;
    }
  }
};
} // end namespace reserved

UNITTEST("context resources released on finalize")
{
  bool released = false;
  context ctx;
  ctx.add_resource(::std::make_shared<reserved::dummy_released_resource>(&released));
  // This is a blocking call, resources should have been released when it returns
  ctx.finalize();
  EXPECT(released);
};

UNITTEST("context resources released on finalize non blocking")
{
  const cudaStream_t stream = ::cuda::experimental::stf::cuda_try<cudaStreamCreate>();
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaStreamDestroy>(stream);
  };

  bool released = false;
  context ctx(stream, async_resources_handle());
  ctx.add_resource(::std::make_shared<reserved::dummy_released_resource>(&released));
  ctx.finalize(); // non-blocking: context was created with user stream
  EXPECT(!released); // not yet, callback not run
  ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(stream);
  EXPECT(released);
};

UNITTEST("context import_resources_from")
{
  bool released = false;
  context child_ctx;
  child_ctx.add_resource(::std::make_shared<reserved::dummy_released_resource>(&released));
  context parent_ctx;
  parent_ctx.import_resources_from(child_ctx);
  // This is a blocking call, resources should have been released when it returns
  parent_ctx.finalize();
  EXPECT(released);
};

UNITTEST("context graph and stage")
{
  // stream_ctx: graph() is nullptr, stage() is size_t(-1)
  context ctx;
  EXPECT(ctx.graph() == nullptr);
  ctx.finalize();

  // graph_ctx: graph() and stage() delegate to backend
  context ctx2 = graph_ctx();
  ctx2.logical_data(1); // ensure context has been used so graph may be created
  EXPECT(ctx2.graph() != nullptr);
  ctx2.finalize();
};

UNITTEST("context with arguments")
{
  const cudaStream_t stream = ::cuda::experimental::stf::cuda_try<cudaStreamCreate>();
  SCOPE(exit)
  {
    ::cuda::experimental::stf::cuda_safe_call<cudaStreamDestroy>(stream);
  };

  const async_resources_handle h;

  context ctx(h);
  ctx.finalize();

  context ctx2(stream, h);
  ctx2.finalize();

  context ctx3 = graph_ctx(h);
  ctx3.finalize();

  context ctx4 = graph_ctx(stream, h);
  ctx4.finalize();
};

#  if !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()
namespace reserved
{
_CCCL_HOST_API inline void unit_test_context_pfor_integral()
{
  context ctx;
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));

  // Directly use 64 as a shape here
  ctx.parallel_for(64, lA.write())->*[] _CCCL_DEVICE(size_t i, slice<size_t> A) {
    A(i) = 2 * i;
  };
  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 2 * i);
    }
  };
  ctx.finalize();
}

UNITTEST("context parallel_for integral shape")
{
  ::cuda::experimental::stf::reserved::unit_test_context_pfor_integral();
};

_CCCL_HOST_API inline void unit_test_context_pfor()
{
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.parallel_for(lA.shape(), lA.write())->*[] _CCCL_DEVICE(size_t i, slice<size_t> A) {
    A(i) = 2 * i;
  };
  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 2 * i);
    }
  };
}

UNITTEST("context parallel_for")
{
  ::cuda::experimental::stf::reserved::unit_test_context_pfor();
};

template <bool use_graph, bool use_con>
_CCCL_HOST_API inline void unit_test_context_launch()
{
  context ctx;
  if constexpr (use_graph)
  {
    ctx = graph_ctx();
  }

  /* Statically decide the type of the spec (to avoid duplicating code) */
  auto spec = []() {
    if constexpr (use_con)
    {
      return ::cuda::experimental::stf::con();
    }
    else
    {
      return ::cuda::experimental::stf::par();
    }
  }();

  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.launch(spec, lA.write())->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
    for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
    {
      A(i) = 2 * i;
    }
  };
  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 2 * i);
    }
  };
}

UNITTEST("context launch")
{
  // par() (normal launch)
  ::cuda::experimental::stf::reserved::unit_test_context_launch<false, false>();
  ::cuda::experimental::stf::reserved::unit_test_context_launch<true, false>();

  // con() cooperative kernel
  ::cuda::experimental::stf::reserved::unit_test_context_launch<false, true>();
  ::cuda::experimental::stf::reserved::unit_test_context_launch<true, true>();
};

/* Do not provide an exec_place, but put a spec */
_CCCL_HOST_API inline void unit_test_context_launch_spec_noplace()
{
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.launch(::cuda::experimental::stf::par(), lA.write())->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
    for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
    {
      A(i) = 2 * i;
    }
  };
  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 2 * i);
    }
  };
}

UNITTEST("context launch spec noplace")
{
  ::cuda::experimental::stf::reserved::unit_test_context_launch_spec_noplace();
};

_CCCL_HOST_API inline void unit_test_context_launch_generic()
{
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.host_launch(lA.write())->*[](slice<size_t> A) {
    for (auto i : ::cuda::experimental::stf::shape(A))
    {
      A(i) = 2 * i;
    }
  };

  exec_place where2 = ::cuda::experimental::stf::exec_place::current_device();
  // This will not compile because launch implementation will try to generate a CUDA kernel from that non device
  // lambda
  ctx.launch(where2, lA.rw())->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
    for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
    {
      A(i) = 2 * A(i);
    }
  };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 4 * i);
    }
  };
}

UNITTEST("context launch test generic")
{
  ::cuda::experimental::stf::reserved::unit_test_context_launch_generic();
};

_CCCL_HOST_API inline void unit_test_context_launch_exec_places()
{
  // OK with this
  // stream_ctx ctx;

  // does not compile with context
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.host_launch(lA.write())->*[](slice<size_t> A) {
    for (auto i : ::cuda::experimental::stf::shape(A))
    {
      A(i) = 2 * i;
    }
  };

  ctx.launch(::cuda::experimental::stf::exec_place::current_device(), lA.rw())
      ->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
            for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
            {
              A(i) = 2 * A(i);
            }
          };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 4 * i);
    }
  };
}

UNITTEST("context launch specific exec places")
{
  ::cuda::experimental::stf::reserved::unit_test_context_launch_exec_places();
};

_CCCL_HOST_API inline void unit_test_context_launch_sync()
{
  // OK with this (workaround)
  stream_ctx ctx;

  // does not compile with context
  // context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));

  auto spec = ::cuda::experimental::stf::con<1024>();
  ctx.host_launch(lA.write())->*[](slice<size_t> A) {
    for (auto i : ::cuda::experimental::stf::shape(A))
    {
      A(i) = 2 * i;
    }
  };

  ctx.launch(spec, ::cuda::experimental::stf::exec_place::current_device(), lA.rw())
      ->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
            for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
            {
              A(i) = 2 * A(i);
            }

            th.sync();
          };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 4 * i);
    }
  };
}

UNITTEST("context launch sync")
{
  ::cuda::experimental::stf::reserved::unit_test_context_launch_sync();
};

_CCCL_HOST_API inline void unit_test_context_repeat()
{
  context ctx;

  constexpr size_t K = 10;

  // does not compile with context
  // context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));

  ctx.launch(lA.write())->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
    for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
    {
      A(i) = i;
    }
  };

  // Repeat K times : A(i) = 2 * A(i)
  ctx.repeat(K)->*[&](context repeat_ctx, size_t) {
    repeat_ctx.launch(lA.rw())->*[] _CCCL_DEVICE(auto th, slice<size_t> sA) {
      for (auto i : th.apply_partition(::cuda::experimental::stf::shape(sA)))
      {
        sA(i) = 2 * sA(i);
      }
    };
  };

  // Check that we have A(i) = 2^K * i
  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == (1 << K) * i);
    }
  };
}

UNITTEST("context repeat")
{
  ::cuda::experimental::stf::reserved::unit_test_context_repeat();
};

template <typename spec_t>
_CCCL_HOST_API inline void unit_test_context_launch_implicit_widths(spec_t spec)
{
  // OK with this (workaround)
  stream_ctx ctx;

  // does not compile with context
  // context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));

  ctx.host_launch(lA.write())->*[](slice<size_t> A) {
    for (auto i : ::cuda::experimental::stf::shape(A))
    {
      A(i) = 2 * i;
    }
  };

  ctx.launch(spec, ::cuda::experimental::stf::exec_place::current_device(), lA.rw())
      ->*[] _CCCL_DEVICE(auto th, slice<size_t> A) {
            for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A)))
            {
              A(i) = 2 * A(i);
            }
          };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 64; i++)
    {
      EXPECT(A(i) == 4 * i);
    }
  };
}

UNITTEST("context launch implicit widths")
{
  ::cuda::experimental::stf::reserved::unit_test_context_launch_implicit_widths(::cuda::experimental::stf::par());
  ::cuda::experimental::stf::reserved::unit_test_context_launch_implicit_widths(
    ::cuda::experimental::stf::par(::cuda::experimental::stf::par()));
};

// make sure we have the different interfaces to declare logical_data
UNITTEST("context logical_data")
{
  context ctx;
  // shape of 32 double
  auto lA = ctx.logical_data<double>(32);
  auto lB = ctx.logical_data<double>(32, 128);
  int array[128];
  auto lC = ctx.logical_data(array);
  int array2[128];
  auto lD = ctx.logical_data(&array2[0], 128);
  ctx.finalize();
};

UNITTEST("context task")
{
  // stream_ctx ctx;
  context ctx;
  int a = 42;

  auto la = ctx.logical_data(&a, 1);

  auto lb = ctx.logical_data(la.shape());

  ctx.task(la.read(), lb.write())->*[](auto s, auto sa, auto sb) {
    // cudaMemcpyAsync is overloaded in CTK 13.3, so the introspected `cuda_try<fun>` form cannot name it
    ::cuda::experimental::stf::cuda_try(::cudaMemcpyAsync(&sb(0), &sa(0), sizeof(int), cudaMemcpyDeviceToDevice, s));
  };

  ctx.finalize();
};

_CCCL_HOST_API inline void unit_test_recursive_apply()
{
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };

  /* 2 level spec */
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(1280));

  /* This creates a spec with 2 levels, and applies a partitionner defined as
   * the composition of blocked() in the first level, and cyclic() in the second
   * level */
  auto spec = ::cuda::experimental::stf::par<8>(::cuda::experimental::stf::par<16>());
  ctx.launch(spec, ::cuda::experimental::stf::exec_place::current_device(), lA.write())
      ->*[]
    _CCCL_DEVICE(auto th, slice<size_t> A) {
      for (auto i :
           th.apply_partition(::cuda::experimental::stf::shape(A), ::std::tuple<blocked_partition, cyclic_partition>()))
      {
        A(i) = 2 * i + 7;
      }
    };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 1280; i++)
    {
      EXPECT(A(i) == (2 * i) + 7);
    }
  };

  /* 3 level spec */
  auto lB = ctx.logical_data(shape_of<slice<size_t>>(1280));

  auto spec3 = ::cuda::experimental::stf::par(::cuda::experimental::stf::par<8>(::cuda::experimental::stf::par<16>()));
  ctx.launch(spec3, ::cuda::experimental::stf::exec_place::current_device(), lB.write())
      ->*[] _CCCL_DEVICE(auto th, slice<size_t> B) {
            for (auto i : th.apply_partition(::cuda::experimental::stf::shape(B),
                                             ::std::tuple<blocked_partition, blocked_partition, cyclic_partition>()))
            {
              B(i) = 2 * i + 7;
            }
          };

  ctx.host_launch(lB.read())->*[](auto B) {
    for (size_t i = 0; i < 1280; i++)
    {
      EXPECT(B(i) == (2 * i) + 7);
    }
  };
}

UNITTEST("launch recursive apply")
{
  ::cuda::experimental::stf::reserved::unit_test_recursive_apply();
};

UNITTEST("logical data slice const")
{
  context ctx;
  double A[128];
  slice<const double> cA = ::cuda::experimental::stf::make_slice((const double*) &A[0], 128);
  auto lA                = ctx.logical_data(cA);
  ctx.task(lA.read())->*[](cudaStream_t, auto sA) {
    static_assert(::cuda::std::is_same_v<decltype(sA), slice<const double>>);
  };
  ctx.finalize();
};

_CCCL_HOST_API inline void unit_test_partitioner_product()
{
  context ctx;
  SCOPE(exit)
  {
    ctx.finalize();
  };

  // Define the combination of partitioners as a product of partitioners
  auto p = ::std::tuple<blocked_partition, cyclic_partition>();

  auto lA = ctx.logical_data(shape_of<slice<size_t>>(1280));

  /* This creates a spec with 2 levels, and applies a partitionner defined as
   * the composition of blocked() in the first level, and cyclic() in the second
   * level */
  auto spec = ::cuda::experimental::stf::par<8>(::cuda::experimental::stf::par<16>());

  ctx.launch(spec, ::cuda::experimental::stf::exec_place::current_device(), lA.write())
      ->*[=] _CCCL_DEVICE(auto th, slice<size_t> A) {
            for (auto i : th.apply_partition(::cuda::experimental::stf::shape(A), p))
            {
              A(i) = 2 * i + 7;
            }
          };

  ctx.host_launch(lA.read())->*[](auto A) {
    for (size_t i = 0; i < 1280; i++)
    {
      EXPECT(A(i) == (2 * i) + 7);
    }
  };
}

UNITTEST("unit_test_partitioner_product")
{
  ::cuda::experimental::stf::reserved::unit_test_partitioner_product();
};
} // namespace reserved
#  endif // !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()

UNITTEST("make_tuple_indexwise")
{
  auto t1 = ::cuda::experimental::stf::make_tuple_indexwise<3>([&](auto i) {
    if constexpr (i == 2)
    {
      return ::std::ignore;
    }
    else
    {
      return int(i);
    }
  });
  static_assert(::cuda::std::is_same_v<decltype(t1), ::std::tuple<int, int>>);
  EXPECT(t1 == ::std::tuple(0, 1));

  auto t2 = ::cuda::experimental::stf::make_tuple_indexwise<3>([&](auto i) {
    if constexpr (i == 1)
    {
      return ::std::ignore;
    }
    else
    {
      return int(i);
    }
  });
  static_assert(::cuda::std::is_same_v<decltype(t2), ::std::tuple<int, int>>);
  EXPECT(t2 == ::std::tuple(0, 2));
};

UNITTEST("cuda stream place")
{
  const cudaStream_t user_stream = ::cuda::experimental::stf::cuda_try<cudaStreamCreate>();

  context ctx;

  int A[1024];
  int B[1024];
  auto lA = ctx.logical_data(A);
  auto lB = ctx.logical_data(B);

  // Make sure that a task using exec_place::cuda_stream(user_stream) does run with user_stream
  ctx.task(::cuda::experimental::stf::exec_place::cuda_stream(user_stream), lA.write(), lB.write())
      ->*[=](cudaStream_t stream, auto, auto) {
            EXPECT(stream == user_stream);
          };

  ctx.finalize();
};

UNITTEST("cuda stream place multi-gpu")
{
  // Create a CUDA stream in a different device (if available)
  const int ndevices = ::cuda::experimental::stf::cuda_try<cudaGetDeviceCount>();
  // use the last device
  const int target_dev_id = ndevices - 1;

  ::cuda::experimental::stf::cuda_try<cudaSetDevice>(target_dev_id);
  const cudaStream_t user_stream = ::cuda::experimental::stf::cuda_try<cudaStreamCreate>();
  ::cuda::experimental::stf::cuda_try<cudaSetDevice>(0);

  context ctx;

  int A[1024];
  int B[1024];
  auto lA = ctx.logical_data(A);
  auto lB = ctx.logical_data(B);

  // Make sure that a task using exec_place::cuda_stream(user_stream) does run with user_stream
  ctx.task(::cuda::experimental::stf::exec_place::cuda_stream(user_stream), lA.write(), lB.write())
      ->*[=](cudaStream_t stream, auto, auto) {
            EXPECT(stream == user_stream);
            EXPECT(target_dev_id == ::cuda::experimental::stf::cuda_try<cudaGetDevice>());
          };

  // Make sure we restored the device
  EXPECT(0 == ::cuda::experimental::stf::cuda_try<cudaGetDevice>());

  ctx.finalize();
};

// Ensure we can skip tokens
UNITTEST("token elision")
{
  context ctx;

  int buf[1024];

  auto lA = ctx.token();
  auto lB = ctx.token();
  auto lC = ctx.logical_data(buf);

  // with all arguments
  ctx.task(lA.read(), lB.read(), lC.write())->*[](cudaStream_t, slice<int>) {};

  // with argument elision
  ctx.task(lA.read(), lB.read(), lC.write())->*[](cudaStream_t, slice<int>) {};

  // with all arguments
  ctx.host_launch(lA.read(), lB.read(), lC.write())->*[](slice<int>) {};

  // with argument elision
  ctx.host_launch(lA.read(), lB.read(), lC.write())->*[](slice<int>) {};

  ctx.finalize();
};

// Use the token type shorthand
UNITTEST("token vector")
{
  context ctx;

  ::std::vector<token> tokens(4);

  for (size_t i = 0; i < 4; i++)
  {
    tokens[i] = ctx.token();
  }

  ctx.task(tokens[0].write())->*[](cudaStream_t) {};
  ctx.task(tokens[0].read(), tokens[1].write())->*[](cudaStream_t) {};
  ctx.task(tokens[0].read(), tokens[2].write())->*[](cudaStream_t) {};
  ctx.task(tokens[1].read(), tokens[2].read(), tokens[3].write())->*[](cudaStream_t) {};

  ctx.finalize();
};

// Blocking wait on a token returns void and only synchronizes the host
UNITTEST("wait on token")
{
  context ctx;

  auto tok = ctx.token();
  ctx.task(tok.write())->*[](cudaStream_t) {};

  static_assert(::cuda::std::is_void_v<decltype(ctx.wait(tok))>, "wait(token) must return void");
  ctx.wait(tok);

  ctx.finalize();
};

UNITTEST("get_stream")
{
  context ctx;

  auto token = ctx.token();
  EXPECT(token.is_void_interface());
  auto t = ctx.task(token.write());
  t.start();
  cudaStream_t s = t.get_stream();
  EXPECT(s != nullptr);
#  if _CCCL_CUDA_COMPILATION()
  // The stream of the task can be used to submit work
  ::cuda::experimental::stf::reserved::dummy<<<1, 1, 0, s>>>();
#  endif // _CCCL_CUDA_COMPILATION()
  t.end();
  ctx.finalize();
};

UNITTEST("get_stream graph")
{
  graph_ctx ctx;

  auto token = ctx.token();

  auto t = ctx.task(token.write());
  t.start();
  cudaStream_t s = t.get_stream();
  // We are not capturing so there is no stream associated
  EXPECT(s == nullptr);
  ::std::ignore = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(t.get_graph(), nullptr, 0);
  t.end();

  auto t2 = ctx.task(token.rw());
  t2.enable_capture();
  t2.start();
  cudaStream_t s2 = t2.get_stream();
  // We are capturing so the stream used for capture is associated to the task
  EXPECT(s2 != nullptr);
  t2.end();

  ctx.finalize();
};

UNITTEST("move logical_data_untyped")
{
  // A class that owns a logical data handle
  struct holder
  {
    logical_data_untyped h;
  };

  auto run = [](auto ctx) {
    const int N = 16;
    double X[N] = {};
    double Y[N] = {};
    double Z[N] = {};

    // Move a handle directly
    logical_data_untyped h1 = ctx.logical_data(X);
    const int id1           = h1.get_unique_id();
    const logical_data_untyped h2(::cuda::experimental::stf::mv(h1));
    EXPECT(h2.is_initialized());
    EXPECT(h2.get_unique_id() == id1);
    EXPECT(!h1.is_initialized()); // NOLINT(bugprone-use-after-move)

    // The move still works when the context holds several handles
    logical_data_untyped h3 = ctx.logical_data(Y);
    const int id3           = h3.get_unique_id();
    const logical_data_untyped h4(::cuda::experimental::stf::mv(h3));
    EXPECT(h4.get_unique_id() == id3);
    EXPECT(h4.get_unique_id() != h2.get_unique_id());

    // A class that contains a handle is movable
    holder a{ctx.logical_data(&Z[0], N)};
    const int ida  = a.h.get_unique_id();
    const holder b = ::cuda::experimental::stf::mv(a);
    EXPECT(b.h.get_unique_id() == ida);

    ctx.finalize();
  };

  run(stream_ctx{});
  run(graph_ctx{});
  run(context{});
};

UNITTEST("get_stream graph through a generic context")
{
  context ctx = graph_ctx();

  auto token = ctx.token();

  auto t = ctx.task(token.write());
  t.start();
  cudaStream_t s = t.get_stream();
  // We are not capturing so there is no stream associated
  EXPECT(s == nullptr);
  t.end();

  auto t2 = ctx.task(token.rw());
  t2.enable_capture();
  t2.start();
  cudaStream_t s2 = t2.get_stream();
  // We are capturing so the stream used for capture is associated to the task
  EXPECT(s2 != nullptr);
  t2.end();

  ctx.finalize();
};

#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf
