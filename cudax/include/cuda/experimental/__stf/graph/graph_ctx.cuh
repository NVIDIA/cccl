//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Implements the graph_ctx backend that executes tasks using the CUDA graph API
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/cassert>

#include <cuda/experimental/__places/partitions/blocked_partition.cuh> // for unit test!
#include <cuda/experimental/__stf/allocators/block_allocator.cuh>
#include <cuda/experimental/__stf/graph/graph_task.cuh>
#include <cuda/experimental/__stf/graph/interfaces/slice.cuh>
#include <cuda/experimental/__stf/graph/interfaces/void_interface.cuh>
#include <cuda/experimental/__stf/graph/internal/event_types.cuh>
#include <cuda/experimental/__stf/internal/acquire_release.cuh> // IWYU pragma: keep
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/async_resources_handle.cuh>
#include <cuda/experimental/__stf/internal/backend_allocator_setup.cuh>
#include <cuda/experimental/__stf/internal/backend_ctx.cuh>
#include <cuda/experimental/__stf/internal/cuda_kernel_scope.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/executable_graph_cache.cuh>
#include <cuda/experimental/__stf/internal/host_launch_scope.cuh>
#include <cuda/experimental/__stf/internal/launch.cuh>
#include <cuda/experimental/__stf/internal/parallel_for_scope.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/internal/task_dep.cuh>
#include <cuda/experimental/__stf/internal/void_interface.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <cuda.h>

#ifdef UNITTESTED_FILE
#  include <cuda/experimental/__stf/internal/data_interface.cuh>
#  include <cuda/experimental/__stf/internal/execution_policy.cuh>
#  include <cuda/experimental/__stf/internal/slice.cuh>
#  include <cuda/experimental/__stf/utility/memory.cuh>

#  include <cmath>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
/**
 * @brief Uncached allocator (used as a base for other allocators)
 *
 * Any allocation/deallocation results in an actual underlying CUDA API call
 * (e.g. `cudaGraphAddMemAllocNode`). This allocator should generally not be used
 * directly, but used within an allocator with a more advanced strategy
 * (caching, heap allocation, ...)
 *
 * @note This allocator does not lock the context graph itself. Allocation and
 * deallocation from graph tasks happen while the caller holds `graph_mutex`;
 * any new caller that mutates the graph must preserve that invariant.
 */
class uncached_graph_allocator : public block_allocator_interface
{
public:
  _CCCL_HIDE_FROM_ABI uncached_graph_allocator() = default;

  _CCCL_HOST_API void*
  allocate(backend_ctx_untyped& ctx, const data_place& memory_node, ::std::ptrdiff_t& s, event_list& prereqs) override
  {
    // This is not implemented yet
    EXPECT(!memory_node.is_composite(), "Composite data places are not implemented yet.");

    void* result = nullptr;

    const size_t graph_stage = ctx.stage();
    const cudaGraph_t graph  = ctx.graph();
    const ::std::vector<cudaGraphNode_t> nodes =
      ::cuda::experimental::stf::reserved::join_with_graph_nodes(ctx, prereqs, graph_stage);
    cudaGraphNode_t out = nullptr;

    if (memory_node.is_host())
    {
      ::cuda::experimental::stf::cuda_try(::cudaMallocHost(&result, s));
      // If adding the node throws, the buffer is released with that exception in flight: a failing
      // free leaks it and is reported, it cannot become a second exception.
      SCOPE(fail)
      {
        sump::notify->*[&] {
          ::cuda::experimental::stf::cuda_try<cudaFreeHost>(result);
        };
      };
      out = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(graph, nodes.data(), nodes.size());
    }
    else
    {
      if (::getenv("USE_CUDA_MALLOC"))
      {
        // Same order as the host branch: allocate first, then add the node, so a failure in
        // either step leaves neither an orphan node in the graph nor an unreachable buffer.
        ::cuda::experimental::stf::cuda_try(::cudaMalloc(&result, s));
        SCOPE(fail)
        {
          sump::notify->*[&] {
            ::cuda::experimental::stf::cuda_try<cudaFree>(result);
          };
        };
        out = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(graph, nodes.data(), nodes.size());
      }
      else
      {
        result = add_mem_alloc_node(memory_node, out, graph, s, nodes);
      }
      assert(s > 0);
    }

    ::cuda::experimental::stf::reserved::fork_from_graph_node(ctx, out, graph, graph_stage, prereqs, "alloc");
    return result;
  }

  _CCCL_HOST_API void deallocate(
    backend_ctx_untyped& ctx, const data_place& memory_node, event_list& prereqs, void* ptr, size_t /*sz*/) override
  {
    const cudaGraph_t graph  = ctx.graph();
    const size_t graph_stage = ctx.stage();
    cudaGraphNode_t out      = nullptr;
    const ::std::vector<cudaGraphNode_t> nodes =
      ::cuda::experimental::stf::reserved::join_with_graph_nodes(ctx, prereqs, graph_stage);
    if (memory_node.is_host())
    {
      // fprintf(stderr, "TODO deallocate host memory (graph_ctx)\n");
      out = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(graph, nodes.data(), nodes.size());
    }
    else
    {
      out = ::cuda::experimental::stf::cuda_try<cudaGraphAddMemFreeNode>(graph, nodes.data(), nodes.size(), ptr);
    }
    ::cuda::experimental::stf::reserved::fork_from_graph_node(ctx, out, graph, graph_stage, prereqs, "dealloc");
  }

  // Allocations are graph nodes: only work ordered after the node may use them.
  _CCCL_HOST_API bool allocation_is_stream_ordered(backend_ctx_untyped&) const override
  {
    return false;
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "uncached graph allocator";
  }

  // Nothing is done as all deallocation are done immediately
  _CCCL_HOST_API event_list deinit(backend_ctx_untyped& /* ctx */) override
  {
    return event_list();
  }

private:
  _CCCL_HOST_API void* add_mem_alloc_node(
    const data_place& memory_node,
    cudaGraphNode_t& out,
    cudaGraph_t graph,
    size_t s,
    const ::std::vector<cudaGraphNode_t>& input_nodes)
  {
    static const int ndevices = ::cuda::experimental::stf::cuda_try<cudaGetDeviceCount>();
    // We need to declare who may access this buffer
    ::std::vector<cudaMemAccessDesc> desc(ndevices);
    for (const int peer : ::cuda::experimental::stf::each(0, ndevices))
    {
      desc[peer].location.type = cudaMemLocationTypeDevice;
      desc[peer].location.id   = peer;
      desc[peer].flags         = cudaMemAccessFlagsProtReadWrite;
    }

    // Parameter structure for cudaGraphAddMemAllocNode - most values are
    // constants. This MUST be a local, not a function-local static: the driver
    // writes the resulting device pointer back into params.dptr (read below),
    // so a shared static would let two graph contexts allocating concurrently
    // read each other's dptr -> silent wrong-pointer/data corruption.
    cudaMemAllocNodeParams params{};
    params.poolProps.allocType               = cudaMemAllocationTypePinned;
    params.poolProps.handleTypes             = cudaMemHandleTypeNone;
    params.poolProps.location                = {.type = cudaMemLocationTypeDevice, .id = 0};
    params.poolProps.win32SecurityAttributes = nullptr;
#if _CCCL_CTK_AT_LEAST(12, 3)
    params.poolProps.maxSize = 0;
#endif // _CCCL_CTK_AT_LEAST(12, 3)
    params.accessDescs     = nullptr;
    params.accessDescCount = 0;
    params.bytesize        = 0;
    params.dptr            = nullptr;

    // Set only the variable parameters
    params.poolProps.location.id = ::cuda::experimental::stf::device_ordinal(memory_node);
    params.accessDescs           = desc.data();
    params.accessDescCount       = size_t(ndevices);
    params.bytesize              = s;

    out = ::cuda::experimental::stf::cuda_try<cudaGraphAddMemAllocNode>(
      graph, input_nodes.data(), input_nodes.size(), &params);

    return params.dptr;
  }
};

/**
 * @brief A graph context, which is a CUDA graph that we can automatically built using tasks.
 *
 * @par Caller-stream finalize semantics
 *
 * Default-constructed `graph_ctx` instances launch their CUDA graph on an
 * internal stream and block in `finalize()` until that stream drains.
 * Instances constructed with `graph_ctx(user_stream, handle)` (or the
 * matching explicit-graph constructor) instead launch every graph on the
 * caller-provided `user_stream`, set `blocking_finalize = false`, and make
 * `finalize()` non-blocking: the graph launch and the context's
 * resource-release callback are enqueued on `user_stream` and `finalize()`
 * returns without synchronizing it. The caller must therefore drive
 * `user_stream` to completion (e.g. via `cudaStreamSynchronize(user_stream)`)
 * before observing results on the host or destroying any shared
 * `async_resources_handle` that was passed to the context (which is
 * particularly relevant for graph contexts because the handle also owns the
 * executable-graph cache).
 */
class graph_ctx : public backend_ctx<graph_ctx>
{
  using backend_impl = backend_ctx<graph_ctx>::impl;

  class impl : public backend_impl
  {
  public:
    _CCCL_HOST_API impl(async_resources_handle _async_resources = async_resources_handle(nullptr))
        : backend_impl(::cuda::experimental::stf::mv(_async_resources))
        , _graph(shared_cuda_graph())
    {
      ::cuda::experimental::stf::reserved::backend_ctx_setup_allocators<impl, uncached_graph_allocator>(*this);
    }

    // Note that graph contexts with an explicit graph passed by the user cannot use stages
    _CCCL_HOST_API impl(cudaGraph_t g, async_resources_handle _async_resources = async_resources_handle(nullptr))
        : backend_impl(::cuda::experimental::stf::mv(_async_resources))
        , _graph(wrap_cuda_graph(g))
        , explicit_graph(true)
    {
      ::cuda::experimental::stf::reserved::backend_ctx_setup_allocators<impl, uncached_graph_allocator>(*this);
    }

    // Constructor with explicit graph, user stream, and async resources
    _CCCL_HOST_API impl(cudaGraph_t g,
                        cudaStream_t user_stream,
                        async_resources_handle _async_resources = async_resources_handle(nullptr))
        : backend_impl(::cuda::experimental::stf::mv(_async_resources))
        , submitted_stream(user_stream)
        , _graph(wrap_cuda_graph(g))
        , explicit_graph(true)
        , blocking_finalize(false)
    {
      ::cuda::experimental::stf::reserved::backend_ctx_setup_allocators<impl, uncached_graph_allocator>(*this);
    }

    _CCCL_HIDE_FROM_ABI ~impl() override = default;

    _CCCL_HOST_API ::std::string to_string() const override
    {
      return "graph backend context";
    }

    // Due to circular dependencies, we need to define it here, and not in backend_ctx_untyped
    _CCCL_HOST_API void update_uncached_allocator(block_allocator_untyped custom) override
    {
      ::cuda::experimental::stf::reserved::backend_ctx_update_uncached_allocator(
        *this, ::cuda::experimental::stf::mv(custom));
    }

    _CCCL_HOST_API cudaGraph_t graph() const override
    {
      assert(_graph.get());
      return *_graph;
    }

    _CCCL_HOST_API bool is_graph_ctx() const override
    {
      return true;
    }

    _CCCL_HOST_API executable_graph_cache_stat* graph_get_cache_stat() override
    {
      return &cache_stats;
    }

    _CCCL_HOST_API size_t stage() const override
    {
      return graph_stage;
    }

    // The completion of the CUDA graph implies the completion of all nodes in
    // the graph
    _CCCL_HOST_API bool track_dangling_events() const override
    {
      return false;
    }

    /* Store a vector of previously instantiated graphs, with the number of
     * nodes, number of edges, the executable graph, and the corresponding stage.
     * */
    ::std::vector<::std::tuple<size_t, size_t, ::std::shared_ptr<cudaGraphExec_t>, size_t>> previous_exec_graphs;
    cudaStream_t submitted_stream                 = nullptr; // stream used in submit
    ::std::shared_ptr<cudaGraphExec_t> exec_graph = nullptr;
    ::std::shared_ptr<cudaGraph_t> _graph         = nullptr;
    size_t graph_stage                            = 0;
    bool submitted                                = false; // did we submit ?
    mutable bool explicit_graph                   = false;

    // To protect _graph against concurrent modifications
    ::std::mutex graph_mutex;

    executable_graph_cache_stat cache_stats;

    /* By default, the finalize operation is blocking, unless user provided
     * a stream when creating the context */
    bool blocking_finalize = true;

    _CCCL_HOST_API bool finalize_is_blocking() const override
    {
      return blocking_finalize;
    }
  };

public:
  using task_type = graph_task<>;

  /**
   * @brief Definition for the underlying implementation of `data_interface<T>`
   *
   * @tparam T
   */
  template <typename T>
  using data_interface = typename graphed_interface_of<T>::type;

  /// @brief This type is copyable, assignable, and movable. However, copies have reference semantics.
  ///@{
  _CCCL_HOST_API graph_ctx(async_resources_handle handle = async_resources_handle(nullptr))
      : backend_ctx<graph_ctx>(::std::make_shared<impl>(::cuda::experimental::stf::mv(handle)))
  {}

  _CCCL_HOST_API graph_ctx(cudaStream_t user_stream, async_resources_handle handle = async_resources_handle(nullptr))
      : backend_ctx<graph_ctx>(::std::make_shared<impl>(::cuda::experimental::stf::mv(handle)))
  {
    auto& state = this->state();

    // Ensure that we use this stream to launch the graph(s)
    state.submitted_stream = user_stream;

    state.blocking_finalize = false;
  }

  /// @brief Constructor taking a user-provided graph. User code is not supposed to destroy the graph later.
  _CCCL_HOST_API graph_ctx(cudaGraph_t g, async_resources_handle handle = async_resources_handle(nullptr))
      : backend_ctx<graph_ctx>(::std::make_shared<impl>(g, ::cuda::experimental::stf::mv(handle)))
  {}

  /// @brief Constructor with explicit graph, support stream, and async resources
  _CCCL_HOST_API
  graph_ctx(cudaGraph_t g, cudaStream_t user_stream, async_resources_handle handle = async_resources_handle(nullptr))
      : backend_ctx<graph_ctx>(::std::make_shared<impl>(g, user_stream, ::cuda::experimental::stf::mv(handle)))
  {}
  ///@}

  using backend_ctx<graph_ctx>::task;

  /**
   * @brief Creates a typed task on the specified execution place
   */
  template <typename... Deps>
  _CCCL_HOST_API auto task(exec_place e_place, task_dep<Deps>... deps)
  {
    return graph_task<Deps...>(
      *this,
      get_graph(),
      this->state().graph_mutex,
      get_graph_stage(),
      ::cuda::experimental::stf::mv(e_place),
      ::cuda::experimental::stf::mv(deps)...);
  }

  // submit a new stage : this will submit a graph in a stream that we return
  _CCCL_HOST_API cudaStream_t fence()
  {
    change_stage();
    // Get the stream used to submit the graph of the stage we have
    // launched when changing the stage
    return this->state().submitted_stream;
  }

  _CCCL_HOST_API void finalize()
  {
    _CCCL_ASSERT(get_phase() < backend_ctx_untyped::phase::finalized, "");
    auto& state = this->state();
    if (!state.submitted)
    {
      // Not submitted yet
      submit();
    }
    assert(state.submitted_stream);

    // Make sure we release resources attached to this context
    state.release_ctx_resources(state.submitted_stream);

    // Finalization has to complete even when the synchronize below reports a failure, which is
    // the likely case rather than the exotic one: cudaStreamSynchronize is where asynchronous
    // errors from earlier work surface. Leaving the context in `submitted` with its resources
    // already released makes it unusable AND unretryable -- a second finalize() re-enters
    // release_ctx_resources and trips its "already released" assertion. The release itself
    // cannot fail here: release_ctx_resources is noexcept and aborts on a failure.
    //
    // The error still propagates; the caller simply gets a consistent context along with it.
    SCOPE(exit)
    {
      state.submitted_stream = nullptr;
      state.cleanup();
      set_phase(backend_ctx_untyped::phase::finalized);
    };

    if (state.blocking_finalize)
    {
      ::cuda::experimental::stf::cuda_try(::cudaStreamSynchronize(state.submitted_stream));
    }
  }

  _CCCL_HOST_API void submit(cudaStream_t stream = nullptr)
  {
    _CCCL_ASSERT(get_phase() < backend_ctx_untyped::phase::submitted, "");
    auto& state = this->state();
    if (!state.submitted_stream)
    {
      if (stream)
      {
        // We could submit just the last iteration in that specific stream, and synchronize the user-provided
        // stream with this one
        EXPECT(state.graph_stage == 0, "Cannot call submit with an explicit stream and change stage.");
        state.submitted_stream = stream;
      }
      else if (!state.submitted_stream)
      {
        state.submitted_stream = pick_stream();
        assert(state.submitted_stream != nullptr);
      }
    }

    // Only for the latest graph ... Will also do write-back and cleanup
    instantiate();

    ::cuda::experimental::stf::cuda_try(::cudaGraphLaunch(*state.exec_graph, state.submitted_stream));

    state.submitted = true;
    set_phase(backend_ctx_untyped::phase::submitted);
  }

  // Start a new stage !
  _CCCL_HOST_API void change_stage()
  {
    auto& state = this->state();

    EXPECT(!state.explicit_graph);

    // Put the graph of the current stage on the vector of previous graphs
    submit_one_stage(*state._graph, state.graph_stage);

    // We now use a new graph for that stage
    state._graph = shared_cuda_graph();

    state.graph_stage++;

    // fprintf(stderr, "Starting stage %ld : previous graph %p new graph %p\n", state.graph_stage, prev_graph,
    //         new_graph);
  }

  /// @brief Get the "support" graph associated with the context
  _CCCL_HOST_API ::std::shared_ptr<cudaGraph_t> get_shared_graph() const
  {
    return state()._graph;
  }

  _CCCL_HOST_API cudaGraph_t& get_graph() const
  {
    assert(state()._graph);
    return *(state()._graph);
  }

  _CCCL_HOST_API size_t get_graph_stage() const
  {
    return state().graph_stage;
  }

  _CCCL_HOST_API auto get_exec_graph() const
  {
    return state().exec_graph;
  }

  /* Make sure all pending operations are finished, and release resources */
  _CCCL_HOST_API ::std::shared_ptr<cudaGraph_t> finalize_as_graph()
  {
    // Write-back data and erase automatically created data instances
    get_state().erase_all_logical_data();
    get_state().detach_allocators(*this);

    // Make sure all pending async ops are sync'ed with
    fence_impl(*this);

    auto& state = this->state();

    if (::getenv("CUDASTF_DISPLAY_GRAPH_INFO"))
    {
      display_graph_info(get_graph());
    }

    return state._graph;
  }

  // Execute the CUDA graph in the provided stream.
  _CCCL_HOST_API ::std::shared_ptr<cudaGraphExec_t> instantiate()
  {
    const ::std::shared_ptr<cudaGraph_t> g = finalize_as_graph();

    size_t nedges;
    size_t nnodes;

    ::cuda::experimental::stf::cuda_try(::cudaGraphGetNodes(*g, nullptr, &nnodes));
#if _CCCL_CTK_AT_LEAST(13, 0)
    cuda_try(cudaGraphGetEdges(*g, nullptr, nullptr, nullptr, &nedges));
#else // _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::experimental::stf::cuda_try(::cudaGraphGetEdges(*g, nullptr, nullptr, &nedges));
#endif // _CCCL_CTK_AT_LEAST(13, 0)

    auto& state = this->state();

    if (::getenv("CUDASTF_DUMP_GRAPHS"))
    {
      static int instantiated_graph = 0;
      print_to_dot("instantiated_graph" + ::std::to_string(instantiated_graph++) + ".dot");
    }

    bool use_cache = true;
    bool hit       = false;

    // If there is a policy, check whether it enables or disables the use of
    // the cache
    if (get_graph_cache_policy().has_value())
    {
      const ::std::function<bool()> policy = get_graph_cache_policy().value();
      use_cache                            = policy();
    }

    if (use_cache)
    {
      /* This will lookup in the cache (if any) and update an existing entry, or
       * instantiate a graph if none is found. */
      auto query_result = async_resources().cached_graphs_query(nnodes, nedges, *g);
      state.exec_graph  = query_result.first;

      hit = query_result.second; // indicate if this was a hit or miss in the cache
    }
    else
    {
      state.exec_graph = ::cuda::experimental::stf::reserved::graph_instantiate(*g);
    }

    // Update the statistics associated to the context
    auto* stats = graph_get_cache_stat();
    if (hit)
    {
      stats->update_cnt++;
    }
    else
    {
      stats->instantiate_cnt++;
    }

    stats->nnodes += nnodes;
    stats->nedges += nedges;

    return state.exec_graph;
  }

  _CCCL_HOST_API void display_graph_info(cudaGraph_t g)
  {
    size_t numNodes;
    ::cuda::experimental::stf::cuda_try(::cudaGraphGetNodes(g, nullptr, &numNodes));

    size_t numEdges;
#if _CCCL_CTK_AT_LEAST(13, 0)
    cuda_try(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &numEdges));
#else // _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::experimental::stf::cuda_try(::cudaGraphGetEdges(g, nullptr, nullptr, &numEdges));
#endif // _CCCL_CTK_AT_LEAST(13, 0)

    cuuint64_t mem_attr;
    ::cuda::experimental::stf::cuda_try(::cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrUsedMemHigh, &mem_attr));

    // fprintf(stderr, "INSTANTIATING graph %p with %ld nodes %ld edges - MEM %ld\n", g, numNodes, numEdges,
    // mem_attr);
  }

  // flags = cudaGraphDebugDotFlagsVerbose to display all available debug information
  _CCCL_HOST_API void print_to_dot(const ::std::string& filename,
                                   enum cudaGraphDebugDotFlags flags = cudaGraphDebugDotFlags(0)) const
  {
    ::cuda::experimental::stf::cuda_try(::cudaGraphDebugDotPrint(get_graph(), filename.c_str(), flags));
  }

  template <typename T>
  _CCCL_HOST_API auto wait(cuda::experimental::stf::logical_data<T>& ldata)
  {
    if constexpr (::cuda::std::is_same_v<T, void_interface>)
    {
      // A token has no content to materialize: only synchronize the host with
      // the work the token depends on, and return void.
      this->host_launch(ldata.read()).set_symbol("wait")->*[] {};

      /* This forces the completion of the host callback, so that the host
       * thread can use it as a synchronization point for dynamic control flow */
      ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(fence());
    }
    else
    {
      typename owning_container_of<T>::type out;

      this->host_launch(ldata.read()).set_symbol("wait")->*[&](auto data) {
        out = owning_container_of<T>::get_value(data);
      };

      /* This forces the completion of the host callback, so that the host
       * thread can use the content for dynamic control flow */
      ::cuda::experimental::stf::cuda_try<cudaStreamSynchronize>(fence());

      return out;
    }
  }

private:
  _CCCL_HOST_API impl& state()
  {
    return dynamic_cast<impl&>(get_state());
  }
  _CCCL_HOST_API const impl& state() const
  {
    return dynamic_cast<const impl&>(get_state());
  }

  /// @brief Inserts an empty node that depends on all pending operations
  _CCCL_HOST_API cudaStream_t fence_impl(backend_ctx_untyped& bctx)
  {
    auto& state = this->state();

    auto prereq_fence = state.insert_fence(*get_dot());

    const size_t graph_stage = state.graph_stage;
    ::std::vector<cudaGraphNode_t> nodes =
      ::cuda::experimental::stf::reserved::join_with_graph_nodes(bctx, prereq_fence, graph_stage);

    // Create an empty graph node
    const cudaGraphNode_t n =
      ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(get_graph(), nodes.data(), nodes.size());

    ::cuda::experimental::stf::reserved::fork_from_graph_node(*this, n, get_graph(), graph_stage, prereq_fence, "fence");

    return nullptr; // for conformity with the stream version
  }

  // Instantiate a CUDA graph
  _CCCL_HOST_API static ::std::shared_ptr<cudaGraphExec_t> graph_instantiate(cudaGraph_t g)
  {
    // Custom deleter specifically for cudaGraphExec_t. The handle is
    // value-initialized and stays null if instantiation throws: do not
    // destroy it in that case (that would mask the instantiation error).
    // A deleter cannot throw; a failing destroy leaks the handle and is
    // reported, with its location, rather than dropped silently.
    auto cudaGraphExecDeleter = [](cudaGraphExec_t* pGraphExec) {
      if (*pGraphExec)
      {
        sump::notify->*[&] {
          ::cuda::experimental::stf::cuda_try<cudaGraphExecDestroy>(*pGraphExec);
        };
      }
      delete pGraphExec;
    };

    ::std::shared_ptr<cudaGraphExec_t> res(new cudaGraphExec_t{}, cudaGraphExecDeleter);

    ::cuda::experimental::stf::cuda_try<cudaGraphInstantiateWithFlags>(
      res.get(), g, cudaGraphInstantiateFlagAutoFreeOnLaunch);

    return res;
  }

  // Creates a new CUDA graph and wrap it into a shared_ptr
  _CCCL_HOST_API static ::std::shared_ptr<cudaGraph_t> shared_cuda_graph()
  {
    // Same precautions as cudaGraphExecDeleter above, for the same reasons. A custom deleter
    // replaces the default `delete`, so it has to free the cell itself. And the handle is
    // value-initialized so it stays null if cudaGraphCreate throws, since destroying an
    // indeterminate handle is undefined behaviour rather than a no-op.
    //
    // Not a bare call: a failed destroy would otherwise be dropped silently and leave a sticky
    // error to surface at some later, unrelated CUDA call. Reported here, with its location.
    auto cudaGraphDeleter = [](cudaGraph_t* pGraph) {
      if (*pGraph)
      {
        sump::notify->*[&] {
          ::cuda::experimental::stf::cuda_try<cudaGraphDestroy>(*pGraph);
        };
      }
      delete pGraph;
    };

    ::std::shared_ptr<cudaGraph_t> res(new cudaGraph_t{}, cudaGraphDeleter);

    ::cuda::experimental::stf::cuda_try(::cudaGraphCreate(res.get(), 0));

    return res;
  }

  // Wrap an existing CUDA graph into a shared_ptr, the destruction of the graph is let to the application
  _CCCL_HOST_API static ::std::shared_ptr<cudaGraph_t> wrap_cuda_graph(cudaGraph_t g)
  {
    // No custom deleter: the graph's lifetime belongs to the application, so only the cell
    // holding the handle is freed. make_shared keeps that allocation exception-safe -- a raw
    // `new` followed by a throwing shared_ptr construction would leak it -- and folds the
    // control block into the same allocation.
    return ::std::make_shared<cudaGraph_t>(g);
  }

  _CCCL_HOST_API cudaStream_t submit_one_stage(cudaGraph_t g, size_t stage)
  {
    auto& state = this->state();
    // TODO rework to make sure we don't push a specific stream later ?
    if (!state.submitted_stream)
    {
      // fprintf(stderr, "Initializing stream support for ctx ...\n");
      state.submitted_stream = pick_stream();
      assert(state.submitted_stream != nullptr);
    }
    size_t nedges;
    size_t nnodes;

    ::cuda::experimental::stf::cuda_try(::cudaGraphGetNodes(g, nullptr, &nnodes));
#if _CCCL_CTK_AT_LEAST(13, 0)
    cuda_try(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &nedges));
#else // _CCCL_CTK_AT_LEAST(13, 0)
    ::cuda::experimental::stf::cuda_try(::cudaGraphGetEdges(g, nullptr, nullptr, &nedges));
#endif // _CCCL_CTK_AT_LEAST(13, 0)

    cudaGraphExec_t local_exec_graph = nullptr;

    // fprintf(stderr, "Instantiate stage %ld\n", stage);
    display_graph_info(g);

// NOLINTNEXTLINE(readability-avoid-unconditional-preprocessor-if)
#if 0
        ::std::string name = "stage" + ::std::to_string(stage) + ".dot";
        cudaGraphDebugDotPrint(g, name.c_str(), cudaGraphDebugDotFlagsVerbose);
#endif

    bool found = false;

    // Try to reuse previous instantiated graphs
    for (auto& [prev_nnodes, prev_nedges, prev_e_ptr, last_stage] : state.previous_exec_graphs)
    {
      // Early exit if the topology cannot match
      if (prev_nnodes != nnodes || prev_nedges != nedges)
      {
        continue;
      }
      cudaGraphExec_t& prev_e = *prev_e_ptr;
      if (::cuda::experimental::stf::reserved::try_updating_executable_graph(prev_e, g))
      {
        local_exec_graph = prev_e;

        // Update stage in the vector of pairs
        last_stage = stage;

        found = true;
        break;
      }
    }

    if (!found)
    {
      // We need to instantiate a new exec_graph
      auto e_graph_ptr = graph_instantiate(g);

      // Save for future use
      state.previous_exec_graphs.emplace_back(nnodes, nedges, e_graph_ptr, stage);

      local_exec_graph = *e_graph_ptr;
    }

    ::cuda::experimental::stf::cuda_try(::cudaGraphLaunch(local_exec_graph, state.submitted_stream));

    return state.submitted_stream;
  }

public:
  _CCCL_HOST_API friend cudaGraph_t ctx_to_graph(backend_ctx_untyped& ctx)
  {
    return ctx.graph();
  }

  _CCCL_HOST_API friend size_t ctx_to_graph_stage(backend_ctx_untyped& ctx)
  {
    return ctx.stage();
  }
};

#ifdef UNITTESTED_FILE

UNITTEST("movable graph_ctx")
{
  graph_ctx ctx;
  const graph_ctx ctx2 = ::cuda::experimental::stf::mv(ctx);
};

UNITTEST("copyable graph_ctx")
{
  const graph_ctx ctx;
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) -- the copy is what this test exercises
  const graph_ctx ctx2 = ctx;
};

UNITTEST("movable graph_task<>")
{
  graph_ctx ctx;
  graph_task<> t           = ctx.task();
  const graph_task<> t_cpy = ::cuda::experimental::stf::mv(t);
};

UNITTEST("set_symbol on graph_task and graph_task<>")
{
  // Should a step throw, the guards below end the tasks and unpin the buffers, in that order. Each
  // task lives in its own block, since a task holds its data locked until it ends.
  graph_ctx ctx;

  double X[1024];
  double Y[1024];
  auto lX = ctx.logical_data(X);
  auto lY = ctx.logical_data(Y);

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(X));
  SCOPE(exit)
  {
    ::cuda::experimental::stf::unpin_memory(X);
  };
  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(Y));
  SCOPE(exit)
  {
    ::cuda::experimental::stf::unpin_memory(Y);
  };
  // SCOPE(success), since finalize() may throw: a failing step leaves the context alone and its
  // own exception propagates, instead of an exit guard aborting while unwinding.
  SCOPE(success)
  {
    ctx.finalize();
  };

  {
    graph_task<> t = ctx.task();
    t.add_deps(lX.rw(), lY.rw());
    t.set_symbol("graph_task<>");
    t.start();
    SCOPE(exit)
    {
      t.end();
    };
    ::std::ignore = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(t.get_graph(), nullptr, 0);
  }

  {
    graph_task<slice<double>, slice<double>> t2 = ctx.task(lX.rw(), lY.rw());
    t2.set_symbol("graph_task");
    t2.start();
    SCOPE(exit)
    {
      t2.end();
    };
    ::std::ignore = ::cuda::experimental::stf::cuda_try<cudaGraphAddEmptyNode>(t2.get_graph(), nullptr, 0);
  }
};

#  if !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()
namespace reserved
{
_CCCL_HOST_API inline void unit_test_graph_stage()
{
  graph_ctx ctx;

  const size_t N     = 8;
  const size_t NITER = 10;

  ::std::vector<double> A(N);
  for (size_t i = 0; i < N; i++)
  {
    A[i] = 1.0 * static_cast<double>(i);
  }

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(A));

  auto lA = ctx.logical_data(::cuda::experimental::stf::make_slice(A.data(), N));

  for (size_t k = 0; k < NITER; k++)
  {
    ctx.parallel_for(blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.rw())
        ->*[] _CCCL_HOST_DEVICE(size_t i, slice<double> sA) {
              sA(i) = ::cos(sA(i));
            };

    ctx.change_stage();
  }

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    double Ai_ref = 1.0 * static_cast<double>(i);
    for (size_t k = 0; k < NITER; k++)
    {
      Ai_ref = cos(Ai_ref);
    }

    EXPECT(::fabs(A[i] - Ai_ref) < 0.01);
  }

  ::cuda::experimental::stf::unpin_memory(A);
}

UNITTEST("graph with stage")
{
  ::cuda::experimental::stf::reserved::unit_test_graph_stage();
};

_CCCL_HOST_API inline void unit_test_graph_empty_stage()
{
  graph_ctx ctx;

  const size_t N     = 8;
  const size_t NITER = 10;

  double A[N];
  for (size_t i = 0; i < N; i++)
  {
    A[i] = 1.0 * static_cast<double>(i);
  }

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(A));

  auto lA = ctx.logical_data(A);

  for (size_t k = 0; k < NITER; k++)
  {
    ctx.parallel_for(blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.rw())
        ->*[] _CCCL_HOST_DEVICE(size_t i, slice<double> sA) {
              sA(i) = ::cos(sA(i));
            };

    ctx.change_stage();
    // Nothing in between
    ctx.change_stage();
  }

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    double Ai_ref = 1.0 * static_cast<double>(i);
    for (size_t k = 0; k < NITER; k++)
    {
      Ai_ref = cos(Ai_ref);
    }

    EXPECT(fabs(A[i] - Ai_ref) < 0.01);
  }

  ::cuda::experimental::stf::unpin_memory(A);
}

UNITTEST("graph with empty stage")
{
  ::cuda::experimental::stf::reserved::unit_test_graph_empty_stage();
};

_CCCL_HOST_API inline void unit_test_graph_stage_2()
{
  graph_ctx ctx;

  const size_t N     = 8;
  const size_t NITER = 10;

  double A[N];
  for (size_t i = 0; i < N; i++)
  {
    A[i] = 1.0 * static_cast<double>(i);
  }

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(A));

  auto lA = ctx.logical_data(A);

  for (size_t k = 0; k < NITER; k++)
  {
    if ((k % 2) == 0)
    {
      ctx.parallel_for(blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.rw())
          ->*[] _CCCL_HOST_DEVICE(size_t i, slice<double> sA) {
                sA(i) = ::cos(sA(i));
              };
    }
    else
    {
      ctx.parallel_for(blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.rw())
          ->*[] _CCCL_HOST_DEVICE(size_t i, slice<double> sA) {
                sA(i) = ::sin(sA(i));
              };
    }

    ctx.change_stage();
  }

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    double Ai_ref = 1.0 * static_cast<double>(i);
    for (size_t k = 0; k < NITER; k++)
    {
      Ai_ref = ((k % 2) == 0) ? cos(Ai_ref) : sin(Ai_ref);
    }

    EXPECT(fabs(A[i] - Ai_ref) < 0.01);
  }

  ::cuda::experimental::stf::unpin_memory(A);
}

UNITTEST("graph with stage 2")
{
  ::cuda::experimental::stf::reserved::unit_test_graph_stage_2();
};

_CCCL_HOST_API inline void unit_test_graph_stage_3()
{
  graph_ctx ctx;

  const size_t N     = 8;
  const size_t NITER = 10;

  double A[N];
  double B[N];
  for (size_t i = 0; i < N; i++)
  {
    A[i] = 1.0 * static_cast<double>(i);
    B[i] = -1.0 * static_cast<double>(i);
  }

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(A));
  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(B));

  auto lA = ctx.logical_data(A);
  auto lB = ctx.logical_data(B);

  for (size_t k = 0; k < NITER; k++)
  {
    if ((k % 2) == 0)
    {
      ctx.parallel_for(
        blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.rw(), lB.read())
          ->*[] _CCCL_HOST_DEVICE(size_t i, slice<double> sA, slice<const double> sB) {
                sA(i) = ::cos(sB(i));
              };
    }
    else
    {
      ctx.parallel_for(
        blocked_partition(), ::cuda::experimental::stf::exec_place::current_device(), lA.shape(), lA.read(), lB.rw())
          ->*[] _CCCL_HOST_DEVICE(size_t i, slice<const double> sA, slice<double> sB) {
                sB(i) = ::sin(sA(i));
              };
    }

    ctx.change_stage();
  }

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    double Ai_ref = 1.0 * static_cast<double>(i);
    double Bi_ref = -1.0 * static_cast<double>(i);
    for (size_t k = 0; k < NITER; k++)
    {
      if ((k % 2) == 0)
      {
        Ai_ref = cos(Bi_ref);
      }
      else
      {
        Bi_ref = sin(Ai_ref);
      }
    }

    EXPECT(fabs(A[i] - Ai_ref) < 0.01);
    EXPECT(fabs(B[i] - Bi_ref) < 0.01);
  }

  ::cuda::experimental::stf::unpin_memory(A);
  ::cuda::experimental::stf::unpin_memory(B);
}

UNITTEST("graph with stage 3")
{
  ::cuda::experimental::stf::reserved::unit_test_graph_stage_3();
};

_CCCL_HOST_API inline void unit_test_launch_graph()
{
  graph_ctx ctx;
  // finalize() submits pending work and synchronizes, so it belongs on the normal path only:
  // finalizing a context that is being torn down by an exception is neither meaningful nor
  // safe, and SCOPE(success) is the flavor whose body may throw.
  SCOPE(success)
  {
    ctx.finalize();
  };
  auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
  ctx.launch(lA.write())->*[] _CCCL_DEVICE(auto t, slice<size_t> A) {
    for (auto i : t.apply_partition(::cuda::experimental::stf::shape(A)))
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

UNITTEST("basic launch test (graph_ctx)")
{
  ::cuda::experimental::stf::reserved::unit_test_launch_graph();
};

_CCCL_HOST_API inline void unit_test_graph_device_scratch()
{
  graph_ctx ctx;
  int* result = nullptr;
  cuda_safe_call(cudaMalloc(&result, sizeof(int)));
  cuda_safe_call(cudaMemset(result, 0, sizeof(int)));
  auto x = ctx.logical_data(make_slice(result, 1), data_place::current_device());
  // Two blocks force the outer level to use device storage.
  auto spec = par<2>(mem(32 * sizeof(int)), con<32>());
  ctx.launch(spec, exec_place::current_device(), x.rw())->*[] _CCCL_DEVICE(auto th, slice<int> out) {
    if (th.rank() == 0)
    {
      auto tmp = th.template storage<int>(0);
      if (tmp.data_handle() && tmp.size() == 32)
      {
        // Force a real access at the end of the allocation on both launches.
        volatile int* ptr = tmp.data_handle();
        ptr[31]           = out(0) + 1;
        out(0)            = ptr[31];
      }
    }
  };

  const auto exec = ctx.instantiate();
  cuda_safe_call(cudaGraphLaunch(*exec, nullptr));
  cuda_safe_call(cudaGraphLaunch(*exec, nullptr));
  int value = 0;
  cuda_safe_call(cudaMemcpy(&value, result, sizeof(value), cudaMemcpyDeviceToHost));
  cuda_safe_call(cudaFree(result));
  EXPECT(value == 2);
}

UNITTEST("graph launches provide device scratch on every replay")
{
  ::cuda::experimental::stf::reserved::unit_test_graph_device_scratch();
};

_CCCL_HOST_API inline void unit_test_launch_many_graph_ctx()
{
  // Stress the allocators and all resources !
  for (size_t i = 0; i < 256; i++)
  {
    graph_ctx ctx;
    auto lA = ctx.logical_data(shape_of<slice<size_t>>(64));
    ctx.launch(lA.write())->*[] _CCCL_DEVICE(auto t, slice<size_t> A) {
      for (auto i : t.apply_partition(::cuda::experimental::stf::shape(A)))
      {
        A(i) = 2 * i;
      }
    };
    ctx.finalize();
  }
}

UNITTEST("create many graph ctxs")
{
  ::cuda::experimental::stf::reserved::unit_test_launch_many_graph_ctx();
};
} // end namespace reserved

#  endif // !defined(CUDASTF_DISABLE_CODE_GENERATION) && _CCCL_CUDA_COMPILATION()

#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf
