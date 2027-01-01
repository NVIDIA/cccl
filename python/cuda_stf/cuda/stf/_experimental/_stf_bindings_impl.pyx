# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# distutils: language = c++
# cython: language_level=3
# cython: linetrace=False


from cpython.buffer cimport (
    Py_buffer, PyBUF_FORMAT, PyBUF_ND, PyBUF_SIMPLE, PyBUF_ANY_CONTIGUOUS,
    PyBUF_WRITABLE, PyBUF_C_CONTIGUOUS,
    PyObject_GetBuffer, PyBuffer_Release, PyObject_CheckBuffer
)
from cpython.ref cimport PyObject, Py_INCREF, Py_XDECREF
from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.pycapsule cimport (
    PyCapsule_CheckExact, PyCapsule_IsValid, PyCapsule_GetPointer,
    PyCapsule_New
)
from libc.stddef cimport ptrdiff_t
from libc.stdint cimport (
    uint8_t, uint16_t, uint32_t, uint64_t, int32_t, int64_t, uintptr_t
)
from libc.stdlib cimport malloc, free
from libc.string cimport memset, memcpy

import numpy as np

import ctypes
import numbers as _numbers
import warnings
from enum import IntFlag

cdef extern from "<cuda.h>":
    cdef struct OpaqueCUstream_st
    cdef struct OpaqueCUctx_st
    cdef struct OpaqueCUkernel_st
    cdef struct OpaqueCUlibrary_st
    cdef struct OpaqueCUfunc_st

    ctypedef int CUresult
    ctypedef int CUdevice
    ctypedef OpaqueCUctx_st *CUcontext
    ctypedef OpaqueCUstream_st *CUstream
    ctypedef OpaqueCUkernel_st *CUkernel
    ctypedef OpaqueCUlibrary_st *CUlibrary
    ctypedef OpaqueCUfunc_st *CUfunction

    CUresult cuInit(unsigned int flags)
    CUresult cuDeviceGetCount(int* count)
    CUresult cuDeviceGet(CUdevice* device, int ordinal)
    CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev)
    CUresult cuDevicePrimaryCtxRelease(CUdevice dev)


cdef extern from "<cuda_runtime.h>":
    cdef struct dim3:
        unsigned int x, y, z
    ctypedef OpaqueCUstream_st *cudaStream_t
    ctypedef int cudaError_t
    cdef struct CUgraphExec_st
    ctypedef CUgraphExec_st *cudaGraphExec_t
    cdef struct CUgraph_st
    ctypedef CUgraph_st *cudaGraph_t

# GIL policy for the calls into the C library.
#
# CUDA runs a host_launch callback on a thread of its own, and a Python
# callback needs the GIL there. A CUDA call can wait for a running host
# function (stream creation, cudaFree and synchronous copies were observed to),
# so a call that holds the GIL while it waits deadlocks against a callback
# that is waiting for the GIL. Therefore every entry that can reach a CUDA
# call is called inside ``with nogil``; arguments are converted from Python
# objects before, and the status is checked after, with the GIL held. Entries
# that only read or set fields of a handle (accessors, symbols, dependencies,
# kernel descriptions, partition descriptors) keep the GIL: they are short and
# have nothing to wait for. The block is declared ``nogil`` to allow both.
cdef extern from "cccl/c/experimental/stf/stf.h" nogil:
    #
    # Error reporting: every entry catches C++ exceptions, records them for the
    # calling thread and returns a failure value (NULL handle / stf_error_t).
    #
    ctypedef enum stf_error_t:
        STF_SUCCESS
        STF_ERROR_INVALID_ARGUMENT
        STF_ERROR_CUDA
        STF_ERROR_OUT_OF_MEMORY
        STF_ERROR_RUNTIME
        STF_ERROR_UNKNOWN
    stf_error_t stf_get_last_error()
    const char* stf_get_last_error_message()
    void stf_clear_last_error()

    #
    # Contexts
    #
    ctypedef struct stf_ctx_handle_t
    ctypedef stf_ctx_handle_t* stf_ctx_handle
    stf_ctx_handle stf_ctx_create()
    stf_ctx_handle stf_ctx_create_graph()
    stf_error_t stf_ctx_finalize(stf_ctx_handle ctx)
    CUstream stf_fence(stf_ctx_handle ctx)

    #
    # Shareable async_resources_handle (opaque) and unified ctx factory
    #
    ctypedef struct stf_async_resources_opaque_t
    ctypedef stf_async_resources_opaque_t* stf_async_resources_handle
    stf_async_resources_handle stf_async_resources_create()
    stf_error_t stf_async_resources_destroy(stf_async_resources_handle h)

    ctypedef enum stf_backend_kind:
        STF_BACKEND_STREAM
        STF_BACKEND_GRAPH

    ctypedef struct stf_ctx_options:
        stf_backend_kind backend
        int has_stream
        cudaStream_t stream
        stf_async_resources_handle handle

    stf_ctx_handle stf_ctx_create_ex(const stf_ctx_options* opts)

    #
    # 4D position/dimensions for partition mapping
    #
    ctypedef struct stf_pos4:
        int64_t x
        int64_t y
        int64_t z
        int64_t t

    ctypedef struct stf_dim4:
        uint64_t x
        uint64_t y
        uint64_t z
        uint64_t t

    ctypedef void (*stf_get_executor_fn)(stf_pos4* result, stf_pos4 data_coords, stf_dim4 data_dims, stf_dim4 grid_dims)

    # Forward-declare data place handle (needed by stf_exec_place_set_affine_data_place)
    ctypedef struct stf_data_place_opaque_t
    ctypedef stf_data_place_opaque_t* stf_data_place_handle
    ctypedef struct stf_green_context_helper_opaque_t
    ctypedef stf_green_context_helper_opaque_t* stf_green_context_helper_handle

    #
    # Exec places (opaque handles)
    #
    ctypedef struct stf_exec_place_opaque_t
    ctypedef stf_exec_place_opaque_t* stf_exec_place_handle
    stf_exec_place_handle stf_exec_place_host()
    stf_exec_place_handle stf_exec_place_device(int dev_id)
    stf_exec_place_handle stf_exec_place_current_device()
    stf_exec_place_handle stf_exec_place_cuda_context(CUcontext ctx, int dev_id)
    stf_green_context_helper_handle stf_green_context_helper_create(int sm_count, int dev_id)
    stf_error_t stf_green_context_helper_destroy(stf_green_context_helper_handle h)
    size_t stf_green_context_helper_get_count(stf_green_context_helper_handle h)
    int stf_green_context_helper_get_device_id(stf_green_context_helper_handle h)
    stf_exec_place_handle stf_exec_place_clone(stf_exec_place_handle h)
    stf_error_t stf_exec_place_destroy(stf_exec_place_handle h)
    int stf_exec_place_is_host(stf_exec_place_handle h)
    int stf_exec_place_is_device(stf_exec_place_handle h)

    # Grid introspection
    stf_error_t stf_exec_place_get_dims(stf_exec_place_handle h, stf_dim4* out_dims)
    size_t stf_exec_place_size(stf_exec_place_handle h)
    stf_error_t stf_exec_place_set_affine_data_place(stf_exec_place_handle h, stf_data_place_handle affine_dplace)

    # Grid factories
    stf_exec_place_handle stf_exec_place_grid_from_devices(const int* device_ids, size_t count)
    stf_exec_place_handle stf_exec_place_grid_create(const stf_exec_place_handle* places, size_t count, const stf_dim4* grid_dims)
    stf_exec_place_handle stf_exec_place_grid_reshape(stf_exec_place_handle grid, const stf_dim4* grid_dims)
    stf_exec_place_handle stf_exec_place_grid_collapse_axes(stf_exec_place_handle grid, size_t first_axis, size_t last_axis)
    stf_error_t stf_exec_place_grid_destroy(stf_exec_place_handle grid)

    # exec_place_scope
    ctypedef struct stf_exec_place_scope_opaque_t
    ctypedef stf_exec_place_scope_opaque_t* stf_exec_place_scope_handle
    stf_exec_place_scope_handle stf_exec_place_scope_enter(stf_exec_place_handle place, size_t idx)
    stf_error_t stf_exec_place_scope_exit(stf_exec_place_scope_handle scope)

    # Place accessors
    stf_data_place_handle stf_exec_place_get_affine_data_place(stf_exec_place_handle h)
    ctypedef struct stf_exec_place_resources_opaque_t
    ctypedef stf_exec_place_resources_opaque_t* stf_exec_place_resources_handle
    stf_exec_place_resources_handle stf_exec_place_resources_create()
    stf_error_t stf_exec_place_resources_destroy(stf_exec_place_resources_handle h)
    stf_exec_place_resources_handle stf_ctx_get_place_resources(stf_ctx_handle ctx)
    CUstream stf_exec_place_pick_stream(stf_exec_place_resources_handle res, stf_exec_place_handle h, int for_computation)
    stf_exec_place_handle stf_exec_place_get_place(stf_exec_place_handle h, size_t idx)
    stf_exec_place_handle stf_exec_place_green_ctx(stf_green_context_helper_handle helper, size_t idx, int use_green_ctx_data_place)
    stf_error_t stf_machine_init()

    #
    # Data places (functions using the forward-declared handle)
    #
    stf_data_place_handle stf_data_place_host()
    stf_data_place_handle stf_data_place_device(int dev_id)
    stf_data_place_handle stf_data_place_managed()
    stf_data_place_handle stf_data_place_affine()
    uint32_t stf_locality_domain_count(int dev_id)
    ctypedef enum stf_locality_domain_sm_split:
        STF_LOCALITY_DOMAIN_SM_SPLIT_BACKFILL
        STF_LOCALITY_DOMAIN_SM_SPLIT_ALIGNED
        STF_LOCALITY_DOMAIN_SM_SPLIT_FINE
    stf_exec_place_handle stf_exec_place_locality_domain(int dev_id, int domain_id)
    stf_exec_place_handle stf_exec_place_locality_domain_split(
        int dev_id, int domain_id, stf_locality_domain_sm_split split)
    stf_exec_place_handle stf_exec_place_locality_domain_grid(int dev_id)
    stf_exec_place_handle stf_exec_place_locality_domain_grid_split(
        int dev_id, stf_locality_domain_sm_split split)
    stf_data_place_handle stf_data_place_locality_domain(int dev_id, int domain_id)
    stf_data_place_handle stf_data_place_replicated(stf_exec_place_handle grid)
    stf_data_place_handle stf_data_place_replicated_deferred()
    int stf_data_place_is_replicated(stf_data_place_handle h)
    stf_data_place_handle stf_data_place_current_device()
    stf_data_place_handle stf_data_place_composite(stf_exec_place_handle grid, stf_get_executor_fn mapper)
    stf_get_executor_fn stf_partition_fn_blocked(int dim)
    stf_data_place_handle stf_data_place_green_ctx(stf_green_context_helper_handle helper, size_t idx)
    stf_data_place_handle stf_data_place_clone(stf_data_place_handle h)
    stf_error_t stf_data_place_destroy(stf_data_place_handle h)
    int stf_data_place_get_device_ordinal(stf_data_place_handle h)
    const char* stf_data_place_to_string(stf_data_place_handle h)
    void* stf_data_place_allocate(stf_data_place_handle h, ptrdiff_t size, cudaStream_t stream)
    stf_error_t stf_data_place_deallocate(stf_data_place_handle h, void* ptr, size_t size, cudaStream_t stream)
    int stf_data_place_allocation_is_stream_ordered(stf_data_place_handle h)
    void* stf_data_place_allocate_nd(stf_data_place_handle h, const stf_dim4* data_dims, uint64_t elemsize, cudaStream_t stream)

    #
    # Placement (structured partitions + evaluation)
    #
    ctypedef struct stf_cute_partition_opaque_t
    ctypedef stf_cute_partition_opaque_t* stf_cute_partition_handle

    ctypedef struct stf_placement_stats:
        uint64_t total_bytes
        uint64_t vm_bytes
        uint64_t block_size
        uint64_t nblocks
        uint64_t nallocs
        double accuracy

    ctypedef struct stf_partition_dim_spec:
        int policy
        int mesh_axis
        uint64_t block

    int stf_placement_evaluate(stf_exec_place_handle grid, stf_get_executor_fn mapper, const stf_dim4* data_dims, uint64_t elemsize, uint64_t probes, uint64_t block_size, stf_placement_stats* out_stats, uint64_t* bytes_per_grid_index)
    int stf_placement_evaluate_partition(stf_exec_place_handle grid, stf_cute_partition_handle partition, uint64_t elemsize, uint64_t probes, uint64_t block_size, stf_placement_stats* out_stats, uint64_t* bytes_per_grid_index)
    stf_cute_partition_handle stf_cute_partition_create(const stf_dim4* true_dims, const stf_dim4* grid_dims, const stf_partition_dim_spec* spec, size_t rank)
    stf_cute_partition_handle stf_cute_partition_from_leaves(const uint64_t* place_extents, const int64_t* place_strides, const int* place_axes, size_t num_place_leaves, const uint64_t* local_extents, const int64_t* local_strides, size_t num_local_leaves, const stf_dim4* padded_dims, const stf_dim4* true_dims, const stf_dim4* grid_dims)
    void stf_cute_partition_destroy(stf_cute_partition_handle h)
    void stf_cute_partition_true_dims(stf_cute_partition_handle h, stf_dim4* out_dims)
    void stf_cute_partition_padded_dims(stf_cute_partition_handle h, stf_dim4* out_dims)
    void stf_cute_partition_grid_dims(stf_cute_partition_handle h, stf_dim4* out_dims)
    size_t stf_cute_partition_num_place_leaves(stf_cute_partition_handle h)
    size_t stf_cute_partition_num_local_leaves(stf_cute_partition_handle h)
    void stf_cute_partition_get_place_leaves(stf_cute_partition_handle h, uint64_t* extents, int64_t* strides, int* axes)
    void stf_cute_partition_get_local_leaves(stf_cute_partition_handle h, uint64_t* extents, int64_t* strides)
    uint64_t stf_cute_partition_place_offset(stf_cute_partition_handle h, uint64_t place_index)
    int stf_cute_partition_owner(stf_cute_partition_handle h, const stf_pos4* data_coords, stf_pos4* out_grid_pos)
    stf_data_place_handle stf_data_place_composite_cute(stf_exec_place_handle grid, stf_cute_partition_handle partition)
    stf_get_executor_fn stf_partition_fn_blocked(int dim)
    stf_get_executor_fn stf_partition_fn_cyclic()

    #
    # Logical data
    #
    ctypedef struct stf_logical_data_handle_t
    ctypedef stf_logical_data_handle_t* stf_logical_data_handle
    stf_error_t stf_ctx_wait(stf_ctx_handle ctx, stf_logical_data_handle ld, void* out, size_t size)
    stf_logical_data_handle stf_logical_data(stf_ctx_handle ctx, void* addr, size_t sz)
    stf_logical_data_handle stf_logical_data_with_place(stf_ctx_handle ctx, void* addr, size_t sz, stf_data_place_handle dplace)
    stf_error_t stf_logical_data_set_symbol(stf_logical_data_handle ld, const char* symbol)
    stf_error_t stf_logical_data_destroy(stf_logical_data_handle ld)
    stf_logical_data_handle stf_logical_data_empty(stf_ctx_handle ctx, size_t length)
    stf_logical_data_handle stf_token(stf_ctx_handle ctx)

    #
    # Tasks
    #
    ctypedef struct stf_task_handle_t
    ctypedef stf_task_handle_t* stf_task_handle
    stf_task_handle stf_task_create(stf_ctx_handle ctx)
    stf_error_t stf_task_set_exec_place(stf_task_handle t, stf_exec_place_handle exec_p)
    stf_error_t stf_task_set_symbol(stf_task_handle t, const char* symbol)
    stf_error_t stf_task_add_dep(stf_task_handle t, stf_logical_data_handle ld, stf_access_mode m)
    stf_error_t stf_task_add_dep_with_dplace(stf_task_handle t, stf_logical_data_handle ld, stf_access_mode m, stf_data_place_handle data_p)
    stf_error_t stf_task_start(stf_task_handle t)
    stf_error_t stf_task_end(stf_task_handle t)
    stf_error_t stf_task_enable_capture(stf_task_handle t)
    CUstream stf_task_get_custream(stf_task_handle t)
    int stf_task_get_grid_dims(stf_task_handle t, stf_dim4* out_dims)
    int stf_task_get_custream_at_index(stf_task_handle t, size_t place_index, CUstream* out_stream)
    void* stf_task_get(stf_task_handle t, int submitted_index)
    stf_error_t stf_task_destroy(stf_task_handle t)

    cdef enum stf_access_mode:
        STF_NONE
        STF_READ
        STF_WRITE
        STF_RW

    #
    # CUDA kernel tasks
    #
    ctypedef struct stf_cuda_kernel_handle_t
    ctypedef stf_cuda_kernel_handle_t* stf_cuda_kernel_handle
    stf_cuda_kernel_handle stf_cuda_kernel_create(stf_ctx_handle ctx)
    stf_error_t stf_cuda_kernel_set_exec_place(stf_cuda_kernel_handle k, stf_exec_place_handle exec_p)
    stf_error_t stf_cuda_kernel_set_symbol(stf_cuda_kernel_handle k, const char* symbol)
    stf_error_t stf_cuda_kernel_add_dep(stf_cuda_kernel_handle k, stf_logical_data_handle ld, stf_access_mode m)
    stf_error_t stf_cuda_kernel_start(stf_cuda_kernel_handle k)
    void* stf_cuda_kernel_get_arg(stf_cuda_kernel_handle k, int index)
    stf_error_t stf_cuda_kernel_add_desc_cufunc(stf_cuda_kernel_handle k, CUfunction cufunc, dim3 grid_dim_, dim3 block_dim_, size_t shared_mem_, int arg_cnt, const void** args)
    stf_error_t stf_cuda_kernel_end(stf_cuda_kernel_handle k)
    stf_error_t stf_cuda_kernel_destroy(stf_cuda_kernel_handle k)

    #
    # Host launch
    #
    ctypedef struct stf_host_launch_handle_t
    ctypedef stf_host_launch_handle_t* stf_host_launch_handle
    ctypedef struct stf_host_launch_deps_handle_t
    ctypedef stf_host_launch_deps_handle_t* stf_host_launch_deps_handle
    ctypedef void (*stf_host_callback_fn)(stf_host_launch_deps_handle deps) noexcept

    stf_host_launch_handle stf_host_launch_create(stf_ctx_handle ctx)
    stf_error_t stf_host_launch_add_dep(stf_host_launch_handle h, stf_logical_data_handle ld, stf_access_mode m)
    stf_error_t stf_host_launch_set_symbol(stf_host_launch_handle h, const char* symbol)
    stf_error_t stf_host_launch_set_user_data(stf_host_launch_handle h, const void* data, size_t size, void (*dtor)(void*))
    stf_error_t stf_host_launch_submit(stf_host_launch_handle h, stf_host_callback_fn callback)
    stf_error_t stf_host_launch_destroy(stf_host_launch_handle h)
    void* stf_host_launch_deps_get(stf_host_launch_deps_handle deps, size_t index)
    size_t stf_host_launch_deps_get_size(stf_host_launch_deps_handle deps, size_t index)
    size_t stf_host_launch_deps_size(stf_host_launch_deps_handle deps)
    void* stf_host_launch_deps_get_user_data(stf_host_launch_deps_handle deps)

    #
    # Stackable contexts. All stackable_* entry points reuse existing handle
    # types where appropriate (stf_ctx_handle, stf_logical_data_handle,
    # stf_task_handle, stf_host_launch_handle); only while/repeat scopes have
    # their own opaque handles.
    #
    stf_ctx_handle stf_stackable_ctx_create()
    stf_error_t stf_stackable_ctx_finalize(stf_ctx_handle ctx)
    CUstream stf_stackable_ctx_fence(stf_ctx_handle ctx)
    stf_error_t stf_stackable_push_graph(stf_ctx_handle ctx)
    stf_error_t stf_stackable_pop(stf_ctx_handle ctx)

    ctypedef struct stf_while_scope_handle_t
    ctypedef stf_while_scope_handle_t* stf_while_scope_handle
    ctypedef struct stf_repeat_scope_handle_t
    ctypedef stf_repeat_scope_handle_t* stf_repeat_scope_handle

    stf_while_scope_handle stf_stackable_push_while(stf_ctx_handle ctx)
    stf_error_t stf_stackable_pop_while(stf_while_scope_handle scope)
    uint64_t stf_while_scope_get_cond_handle(stf_while_scope_handle scope)
    stf_repeat_scope_handle stf_stackable_push_repeat(stf_ctx_handle ctx, size_t count)
    stf_error_t stf_stackable_pop_repeat(stf_repeat_scope_handle scope)

    ctypedef struct stf_launchable_graph_handle_t
    ctypedef stf_launchable_graph_handle_t* stf_launchable_graph_handle

    stf_launchable_graph_handle stf_stackable_pop_prologue(stf_ctx_handle ctx)
    stf_error_t stf_stackable_pop_epilogue(stf_ctx_handle ctx)
    stf_error_t stf_launchable_graph_launch(stf_launchable_graph_handle h)
    cudaGraphExec_t stf_launchable_graph_exec(stf_launchable_graph_handle h)
    cudaStream_t stf_launchable_graph_stream(stf_launchable_graph_handle h)
    cudaGraph_t stf_launchable_graph_graph(stf_launchable_graph_handle h)
    stf_error_t stf_launchable_graph_destroy(stf_launchable_graph_handle h)

    ctypedef struct stf_launchable_graph_shared_t
    ctypedef stf_launchable_graph_shared_t* stf_launchable_graph_shared

    stf_error_t stf_stackable_pop_prologue_shared(stf_ctx_handle ctx, stf_launchable_graph_shared* out)
    stf_error_t stf_launchable_graph_shared_dup(stf_launchable_graph_shared h, stf_launchable_graph_shared* out)
    stf_error_t stf_launchable_graph_shared_free(stf_launchable_graph_shared h)
    int stf_launchable_graph_shared_valid(stf_launchable_graph_shared h)
    stf_error_t stf_launchable_graph_shared_launch(stf_launchable_graph_shared h)
    cudaGraphExec_t stf_launchable_graph_shared_exec(stf_launchable_graph_shared h)
    cudaStream_t stf_launchable_graph_shared_stream(stf_launchable_graph_shared h)
    cudaGraph_t stf_launchable_graph_shared_graph(stf_launchable_graph_shared h)

    cdef enum stf_compare_op:
        STF_CMP_GT
        STF_CMP_LT
        STF_CMP_GE
        STF_CMP_LE

    cdef enum stf_dtype:
        STF_DTYPE_FLOAT32
        STF_DTYPE_FLOAT64
        STF_DTYPE_INT32
        STF_DTYPE_INT64

    stf_error_t stf_stackable_while_cond_scalar(
        stf_ctx_handle ctx,
        stf_while_scope_handle scope,
        stf_logical_data_handle ld,
        stf_compare_op op,
        double threshold,
        stf_dtype dtype)

    # Declared as an anonymous enum member so Cython treats it as a
    # compile-time constant (usable as a C array size below).
    cdef enum:
        STF_WHILE_COND_MAX_TERMS

    cdef enum stf_cond_combiner:
        STF_COND_ALL
        STF_COND_ANY

    ctypedef struct stf_while_cond_term:
        stf_logical_data_handle ld
        stf_compare_op op
        double threshold
        stf_dtype dtype
        int negate

    stf_error_t stf_stackable_while_cond_multi(
        stf_ctx_handle ctx,
        stf_while_scope_handle scope,
        const stf_while_cond_term* terms,
        int n_terms,
        stf_cond_combiner combiner)

    stf_logical_data_handle stf_stackable_logical_data_with_place(
        stf_ctx_handle ctx, void* addr, size_t sz, stf_data_place_handle dplace)
    stf_logical_data_handle stf_stackable_logical_data(stf_ctx_handle ctx, void* addr, size_t sz)
    stf_logical_data_handle stf_stackable_logical_data_empty(stf_ctx_handle ctx, size_t length)
    stf_logical_data_handle stf_stackable_logical_data_no_export_empty(stf_ctx_handle ctx, size_t length)
    stf_logical_data_handle stf_stackable_token(stf_ctx_handle ctx)
    stf_error_t stf_stackable_set_scope_symbol(stf_ctx_handle ctx, const char* symbol)

    # declared here, after stf_data_place_handle
    void* stf_ctx_allocate(stf_ctx_handle ctx, size_t size, stf_data_place_handle where, int cached)
    stf_error_t stf_ctx_deallocate(stf_ctx_handle ctx, void* ptr, size_t size, stf_data_place_handle where, int cached)
    void* stf_stackable_allocate(stf_ctx_handle ctx, size_t size, stf_data_place_handle where, int cached)
    stf_error_t stf_stackable_deallocate(stf_ctx_handle ctx, void* ptr, size_t size, stf_data_place_handle where, int cached)
    stf_error_t stf_stackable_logical_data_set_symbol(stf_logical_data_handle ld, const char* symbol)
    stf_error_t stf_stackable_logical_data_set_read_only(stf_logical_data_handle ld)
    stf_error_t stf_stackable_logical_data_push(
        stf_logical_data_handle ld, stf_access_mode m, stf_data_place_handle dplace)
    stf_error_t stf_stackable_logical_data_destroy(stf_logical_data_handle ld)
    stf_error_t stf_stackable_token_destroy(stf_logical_data_handle ld)

    stf_task_handle stf_stackable_task_create(stf_ctx_handle ctx)
    stf_error_t stf_stackable_task_add_dep(
        stf_ctx_handle ctx, stf_task_handle t, stf_logical_data_handle ld, stf_access_mode m)
    stf_error_t stf_stackable_task_add_dep_with_dplace(
        stf_ctx_handle ctx, stf_task_handle t, stf_logical_data_handle ld, stf_access_mode m, stf_data_place_handle data_p)

    stf_host_launch_handle stf_stackable_host_launch_create(stf_ctx_handle ctx)
    stf_error_t stf_stackable_host_launch_add_dep(
        stf_ctx_handle ctx, stf_host_launch_handle h, stf_logical_data_handle ld, stf_access_mode m)
    stf_error_t stf_stackable_host_launch_submit(stf_host_launch_handle h, stf_host_callback_fn callback)
    stf_error_t stf_stackable_host_launch_destroy(stf_host_launch_handle h)

# ctypes mirror structs for the partition mapper callback.
# The C API uses an out-pointer signature for stf_get_executor_fn:
#   void (*)(stf_pos4* result, stf_pos4 data_coords, stf_dim4 data_dims, stf_dim4 grid_dims)
# This is directly representable as a ctypes CFUNCTYPE.

# ---------------------------------------------------------------------------
# Error translation
# ---------------------------------------------------------------------------
#
# The C library never lets a C++ exception escape: each entry records the
# failure for the calling thread and returns a failure value. ``_check`` and
# ``_raise_last_error`` turn that record back into a Python exception carrying
# the original C++ message. Only use them right after a C call reported a
# failure: the record describes the last ``stf_*`` call on this thread, so a
# condition detected on the Python side (NULL handle, finalized context, ...)
# must ``raise STFError(...)`` directly instead of reading a stale record.

class STFError(RuntimeError):
    """A failure reported by the CUDASTF library.

    ``code`` is the ``stf_error_t`` category recorded by the C library (or
    ``None`` when the failure was detected on the Python side); the message
    carries the text of the underlying C++ exception.
    """

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class STFInvalidArgument(STFError, ValueError):
    """A precondition on an argument was violated (``STF_ERROR_INVALID_ARGUMENT``)."""


class STFCudaError(STFError):
    """A CUDA runtime or driver call failed inside STF (``STF_ERROR_CUDA``)."""


class STFMemoryError(STFError, MemoryError):
    """A host allocation failed inside STF (``STF_ERROR_OUT_OF_MEMORY``)."""


cdef object _last_error_exception(str context):
    cdef stf_error_t code = stf_get_last_error()
    cdef bytes raw = stf_get_last_error_message()
    cdef str detail = raw.decode("utf-8", "replace")
    message = f"{context}: {detail}" if detail else context
    if code == STF_SUCCESS:
        return STFError(message)
    if code == STF_ERROR_INVALID_ARGUMENT:
        return STFInvalidArgument(message, int(code))
    if code == STF_ERROR_CUDA:
        return STFCudaError(message, int(code))
    if code == STF_ERROR_OUT_OF_MEMORY:
        return STFMemoryError(message, int(code))
    return STFError(message, int(code))


cdef int _raise_last_error(str context) except -1:
    """Raise the exception matching the C library's last error for this thread."""
    raise _last_error_exception(context)


cdef int _check(stf_error_t err, str context) except -1:
    """Raise if an ``stf_error_t``-returning entry reported a failure."""
    if err != STF_SUCCESS:
        _raise_last_error(context)
    return 0


class _mapper_pos4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int64), ("y", ctypes.c_int64),
                ("z", ctypes.c_int64), ("t", ctypes.c_int64)]

class _mapper_dim4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint64), ("y", ctypes.c_uint64),
                ("z", ctypes.c_uint64), ("t", ctypes.c_uint64)]

_mapper_cfunc_type = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(_mapper_pos4), _mapper_pos4, _mapper_dim4, _mapper_dim4)


class _MapperCallbackState:
    """Owned state for a composite-place partition mapper.

    A ctypes host callback cannot propagate a Python exception back through the
    C call boundary: if the mapper raises or returns a malformed result, STF
    would otherwise consume whatever happens to be in the out-pointer. We always
    write a safe in-range fallback and stash the first failure here so the
    Python side can re-check it right after the synchronous submission that
    drove the mapping and re-raise instead of silently misplacing data.
    """

    __slots__ = ("mapper", "data_rank", "error", "callback", "c_ptr")

    def __init__(self, mapper, data_rank):
        self.mapper = mapper
        self.data_rank = data_rank
        self.error = None      # first BaseException raised inside the callback
        self.callback = None   # ctypes callback object (kept alive here)
        self.c_ptr = 0

    def raise_if_error(self):
        """Re-raise (once) the first failure captured inside the callback."""
        exc = self.error
        if exc is not None:
            self.error = None
            raise exc


def _make_mapper_callback(mapper, data_rank, grid_rank):
    """Wrap a Python partitioner as a C function pointer for stf_data_place_composite.

    The Python mapper sees the public C-order contract: it receives
    ``(data_coords, data_dims, grid_dims)`` as C-order tuples of ``data_rank``
    (respectively ``grid_rank``) entries, and returns the owning place's grid
    coordinates as a C-order tuple of ``grid_rank`` entries (or a plain int
    for a 1-D grid). The trampoline converts to and from the native
    dimension-0-fastest representation.

    Returns an owned :class:`_MapperCallbackState`. The caller must keep it alive
    for the lifetime of the composite data place (it retains the ctypes callback)
    and should call :meth:`_MapperCallbackState.raise_if_error` after the
    synchronous submission that triggered mapping.
    """
    if not 1 <= data_rank <= 4:
        raise ValueError(f"data_rank must be between 1 and 4, got {data_rank}")
    if not 1 <= grid_rank <= 4:
        raise ValueError(f"grid_rank must be between 1 and 4, got {grid_rank}")
    state = _MapperCallbackState(mapper, data_rank)

    def _trampoline(result_ptr, c_coords, c_data_dims, c_grid_dims):
        # Leave a valid in-range fallback (place 0) so STF never reads
        # uninitialized coordinates, even if the mapper misbehaves below.
        result_ptr[0].x = 0
        result_ptr[0].y = 0
        result_ptr[0].z = 0
        result_ptr[0].t = 0
        try:
            native_dims = (c_data_dims.x, c_data_dims.y, c_data_dims.z, c_data_dims.t)
            # A declared rank that is too small is provably wrong: the data has
            # a real (extent > 1) dimension the mapper would never see. The
            # converse (data_rank too large) is undetectable here -- a public
            # (n,) tensor and a public (1, n) tensor have identical native
            # dims -- so it is a documented contract instead.
            if any(e > 1 for e in native_dims[data_rank:]):
                raise ValueError(
                    f"composite mapper was created with data_rank={data_rank}, but the "
                    f"partitioned data has a higher rank (native dims {native_dims}); "
                    f"data_rank must equal the tensor's number of dimensions"
                )
            coords = (c_coords.x, c_coords.y, c_coords.z, c_coords.t)[:data_rank][::-1]
            data_dims = native_dims[:data_rank][::-1]
            grid_dims = (c_grid_dims.x, c_grid_dims.y, c_grid_dims.z, c_grid_dims.t)[:grid_rank][::-1]
            result = mapper(coords, data_dims, grid_dims)
            if isinstance(result, _numbers.Integral):
                result = (result,)
            if len(result) != grid_rank:
                raise ValueError(
                    f"mapper returned {len(result)} grid coordinates, expected {grid_rank}")
            out = tuple(int(c) for c in result)
            for value, extent in zip(out, grid_dims):
                if value < 0 or (extent > 0 and value >= extent):
                    raise ValueError(
                        f"partition mapper returned out-of-range coordinate {out} "
                        f"for grid dims {grid_dims}"
                    )
            native = out[::-1]
            result_ptr[0].x = native[0]
            result_ptr[0].y = native[1] if grid_rank > 1 else 0
            result_ptr[0].z = native[2] if grid_rank > 2 else 0
            result_ptr[0].t = native[3] if grid_rank > 3 else 0
        except BaseException as exc:  # noqa: BLE001 - must not escape into C
            if state.error is None:
                state.error = exc

    callback = _mapper_cfunc_type(_trampoline)
    state.callback = callback
    state.c_ptr = ctypes.cast(callback, ctypes.c_void_p).value
    return state

class AccessMode(IntFlag):
    NONE  = STF_NONE
    READ  = STF_READ
    WRITE = STF_WRITE
    RW    = STF_RW


def _logical_data_full(ctx, shape, fill_value, dtype=None, where=None, exec_place=None, name=None, *, no_export=False):
    """Shared implementation for ``context`` and ``stackable_context`` initializers."""
    if dtype is None:
        dtype = np.array(fill_value).dtype
    else:
        dtype = np.dtype(dtype)

    if exec_place is not None:
        if hasattr(exec_place, 'kind') and exec_place.kind == "host":
            raise NotImplementedError(
                "exec_place.host() is not yet supported for logical_data_full. "
                "Use exec_place.device() or omit exec_place parameter."
            )

    if no_export:
        ld = ctx.logical_data_empty(shape, dtype, name, no_export=True)
    else:
        ld = ctx.logical_data_empty(shape, dtype, name)

    try:
        from cuda.stf._experimental.fill_utils import init_logical_data
        init_logical_data(ctx, ld, fill_value, where, exec_place)
    except ImportError as e:
        raise RuntimeError("Fill support (cuda.core) is not available for logical_data_full") from e

    return ld


def _logical_data_default_dtype(dtype):
    return np.float64 if dtype is None else dtype


def _normalize_alloc_shape(shape):
    """Validate and normalize an allocation shape to a tuple of positive ints.

    Shared by the regular and stackable ``logical_data`` allocation paths so
    both reject empty, zero, negative, and non-integral dimensions with the
    same clear diagnostics instead of silently computing a bogus byte size.
    Uses ``__index__`` semantics (like NumPy) rather than ``int()`` truncation.
    """
    try:
        dims = tuple(shape)
    except TypeError:
        raise TypeError("shape must be an iterable of integers")
    normalized = []
    for dim in dims:
        try:
            idim = dim.__index__()
        except AttributeError:
            raise TypeError("shape dimensions must be integers")
        if idim <= 0:
            raise ValueError("all shape dimensions must be positive integers")
        normalized.append(idim)
    if not normalized:
        raise ValueError("shape must contain at least one dimension")
    return tuple(normalized)


cdef uintptr_t _get_stream_pointer(object stream) except? 0:
    """Resolve a user stream to a raw CUstream pointer (0 == null stream).

    Accepts None, a raw integer pointer, or any object implementing the
    __cuda_stream__ protocol.
    """
    cdef object cuda_stream
    cdef object stream_property
    cdef object version
    cdef object handle

    if stream is None:
        return 0

    cuda_stream = getattr(stream, "__cuda_stream__", None)
    if cuda_stream is not None:
        try:
            stream_property = cuda_stream()
            version = stream_property[0]
            handle = stream_property[1]
        except (TypeError, ValueError, IndexError) as e:
            raise TypeError(
                f"could not obtain __cuda_stream__ protocol version and handle from {stream}"
            ) from e
        if version != 0:
            raise TypeError(f"unsupported __cuda_stream__ version {version}")
        if not isinstance(handle, int):
            raise TypeError(f"invalid stream handle {handle}")
        return <uintptr_t>handle

    if isinstance(stream, int):
        return <uintptr_t>stream

    raise TypeError(
        f"stream argument {stream!r} does not implement the '__cuda_stream__' "
        "protocol and is not an int pointer"
    )


def _dtype_from_cai(dict cai):
    """Return the numpy dtype described by a CUDA Array Interface dict."""
    typestr = cai["typestr"]
    if typestr.startswith("|V") and "descr" in cai:
        return np.dtype(cai["descr"])
    return np.dtype(typestr)


def _validate_cai_c_contiguous(dict cai, dtype):
    """Reject CUDA Array Interface inputs that are not C-contiguous.

    Shape validation runs unconditionally: a ``strides`` value of ``None``
    means the producer advertises C-contiguous layout, but the shape itself
    still has to be well formed before we register a flat byte range with STF.
    """
    shape = tuple(int(dim) for dim in cai["shape"])
    if any(dim < 0 for dim in shape):
        raise ValueError("CUDA Array Interface shape dimensions must be non-negative")

    strides = cai.get("strides")
    if strides is None:
        return

    if len(strides) != len(shape):
        raise ValueError(
            "CUDA Array Interface strides must match the number of dimensions"
        )
    if any(dim == 0 for dim in shape):
        return

    expected_stride = np.dtype(dtype).itemsize
    for dim, stride in zip(reversed(shape), reversed(strides)):
        stride = int(stride)
        if dim > 1 and stride != expected_stride:
            raise ValueError("CUDA Array Interface input is not C-contiguous")
        expected_stride *= dim


def _sync_cai_producer_stream(dict cai):
    """Order registration behind the producer stream advertised via CAI.

    A non-``None`` ``stream`` means the producer may still have work in flight
    on that stream, and CAI v3 requires the consumer to synchronize with it
    before touching the data. STF does not (yet) wire an external producer
    stream into its dependency graph as an asynchronous prerequisite, so
    synchronize the stream once here: after registration the buffer is
    coherent and every STF task ordering is handled internally.

    Stream encoding per the CAI v3 spec: ``None`` means no synchronization is
    needed, ``1`` is the legacy default stream, ``2`` the per-thread default
    stream, any other integer a raw ``cudaStream_t`` handle. ``0`` is
    disallowed by the spec. The numeric values 1/2 coincide with the CUDA
    runtime's ``cudaStreamLegacy``/``cudaStreamPerThread`` handles, so all
    non-zero values can be cast directly.
    """
    stream = cai.get("stream")
    if stream is None:
        return
    s = int(stream)
    if s == 0:
        raise ValueError(
            "CUDA Array Interface 'stream' value 0 is disallowed by the CAI "
            "v3 specification"
        )
    # cuda.bindings rather than a linked cudart call: this keeps the compiled
    # extension's symbol table driver-only (registration is not a hot path,
    # and cuda-bindings releases the GIL around the blocking call).
    from cuda.bindings import runtime as _cudart
    (err,) = _cudart.cudaStreamSynchronize(s)
    if err != _cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"cudaStreamSynchronize on the CUDA Array Interface producer "
            f"stream ({stream!r}) failed with error {err}"
        )


def _cai_from_pointer(uintptr_t ptr, tuple shape, dtype, uintptr_t stream=0):
    """Build a CUDA Array Interface v3 dict for an STF task argument."""
    dtype = np.dtype(dtype)
    cai = {
        'version': 3,
        'shape': shape,
        'typestr': dtype.str,
        'data': (ptr, False),
        'strides': None,
        # We advertise stream=None rather than the task stream. Inside a task the
        # caller launches on the task stream(s) themselves (stream_ptr(), or
        # get_stream_at_index()/get_stream_ptrs() for a grid), and STF has already
        # ordered those streams behind the data's producers, so the CAI stream
        # handoff is redundant. It would also be counter-productive: Numba
        # host-synchronizes on an integer CAI stream by default, which is illegal
        # during graph capture. Reporting no stream is likewise what makes a single
        # view valid for a multi-place grid. 0 is disallowed by CAI v3, so map it
        # to None too.
        'stream': stream if stream != 0 else None,
    }
    if dtype.fields is not None:
        # Structured dtypes need ``descr``; ``typestr`` is only "|V..." and
        # loses the field layout. This and _dtype_from_cai are candidates for
        # a future shared, lightweight protocol utility with cuda.compute.
        cai["descr"] = dtype.descr
    return cai


class stf_cai:
    """
    Wrapper that exposes CUDA Array Interface v3 for interop (torch, cupy, etc.).
    Supports dict-style access (e.g. obj['data']) for code that expects a CAI dict.
    """
    def __init__(self, ptr, tuple shape, dtype, stream=0):
        self.ptr = ptr               # integer device pointer
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.stream = int(stream)    # CUDA stream handle (int or 0)
        self.__cuda_array_interface__ = _cai_from_pointer(
            <uintptr_t>self.ptr, self.shape, self.dtype, <uintptr_t>self.stream)

    def __getitem__(self, key):
        return self.__cuda_array_interface__[key]

    def get(self, key, default=None):
        return self.__cuda_array_interface__.get(key, default)


# Shared "alive" sentinel used to safely no-op a child wrapper's __dealloc__
# when its parent (stackable_)context was already finalized.
#
# Implementation note: we use a ``cdef class`` with a single ``bint`` field
# rather than a Python list ``[True]`` because Python lists are GC-tracked
# mutable containers whose contents pytest's ``gc_collect_harder`` may clear
# (causing ``IndexError`` from an emptied list).  A ``cdef class`` instance
# with no Python-object members is *not* GC-tracked and cannot be mutated by
# the cycle collector, giving us a stable shared flag.
cdef class _AliveFlag:
    cdef bint alive

    def __cinit__(self):
        self.alive = True


# Python-only lifetime guard for framework-owned primary CUDA contexts.
#
# Rationale:
# - STF's C++ core assumes callers keep the CUDA context valid for the whole
#   lifetime of a context.
# - In Python that assumption is frequently violated by third-party frameworks
#   (Numba/PyTorch/CuPy) that share the runtime primary context and may release
#   it between tests or after wrapper objects go out of scope.
# - The pragmatic fix is therefore localized to the Python wrappers: when
#   Python creates an STF context, it also retains every visible primary
#   context and releases those retains only after STF finalize() returns.
#
# This keeps the interop workaround out of the C++ core while still protecting
# Python-created STF contexts against refcount-driven teardown of primary
# contexts by foreign libraries.
cdef class _PrimaryContextPin:
    cdef list _devices
    cdef bint _released

    def __cinit__(self):
        cdef int dev_count = 0
        cdef int ordinal
        cdef CUdevice dev = 0
        cdef CUcontext ctx = <CUcontext>NULL
        cdef CUresult status

        self._devices = []
        self._released = False

        status = cuInit(0)
        if status != 0:
            raise RuntimeError(
                f"failed to initialize CUDA driver for STF Python context pin (CUresult={status})"
            )

        status = cuDeviceGetCount(&dev_count)
        if status != 0:
            raise RuntimeError(
                f"failed to enumerate CUDA devices for STF Python context pin (CUresult={status})"
            )

        for ordinal in range(dev_count):
            status = cuDeviceGet(&dev, ordinal)
            if status != 0:
                self.release()
                raise RuntimeError(
                    f"failed to query CUDA device {ordinal} for STF Python context pin "
                    f"(CUresult={status})"
                )

            status = cuDevicePrimaryCtxRetain(&ctx, dev)
            if status != 0:
                self.release()
                raise RuntimeError(
                    f"failed to retain CUDA primary context for device {ordinal} "
                    f"(CUresult={status})"
                )

            self._devices.append(dev)

    cdef void release(self):
        cdef list devices
        cdef object dev_obj

        if self._released or self._devices is None:
            return

        devices = self._devices
        self._devices = None
        self._released = True

        for dev_obj in devices:
            # Best-effort cleanup: reset/teardown paths may already have touched
            # the primary context; the release is only to balance our retain.
            cuDevicePrimaryCtxRelease(<CUdevice>dev_obj)

    def __dealloc__(self):
        # Explicit-finalize policy: do not make CUDA driver calls from GC.
        # If a context leaks without finalize(), its primary-context retain is
        # intentionally abandoned until process exit.
        pass


cdef class logical_data:
    cdef stf_logical_data_handle _ld
    cdef stf_ctx_handle _ctx

    cdef object _dtype
    cdef tuple  _shape
    cdef int    _ndim
    cdef size_t _len
    cdef str    _symbol  # Store symbol for display purposes
    cdef readonly bint _is_token  # readonly makes it accessible from Python
    # Prevent GC of the Python object whose raw pointer was passed to
    # the C API.  STF may access that pointer asynchronously, so the
    # source object must outlive the logical_data.
    cdef object _source_buf
    # Read-only inputs (const CAI export or non-writable Py buffers) may not be
    # requested with write()/rw(); STF would otherwise mutate memory the
    # producer promised was immutable.
    cdef readonly bint _readonly
    # When the source is exposed through the Python buffer protocol we keep the
    # Py_buffer export active for the whole lifetime of the logical_data: STF
    # registers view.buf/view.len and may touch that range asynchronously, so
    # the export must not be released until teardown.
    cdef Py_buffer _view
    cdef bint _has_view
    # Retain the data_place used at registration: it may own external CUDA
    # resources (green contexts, composite mappers) that the C++ handle
    # references but does not own.
    cdef object _dplace
    # Shared "alive" sentinel from the parent context. See context._alive.
    cdef _AliveFlag _alive

    def __cinit__(self, context ctx=None, object buf=None, data_place dplace=None, shape=None, dtype=None, str name=None):
        cdef int flags
        cdef uintptr_t cai_ptr

        if ctx is None or buf is None:
            # allow creation via __new__ (eg. in empty_like)
            self._ld = NULL
            self._ctx = NULL
            self._len = 0
            self._dtype = None
            self._shape = ()
            self._ndim = 0
            self._symbol = None
            self._is_token = False
            self._source_buf = None
            self._readonly = False
            self._has_view = False
            self._dplace = None
            self._alive = None
            return

        self._ctx = ctx._ctx
        self._alive = ctx._alive
        self._symbol = None  # Initialize symbol
        self._is_token = False  # Initialize token flag
        self._source_buf = buf  # prevent garbage collection in the case of numpy objects
        self._readonly = False
        self._has_view = False

        # Default to host data place if not specified (matches C++ API)
        if dplace is None:
            dplace = data_place.host()

        self._dplace = dplace  # retain data_place owner chain

        # Try CUDA Array Interface first
        if hasattr(buf, '__cuda_array_interface__'):
            cai = buf.__cuda_array_interface__

            _sync_cai_producer_stream(cai)

            # Extract CAI information
            data_ptr, readonly = cai['data']
            self._readonly = bool(readonly)
            original_shape = cai['shape']
            self._dtype = _dtype_from_cai(cai)
            _validate_cai_c_contiguous(cai, self._dtype)

            # Shape is always the same regardless of type
            self._shape = tuple(int(dim) for dim in original_shape)

            self._ndim = len(self._shape)

            # Calculate total size in bytes
            itemsize = self._dtype.itemsize
            total_items = 1
            for dim in self._shape:
                total_items *= dim
            self._len = total_items * itemsize

            cai_ptr = <uintptr_t>data_ptr
            with nogil:
                self._ld = stf_logical_data_with_place(ctx._ctx, <void*>cai_ptr, self._len, dplace._h)
            if self._ld == NULL:
                _raise_last_error("failed to create logical_data from CUDA array interface")

        else:
            # Fallback to Python buffer protocol; require C-contiguous memory
            # since STF registers view.buf/view.len as a flat byte range.
            # Fortran-ordered or otherwise strided buffers would register the
            # wrong byte range, so reject anything that is not C-contiguous.
            flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS

            if PyObject_GetBuffer(buf, &self._view, flags) != 0:
                raise ValueError(
                    "object doesn't support the buffer protocol, is not C-contiguous, "
                    "or doesn't expose __cuda_array_interface__"
                )

            # The export stays active until __dealloc__: STF may access
            # view.buf asynchronously, so releasing it here would let the
            # producer resize or free the backing store out from under STF.
            self._has_view = True
            try:
                self._ndim  = self._view.ndim
                self._len = self._view.len
                self._shape = tuple(<Py_ssize_t>self._view.shape[i] for i in range(self._view.ndim))
                self._dtype = np.dtype(self._view.format)
                self._readonly = bool(self._view.readonly)
                with nogil:
                    self._ld = stf_logical_data_with_place(ctx._ctx, self._view.buf, self._view.len, dplace._h)
                if self._ld == NULL:
                    _raise_last_error("failed to create logical_data from buffer")
            except:
                PyBuffer_Release(&self._view)
                self._has_view = False
                raise

        # Apply symbol name if provided
        if name is not None:
            self.set_symbol(name)


    def set_symbol(self, str name):
        _check(stf_logical_data_set_symbol(self._ld, name.encode()), "stf_logical_data_set_symbol")
        self._symbol = name  # Store locally for retrieval

    @property
    def symbol(self):
        """Get the symbol name of this logical data, if set."""
        return self._symbol

    def __dealloc__(self):
        # See stackable_logical_data.__dealloc__ for why _alive may be None
        # here even though it was set in the constructor (Cython's tp_clear
        # resets it to Py_None before tp_dealloc runs when breaking cycles).
        if self._ld != NULL and self._alive is not None and self._alive.alive:
            try:
                with nogil:
                    stf_logical_data_destroy(self._ld)
            except Exception as e:
                print(f"stf.logical_data: cleanup failed: {e}")
        self._ld = NULL
        # Release the buffer-protocol export (if any) only after the logical
        # data has been destroyed, so STF no longer references view.buf.
        if self._has_view:
            PyBuffer_Release(&self._view)
            self._has_view = False

    def __repr__(self):
        """Return a detailed string representation of the logical_data object."""
        return (f"logical_data(shape={self._shape}, dtype={self._dtype}, "
                f"is_token={self._is_token}, symbol={self._symbol!r}, "
                f"len={self._len}, ndim={self._ndim})")

    @property
    def dtype(self):
        """Return the dtype of the logical data."""
        return self._dtype

    @property
    def shape(self):
        """Return the shape of the logical data."""
        return self._shape

    @property
    def readonly(self):
        """True when the backing source forbids write()/rw() dependencies."""
        return self._readonly

    def read(self, dplace=None):
        return dep(self, AccessMode.READ.value, dplace)

    def write(self, dplace=None):
        if self._readonly:
            raise ValueError(
                "cannot request write() access on logical_data backed by a "
                "read-only source; register it with a writable buffer/array"
            )
        return dep(self, AccessMode.WRITE.value, dplace)

    def rw(self, dplace=None):
        if self._readonly:
            raise ValueError(
                "cannot request rw() access on logical_data backed by a "
                "read-only source; register it with a writable buffer/array"
            )
        return dep(self, AccessMode.RW.value, dplace)

    def empty_like(self):
        """
        Create a new logical_data with the same shape (and dtype metadata)
        as this object.
        """
        if self._ld == NULL:
            raise STFError("source logical_data handle is NULL")

        cdef logical_data out = logical_data.__new__(logical_data)
        with nogil:
            out._ld = stf_logical_data_empty(self._ctx, self._len)
        if out._ld == NULL:
            _raise_last_error("failed to create empty logical_data")
        out._ctx   = self._ctx
        out._dtype = self._dtype
        out._shape = self._shape
        out._ndim  = self._ndim
        out._len   = self._len
        out._symbol = None
        out._is_token = False
        out._source_buf = None
        out._alive = self._alive

        return out

    @staticmethod
    def token(context ctx):
        cdef logical_data out = logical_data.__new__(logical_data)
        out._ctx   = ctx._ctx
        out._dtype = None
        out._shape = None
        out._ndim  = 0
        out._len   = 0
        out._symbol = None  # New object has no symbol initially
        out._is_token = True
        out._source_buf = None
        out._alive = ctx._alive
        with nogil:
            out._ld = stf_token(ctx._ctx)
        if out._ld == NULL:
            _raise_last_error("failed to create STF token")

        return out

    @staticmethod
    def init_by_shape(context ctx, shape, dtype, str name=None):
        """
        Create a new logical_data from a shape and a dtype.
        """
        shape_tuple = _normalize_alloc_shape(shape)
        cdef logical_data out = logical_data.__new__(logical_data)
        out._ctx   = ctx._ctx
        out._dtype = np.dtype(dtype)
        out._shape = shape_tuple
        out._ndim  = len(shape_tuple)
        cdef size_t total_items = 1
        for dim in shape_tuple:
            total_items *= dim
        out._len   = total_items * out._dtype.itemsize
        out._symbol = None
        out._is_token = False
        out._source_buf = None
        out._alive = ctx._alive
        with nogil:
            out._ld = stf_logical_data_empty(ctx._ctx, out._len)
        if out._ld == NULL:
            _raise_last_error("failed to create logical_data from shape")

        if name is not None:
            out.set_symbol(name)

        return out

    def borrow_ctx_handle(self):
        ctx = context(borrowed=True)
        ctx.borrow_from_handle(self._ctx)
        ctx._alive = self._alive
        return ctx

class dep:
    __slots__ = ("ld", "mode", "dplace")
    # ld may be either a logical_data or a stackable_logical_data; both classes
    # call dep(self, ...) from their .read()/.write()/.rw() helpers.
    def __init__(self, object ld, int mode, dplace=None):
        # Replicated data places are read-only: mutate the data at another
        # place, the next replicated read re-broadcasts. Validate here so
        # the error is a Python exception at dependency construction rather
        # than a C++ exception at task creation.
        # Access-mode rules (for example: replicated data places are read-only)
        # are enforced by the C++ library when the dependency is registered,
        # and surface as STFInvalidArgument (a ValueError) with its message.
        self.ld   = ld
        self.mode = mode
        self.dplace = dplace  # can be None or a data place
    def __iter__(self):      # nice unpacking support
        yield self.ld
        yield self.mode
        yield self.dplace
    def __repr__(self):
        return f"dep({self.ld!r}, {self.mode}, {self.dplace!r})"
    def get_ld(self):
        return self.ld

def read(ld, dplace=None):   return dep(ld, AccessMode.READ.value, dplace)
def write(ld, dplace=None):  return dep(ld, AccessMode.WRITE.value, dplace)
def rw(ld, dplace=None):     return dep(ld, AccessMode.RW.value, dplace)

def locality_domain_count(int dev_id=0):
    """Number of locality domains of a device. Never 0: without native
    locality-domain support (pre-13.4 toolkit or driver) the device reports
    a single domain covering the whole device. Raises for an invalid
    device ordinal."""
    cdef uint32_t n
    with nogil:
        n = stf_locality_domain_count(dev_id)
    if n == 0:
        _raise_last_error(f"invalid device ordinal {dev_id}")
    return int(n)


# SM split methods for locality-domain execution places (see the
# ``sm_split`` parameter of ``exec_place.locality_domain`` /
# ``exec_place_grid.locality_domains``): "backfill" covers the whole device
# (each place is padded with SMs from outside its domain), while "aligned"
# and "fine" are strictly per-domain (see the docstrings for the tradeoffs).
_SM_SPLIT_METHODS = {
    "backfill": STF_LOCALITY_DOMAIN_SM_SPLIT_BACKFILL,
    "aligned": STF_LOCALITY_DOMAIN_SM_SPLIT_ALIGNED,
    "fine": STF_LOCALITY_DOMAIN_SM_SPLIT_FINE,
}


cdef stf_locality_domain_sm_split _sm_split_from_str(sm_split) except *:
    try:
        return _SM_SPLIT_METHODS[sm_split]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown sm_split {sm_split!r}; expected one of "
            f"{sorted(_SM_SPLIT_METHODS)}"
        ) from None


def machine_init():
    """Initialize machine topology (P2P access, device memory pools).

    This is done automatically when creating an ``stf.context()``, but must
    be called explicitly when using places without an STF task context
    (e.g. for direct ``exec_place`` / ``exec_place_resources`` /
    ``pick_stream`` usage).

    Safe to call multiple times; only the first invocation has effect.
    """
    cdef stf_error_t err
    with nogil:
        err = stf_machine_init()
    _check(err, "stf_machine_init")


class CudaStream(int):
    """An ``int`` subclass that also implements ``__cuda_stream__``.

    Because it **is** an ``int``, it passes ``PyLong_Check`` and works
    everywhere a raw stream pointer was accepted before (PyTorch's
    ``ExternalStream``, Numba's ``external_stream``, CuPy, ctypes, ...).

    The added ``__cuda_stream__`` method satisfies the protocol expected
    by ``cuda.compute`` algorithms, so the object can be passed directly
    as ``stream=`` without a manual wrapper.

    Instances are returned by :meth:`exec_place.pick_stream` and
    :meth:`task.stream_ptr`.
    """

    def __new__(cls, ptr):
        return super().__new__(cls, ptr)

    def __cuda_stream__(self):
        return (0, int(self))

    @property
    def ptr(self) -> int:
        """Raw CUstream pointer as a plain Python ``int``."""
        return int(self)

    def __repr__(self):
        return f"CudaStream(0x{int(self):x})"

cdef class green_ctx_view:
    cdef object _helper
    cdef size_t _idx

    def __cinit__(self):
        self._helper = None
        self._idx = 0

    @property
    def helper(self):
        return self._helper

    @property
    def index(self):
        return self._idx

    @property
    def device_id(self):
        return self._helper.device_id

    def __repr__(self):
        return f"green_ctx_view(device_id={self.device_id}, index={self._idx})"


cdef class green_context_helper:
    cdef stf_green_context_helper_handle _h

    def __cinit__(self, int sm_count, int dev_id=0):
        self._h = NULL
        if sm_count < 1:
            raise ValueError("sm_count must be a positive integer")
        with nogil:
            self._h = stf_green_context_helper_create(sm_count, dev_id)
        if self._h == NULL:
            _raise_last_error(
                f"failed to create green_context_helper(sm_count={sm_count}, dev_id={dev_id})"
            )

    def __dealloc__(self):
        if self._h != NULL:
            try:
                with nogil:
                    stf_green_context_helper_destroy(self._h)
            except Exception as e:
                print(f"stf.green_context_helper: cleanup failed: {e}")
            self._h = NULL

    def get_count(self):
        return stf_green_context_helper_get_count(self._h)

    def __len__(self):
        return self.get_count()

    @property
    def device_id(self):
        return stf_green_context_helper_get_device_id(self._h)

    def get_view(self, size_t idx):
        if idx >= self.get_count():
            raise IndexError(f"green_ctx index {idx} is out of range")
        cdef green_ctx_view view = green_ctx_view.__new__(green_ctx_view)
        view._helper = self
        view._idx = idx
        return view

    def __repr__(self):
        return (
            f"green_context_helper(device_id={self.device_id}, "
            f"count={self.get_count()})"
        )


cdef class exec_place_resources:
    """Standalone per-place stream-pool registry.

    Owns the CUDA streams it lazily creates the first time
    :meth:`exec_place.pick_stream` is called against a given place. Streams
    are released when this registry is garbage-collected (or when the owning
    STF context is finalized, for borrowed instances).

    There are two ways to obtain one:

    * ``exec_place_resources()`` — construct a fresh, owned registry. Use
      this when working with the ``places`` layer without an STF context.
    * ``ctx.place_resources`` — borrow the registry embedded in an STF
      context's ``async_resources_handle``. The borrowed handle's lifetime
      is bounded by ``ctx``; do not keep references past
      ``ctx.finalize()``.
    """
    cdef stf_exec_place_resources_handle _h
    def __cinit__(self, *, bint _borrow=False):
        self._h = NULL

    def __init__(self, *, bint _borrow=False):
        if _borrow:
            return
        self._h = stf_exec_place_resources_create()
        if self._h == NULL:
            _raise_last_error("failed to create exec_place_resources")

    @staticmethod
    cdef exec_place_resources _borrow_from(stf_exec_place_resources_handle h):
        cdef exec_place_resources r = exec_place_resources.__new__(exec_place_resources, _borrow=True)
        r._h = h
        return r

    def __dealloc__(self):
        # Every handle returned by the C API must be destroyed. For
        # ctx.place_resources this only releases the opaque handle wrapper; the
        # context keeps owning the underlying stream pools.
        if self._h != NULL:
            with nogil:
                stf_exec_place_resources_destroy(self._h)
            self._h = NULL


# Public shapes are C order (dimension 0 outermost/slowest). The C ABI and
# the C++ implementation remain dimension-0-fastest; the helpers below are
# the only place the two conventions meet. Rank is always explicit: it is
# never inferred by trimming extent-1 dimensions, which are legitimate.

def _validate_extents(dims, what="shape"):
    """Validate an int or a sequence of 1 to 4 positive integral extents and
    return it as a tuple (public C order, untouched)."""
    if isinstance(dims, bool):
        raise TypeError(f"{what} must be an int or a sequence of ints")
    if isinstance(dims, int):
        dims = (dims,)
    dims = tuple(dims)
    if not 1 <= len(dims) <= 4:
        raise ValueError(f"{what} must have 1 to 4 dimensions, got {len(dims)}")
    for e in dims:
        if isinstance(e, bool) or not isinstance(e, int):
            raise TypeError(f"{what} extents must be ints, got {e!r}")
        if e <= 0:
            raise ValueError(f"{what} extents must be positive, got {e}")
    return dims


cdef int _fill_dim4_c_order(object dims, stf_dim4* out, str what=u"shape") except -1:
    """Convert a public C-order shape into a native dimension-0-fastest
    stf_dim4: reverse the active dimensions, then pad with trailing 1s."""
    rev = _validate_extents(dims, what)[::-1]
    padded = rev + (1,) * (4 - len(rev))
    out.x = <uint64_t>padded[0]
    out.y = <uint64_t>padded[1]
    out.z = <uint64_t>padded[2]
    out.t = <uint64_t>padded[3]
    return 0


def _native_to_public(native, int rank):
    """Convert a native (x, y, z, t) tuple back to a public C-order tuple of
    the stored rank."""
    return tuple(native[:rank])[::-1]


cdef class exec_place:
    cdef stf_exec_place_handle _h
    cdef stf_exec_place_scope_handle _scope
    # Keeps externally-owned objects (e.g. a cuda.core Context backing a
    # from_context place) alive for the lifetime of this place.
    cdef object _keep_alive
    # Transitive Python owners of C++ resources this handle references but does
    # not own (green-context helpers/views, grid sub-places, ...). Retaining
    # them here prevents the referenced handles from being destroyed while this
    # place is still alive.
    cdef list _owners

    def __cinit__(self):
        self._h = NULL
        self._scope = NULL
        self._keep_alive = None
        self._owners = []

    cdef void _add_owner(self, object owner):
        if owner is not None:
            self._owners.append(owner)

    def __dealloc__(self):
        if self._scope != NULL:
            with nogil:
                stf_exec_place_scope_exit(self._scope)
            self._scope = NULL
        if self._h != NULL:
            try:
                with nogil:
                    stf_exec_place_destroy(self._h)
            except Exception as e:
                print(f"stf.exec_place: cleanup failed: {e}")
            self._h = NULL

    @staticmethod
    def device(int dev_id):
        cdef exec_place p = exec_place.__new__(exec_place)
        with nogil:
            p._h = stf_exec_place_device(dev_id)
        if p._h == NULL:
            _raise_last_error(f"failed to create exec_place for device {dev_id}")
        return p

    @staticmethod
    def locality_domain(int dev_id, int domain_id, sm_split="backfill"):
        """Execution place pinned to one locality domain of a device (the
        whole device with the fallback backend). Ordinals are identity
        tokens, validated lazily at use.

        ``sm_split`` selects how the place's SM partition is carved out of
        the device (native backend only; other backends ignore it):

        - ``"backfill"`` (default): an even share of the device total,
          backfilled by the driver to whole-device coverage across the
          domain places. Backfilled SMs may sit outside the place's domain
          (no memory affinity with it), and the partition does not support
          launching thread-block clusters.
        - ``"aligned"``: only SMs of the domain that form complete
          co-scheduled groups at the device's default alignment; strictly
          domain-affine and cluster-capable, but incomplete groups and SMs
          outside any domain are left out.
        - ``"fine"``: all of the domain's SMs at the finest co-scheduling
          granularity; strictly domain-affine, at the cost of thread-block
          cluster launches.
        """
        cdef stf_locality_domain_sm_split split = _sm_split_from_str(sm_split)
        cdef exec_place p = exec_place.__new__(exec_place)
        with nogil:
            p._h = stf_exec_place_locality_domain_split(dev_id, domain_id, split)
        if p._h == NULL:
            _raise_last_error("failed to create locality-domain exec place")
        return p

    @staticmethod
    def host():
        cdef exec_place p = exec_place.__new__(exec_place)
        with nogil:
            p._h = stf_exec_place_host()
        if p._h == NULL:
            _raise_last_error("failed to create host exec_place")
        return p

    @staticmethod
    def current_device():
        cdef exec_place p = exec_place.__new__(exec_place)
        with nogil:
            p._h = stf_exec_place_current_device()
        if p._h == NULL:
            _raise_last_error("failed to create current_device exec_place")
        return p

    @staticmethod
    def green_ctx(green_ctx_view view, use_green_ctx_data_place=False):
        cdef green_context_helper helper = <green_context_helper>view._helper
        cdef exec_place p = exec_place.__new__(exec_place)
        cdef int use_data_place = 1 if use_green_ctx_data_place else 0
        with nogil:
            p._h = stf_exec_place_green_ctx(helper._h, view._idx, use_data_place)
        if p._h == NULL:
            _raise_last_error(f"failed to create green_ctx exec_place for index {view._idx}")
        # The C++ place references the green-context helper but does not own it;
        # retain the view (which retains the helper) for this place's lifetime.
        p._add_owner(view)
        return p

    @staticmethod
    def from_context(ctx, int dev_id=-1):
        """Create an execution place from an externally-owned CUDA context.

        ``ctx`` is either an integer ``CUcontext`` value or any object
        exposing the context through a ``handle`` attribute (e.g. a
        ``cuda.core.Context``, including green contexts created with
        ``Device.create_context``). ``dev_id`` is the device ordinal of the
        context, or -1 (default) to derive it from the context.

        The place is non-owning but keeps a reference to ``ctx`` so a
        backing object (e.g. a cuda.core ``Context``) stays alive for the
        lifetime of the place. Closing/destroying the context while the
        place is in use is undefined behavior.
        """
        raw = getattr(ctx, "handle", ctx)
        cdef uintptr_t ctx_value
        try:
            ctx_value = <uintptr_t>int(raw)
        except (TypeError, ValueError):
            raise TypeError(
                f"exec_place.from_context expects an int CUcontext value or an object "
                f"with a 'handle' attribute, got {type(ctx)!r}"
            )
        if ctx_value == 0:
            raise ValueError("exec_place.from_context received a null CUcontext")
        cdef exec_place p = exec_place.__new__(exec_place)
        with nogil:
            p._h = stf_exec_place_cuda_context(<CUcontext>ctx_value, dev_id)
        if p._h == NULL:
            _raise_last_error(f"failed to create exec_place from CUcontext {ctx_value:#x}")
        p._keep_alive = ctx
        return p

    @staticmethod
    def from_handle(uintptr_t handle):
        """Wrap an existing ``stf_exec_place_handle`` (as an integer).

        Takes ownership of the handle: the returned :class:`exec_place`
        frees it via ``stf_exec_place_destroy`` on destruction. Intended
        for extensibility layers (e.g. custom places built through the
        STF C API) that produce a handle out of band and want to hand it
        to the Python runtime.
        """
        if handle == 0:
            raise ValueError("exec_place.from_handle received a null handle")
        cdef exec_place p = exec_place.__new__(exec_place)
        p._h = <stf_exec_place_handle>handle
        return p

    @property
    def kind(self) -> str:
        if stf_exec_place_is_host(self._h):
            return "host"
        return "device"

    @property
    def backing_context(self):
        """The external object backing this place, or ``None``.

        Set for places created via :meth:`from_context` (e.g. the cuda.core
        ``Context`` returned by ``green_places()``); ``None`` otherwise. The
        backing object is retained for the lifetime of this place so it cannot
        be torn down while the place is still in use. Read-only.
        """
        return self._keep_alive

    @property
    def dims(self):
        """Grid dimensions as a C-order tuple. Scalar places return ``(1,)``;
        grids return a tuple of their grid rank (see exec_place_grid)."""
        cdef stf_dim4 d
        _check(stf_exec_place_get_dims(self._h, &d), "stf_exec_place_get_dims")
        return _native_to_public((d.x, d.y, d.z, d.t), _exec_place_grid_rank(self))

    @property
    def size(self):
        """Number of sub-places (1 for scalar places)."""
        return stf_exec_place_size(self._h)

    @property
    def _handle_int(self):
        """Return the opaque C handle as an integer (for FFI / ctypes use)."""
        return <uintptr_t>self._h

    def set_affine_data_place(self, data_place dplace):
        """Set the affine data place for this exec place grid.

        Dependencies using ``data_place.affine()`` will resolve to ``dplace``
        when this exec place is used as the task's execution place.
        """
        _check(stf_exec_place_set_affine_data_place(self._h, dplace._h), "stf_exec_place_set_affine_data_place")
        # The place now references the affine data place; keep it alive.
        self._add_owner(dplace)

    def __enter__(self):
        if self._h == NULL:
            raise STFError("exec_place handle is null")
        with nogil:
            self._scope = stf_exec_place_scope_enter(self._h, 0)
        if self._scope == NULL:
            _raise_last_error("failed to activate exec_place scope")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        cdef stf_error_t err
        if self._scope != NULL:
            with nogil:
                err = stf_exec_place_scope_exit(self._scope)
            _check(err, "stf_exec_place_scope_exit")
            self._scope = NULL
        return False

    @property
    def affine_data_place(self):
        """Return the data_place associated with this exec_place."""
        cdef stf_data_place_handle dh
        with nogil:
            dh = stf_exec_place_get_affine_data_place(self._h)
        if dh == NULL:
            _raise_last_error("failed to get affine data_place")
        cdef data_place dp = data_place.__new__(data_place)
        dp._h = dh
        # The affine data place may reference this exec place's owned state.
        dp._add_owner(self)
        return dp

    def pick_stream(self, exec_place_resources resources, bint for_computation=True):
        """Return a :class:`CudaStream` from this place's stream pool.

        The pool is owned by ``resources`` and the returned stream remains
        valid until that registry is destroyed (or, for a borrowed registry,
        until the owning STF context is finalized). The returned object
        implements ``__cuda_stream__`` for direct use with ``cuda.compute``
        and behaves like an ``int`` (raw pointer).

        Must be called inside a ``with place:`` block (or after manual scope
        entry).

        Parameters
        ----------
        resources : exec_place_resources
            The registry that should hand out the stream. Construct one
            standalone (``exec_place_resources()``) when using the places
            layer without STF, or borrow ``ctx.place_resources`` to share
            the pools embedded in an STF context. There is intentionally no
            no-arg overload: every stream must be tied to a registry whose
            lifetime governs it.
        for_computation : bool, optional (default ``True``)
            Hint selecting between the compute pool (``True``) and the
            data-transfer pool (``False``). Pooled places (``device(N)``,
            ``host()``) honor it; self-contained places ignore it.
        """
        if resources is None:
            raise TypeError("pick_stream requires an exec_place_resources argument")
        cdef CUstream s
        with nogil:
            s = stf_exec_place_pick_stream(resources._h, self._h, 1 if for_computation else 0)
        return CudaStream(<uintptr_t>s)

    def get_place(self, size_t idx):
        """Get the sub-place at linear index *idx* (0 for scalar places).

        For grids, returns the sub-place at that index.
        Caller owns the returned exec_place.
        """
        cdef stf_exec_place_handle sub
        with nogil:
            sub = stf_exec_place_get_place(self._h, idx)
        if sub == NULL:
            # Keep the IndexError contract of a sequence-like accessor, but carry the recorded message.
            raise IndexError(str(_last_error_exception(f"sub-place index {idx} is out of range")))
        cdef exec_place ep = exec_place.__new__(exec_place)
        ep._h = sub
        # Keep the parent alive: the sub-place may reference parent-owned state.
        ep._add_owner(self)
        return ep

    def __getitem__(self, size_t idx):
        return self.get_place(idx)

    def reshape(self, grid_dims):
        """Return a grid with new C-order dimensions and the same linear
        place order.

        ``math.prod(grid_dims)`` must equal :attr:`size`, and every extent
        must be positive. Reshaping changes only the coordinate system; it
        does not reorder, replicate, or remove places (the public C-order
        linear enumeration and the native enumeration coincide).
        """
        public_grid = _validate_extents(grid_dims, "grid_dims")
        cdef stf_dim4 dims
        _fill_dim4_c_order(public_grid, &dims, u"grid_dims")
        # Read size() before the failing call: it is itself a C entry and would reset the error record.
        cdef size_t nplaces = self.size
        cdef stf_exec_place_handle h
        with nogil:
            h = stf_exec_place_grid_reshape(self._h, &dims)
        if h == NULL:
            _raise_last_error(
                f"cannot reshape a grid of {nplaces} places to {tuple(grid_dims)!r}"
            )
        cdef exec_place_grid result = exec_place_grid.__new__(exec_place_grid)
        result._h = h
        result._grid_rank = len(public_grid)
        return result

    def collapse_axes(self, int first_axis, int last_axis):
        """Collapse a contiguous inclusive range of public (C-order) grid
        axes.

        The selected extents are replaced by their product, the resulting
        grid's rank shrinks accordingly, and linear place order is preserved.
        """
        cdef int rank = _exec_place_grid_rank(self)
        if not (0 <= first_axis <= last_axis < rank):
            raise ValueError(
                f"invalid axis range [{first_axis}, {last_axis}]; expected "
                f"0 <= first_axis <= last_axis < {rank}"
            )
        # Public axes are reversed relative to the native representation: the
        # public inclusive range [first, last] is the native inclusive range
        # [rank-1-last, rank-1-first].
        cdef stf_exec_place_handle h
        with nogil:
            h = stf_exec_place_grid_collapse_axes(self._h, rank - 1 - last_axis, rank - 1 - first_axis)
        if h == NULL:
            _raise_last_error(f"cannot collapse axes [{first_axis}, {last_axis}]")
        cdef exec_place_grid result = exec_place_grid.__new__(exec_place_grid)
        result._h = h
        result._grid_rank = rank - (last_axis - first_axis)
        return result


cdef class exec_place_grid(exec_place):
    """Grid of execution places (a subclass of exec_place).

    Use wherever an exec_place is expected.  Create with ``from_devices()``
    or ``create()``. Grid shapes and axes follow the public C-order contract;
    the grid's rank is stored at creation.
    """
    cdef object _mapper_keep_alive  # prevent GC of ctypes callback if mapper was set
    cdef int _grid_rank

    def __cinit__(self):
        self._mapper_keep_alive = None
        self._grid_rank = 1

    @property
    def grid_rank(self):
        """Rank of the grid (number of public dimensions)."""
        return self._grid_rank

    @staticmethod
    def machine(granularity="device"):
        """Grid covering the current machine at a chosen granularity.

        ``granularity="device"``: one execution place per CUDA device
        (equivalent to ``from_devices(range(ndevs))``).

        ``granularity="locality_domain"``: one place per locality domain of
        every device, device-major order (device 0's domains, then device
        1's, ...). A device without native locality-domain support
        contributes a single whole-device domain, so this degrades to the
        device granularity exactly where domains are unavailable.
        """
        from cuda.bindings import runtime as _rt  # noqa: PLC0415

        err, ndevs = _rt.cudaGetDeviceCount()
        if int(err) != 0 or ndevs == 0:
            raise RuntimeError("no CUDA device available")
        cdef exec_place_grid g
        cdef data_place affine
        if granularity == "device":
            g = <exec_place_grid?>exec_place_grid.from_devices(list(range(ndevs)))
            nplaces = ndevs
        elif granularity == "locality_domain":
            places = []
            for d in range(ndevs):
                for i in range(locality_domain_count(d)):
                    places.append(exec_place.locality_domain(d, i))
            g = <exec_place_grid?>exec_place_grid.create(places)
            nplaces = len(places)
        else:
            raise ValueError(
                f"unknown granularity {granularity!r}; expected 'device' or 'locality_domain'"
            )
        # Default affine: data blocked along dimension 0 over the grid --
        # the natural strategy for a machine-level grid, and it makes bare
        # dependencies (lX.rw() without an explicit data place) resolve
        # instead of failing for lack of an affine.
        #
        # NEVER on a single-place machine: make_grid degenerates size-1
        # grids to the place itself, which for the device granularity is
        # the process-shared exec_place::device(0) -- mutating ITS affine
        # to a composite poisons every later activate/deactivate restore
        # path (cudaSetDevice on the composite ordinal; found on GB300).
        # A scalar place's own device affine already resolves bare deps.
        if nplaces > 1:
            affine = data_place.__new__(data_place)
            with nogil:
                affine._h = stf_data_place_composite(g._h, stf_partition_fn_blocked(0))
            if affine._h == NULL:
                _raise_last_error("failed to create the default blocked affine")
            affine._add_owner(g)
            g.set_affine_data_place(affine)
            g._mapper_keep_alive = affine
        return g

    @staticmethod
    def locality_domains(int dev_id=0, sm_split="backfill"):
        """Grid with one execution place per locality domain of a device
        (a single whole-device place with the fallback backend).

        ``sm_split`` selects the SM split method applied to every place of
        the grid (see ``exec_place.locality_domain``): with the default
        ``"backfill"`` the grid members together cover the whole device,
        while ``"aligned"`` and ``"fine"`` are strictly per-domain."""
        cdef stf_locality_domain_sm_split split = _sm_split_from_str(sm_split)
        cdef exec_place_grid g = exec_place_grid.__new__(exec_place_grid)
        with nogil:
            g._h = stf_exec_place_locality_domain_grid_split(dev_id, split)
        if g._h == NULL:
            _raise_last_error("failed to create locality-domain grid")
        return g

    @staticmethod
    def from_devices(device_ids):
        """Create a 1-D grid with one place per device.

        Parameters
        ----------
        device_ids : sequence of int
            Device ordinals (e.g. ``[0, 1]`` for two GPUs, or ``[0, 0]``
            for the same device repeated).
        """
        cdef int c_ids[64]
        cdef size_t n = len(device_ids)
        if n == 0:
            raise ValueError("device_ids must contain at least one device")
        if n > 64:
            raise ValueError("at most 64 devices supported")
        for i in range(n):
            c_ids[i] = int(device_ids[i])
        cdef exec_place_grid g = exec_place_grid.__new__(exec_place_grid)
        with nogil:
            g._h = stf_exec_place_grid_from_devices(c_ids, n)
        if g._h == NULL:
            _raise_last_error("failed to create exec_place grid from devices")
        return g

    @staticmethod
    def create(places, grid_dims=None, mapper=None, *, data_rank=None):
        """Create a grid from a list of exec_place objects.

        Parameters
        ----------
        places : list of exec_place
            Individual execution places that form the grid, enumerated in
            C-order linear order over ``grid_dims``.
        grid_dims : tuple of int, optional
            C-order shape of the grid.  If *None*, a 1-D grid of length
            ``len(places)`` is used.
        mapper : callable, optional
            If provided, a composite data place is created from this
            partitioner and set as the grid's affine data place so that
            dependencies with ``data_place.affine()`` resolve automatically.
            Signature: ``(data_coords, data_dims, grid_dims) -> grid_coords``,
            all C-order tuples (see :meth:`data_place.composite`).
        data_rank : int, keyword-only
            Rank of the tensors the mapper partitions; must equal their
            number of dimensions. Required when ``mapper`` is a Python
            callable (the callback is shape-free, so the rank cannot be
            inferred); rejected for a native partitioner (see
            :meth:`data_place.composite`).
        """
        cdef size_t n = len(places)
        if n == 0:
            raise ValueError("places must contain at least one place")
        if n > 64:
            raise ValueError("at most 64 places supported")

        cdef stf_exec_place_handle c_places[64]
        cdef stf_dim4 dims
        cdef exec_place ep

        converted = []
        for i in range(n):
            place = places[i]
            if not isinstance(place, exec_place) and hasattr(place, "_as_stf_exec_place"):
                place = place._as_stf_exec_place()
            ep = <exec_place?>place
            converted.append(ep)
            c_places[i] = ep._h

        cdef exec_place_grid g = exec_place_grid.__new__(exec_place_grid)
        if grid_dims is not None:
            public_grid = _validate_extents(grid_dims, "grid_dims")
            product = 1
            for d in public_grid:
                product *= d
            if product != n:
                raise ValueError(
                    f"grid_dims product ({product}) must equal the number of places ({n})"
                )
            _fill_dim4_c_order(public_grid, &dims, u"grid_dims")
            with nogil:
                g._h = stf_exec_place_grid_create(c_places, n, &dims)
            g._grid_rank = len(public_grid)
        else:
            with nogil:
                g._h = stf_exec_place_grid_create(c_places, n, NULL)
            g._grid_rank = 1

        if g._h == NULL:
            _raise_last_error("failed to create exec_place grid")

        # The grid references each sub-place handle but does not own it; retain
        # the Python sub-place objects so their handles outlive the grid.
        for ep in converted:
            g._add_owner(ep)

        if mapper is not None:
            dplace = data_place.composite(g, mapper, data_rank=data_rank)
            g.set_affine_data_place(dplace)
            g._mapper_keep_alive = dplace

        return g


cdef int _exec_place_grid_rank(exec_place place):
    """Grid rank of an exec place: the stored rank for Python-created grids,
    1 for scalar places (their native dims are (1, 1, 1, 1))."""
    if isinstance(place, exec_place_grid):
        return (<exec_place_grid>place)._grid_rank
    return 1


def _public_axis_to_native(axis, int rank, what="axis"):
    """Map a public C-order axis to the native dimension index."""
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"{what} must be an int, got {axis!r}")
    if not 0 <= axis < rank:
        raise ValueError(f"{what} {axis} is out of range for rank {rank}")
    return rank - 1 - axis


# Private construction token: native_partition_fn wraps a raw C function
# pointer that the bindings later INVOKE, so a forged value (e.g.
# native_partition_fn(123)) would crash the interpreter instead of raising.
# Only the trusted factories below hold the token; foreign pointers must go
# through the explicitly-unsafe from_raw_pointer().
_NATIVE_PARTITION_FN_TOKEN = object()


class native_partition_fn:
    """A native (C++) partition function, as returned by
    :func:`partition_fn_blocked` and :func:`partition_fn_cyclic`.

    Wraps the raw function pointer so APIs taking a partitioner can tell a
    hardcoded native policy apart from a Python callable by type: native
    policies run entirely in C++ on the native representation (no FFI
    callback cost) and are shape-free, so they never take ``data_rank``.
    ``int(fn)`` exposes the raw pointer for advanced FFI use.

    Instances are only produced by the ``partition_fn_*`` factories: the
    wrapped pointer is *called* as a C function, so this type is deliberately
    not constructible from an arbitrary integer. A pointer obtained from a
    foreign FFI layer can be wrapped with :meth:`from_raw_pointer`, whose
    caller vouches for its validity.
    """

    __slots__ = ("_ptr",)

    def __init__(self, ptr, *, _token=None):
        if _token is not _NATIVE_PARTITION_FN_TOKEN:
            raise TypeError(
                "native_partition_fn cannot be constructed from a raw value; use the "
                "partition_fn_* factories, or native_partition_fn.from_raw_pointer() "
                "for a pointer whose validity you vouch for")
        ptr = int(ptr)
        if ptr == 0:
            raise ValueError("native partition function pointer must not be NULL")
        self._ptr = ptr

    @classmethod
    def from_raw_pointer(cls, ptr):
        """Wrap a raw ``stf_get_executor_fn`` pointer obtained through a
        foreign FFI layer. The pointer is invoked as a C function during
        placement operations: passing anything else is undefined behavior.
        """
        return cls(ptr, _token=_NATIVE_PARTITION_FN_TOKEN)

    def __index__(self):
        return self._ptr

    def __repr__(self):
        return f"native_partition_fn(0x{self._ptr:x})"


def partition_fn_blocked(int axis=0, data_rank=None):
    """Native blocked partition function along a public (C-order) tensor
    axis, as a :class:`native_partition_fn` usable wherever a partitioner is
    expected (no FFI callback cost).

    ``axis`` 0 (the outermost dimension) without ``data_rank`` uses the
    native adaptive default: it splits along the outermost dimension whose
    extent is greater than one. Whenever the public outermost extent is > 1
    this is exactly public axis 0; for a degenerate tensor whose outermost
    extent is 1 it distributes along the outermost non-unit axis instead of
    producing a single chunk. Pass ``data_rank`` to pin public axis 0
    exactly. Any other axis requires ``data_rank`` so the public axis can
    be mapped to the native dimension.
    """
    if axis == 0 and data_rank is None:
        # Native -1 selects the highest-rank dimension, which is always the
        # public outermost axis regardless of rank.
        return native_partition_fn(<uintptr_t>stf_partition_fn_blocked(-1), _token=_NATIVE_PARTITION_FN_TOKEN)
    if data_rank is None:
        raise ValueError("partition_fn_blocked requires data_rank for a nonzero axis")
    return native_partition_fn(
        <uintptr_t>stf_partition_fn_blocked(
            <int>_public_axis_to_native(axis, data_rank, "partition_fn_blocked axis")),
        _token=_NATIVE_PARTITION_FN_TOKEN)


def partition_fn_cyclic():
    """Native cyclic (round-robin) partition function, as a
    :class:`native_partition_fn` usable wherever a partitioner is expected."""
    return native_partition_fn(<uintptr_t>stf_partition_fn_cyclic(), _token=_NATIVE_PARTITION_FN_TOKEN)


#: Per-dimension policies accepted by cute_partition.from_spec
_DIM_POLICIES = {"whole": 0, "blocked": 1, "cyclic": 2, "block_cyclic": 3}


cdef class cute_partition:
    """A structured description of how a tensor is distributed over a grid of
    places, as a CuTe-style two-mode strided layout over the padded extents.

    Build one from a JAX-like per-dimension specification with
    :meth:`from_spec`, or directly from flattened leaves with
    :meth:`from_leaves`. All shapes, axes, and leaves use the public C/row-
    major contract: axis 0 is the outermost (slowest) dimension and the last
    leaf is the fastest. Strides are in linear element units over the padded
    extents. The stored tensor and grid ranks make the conversion to the
    native dimension-0-fastest representation exact (extent-1 dimensions are
    preserved, never trimmed).
    """

    cdef stf_cute_partition_handle _h
    cdef int _rank
    cdef int _grid_rank

    def __init__(self):
        raise TypeError("use cute_partition.from_spec() or cute_partition.from_leaves()")

    def __dealloc__(self):
        if self._h != NULL:
            stf_cute_partition_destroy(self._h)
            self._h = NULL

    @staticmethod
    def from_spec(true_dims, spec, grid_dims):
        """Build a partition from one entry per tensor dimension (C order).

        Each entry is ``None`` (dimension not distributed) or a tuple:
        ``("blocked", axis)``, ``("cyclic", axis)``, or
        ``("block_cyclic", axis, block)``, where *axis* is the C-order grid
        axis the dimension distributes over. ``spec`` must have exactly one
        entry per dimension of ``true_dims``, in the same C order. Split
        dimensions are padded up to divisibility (coordinates beyond the true
        extents own no bytes).

        Example - 3-D tensor, dimension 1 blocked over grid axis 0::

            part = cute_partition.from_spec((nz, ny, nx), (None, ("blocked", 0), None), (nplaces,))
        """
        public_dims = _validate_extents(true_dims, "true_dims")
        public_grid = _validate_extents(grid_dims, "grid_dims")
        cdef int rank = len(public_dims)
        cdef int grid_rank = len(public_grid)
        if len(spec) != rank:
            raise ValueError(
                f"spec must have one entry per dimension of true_dims "
                f"({rank}), got {len(spec)}")
        cdef stf_dim4 td, gd
        _fill_dim4_c_order(public_dims, &td, u"true_dims")
        _fill_dim4_c_order(public_grid, &gd, u"grid_dims")
        cdef stf_partition_dim_spec[4] c_spec
        # Native dimension i describes public dimension rank-1-i: reverse the
        # spec together with the extents, and remap each grid axis.
        for i, entry in enumerate(reversed(tuple(spec))):
            if entry is None:
                c_spec[i].policy = 0
                c_spec[i].mesh_axis = -1
                c_spec[i].block = 0
                continue
            policy = _DIM_POLICIES.get(entry[0])
            if policy is None:
                raise ValueError(f"unknown policy {entry[0]!r}; expected one of {sorted(_DIM_POLICIES)}")
            c_spec[i].policy = policy
            c_spec[i].mesh_axis = _public_axis_to_native(entry[1], grid_rank, "grid axis")
            c_spec[i].block = entry[2] if policy == 3 else 0
        cdef cute_partition p = cute_partition.__new__(cute_partition)
        p._h = stf_cute_partition_create(&td, &gd, c_spec, <size_t>rank)
        if p._h == NULL:
            _raise_last_error("invalid partition specification")
        p._rank = rank
        p._grid_rank = grid_rank
        return p

    @staticmethod
    def from_leaves(place_leaves, local_leaves, padded_dims, true_dims, grid_dims):
        """Build a partition from flattened leaves (expert form, C order).

        ``place_leaves`` is a sequence of ``(extent, stride, grid_axis)``
        tuples and ``local_leaves`` of ``(extent, stride)`` tuples, the last
        leaf fastest (matching a row-major reading). Grid axes are C-order.
        The leaves must tile the padded extents exactly.
        """
        public_padded = _validate_extents(padded_dims, "padded_dims")
        public_dims = _validate_extents(true_dims, "true_dims")
        public_grid = _validate_extents(grid_dims, "grid_dims")
        cdef int rank = len(public_dims)
        cdef int grid_rank = len(public_grid)
        if len(public_padded) != rank:
            raise ValueError(
                f"padded_dims rank {len(public_padded)} does not match true_dims rank {rank}")
        cdef stf_dim4 pd, td, gd
        _fill_dim4_c_order(public_padded, &pd, u"padded_dims")
        _fill_dim4_c_order(public_dims, &td, u"true_dims")
        _fill_dim4_c_order(public_grid, &gd, u"grid_dims")
        cdef size_t np_ = len(place_leaves)
        cdef size_t nl = len(local_leaves)
        if np_ > 16 or nl > 16:
            raise ValueError("at most 16 leaves are supported per mode")
        cdef uint64_t[16] p_ext
        cdef uint64_t[16] l_ext
        cdef int64_t[16] p_str
        cdef int64_t[16] l_str
        cdef int[16] p_axes
        # Public leaves are last-fastest; the native representation is
        # leaf-0-fastest: reverse the leaf order and remap the grid axes.
        for i, (e, st, a) in enumerate(reversed(tuple(place_leaves))):
            p_ext[i] = <uint64_t>e
            p_str[i] = <int64_t>st
            p_axes[i] = <int>_public_axis_to_native(a, grid_rank, "place-leaf grid axis")
        for i, (e, st) in enumerate(reversed(tuple(local_leaves))):
            l_ext[i] = <uint64_t>e
            l_str[i] = <int64_t>st
        cdef cute_partition p = cute_partition.__new__(cute_partition)
        p._h = stf_cute_partition_from_leaves(
            p_ext, p_str, p_axes, np_, l_ext, l_str, nl, &pd, &td, &gd)
        if p._h == NULL:
            _raise_last_error("leaves do not describe an exact partition of the padded extents")
        p._rank = rank
        p._grid_rank = grid_rank
        return p

    @property
    def rank(self):
        """Tensor rank (number of public dimensions)."""
        return self._rank

    @property
    def grid_rank(self):
        """Rank of the grid of places."""
        return self._grid_rank

    @property
    def true_dims(self):
        """True tensor extents (C-order tuple of :attr:`rank` entries)."""
        cdef stf_dim4 d
        stf_cute_partition_true_dims(self._h, &d)
        return _native_to_public((d.x, d.y, d.z, d.t), self._rank)

    @property
    def padded_dims(self):
        """Padded tensor extents the leaf strides refer to (C-order tuple)."""
        cdef stf_dim4 d
        stf_cute_partition_padded_dims(self._h, &d)
        return _native_to_public((d.x, d.y, d.z, d.t), self._rank)

    @property
    def grid_dims(self):
        """Extents of the grid of places (C-order tuple of :attr:`grid_rank`
        entries)."""
        cdef stf_dim4 d
        stf_cute_partition_grid_dims(self._h, &d)
        return _native_to_public((d.x, d.y, d.z, d.t), self._grid_rank)

    @property
    def place_leaves(self):
        """Leaves of the place mode as ``(extent, stride, grid_axis)`` tuples,
        last leaf fastest, grid axes C-order."""
        cdef size_t n = stf_cute_partition_num_place_leaves(self._h)
        cdef uint64_t[16] ext
        cdef int64_t[16] str_
        cdef int[16] axes
        if n > 16:
            raise ValueError("at most 16 leaves are supported per mode")
        if n > 0:
            stf_cute_partition_get_place_leaves(self._h, ext, str_, axes)
        return [(ext[i], str_[i], self._grid_rank - 1 - axes[i])
                for i in reversed(range(n))]

    @property
    def local_leaves(self):
        """Leaves of the local mode as ``(extent, stride)`` tuples, last leaf
        fastest."""
        cdef size_t n = stf_cute_partition_num_local_leaves(self._h)
        cdef uint64_t[16] ext
        cdef int64_t[16] str_
        if n > 16:
            raise ValueError("at most 16 leaves are supported per mode")
        if n > 0:
            stf_cute_partition_get_local_leaves(self._h, ext, str_)
        return [(ext[i], str_[i]) for i in reversed(range(n))]

    def place_offset(self, place_index):
        """Linear element offset (in the padded space) of a place's first
        element, given the place's linear index in *place-mode* order (the
        leaf order of :attr:`place_leaves`). Note this is not the execution
        grid's linear place order when tensor dimensions map to grid axes in
        a different order; see :meth:`grid_place_offset`.
        """
        if isinstance(place_index, bool) or not isinstance(place_index, _numbers.Integral):
            raise TypeError(f"place_index must be an integer, got {place_index!r}")
        place_index = int(place_index)
        total = 1
        for extent, _, _ in self.place_leaves:
            total *= extent
        if not 0 <= place_index < total:
            raise ValueError(f"place_index {place_index} out of range for {total} places")
        cdef uint64_t offset = stf_cute_partition_place_offset(self._h, <uint64_t>place_index)
        if offset == 0xffffffffffffffff:
            _raise_last_error(f"place_offset query failed for place_index {place_index}")
        return offset

    def owner(self, coords):
        """Grid coordinates of the place owning the element at ``coords``.

        ``coords`` is a C-order tuple of :attr:`rank` entries (within the
        padded extents); the result is a C-order tuple of :attr:`grid_rank`
        entries. Ownership is closed-form (no sampling); note that physical
        placement of an allocation is page-granular and may only approximate
        this element-level ownership (see :func:`placement_evaluate`).
        """
        coords = tuple(coords) if not isinstance(coords, int) else (coords,)
        if len(coords) != self._rank:
            raise ValueError(f"expected {self._rank} coordinates, got {len(coords)}")
        cdef stf_pos4 c_coords
        rev = tuple(int(c) for c in coords)[::-1] + (0,) * (4 - len(coords))
        c_coords.x = rev[0]
        c_coords.y = rev[1]
        c_coords.z = rev[2]
        c_coords.t = rev[3]
        cdef stf_pos4 out
        if stf_cute_partition_owner(self._h, &c_coords, &out) != 0:
            _raise_last_error(f"owner query failed for coordinates {coords}")
        return _native_to_public((out.x, out.y, out.z, out.t), self._grid_rank)

    def grid_place_offset(self, place_index):
        """Linear element offset (in the padded space) of the first element
        owned by the place at linear index ``place_index`` in the execution
        grid's C-order enumeration (identical to the native linear order).
        """
        cdef stf_dim4 gd
        stf_cute_partition_grid_dims(self._h, &gd)
        cdef uint64_t total = gd.x * gd.y * gd.z * gd.t
        if not 0 <= place_index < total:
            raise ValueError(f"place_index {place_index} out of range for {total} places")
        # Decode the grid-linear index into native grid coordinates
        # (dimension 0 fastest), then dot with the place leaves through their
        # native grid-axis bindings.
        cdef uint64_t rem = <uint64_t>place_index
        native_extents = (gd.x, gd.y, gd.z, gd.t)
        coords = []
        for e in native_extents:
            coords.append(rem % e)
            rem //= e
        cdef size_t n = stf_cute_partition_num_place_leaves(self._h)
        cdef uint64_t[16] ext
        cdef int64_t[16] str_
        cdef int[16] axes
        if n > 0:
            stf_cute_partition_get_place_leaves(self._h, ext, str_, axes)
        cdef int64_t offset = 0
        for i in range(n):
            offset += <int64_t>coords[axes[i]] * str_[i]
        return offset


class placement_stats:
    """Statistics describing how a localized allocation (or a dry-run
    evaluation of one) distributes a tensor over data places."""

    def __init__(self, total_bytes, vm_bytes, block_size, nblocks, nallocs,
                 accuracy, bytes_per_grid_index):
        self.total_bytes = total_bytes
        self.vm_bytes = vm_bytes
        self.block_size = block_size
        self.nblocks = nblocks
        self.nallocs = nallocs
        #: fraction of bytes local to their owner once ownership is quantized
        #: to placement blocks (exact for a cute_partition, a sampled estimate
        #: for a callable mapper)
        self.accuracy = accuracy
        #: bytes owned by each grid position (list indexed by linear grid index)
        self.bytes_per_grid_index = bytes_per_grid_index

    def __repr__(self):
        return (f"placement_stats(total_bytes={self.total_bytes}, nblocks={self.nblocks}, "
                f"nallocs={self.nallocs}, accuracy={self.accuracy:.3f}, "
                f"bytes_per_grid_index={self.bytes_per_grid_index})")


def placement_evaluate(exec_place grid, mapper, data_dims, elemsize, probes=0, block_size=0):
    """Evaluate - without allocating - how a localized allocation would
    distribute a tensor over the places of a grid.

    Runs the exact same block-owner decision procedure as the allocation path
    and returns a :class:`placement_stats`, so a candidate mapping can be
    scored (and its parameters tuned) before committing memory.

    ``mapper`` is a :class:`cute_partition`, a native partition function
    (:class:`native_partition_fn`, see :func:`partition_fn_blocked`), or a
    Python callable
    ``(data_coords, data_dims, grid_dims) -> grid_coords`` where every tuple
    is C-order (``data_coords``/``data_dims`` have ``len(data_dims)`` entries
    and ``grid_dims``/``grid_coords`` the grid's rank). Note the callable
    form crosses the GIL for every probe: the structured/native forms are the
    fast path.

    ``probes`` and ``block_size`` of 0 select the defaults (10 samples per
    block; the allocation granularity queried on device 0, assumed uniform
    across devices, or 2 MiB without a GPU).
    """
    cdef stf_dim4 dims
    cdef stf_dim4 gd
    cdef stf_placement_stats c_stats
    cdef uint64_t c_elemsize
    cdef uint64_t c_probes
    cdef uint64_t c_block_size
    if grid._h == NULL:
        raise RuntimeError("exec_place handle is null")
    stf_exec_place_get_dims(grid._h, &gd)
    cdef size_t grid_size = gd.x * gd.y * gd.z * gd.t
    cdef uint64_t* per_pos = <uint64_t*>malloc(grid_size * sizeof(uint64_t))
    if per_pos == NULL:
        raise MemoryError()

    cdef uintptr_t ptr_val
    cdef int rc
    cdef cute_partition part
    try:
        if isinstance(mapper, cute_partition):
            part = <cute_partition>mapper
            if data_dims is not None and _validate_extents(data_dims, "data_dims") != tuple(part.true_dims):
                raise ValueError(
                    f"data_dims {data_dims} do not match the partition's true extents {part.true_dims} "
                    "(pass None to use the partition's extents)")
            c_elemsize = <uint64_t>elemsize
            c_probes = <uint64_t>probes
            c_block_size = <uint64_t>block_size
            with nogil:
                rc = stf_placement_evaluate_partition(
                    grid._h, part._h, c_elemsize, c_probes, c_block_size, &c_stats, per_pos)
        else:
            public_dims = _validate_extents(data_dims, "data_dims")
            _fill_dim4_c_order(public_dims, &dims, u"data_dims")
            mapper_state = None
            if isinstance(mapper, bool):
                raise TypeError("mapper must not be a bool")
            elif isinstance(mapper, native_partition_fn):
                ptr_val = <uintptr_t>int(mapper)
                if ptr_val == 0:
                    raise ValueError("mapper function pointer must not be NULL")
            elif callable(mapper):
                mapper_state = _make_mapper_callback(
                    mapper, len(public_dims), _exec_place_grid_rank(grid))
                ptr_val = mapper_state.c_ptr
            else:
                raise TypeError(
                    "mapper must be a cute_partition, a native_partition_fn, or a callable")
            c_elemsize = <uint64_t>elemsize
            c_probes = <uint64_t>probes
            c_block_size = <uint64_t>block_size
            with nogil:
                rc = stf_placement_evaluate(
                    grid._h, <stf_get_executor_fn>ptr_val, &dims, c_elemsize, c_probes, c_block_size,
                    &c_stats, per_pos)
            if mapper_state is not None and mapper_state.error is not None:
                raise RuntimeError("the mapper raised during placement evaluation") from mapper_state.error
        if rc != 0:
            _raise_last_error("placement evaluation failed")

        return placement_stats(
            c_stats.total_bytes,
            c_stats.vm_bytes,
            c_stats.block_size,
            c_stats.nblocks,
            c_stats.nallocs,
            c_stats.accuracy,
            [per_pos[i] for i in range(grid_size)])
    finally:
        free(per_pos)


cdef class data_place:
    cdef stf_data_place_handle _h
    cdef object _mapper_callback  # prevent GC of ctypes callback for composite places
    # Transitive Python owners of C++ resources this handle references but does
    # not own (composite grids, green-context views, ...).
    cdef list _owners

    def __cinit__(self):
        self._h = NULL
        self._mapper_callback = None
        self._owners = []

    cdef void _add_owner(self, object owner):
        if owner is not None:
            self._owners.append(owner)

    def __dealloc__(self):
        if self._h != NULL:
            try:
                with nogil:
                    stf_data_place_destroy(self._h)
            except Exception as e:
                print(f"stf.data_place: cleanup failed: {e}")
            self._h = NULL

    @staticmethod
    def device(int dev_id):
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_device(dev_id)
        if p._h == NULL:
            _raise_last_error(f"failed to create data_place for device {dev_id}")
        return p

    @staticmethod
    def locality_domain(int dev_id, int domain_id):
        """Data place whose allocations are localized to one locality
        domain of a device (plain device memory with the fallback
        backend)."""
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_locality_domain(dev_id, domain_id)
        if p._h == NULL:
            _raise_last_error("failed to create locality-domain data place")
        return p

    @staticmethod
    def host():
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_host()
        if p._h == NULL:
            _raise_last_error("failed to create host data_place")
        return p

    @staticmethod
    def managed():
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_managed()
        if p._h == NULL:
            _raise_last_error("failed to create managed data_place")
        return p

    @staticmethod
    def affine():
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_affine()
        if p._h == NULL:
            _raise_last_error("failed to create affine data_place")
        return p

    @staticmethod
    def replicated(exec_place grid=None):
        """One copy of the data per member of ``grid`` (read-only at the
        place). With no argument, the deferred form: replicated over the
        grid of whichever task the dependency is used with (bound at task
        acquisition; a scalar execution place degenerates to affine)."""
        cdef data_place p = data_place.__new__(data_place)
        if grid is None:
            with nogil:
                p._h = stf_data_place_replicated_deferred()
        else:
            with nogil:
                p._h = stf_data_place_replicated(grid._h)
            p._add_owner(grid)
        if p._h == NULL:
            _raise_last_error("failed to create replicated data_place")
        return p

    @staticmethod
    def current_device():
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_current_device()
        if p._h == NULL:
            _raise_last_error("failed to create current_device data_place")
        return p

    @staticmethod
    def green_ctx(green_ctx_view view):
        cdef green_context_helper helper = <green_context_helper>view._helper
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_green_ctx(helper._h, view._idx)
        if p._h == NULL:
            _raise_last_error(f"failed to create green_ctx data_place for index {view._idx}")
        # Retain the view (hence the green-context helper) referenced by the place.
        p._add_owner(view)
        return p

    @staticmethod
    def from_handle(uintptr_t handle):
        """Wrap an existing ``stf_data_place_handle`` (as an integer).

        Takes ownership of the handle: the returned :class:`data_place`
        frees it via ``stf_data_place_destroy`` on destruction. Intended
        for extensibility layers that produce a handle through the STF C
        API and want to hand it to the Python runtime.
        """
        if handle == 0:
            raise ValueError("data_place.from_handle received a null handle")
        cdef data_place p = data_place.__new__(data_place)
        p._h = <stf_data_place_handle>handle
        return p

    @staticmethod
    def composite(exec_place grid, object mapper, *, data_rank=None):
        """Create a composite data place: grid of execution places + partition function.

        The partitioner (mapper) is a callable with signature::

            (data_coords, data_dims, grid_dims) -> grid_coords

        Every argument and the return value are C-order tuples of integers:
        ``data_coords`` and ``data_dims`` have ``data_rank`` entries,
        ``grid_dims`` and the returned ``grid_coords`` have the grid's rank
        (a plain int is accepted for a 1-D grid).

        - *data_coords*: logical position in the data
        - *data_dims*: full shape of the data
        - *grid_dims*: shape of the execution place grid
        - return: position in the grid (which place owns this data element)

        Example — blocked partition along the outermost dimension::

            def blocked_1d(data_coords, data_dims, grid_dims):
                n = data_dims[0]
                nplaces = grid_dims[0]
                part_size = max((n + nplaces - 1) // nplaces, 1)
                return min(data_coords[0] // part_size, nplaces - 1)

            grid = exec_place_grid.from_devices([0, 1])
            dplace = data_place.composite(grid, blocked_1d, data_rank=1)

        Three kinds of partitioner are accepted, distinguished by type:

        ============================================  =============  ==============
        partitioner                                   ``data_rank``  runs in
        ============================================  =============  ==============
        Python callable                               required       Python (FFI)
        :class:`native_partition_fn`                  rejected       C++
        :class:`cute_partition` (via
        :meth:`composite_cute`)                       rejected       C++
        ============================================  =============  ==============

        ``data_rank`` is required for Python callables because the callback
        API is shape-free: the tensor rank cannot be inferred, and it must
        equal the partitioned tensor's number of dimensions. A too-small
        value is detected and raises when the mapper runs; a too-large value
        is indistinguishable from data with leading extent-1 axes and would
        silently change which axes the mapper sees. Native partitioners (from
        :func:`partition_fn_blocked` / :func:`partition_fn_cyclic`) are
        shape-free by construction and reject ``data_rank``.

        What the mapper partitions depends on how the place is used. Shaped
        allocations (``allocate((extents, ...), elemsize=...)``, a
        :class:`DeviceArray` on this place) invoke it with true element
        coordinates of the declared rank. Task-backed logical data currently
        reaches the native layer as a flat byte buffer
        (``stf_logical_data(addr, nbytes)``), so that path accepts only a
        ``data_rank=1`` Python mapper; higher-rank places are rejected instead
        of silently interpreting byte offsets as element coordinates.
        """
        cdef data_place p = data_place.__new__(data_place)
        cdef uintptr_t ptr_val
        cdef object state
        if isinstance(mapper, bool):
            raise TypeError("mapper must be a partition function or a callable, not a bool")
        if isinstance(mapper, native_partition_fn):
            if data_rank is not None:
                raise ValueError(
                    "data_rank only applies to Python callables; a native partition "
                    "function is shape-free")
            ptr_val = <uintptr_t>int(mapper)
            if ptr_val == 0:
                raise ValueError("mapper function pointer must not be NULL")
        elif callable(mapper):
            if data_rank is None:
                raise ValueError(
                    "data_place.composite requires data_rank for a Python mapper "
                    "(the callback is shape-free, so the tensor rank cannot be inferred)")
            state = _make_mapper_callback(mapper, data_rank, _exec_place_grid_rank(grid))
            p._mapper_callback = state
            ptr_val = state.c_ptr
        else:
            raise TypeError(
                "mapper must be callable (data_coords, data_dims, grid_dims) -> grid_coords "
                "or a native_partition_fn")
        with nogil:
            p._h = stf_data_place_composite(grid._h, <stf_get_executor_fn>ptr_val)
        if p._h == NULL:
            _raise_last_error("failed to create composite data_place")
        # The composite place references the grid's sub-place handles and the
        # ctypes mapper closure; retain both for this place's lifetime.
        p._add_owner(grid)
        return p

    @staticmethod
    def composite_cute(exec_place grid, cute_partition partition):
        """Create a composite data place backed by a structured partition.

        Such a place is specific to one tensor (the partition's true extents):
        allocate with ``allocate(dims, elemsize=...)`` using those extents.
        """
        cdef data_place p = data_place.__new__(data_place)
        with nogil:
            p._h = stf_data_place_composite_cute(grid._h, partition._h)
        if p._h == NULL:
            _raise_last_error("failed to create cute composite data_place")
        # The C++ place copies the exec_place (a shared handle) and the
        # partition descriptor by value, so no retain is strictly required;
        # keep the grid alive anyway so both composite constructors share
        # the same lifetime story.
        p._add_owner(grid)
        return p

    @property
    def kind(self) -> str:
        cdef const char* s = stf_data_place_to_string(self._h)
        return s.decode("utf-8") if s != NULL else "unknown"

    @property
    def device_id(self) -> int:
        return stf_data_place_get_device_ordinal(self._h)

    def allocate(self, size_or_dims, stream=None, *, elemsize=1):
        """Allocate memory on this data place.

        Parameters
        ----------
        size_or_dims : int or sequence of int
            Either a byte count, or the tensor extents (C order, at most 4
            dimensions). Composite places require the extents form: their
            partitioner maps element coordinates to places, which a byte
            count alone cannot express.
        stream : optional
            CUDA stream for stream-ordered allocation (int, CudaStream, or
            any object implementing ``__cuda_stream__``).  ``None`` uses the
            default (null) stream.
        elemsize : int, keyword-only
            Size of one element in bytes (extents form only).

        Returns
        -------
        int
            Device (or host) pointer as a Python int.

        Raises
        ------
        STFError
            If the underlying place cannot allocate: ``STFInvalidArgument``
            for a missing or mismatched geometry on a composite place,
            ``STFCudaError`` or ``STFMemoryError`` when the allocation itself
            fails, ``STFError`` if the place type does not support allocation.
        ValueError
            If a byte count is negative.
        """
        cdef uintptr_t s_val = _get_stream_pointer(stream)
        cdef cudaStream_t s = <cudaStream_t>s_val
        cdef stf_dim4 dims
        cdef void* ptr
        cdef uint64_t c_elemsize
        cdef uint64_t c_nbytes
        cdef ptrdiff_t c_size
        if isinstance(size_or_dims, (tuple, list)):
            _fill_dim4_c_order(size_or_dims, &dims, u"extents")
            c_elemsize = <uint64_t>elemsize
            with nogil:
                ptr = stf_data_place_allocate_nd(self._h, &dims, c_elemsize, s)
            # A Python mapper failure during a composite allocation cannot
            # cross the C boundary: it is stashed in the callback state (the
            # native side falls back to place 0). Surface it here, before the
            # generic failure, so misuse raises instead of silently
            # misplacing every block. The fallback-placed allocation, if any,
            # is released first: the caller never sees its pointer.
            if self._mapper_callback is not None and self._mapper_callback.error is not None:
                if ptr != NULL:
                    nbytes_alloc = <uint64_t>elemsize
                    for e in size_or_dims:
                        nbytes_alloc *= <uint64_t>e
                    c_nbytes = <uint64_t>nbytes_alloc
                    with nogil:
                        stf_data_place_deallocate(self._h, ptr, <size_t>c_nbytes, s)
                self._mapper_callback.raise_if_error()
            if ptr == NULL:
                _raise_last_error(
                    f"data_place.allocate failed for extents {tuple(size_or_dims)} x {elemsize} bytes")
        else:
            if elemsize != 1:
                raise ValueError("elemsize is only meaningful with the extents form; pass a tuple of extents")
            if size_or_dims < 0:
                raise ValueError(f"byte count must be non-negative, got {size_or_dims}")
            c_size = <ptrdiff_t>size_or_dims
            with nogil:
                ptr = stf_data_place_allocate(self._h, c_size, s)
            if ptr == NULL:
                _raise_last_error(f"data_place.allocate failed for {size_or_dims} bytes")
        return <uintptr_t>ptr

    def deallocate(self, uintptr_t ptr, size_t nbytes, stream=None):
        """Free memory previously obtained from :meth:`allocate`.

        Parameters
        ----------
        ptr : int
            Pointer returned by :meth:`allocate`.
        nbytes : int
            Size of the original allocation in bytes.
        stream : optional
            CUDA stream for stream-ordered deallocation.
        """
        cdef stf_error_t err
        cdef uintptr_t s_val = _get_stream_pointer(stream)
        cdef cudaStream_t s = <cudaStream_t>s_val
        with nogil:
            err = stf_data_place_deallocate(self._h, <void*>ptr, nbytes, s)
        _check(err, "stf_data_place_deallocate")

    @property
    def allocation_is_stream_ordered(self):
        """Whether allocations on this place are stream-ordered."""
        return bool(stf_data_place_allocation_is_stream_ordered(self._h))


def _collect_mapper_states_from(object obj, list out, set seen):
    """Gather composite-place mapper states reachable from *obj*.

    Composite data places (``data_place.composite``) own a
    ``_MapperCallbackState``; a task that maps data through such a place must
    re-check it after a synchronous submit so a mapper failure surfaces as a
    Python exception rather than silently misplacing data. Owner chains can be
    cyclic (a grid retains its affine composite place, which retains the grid),
    so *seen* guards the recursion by object identity.
    """
    cdef data_place dp
    cdef exec_place ep
    cdef exec_place_grid g
    if obj is None:
        return
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, data_place):
        dp = <data_place>obj
        if dp._mapper_callback is not None and dp._mapper_callback not in out:
            out.append(dp._mapper_callback)
        for owner in dp._owners:
            _collect_mapper_states_from(owner, out, seen)
    elif isinstance(obj, exec_place_grid):
        g = <exec_place_grid>obj
        if g._mapper_keep_alive is not None:
            _collect_mapper_states_from(g._mapper_keep_alive, out, seen)
        for owner in (<exec_place>g)._owners:
            _collect_mapper_states_from(owner, out, seen)
    elif isinstance(obj, exec_place):
        ep = <exec_place>obj
        for owner in ep._owners:
            _collect_mapper_states_from(owner, out, seen)


cdef _raise_first_mapper_error(list states):
    """Re-raise the first captured mapper failure among *states*, if any."""
    for st in states:
        if st.error is not None:
            st.raise_if_error()


cdef _reject_ranked_mapper_on_task_path(list states):
    """Reject Python mappers that need geometry the task path cannot carry."""
    for st in states:
        if st.data_rank > 1:
            raise ValueError(
                f"a data_rank={st.data_rank} Python partition mapper cannot be used "
                "with task-backed logical data: that path currently exposes a flat "
                "rank-1 byte buffer; use data_rank=1 or a native partition function"
            )


cdef class task:
    cdef stf_task_handle _t
    cdef stf_ctx_handle _ctx

    # list of logical data in deps: we need this because we can't exchange
    # dtype/shape easily through the C API of STF
    cdef list _lds_args
    # Retain exec places and per-dep data-place overrides referenced by the
    # task so their C++ handles (and any external CUDA resources they own)
    # outlive the task.
    cdef list _owners
    # Composite-place mapper states referenced by this task's exec place or
    # deps; checked after start() so a mapper failure surfaces as a Python error.
    cdef list _mapper_states
    # Mapper states inherited from the execution place's affine data place.
    # These apply only to dependencies without an explicit data-place override.
    cdef list _default_mapper_states
    cdef bint _has_default_dplace_dep
    # Shared "alive" sentinel from the parent context. See context._alive.
    cdef _AliveFlag _alive
    # Grid rank of the exec place set through set_exec_place (1 = scalar)
    cdef int _grid_rank

    def __cinit__(self, context ctx):
        with nogil:
            self._t = stf_task_create(ctx._ctx)
        if self._t == NULL:
            _raise_last_error("failed to create STF task")
        self._ctx = ctx._ctx
        self._lds_args = []
        self._owners = []
        self._mapper_states = []
        self._default_mapper_states = []
        self._has_default_dplace_dep = False
        self._alive = ctx._alive
        self._grid_rank = 1

    def __dealloc__(self):
        # See stackable_logical_data.__dealloc__ for why a None _alive must
        # be treated as "context already gone" rather than "no parent".
        if self._t != NULL and self._alive is not None and self._alive.alive:
            try:
                with nogil:
                    stf_task_destroy(self._t)
            except Exception as e:
                print(f"stf.task: cleanup failed: {e}")
        self._t = NULL

    def start(self):
        cdef stf_error_t err
        if self._has_default_dplace_dep:
            _reject_ranked_mapper_on_task_path(self._default_mapper_states)
        # This is ignored if this is not a graph task
        _check(stf_task_enable_capture(self._t), "stf_task_enable_capture")

        with nogil:
            err = stf_task_start(self._t)
        _check(err, "stf_task_start")
        # If a composite partition mapper failed during placement, the ctypes
        # callback could not raise; surface it now and end the started task so
        # we do not execute with mis-placed data.
        if self._mapper_states:
            try:
                _raise_first_mapper_error(self._mapper_states)
            except BaseException:
                try:
                    with nogil:
                        err = stf_task_end(self._t)
                    _check(err, "stf_task_end")
                except Exception:
                    pass
                raise

    def end(self):
        cdef stf_error_t err
        with nogil:
            err = stf_task_end(self._t)
        _check(err, "stf_task_end")

    def add_dep(self, object d):
        """
        Accept a `dep` instance created with read(ld), write(ld), or rw(ld).
        """
        if not isinstance(d, dep):
            raise TypeError("add_dep expects read(ld), write(ld) or rw(ld)")
        if not isinstance(d.ld, logical_data):
            raise TypeError(
                "dep payload must be a logical_data for context.task(); "
                "did you mix stackable and non-stackable deps?"
            )

        cdef logical_data ldata = <logical_data> d.ld
        cdef int           mode_int  = int(d.mode)
        cdef stf_access_mode mode_ce = <stf_access_mode> mode_int
        cdef data_place dp
        cdef list states

        if ldata._ctx != self._ctx:
            raise ValueError("dep logical_data belongs to a different context")

        if d.dplace is None:
            self._has_default_dplace_dep = True
            _check(stf_task_add_dep(self._t, ldata._ld, mode_ce), "stf_task_add_dep")
        else:
            if not isinstance(d.dplace, data_place):
                raise TypeError("dep data_place override must be a data_place")
            dp = <data_place> d.dplace
            states = []
            _collect_mapper_states_from(dp, states, set())
            _reject_ranked_mapper_on_task_path(states)
            _check(stf_task_add_dep_with_dplace(self._t, ldata._ld, mode_ce, dp._h), "stf_task_add_dep_with_dplace")
            # Retain the override data place for the task's lifetime.
            self._owners.append(dp)
            for state in states:
                if state not in self._mapper_states:
                    self._mapper_states.append(state)

        self._lds_args.append(ldata)

    def set_symbol(self, str name):
        _check(stf_task_set_symbol(self._t, name.encode()), "stf_task_set_symbol")

    def set_exec_place(self, object exec_p):
        if not isinstance(exec_p, exec_place):
            raise TypeError("set_exec_place expects an exec_place argument")

        cdef exec_place ep = <exec_place> exec_p
        _check(stf_task_set_exec_place(self._t, ep._h), "stf_task_set_exec_place")
        self._grid_rank = _exec_place_grid_rank(ep)
        # Retain the exec place (and its owner chain) for the task's lifetime.
        self._owners.append(ep)
        _collect_mapper_states_from(ep, self._default_mapper_states, set())
        for state in self._default_mapper_states:
            if state not in self._mapper_states:
                self._mapper_states.append(state)

    def stream_ptr(self):
        """Return a :class:`CudaStream` for this task's CUDA stream.

        The returned object implements ``__cuda_stream__`` for direct use
        with ``cuda.compute`` and behaves like an ``int`` (raw pointer)
        for ctypes or PyCUDA.
        """
        cdef CUstream s = stf_task_get_custream(self._t)
        return CudaStream(<uintptr_t>s)

    def get_grid_dims(self):
        """When the task's exec place is a grid, return its C-order shape
        (rank taken from the grid set with :meth:`set_exec_place`).

        Call after start(). Returns None if the task is not on a grid.
        """
        cdef stf_dim4 dims
        if stf_task_get_grid_dims(self._t, &dims) != 0:
            return None
        return _native_to_public((dims.x, dims.y, dims.z, dims.t), self._grid_rank)

    def get_stream_at_index(self, size_t place_index):
        """When the task's exec place is a grid, return the CUstream for the
        given linear index (0 to product of grid dims - 1) as a Python int.

        Call after start(). Raises if not a grid or index invalid.
        """
        cdef CUstream s
        if stf_task_get_custream_at_index(self._t, place_index, &s) != 0:
            raise RuntimeError("task is not on a grid or place_index out of range")
        return <uintptr_t> s

    def get_stream_ptrs(self):
        """Return a list of raw CUstream pointers (as ints), one per place in the grid.

        Convenience for grid tasks. Returns [stream_ptr()] (length 1) for non-grid tasks.
        Call after start().
        """
        dims = self.get_grid_dims()
        if dims is None:
            return [self.stream_ptr()]
        cdef size_t n = 1
        for e in dims:
            n *= e
        return [self.get_stream_at_index(i) for i in range(n)]

    def get_arg(self, index) -> int:
        if self._lds_args[index]._is_token:
           raise RuntimeError("cannot materialize a token argument")

        cdef void *ptr = stf_task_get(self._t, index)
        return <uintptr_t>ptr

    def get_arg_cai(self, index):
        """Return the argument as a CUDA Array Interface v3 object.
        The returned view is only valid while the task is active, i.e. until stf_task_end()
        or the end of the surrounding ``with ctx.task(...)`` block.

        The view advertises no stream (CAI ``stream`` is ``None``). Inside a task
        you must launch your own work on the task stream(s) -- ``stream_ptr()`` for a
        scalar task, or ``get_stream_at_index()`` / ``get_stream_ptrs()`` for a grid --
        and STF has already ordered those streams behind the data's producers, so no
        extra synchronization is required. This also avoids the host-side synchronize
        that consumers such as Numba perform on an advertised integer stream (which is
        illegal during graph capture)."""
        ptr = self.get_arg(index)
        # stream is intentionally left as None here; see _cai_from_pointer().
        return stf_cai(ptr, self._lds_args[index].shape, self._lds_args[index].dtype)

    def args_cai(self):
        """
        Return all non-token buffer arguments as CUDA Array Interface v3 objects.
        Returns None, a single object, or a tuple. Use from non-shipped code (e.g. tests) to
        convert to numba/torch/cupy via from_cuda_array_interface or torch.as_tensor(obj).
        Returned views are only valid while the task is active.
        """
        non_token_cais = [self.get_arg_cai(i) for i in range(len(self._lds_args))
                          if not self._lds_args[i]._is_token]

        if len(non_token_cais) == 0:
            return None
        elif len(non_token_cais) == 1:
            return non_token_cais[0]
        return tuple(non_token_cais)

    # ---- context‑manager helpers -------------------------------
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, object exc_type, object exc, object tb):
        """
        Always called, even if an exception occurred inside the block.
        """
        self.end()
        return False

cdef long long _positive_dim(object value):
    """Coerce *value* to a positive C dimension, rejecting 0/negatives.

    ``dim3`` fields are unsigned, so a 0 or negative dimension would otherwise
    wrap to a bogus launch config instead of failing with a clear Python error.
    """
    cdef long long dim = int(value)
    if dim <= 0:
        raise ValueError(f"grid/block dimensions must be positive, got {value!r}")
    return dim


cdef dim3 _to_dim3(object val):
    """Convert an int or 1-3 element tuple to a dim3 struct."""
    cdef dim3 d
    cdef tuple t
    cdef int n
    if isinstance(val, int):
        d.x = _positive_dim(val); d.y = 1; d.z = 1
        return d
    t = tuple(val)
    n = len(t)
    if n == 1:
        d.x = _positive_dim(t[0]); d.y = 1; d.z = 1
    elif n == 2:
        d.x = _positive_dim(t[0]); d.y = _positive_dim(t[1]); d.z = 1
    elif n == 3:
        d.x = _positive_dim(t[0]); d.y = _positive_dim(t[1]); d.z = _positive_dim(t[2])
    else:
        raise ValueError("grid/block must have 1-3 dimensions")
    return d


cdef class cuda_kernel:
    """Optimized CUDA kernel task with full dependency tracking.

    Unlike a generic ``task`` where the user manually launches work on a
    stream, ``cuda_kernel`` receives the complete kernel description
    (function, grid, block, args) so STF can create native CUDA graph
    kernel nodes, avoiding stream-capture overhead.
    """
    cdef stf_cuda_kernel_handle _k
    cdef stf_ctx_handle _ctx
    cdef list _lds_args
    cdef list _arg_holders  # keep ParamHolder(s) alive until end()
    cdef list _owners       # retain exec places referenced by the kernel
    # Composite-place mapper states referenced by this kernel's exec place.
    cdef list _mapper_states
    # Shared "alive" sentinel from the parent context. See context._alive.
    cdef _AliveFlag _alive

    def __cinit__(self, context ctx):
        with nogil:
            self._k = stf_cuda_kernel_create(ctx._ctx)
        if self._k == NULL:
            _raise_last_error("failed to create STF cuda_kernel")
        self._ctx = ctx._ctx
        self._lds_args = []
        self._arg_holders = []
        self._owners = []
        self._mapper_states = []
        self._alive = ctx._alive

    def __dealloc__(self):
        # See stackable_logical_data.__dealloc__ for why a None _alive must
        # be treated as "context already gone" rather than "no parent".
        if self._k != NULL and self._alive is not None and self._alive.alive:
            try:
                with nogil:
                    stf_cuda_kernel_destroy(self._k)
            except Exception as e:
                print(f"stf.cuda_kernel: cleanup failed: {e}")
        self._k = NULL

    def start(self):
        cdef stf_error_t err
        if self._lds_args:
            _reject_ranked_mapper_on_task_path(self._mapper_states)
        with nogil:
            err = stf_cuda_kernel_start(self._k)
        _check(err, "stf_cuda_kernel_start")
        if self._mapper_states:
            try:
                _raise_first_mapper_error(self._mapper_states)
            except BaseException:
                try:
                    with nogil:
                        err = stf_cuda_kernel_end(self._k)
                    _check(err, "stf_cuda_kernel_end")
                except Exception:
                    pass
                raise

    def end(self):
        cdef stf_error_t err
        with nogil:
            err = stf_cuda_kernel_end(self._k)
        _check(err, "stf_cuda_kernel_end")
        self._arg_holders.clear()

    def add_dep(self, object d):
        if not isinstance(d, dep):
            raise TypeError("add_dep expects read(ld), write(ld) or rw(ld)")
        if not isinstance(d.ld, logical_data):
            raise TypeError(
                "dep payload must be a logical_data for context.cuda_kernel(); "
                "did you mix stackable and non-stackable deps?"
            )
        cdef logical_data ldata = <logical_data>d.ld
        cdef int mode_int = int(d.mode)
        cdef stf_access_mode mode_ce = <stf_access_mode>mode_int
        if ldata._ctx != self._ctx:
            raise ValueError("dep logical_data belongs to a different context")

        _check(stf_cuda_kernel_add_dep(self._k, ldata._ld, mode_ce), "stf_cuda_kernel_add_dep")
        self._lds_args.append(ldata)

    def set_symbol(self, str name):
        _check(stf_cuda_kernel_set_symbol(self._k, name.encode()), "stf_cuda_kernel_set_symbol")

    def set_exec_place(self, object exec_p):
        if not isinstance(exec_p, exec_place):
            raise TypeError("set_exec_place expects an exec_place argument")
        cdef exec_place ep = <exec_place>exec_p
        _check(stf_cuda_kernel_set_exec_place(self._k, ep._h), "stf_cuda_kernel_set_exec_place")
        # Retain the exec place (and its owner chain) for the kernel's lifetime.
        self._owners.append(ep)
        _collect_mapper_states_from(ep, self._mapper_states, set())

    def get_arg(self, int index) -> int:
        if self._lds_args[index]._is_token:
            raise RuntimeError("cannot materialize a token argument")
        cdef void* ptr = stf_cuda_kernel_get_arg(self._k, index)
        return <uintptr_t>ptr

    def get_arg_cai(self, int index):
        ptr = self.get_arg(index)
        return stf_cai(ptr, self._lds_args[index].shape, self._lds_args[index].dtype)

    def launch(self, kernel, grid, block, args, size_t shmem=0):
        """Launch a CUDA kernel through STF.

        Parameters
        ----------
        kernel : cuda.core.Kernel or int
            Compiled kernel object (``cuda.core.Kernel``) or raw
            ``CUfunction`` handle as an integer.
        grid : int or tuple
            Grid dimensions (up to 3D).
        block : int or tuple
            Block dimensions (up to 3D).
        args : list
            Kernel arguments.  ``int`` values are treated as device
            pointers (matching ``cuda.core.launch`` conventions);
            use ``ctypes`` or ``numpy`` scalars for typed values.
        shmem : int, optional
            Dynamic shared memory in bytes (default 0).
        """
        from cuda.core._kernel_arg_handler import ParamHolder

        cdef uintptr_t func_handle
        if hasattr(kernel, '_handle'):
            handle = kernel._handle
            try:
                from cuda.bindings.driver import CUkernel as _CUkernel
                if isinstance(handle, _CUkernel):
                    from cuda.bindings.driver import cuKernelGetFunction
                    err, cufunc = cuKernelGetFunction(handle)
                    if int(err) != 0:
                        raise RuntimeError(
                            f"cuKernelGetFunction failed with error {err}")
                    func_handle = <uintptr_t>int(cufunc)
                else:
                    func_handle = <uintptr_t>int(handle)
            except ImportError:
                func_handle = <uintptr_t>int(handle)
        else:
            func_handle = <uintptr_t>int(kernel)

        cdef dim3 grid_dim = _to_dim3(grid)
        cdef dim3 block_dim = _to_dim3(block)

        holder = ParamHolder(tuple(args))
        cdef const void** raw_args = <const void**><uintptr_t>(holder.ptr)

        _check(stf_cuda_kernel_add_desc_cufunc(
            self._k, <CUfunction>func_handle,
            grid_dim, block_dim, shmem,
            <int>len(args), raw_args), "stf_cuda_kernel_add_desc_cufunc")

        self._arg_holders.append(holder)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, object exc_type, object exc, object tb):
        self.end()
        return False


# ---------------------------------------------------------------------------
# host_launch helpers: C callback trampoline and Python payload destructor
# ---------------------------------------------------------------------------

cdef void _python_payload_destructor(void* data) noexcept with gil:
    """Release the Python payload tuple when C++ destroys the host_launch scope."""
    cdef PyObject* obj = (<PyObject**>data)[0]
    Py_XDECREF(obj)

cdef void _host_launch_trampoline(stf_host_launch_deps_handle deps_h) noexcept with gil:
    """C callback that unpacks deps as numpy arrays and calls the Python fn.

    Runs on a CUDA host thread and must not let a Python exception escape (the
    C signature is ``noexcept``). Any exception raised by ``fn`` is captured in
    the context-owned error sink so blocking wait()/finalize() or an explicit
    check_errors() can re-raise it on the caller's thread.

    Token dependencies are ordering-only: they carry no buffer, so they are
    added to STF for scheduling but skipped when materializing ndarray
    positional arguments for ``fn``.
    """
    cdef PyObject** payload_ptr_ptr = <PyObject**>stf_host_launch_deps_get_user_data(deps_h)
    cdef object payload = <object>(payload_ptr_ptr[0])
    fn, user_args, dep_meta, error_sink = payload

    cdef size_t ndeps = stf_host_launch_deps_size(deps_h)
    dep_arrays = []
    cdef size_t i
    cdef void* ptr
    cdef size_t nbytes
    try:
        for i in range(ndeps):
            shape, dtype, is_token = dep_meta[i]
            if is_token:
                # Ordering-only dependency: do not materialize or pass to fn.
                continue
            ptr = stf_host_launch_deps_get(deps_h, i)
            nbytes = stf_host_launch_deps_get_size(deps_h, i)
            dt = np.dtype(dtype)
            cbuf = (ctypes.c_char * nbytes).from_address(<uintptr_t>ptr)
            arr = np.frombuffer(cbuf, dtype=dt).reshape(shape)
            dep_arrays.append(arr)

        fn(*dep_arrays, *user_args)
    except BaseException as exc:
        # Never propagate out of the noexcept trampoline; record for later.
        if error_sink is not None:
            error_sink.append(exc)

cdef class async_resources:
    """Shareable ``async_resources_handle`` for STF contexts.

    Wraps the C++ ``async_resources_handle``. Reusing a single instance
    across multiple ``context`` constructions lets the graph backend amortize
    graph-instantiation cost and lets every context share the same per-place
    stream pools. Mirrors the C++ pattern::

        async_resources_handle h;
        for (...) {
            graph_ctx ctx(stream, h);   // or stream_ctx(stream, h)
            // ...
            ctx.finalize();
        }

    The handle must outlive every context it was passed to: ``finalize()``
    those contexts before dropping the Python handle.
    """
    cdef stf_async_resources_handle _h

    def __cinit__(self):
        with nogil:
            self._h = stf_async_resources_create()
        if self._h == NULL:
            _raise_last_error("failed to create stf async_resources handle")

    def __dealloc__(self):
        if self._h != NULL:
            with nogil:
                stf_async_resources_destroy(self._h)
            self._h = <stf_async_resources_handle>NULL

    def __repr__(self):
        return f"async_resources(handle={<uintptr_t>self._h})"


cdef inline data_place _data_place_or_current_device(data_place where):
    # the default data place of a raw allocation (see stf_ctx_allocate)
    return data_place.current_device() if where is None else where


cdef class context:
    cdef stf_ctx_handle _ctx
    # Is this a context that we have borrowed ?
    cdef bint _borrowed
    # Python-only primary-context retain. This is intentionally kept out of the
    # C++ core and exists only to shield Python interop with frameworks that
    # share and later release CUDA primary contexts.
    cdef _PrimaryContextPin _pin
    # Shared "alive" sentinel: an _AliveFlag whose .alive bint is flipped to
    # False by finalize(). Every child wrapper (logical_data, task, ...)
    # created from this context holds the same _AliveFlag by reference and
    # consults it before calling its C destroy in __dealloc__. This prevents
    # use-after-free when a child outlives its context (e.g. a logical_data
    # still on the Python stack when the next test's context creation /
    # numba kernel rebinds the CUDA primary context).
    cdef _AliveFlag _alive
    # Keep-alive reference to a caller-provided async_resources, if any,
    # so Python-side GC cannot destroy it while this context still uses it.
    cdef async_resources _handle_ref
    # Exceptions raised by host_launch Python callbacks are captured here
    # (callbacks run on a CUDA host thread through a ``noexcept`` trampoline
    # that must not let exceptions escape). Blocking wait()/finalize() re-raise
    # them; caller-stream contexts surface them through check_errors().
    cdef object _callback_errors
    # True when this context was created bound to a caller-owned stream, in
    # which case finalize() is asynchronous and cannot itself report callbacks
    # that have not run yet.
    cdef bint _has_stream
    # Retain the caller-provided stream object (if any) for the whole lifetime
    # of the context: STF emits work on it and, for caller-stream contexts,
    # finalize() is asynchronous, so the stream must not be torn down early.
    cdef object _stream_ref

    def __cinit__(self, bint use_graph=False, bint borrowed=False,
                  stream=None, async_resources handle=None):
        """Create an STF context.

        Parameters
        ----------
        use_graph : bool, default False
            If ``True``, use the CUDA-graph backend (equivalent to C++
            ``graph_ctx``). Otherwise the default stream backend.
        borrowed : bool, default False
            Internal: wrap an externally-owned ``stf_ctx_handle``.
        stream : optional
            CUDA stream to inherit (any object implementing the
            ``__cuda_stream__`` protocol, or a pointer-valued int).
            When provided, STF emits its work on top of this stream
            instead of picking one from its internal pool. Mirrors the
            C++ ``stream_ctx ctx(stream)`` / ``graph_ctx ctx(stream)``.
        handle : async_resources, optional
            Shareable resources handle. Reusing one across many contexts
            lets the graph backend cache instantiated graphs and lets the
            stream backend reuse its stream pools. Mirrors the C++
            ``stream_ctx ctx(stream, handle)`` / ``graph_ctx ctx(stream,
            handle)``.
        """
        self._ctx = <stf_ctx_handle>NULL
        self._borrowed = borrowed
        self._pin = None
        self._alive = _AliveFlag()
        self._handle_ref = None
        self._callback_errors = []
        self._has_stream = (stream is not None)
        self._stream_ref = stream
        if borrowed:
            return

        cdef bint has_overrides = (stream is not None) or (handle is not None)
        cdef stf_ctx_options opts
        cdef uintptr_t stream_val = 0

        # Resolve the stream pointer before retaining the primary-context pin:
        # _get_stream_pointer raises on malformed stream arguments, and a pin
        # acquired here would leak because _PrimaryContextPin.__dealloc__ is a
        # deliberate no-op and __dealloc__ only sees _ctx == NULL.
        if stream is not None:
            stream_val = _get_stream_pointer(stream)

        self._pin = _PrimaryContextPin()

        if has_overrides:
            opts.backend = STF_BACKEND_GRAPH if use_graph else STF_BACKEND_STREAM
            # has_stream distinguishes "user explicitly passed a stream" from
            # "user omitted stream" (unlike nullptr, which is a valid NULL stream).
            if stream is not None:
                opts.has_stream = 1
            else:
                opts.has_stream = 0
            opts.stream = <cudaStream_t>stream_val
            if handle is not None:
                opts.handle = handle._h
                self._handle_ref = handle
            else:
                opts.handle = <stf_async_resources_handle>NULL
            with nogil:
                self._ctx = stf_ctx_create_ex(&opts)
        elif use_graph:
            with nogil:
                self._ctx = stf_ctx_create_graph()
        else:
            with nogil:
                self._ctx = stf_ctx_create()

        if self._ctx == NULL:
            self._handle_ref = None
            self._pin.release()
            self._pin = None
            _raise_last_error("failed to create STF context")

    cdef borrow_from_handle(self, stf_ctx_handle ctx_handle):
        if self._ctx != NULL:
            raise RuntimeError("context already initialized")

        if not self._borrowed:
            raise RuntimeError("cannot call borrow_from_handle on this context")

        self._ctx = ctx_handle

    def __repr__(self):
        return f"context(handle={<uintptr_t>self._ctx}, borrowed={self._borrowed})"

    def __dealloc__(self):
        if self._borrowed:
            self._ctx = <stf_ctx_handle>NULL
            return

        if self._ctx != NULL:
            if self._alive is not None:
                self._alive.alive = False
            try:
                warnings.warn(
                    "cuda.stf._experimental.context was garbage-collected without an explicit finalize(); "
                    "STF/CUDA resources were abandoned. Call finalize() explicitly or use "
                    "'with cuda.stf._experimental.context(...) as ctx:'.",
                    ResourceWarning,
                )
            except Exception:
                pass
            self._ctx = <stf_ctx_handle>NULL

    def check_errors(self):
        """Re-raise the first pending host_launch callback exception, if any.

        host_launch callbacks run asynchronously on a CUDA host thread through
        a ``noexcept`` trampoline, so their exceptions cannot propagate at the
        point of failure. Blocking :meth:`wait` and blocking :meth:`finalize`
        call this automatically. For caller-stream contexts (where finalize is
        asynchronous), call this yourself once you have established that the
        work completed (e.g. after synchronizing the caller stream). Each call
        surfaces and clears one pending error; returns ``None`` when there are
        none.
        """
        if self._callback_errors:
            raise self._callback_errors.pop(0)

    def finalize(self):
        cdef _PrimaryContextPin pin = self._pin

        if self._borrowed:
            raise RuntimeError("cannot finalize borrowed context")

        # Flip the shared sentinel first so every surviving child wrapper
        # turns its __dealloc__ into a no-op. Idempotent: safe to call twice
        # (e.g. explicit finalize() then implicit one via __dealloc__).
        if self._alive is not None:
            self._alive.alive = False

        cdef stf_ctx_handle h = self._ctx
        cdef bint was_blocking = not self._has_stream
        self._pin = None
        cdef stf_error_t err = STF_SUCCESS
        if h != NULL:
            self._ctx = NULL
            with nogil:
                err = stf_ctx_finalize(h)
        else:
            self._ctx = NULL

        # Drop the keep-alive on the shared async_resources once no pending
        # work can still reference it. For a default context stf_ctx_finalize()
        # has blocked until all work -- including the queued resource release --
        # completed, so it is safe to release now. For a caller-stream context
        # finalize() is asynchronous: that release runs later on the caller's
        # stream, so destroying the async_resources here (when e.g. a temporary
        # ``handle=async_resources()`` has no other reference) would free it
        # before that work runs. Keep it on the context object until __dealloc__
        # instead; the caller must synchronize their stream before releasing or
        # reusing resources (see the finalize() semantics documented above), so
        # by the time this context is collected the stream work has completed.
        if was_blocking:
            self._handle_ref = None

        if pin is not None:
            pin.release()

        _check(err, "stf_ctx_finalize")

        # For non-caller-stream contexts stf_ctx_finalize blocks, so any
        # host_launch callback has run: surface its exception. Caller-stream
        # contexts finalize asynchronously and must use check_errors() after
        # synchronizing their stream, since the callback may not have run yet.
        if was_blocking:
            self.check_errors()

    def __enter__(self):
        return self

    def __exit__(self, object exc_type, object exc, object tb):
        if not self._borrowed:
            self.finalize()
        return False

    @property
    def place_resources(self):
        """Borrowed reference to this context's per-place stream-pool registry.

        The returned :class:`exec_place_resources` is owned by the context;
        do **not** keep references to it (or to streams it has handed out)
        past :meth:`finalize`. Useful for sharing pools between STF code and
        standalone places-layer calls within one context's lifetime.
        """
        if self._ctx == NULL:
            raise STFError("context has been finalized")
        cdef stf_exec_place_resources_handle h = stf_ctx_get_place_resources(self._ctx)
        return exec_place_resources._borrow_from(h)

    def fence(self):
        """Return a CUDA stream that completes when all pending tasks finish.

        Provides a non-blocking synchronization point: the returned stream
        will be signaled once every task submitted so far has completed.
        Unlike ``finalize()``, this does **not** destroy the context, so
        more tasks can be submitted afterwards.

        Returns
        -------
        int
            Raw ``CUstream`` handle as a Python integer (suitable for
            ``cudaStreamSynchronize`` via ctypes, PyCUDA, etc.).

        Examples
        --------
        >>> ctx = stf.context()
        >>> ld = ctx.logical_data(np.zeros(8, dtype=np.float32))
        >>> with ctx.task(ld.rw()):
        ...     pass
        >>> stream = ctx.fence()
        >>> # cudaStreamSynchronize(stream) to wait for completion
        >>> ctx.finalize()
        """
        if self._ctx == NULL:
            raise STFError("context handle is NULL")
        cdef CUstream s
        with nogil:
            s = stf_fence(self._ctx)
        return <uintptr_t>s

    def wait(self, ld not None):
        """Synchronize and return a logical data's contents as a numpy array.

        Like C++ ``ctx.wait(ldata)``, this blocks until the data is
        available and returns a host copy.  The context remains usable
        afterwards, unlike ``finalize()``.

        Parameters
        ----------
        ld : logical_data
            The logical data whose contents should be retrieved.

        Returns
        -------
        numpy.ndarray
            A new numpy array with the same shape and dtype as ``ld``.

        Examples
        --------
        >>> ctx = stf.context()
        >>> lSum = ctx.logical_data(np.zeros(1, dtype=np.float64))
        >>> # ... submit tasks that write to lSum ...
        >>> result = ctx.wait(lSum)   # blocks, returns numpy array
        >>> print(result[0])          # context still usable
        >>> ctx.finalize()
        """
        if self._ctx == NULL:
            raise STFError("context handle is NULL")
        if not isinstance(ld, logical_data):
            raise TypeError("wait() requires a logical_data object")
        cdef logical_data ldata = <logical_data>ld
        if ldata._ctx != self._ctx:
            raise ValueError("logical_data belongs to a different context")
        import numpy as np
        cdef object buf = np.empty(ldata._shape, dtype=ldata._dtype)
        cdef Py_buffer pybuf
        PyObject_GetBuffer(buf, &pybuf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)
        cdef void* ptr = pybuf.buf
        cdef size_t sz = <size_t>pybuf.len
        cdef stf_error_t rc
        try:
            with nogil:
                rc = stf_ctx_wait(self._ctx, ldata._ld, ptr, sz)
        finally:
            PyBuffer_Release(&pybuf)
        _check(rc, "stf_ctx_wait")
        # wait() blocks until the data is ready, so any host_launch callback
        # ordered before it has run; surface a captured exception if present.
        self.check_errors()
        return buf

    def logical_data(self, object buf, data_place dplace=None, str name=None):
        """
        Create and return a `logical_data` object bound to this context [PRIMARY API].

        This is the primary function for creating logical data from existing buffers.
        It supports both Python buffer protocol objects and CUDA Array Interface objects,
        with explicit data_place specification for optimal STF data movement strategies.

        Parameters
        ----------
        buf : any buffer‑supporting Python object or __cuda_array_interface__ object
              (NumPy array, Warp array, CuPy array, bytes, bytearray, memoryview, …)
        dplace : data_place, optional
              Specifies where the buffer is located (host, device, managed, affine).
              Defaults to data_place.host() for backward compatibility.
              Essential for GPU arrays - use data_place.device() for optimal performance.
        name : str, optional
              Symbol name for debugging and DOT graph output.

        Examples
        --------
        >>> # Host memory (explicit - recommended)
        >>> host_place = data_place.host()
        >>> ld = ctx.logical_data(numpy_array, host_place)
        >>>
        >>> # GPU device memory (recommended for CUDA arrays)
        >>> device_place = data_place.device(0)
        >>> ld = ctx.logical_data(warp_array, device_place)
        >>>
        >>> # With a symbol name for debugging
        >>> ld = ctx.logical_data(numpy_array, name="X")
        >>>
        >>> # Backward compatibility (defaults to host)
        >>> ld = ctx.logical_data(numpy_array)  # Same as specifying host

        Note
        ----
        For GPU arrays (Warp, CuPy, etc.), always specify data_place.device()
        for zero-copy performance and correct memory management.
        """
        return logical_data(self, buf, dplace, name=name)


    def logical_data_empty(self, shape, dtype=None, str name=None):
        """
        Create logical data with uninitialized values.

        Equivalent to numpy.empty() but for STF logical data.

        Parameters
        ----------
        shape : tuple
            Shape of the array
        dtype : numpy.dtype, optional
            Data type. Defaults to np.float64.
        name : str, optional
            Symbol name for debugging and DOT graph output.

        Returns
        -------
        logical_data
            New logical data with uninitialized values

        Examples
        --------
        >>> # Create uninitialized array (fast but contains garbage)
        >>> ld = ctx.logical_data_empty((100, 100), dtype=np.float32)

        >>> # Fast allocation without initialization
        >>> ld = ctx.logical_data_empty((50, 50, 50), name="tmp")
        """
        if dtype is None:
            dtype = np.float64
        return logical_data.init_by_shape(self, shape, dtype, name)

    def logical_data_full(self, shape, fill_value, dtype=None, where=None, exec_place=None, str name=None):
        """
        Create logical data initialized with a constant value.

        Similar to numpy.full(), this creates a new logical data with the given
        shape and fills it with fill_value.

        Parameters
        ----------
        shape : tuple
            Shape of the array
        fill_value : scalar
            Value to fill the array with
        dtype : numpy.dtype, optional
            Data type. If None, infer from fill_value.
        where : data_place, optional
            Data placement for initialization. Defaults to current device.
        exec_place : exec_place, optional
            Execution place for the fill operation. Defaults to current device.
            Note: exec_place.host() is not yet supported.
        name : str, optional
            Symbol name for debugging and DOT graph output.

        Returns
        -------
        logical_data
            New logical data initialized with fill_value

        Examples
        --------
        >>> # Create array filled with epsilon0 on current device
        >>> ld = ctx.logical_data_full((100, 100), 8.85e-12, dtype=np.float64)

        >>> # Create array on host memory
        >>> ld = ctx.logical_data_full((50, 50), 1.0, where=data_place.host())

        >>> # With a symbol name
        >>> ld = ctx.logical_data_full((200, 200), 0.0, name="epsilon")
        """
        return _logical_data_full(self, shape, fill_value, dtype, where, exec_place, name)

    def logical_data_zeros(self, shape, dtype=None, where=None, exec_place=None, str name=None):
        """
        Create logical data filled with zeros.

        Equivalent to numpy.zeros() but for STF logical data.

        Parameters
        ----------
        shape : tuple
            Shape of the array
        dtype : numpy.dtype, optional
            Data type. Defaults to np.float64.
        where : data_place, optional
            Data placement. Defaults to current device.
        exec_place : exec_place, optional
            Execution place for the fill operation. Defaults to current device.
        name : str, optional
            Symbol name for debugging and DOT graph output.

        Returns
        -------
        logical_data
            New logical data filled with zeros

        Examples
        --------
        >>> # Create zero-filled array
        >>> ld = ctx.logical_data_zeros((100, 100), dtype=np.float32)

        >>> # Create on host memory with a name
        >>> ld = ctx.logical_data_zeros((50, 50), where=data_place.host(), name="Z")
        """
        dtype = _logical_data_default_dtype(dtype)
        return self.logical_data_full(shape, 0.0, dtype, where, exec_place, name)

    def logical_data_ones(self, shape, dtype=None, where=None, exec_place=None, str name=None):
        """
        Create logical data filled with ones.

        Equivalent to numpy.ones() but for STF logical data.

        Parameters
        ----------
        shape : tuple
            Shape of the array
        dtype : numpy.dtype, optional
            Data type. Defaults to np.float64.
        where : data_place, optional
            Data placement. Defaults to current device.
        exec_place : exec_place, optional
            Execution place for the fill operation. Defaults to current device.
        name : str, optional
            Symbol name for debugging and DOT graph output.

        Returns
        -------
        logical_data
            New logical data filled with ones

        Examples
        --------
        >>> # Create ones-filled array
        >>> ld = ctx.logical_data_ones((100, 100), dtype=np.float32)

        >>> # Create on specific device with a name
        >>> ld = ctx.logical_data_ones((50, 50), name="ones")
        """
        dtype = _logical_data_default_dtype(dtype)
        return self.logical_data_full(shape, 1.0, dtype, where, exec_place, name)

    def allocate(self, size_t size, *, bint cached=False, data_place where=None):
        """Allocate ``size`` bytes through this context's allocator; returns
        the raw pointer as an ``int``.

        ``where`` is the :class:`data_place` to allocate on; ``None`` is the
        current device.

        ``cached=True`` uses the context's current allocator (a cached block
        allocator by default), ``cached=False`` its uncached one. Like every
        STF operation the allocation is asynchronous with respect to the
        context: complete on the stream :meth:`fence` returns. The allocator
        decides whether it can serve a raw allocation (stream-ordered ones
        can; the graph backend's node allocator cannot and the call raises)."""
        if self._ctx == NULL:
            raise STFError("context handle is NULL")
        cdef data_place dp = _data_place_or_current_device(where)
        cdef void* p
        with nogil:
            p = stf_ctx_allocate(self._ctx, size, dp._h, 1 if cached else 0)
        if p == NULL:
            _raise_last_error("stf_ctx_allocate")
        return <size_t> p

    def deallocate(self, size_t ptr, size_t size, *, bint cached=False, data_place where=None):
        """Return memory from :meth:`allocate` (same ``cached`` and ``where``). The
        memory must no longer be in use."""
        if self._ctx == NULL:
            raise STFError("context handle is NULL")
        cdef data_place dp = _data_place_or_current_device(where)
        cdef stf_error_t err
        with nogil:
            err = stf_ctx_deallocate(self._ctx, <void*> ptr, size, dp._h, 1 if cached else 0)
        _check(err, "stf_ctx_deallocate")

    def token(self):
        return logical_data.token(self)

    def task(self, *args, symbol=None):
        """
        Create a `task`

        Example
        -------
        >>> t = ctx.task(read(lX), rw(lY), symbol="axpy")
        >>> t.start()
        >>> t.end()
        """
        exec_place_set = False
        t = task(self)          # construct with this context
        if symbol is not None:
            t.set_symbol(symbol)
        for d in args:
            if isinstance(d, dep):
                t.add_dep(d)
            elif isinstance(d, exec_place):
                if exec_place_set:
                      raise ValueError("Only one exec_place can be given")
                t.set_exec_place(d)
                exec_place_set = True
            elif hasattr(d, "_as_stf_exec_place"):
                if exec_place_set:
                    raise ValueError("Only one exec_place can be given")
                converted = d._as_stf_exec_place()
                if not isinstance(converted, exec_place):
                    raise TypeError(
                        "_as_stf_exec_place() must return a cuda.stf exec_place"
                    )
                t.set_exec_place(converted)
                exec_place_set = True
            else:
                raise TypeError(
                    "Arguments must be dependency objects or an exec_place"
                )
        return t

    def cuda_kernel(self, *args, symbol=None):
        """Create an optimized CUDA kernel task.

        Accepts the same positional dep/exec_place arguments as
        ``ctx.task()``, but the resulting object exposes a ``launch()``
        method that describes a kernel to STF directly (enabling native
        graph-kernel nodes instead of stream capture).

        Example
        -------
        >>> with ctx.cuda_kernel(lX.read(), lY.rw(), symbol="axpy") as k:
        ...     dX, dY = k.get_arg(0), k.get_arg(1)
        ...     k.launch(kernel, grid=(4,), block=(256,),
        ...              args=[ctypes.c_int(N), ctypes.c_double(alpha), dX, dY])
        """
        exec_place_set = False
        k = cuda_kernel(self)
        if symbol is not None:
            k.set_symbol(symbol)
        for d in args:
            if isinstance(d, dep):
                k.add_dep(d)
            elif isinstance(d, exec_place):
                if exec_place_set:
                    raise ValueError("Only one exec_place can be given")
                k.set_exec_place(d)
                exec_place_set = True
            elif hasattr(d, "_as_stf_exec_place"):
                if exec_place_set:
                    raise ValueError("Only one exec_place can be given")
                converted = d._as_stf_exec_place()
                if not isinstance(converted, exec_place):
                    raise TypeError(
                        "_as_stf_exec_place() must return a cuda.stf exec_place"
                    )
                k.set_exec_place(converted)
                exec_place_set = True
            else:
                raise TypeError(
                    "Arguments must be dependency objects or an exec_place"
                )
        return k

    def host_launch(self, *deps, fn, args=None, symbol=None):
        """Schedule a host callback with dependency tracking.

        Deps (positional) are auto-unpacked as numpy arrays and passed as
        the first N arguments to ``fn``.  Extra user data goes through
        ``args`` and is appended after the dep arrays.

        Example::

            ctx.host_launch(lX.read(), fn=lambda x: print(x.sum()))
            ctx.host_launch(lX.read(), lY.read(), fn=check, args=[result])
        """
        if args is None:
            user_args = ()
        else:
            user_args = tuple(args)

        cdef logical_data ldata
        dep_meta = []
        for d in deps:
            if not isinstance(d, dep):
                raise TypeError(
                    "Positional arguments must be dep objects "
                    "(use ld.read(), ld.write(), or ld.rw())")
            if not isinstance(d.ld, logical_data):
                raise TypeError(
                    "host_launch deps must come from logical_data "
                    "(non-stackable context)"
                )
            ldata = <logical_data>d.ld
            if ldata._ctx != self._ctx:
                raise ValueError("dep logical_data belongs to a different context")
            dep_meta.append((ldata._shape, ldata._dtype, bool(ldata._is_token)))

        payload = (fn, user_args, dep_meta, self._callback_errors)
        Py_INCREF(payload)
        cdef PyObject* payload_ptr = <PyObject*>payload

        cdef stf_host_launch_handle h
        cdef int mode_ce
        cdef stf_error_t err
        with nogil:
            h = stf_host_launch_create(self._ctx)
        if h == NULL:
            Py_XDECREF(<PyObject*>payload)
            _raise_last_error("failed to create STF host_launch")
        try:
            if symbol is not None:
                sym_bytes = symbol.encode("utf-8")
                _check(stf_host_launch_set_symbol(h, sym_bytes), "stf_host_launch_set_symbol")
            for d in deps:
                ldata = <logical_data>d.ld
                mode_ce = <int>d.mode
                _check(stf_host_launch_add_dep(h, ldata._ld, <stf_access_mode>mode_ce), "stf_host_launch_add_dep")
            _check(stf_host_launch_set_user_data(
                h, &payload_ptr, sizeof(PyObject*), _python_payload_destructor), "stf_host_launch_set_user_data")
            # Submit may enter a CUDA call that waits for a running host
            # function. If that function is the Python callback of an earlier
            # host_launch, it is waiting for the GIL: release it here (see the
            # GIL policy above the extern block).
            with nogil:
                err = stf_host_launch_submit(h, _host_launch_trampoline)
            _check(err, "stf_host_launch_submit")
        finally:
            with nogil:
                err = stf_host_launch_destroy(h)
            _check(err, "stf_host_launch_destroy")


# ===========================================================================
# Stackable bindings. The classes below mirror the non-stackable surface,
# but every C call goes through the stf_stackable_* entry points so logical
# data is auto-pushed across nested scopes (push_graph / push_while /
# push_repeat).
# ===========================================================================

cdef class stackable_logical_data:
    cdef stf_logical_data_handle _ld
    cdef stf_ctx_handle _ctx

    cdef object _dtype
    cdef tuple  _shape
    cdef int    _ndim
    cdef size_t _len
    cdef str    _symbol
    cdef readonly bint _is_token
    cdef object _source_buf
    # Read-only inputs (const CAI export or non-writable Py buffers) may not be
    # requested with write()/rw(); STF would otherwise mutate memory the
    # producer promised was immutable.
    cdef readonly bint _readonly
    # When the source is exposed through the Python buffer protocol we keep the
    # Py_buffer export active for the whole lifetime of the logical_data: STF
    # registers view.buf/view.len and may touch that range asynchronously, so
    # the export must not be released until teardown.
    cdef Py_buffer _view
    cdef bint _has_view
    # Shared "alive" sentinel from the parent stackable_context. See
    # context._alive for the rationale.
    cdef _AliveFlag _alive

    def __cinit__(self):
        self._ld = NULL
        self._ctx = NULL
        self._len = 0
        self._dtype = None
        self._shape = ()
        self._ndim = 0
        self._symbol = None
        self._is_token = False
        self._source_buf = None
        self._readonly = False
        self._has_view = False
        self._alive = None

    def __dealloc__(self):
        # We must only call into STF when the parent context is still alive.
        # Note: a None _alive may be seen here even though it was set in the
        # constructor: Cython's tp_clear is called before tp_dealloc when
        # breaking reference cycles, and it resets _alive to Py_None. In that
        # case the safe action is to skip the destroy call (the parent will
        # tear down the underlying handle, or the GC will reclaim everything
        # at interpreter shutdown).
        if self._ld != NULL and self._alive is not None and self._alive.alive:
            try:
                if self._is_token:
                    with nogil:
                        stf_stackable_token_destroy(self._ld)
                else:
                    with nogil:
                        stf_stackable_logical_data_destroy(self._ld)
            except Exception as e:
                print(f"stf.stackable_logical_data: cleanup failed: {e}")
        self._ld = NULL
        # Release the buffer-protocol export (if any) only after the logical
        # data has been destroyed, so STF no longer references view.buf.
        if self._has_view:
            PyBuffer_Release(&self._view)
            self._has_view = False

    def set_symbol(self, str name):
        _check(stf_stackable_logical_data_set_symbol(self._ld, name.encode()), "stf_stackable_logical_data_set_symbol")
        self._symbol = name

    @property
    def symbol(self):
        return self._symbol

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._shape

    # Ordering comparisons against host scalars are sugar for the while-loop
    # condition leaf ``cond(self, op, other)`` (see the condition-expression
    # section near ``_WhileLoop``).  ``==`` / ``!=`` keep their default
    # identity semantics, so hashing and container membership are unaffected.
    # Anything but a real scalar RHS is rejected loudly rather than returning
    # NotImplemented: a reflected fallback (e.g. numpy broadcasting over this
    # object) would silently build something other than a condition.
    def _cond_from_compare(self, other, str op):
        if isinstance(other, stackable_logical_data):
            raise TypeError(
                "comparing two logical data is not supported in while "
                "conditions; compare each against a host scalar")
        if not isinstance(other, _numbers.Real):
            raise TypeError(
                "logical data comparisons expect a real scalar (int or "
                f"float), got {type(other).__name__}")
        return cond(self, op, other)

    def __gt__(self, other):
        return self._cond_from_compare(other, ">")

    def __lt__(self, other):
        return self._cond_from_compare(other, "<")

    def __ge__(self, other):
        return self._cond_from_compare(other, ">=")

    def __le__(self, other):
        return self._cond_from_compare(other, "<=")

    def __hash__(self):
        # Defining rich comparisons resets tp_hash; restore the default
        # identity hash so sets/dicts keyed on logical data keep working.
        return object.__hash__(self)

    def set_read_only(self):
        """Require read-only access in the owning scope and all nested scopes.

        Subsequent write-capable tasks and explicit pushes fail even for an
        existing import. New imports use fixed read grants at every level.
        """
        _check(stf_stackable_logical_data_set_read_only(self._ld), "stf_stackable_logical_data_set_read_only")
        # Reject write-capable descriptors as soon as Python constructs them.
        self._readonly = True

    def push(self, mode, data_place dplace=None):
        """Explicitly import this logical data into the current stackable scope.

        Must be called while a ``graph_scope`` / ``while_loop`` / ``repeat``
        scope is open on the parent context. By default, the first read of a
        single instance imports it for reading. A later write promotes the
        implicit imports to read-write. If the first access is write-only,
        later reads use the new value and the import stays write-only.

        Use ``ld.push(AccessMode.READ)`` to require read-only access in this
        scope and its descendants. This fails if the current scope already
        has a writable import. Use ``ld.read()`` for an ordinary read task
        after a write. Shared reads cannot be promoted.

        Parameters
        ----------
        mode : AccessMode or int
            Desired access mode for the data inside the current scope
            (typically ``AccessMode.READ``).
        dplace : data_place, optional
            Data placement for the imported view. ``None`` (default) uses the
            default placement.
        """
        cdef stf_error_t err
        cdef int m = int(mode)
        if self._readonly and (m & <int>STF_WRITE):
            raise ValueError(
                "cannot push() a write-capable access mode on read-only "
                "logical data; use AccessMode.READ"
            )
        cdef stf_data_place_handle dh = NULL
        if dplace is not None:
            dh = dplace._h
        with nogil:
            err = stf_stackable_logical_data_push(self._ld, <stf_access_mode>m, dh)
        _check(err, "stf_stackable_logical_data_push")

    @property
    def readonly(self):
        """True when the backing source forbids write()/rw() dependencies."""
        return self._readonly

    def read(self, dplace=None):
        return dep(self, AccessMode.READ.value, dplace)

    def write(self, dplace=None):
        if self._readonly:
            raise ValueError(
                "cannot request write() access on logical_data backed by a "
                "read-only source; register it with a writable buffer/array"
            )
        return dep(self, AccessMode.WRITE.value, dplace)

    def rw(self, dplace=None):
        if self._readonly:
            raise ValueError(
                "cannot request rw() access on logical_data backed by a "
                "read-only source; register it with a writable buffer/array"
            )
        return dep(self, AccessMode.RW.value, dplace)

    def empty_like(self):
        cdef stackable_logical_data out = stackable_logical_data.__new__(stackable_logical_data)
        with nogil:
            out._ld = stf_stackable_logical_data_empty(self._ctx, self._len)
        if out._ld == NULL:
            _raise_last_error("failed to create empty stackable_logical_data")
        out._ctx   = self._ctx
        out._dtype = self._dtype
        out._shape = self._shape
        out._ndim  = self._ndim
        out._len   = self._len
        out._symbol = None
        out._is_token = False
        out._alive = self._alive
        return out

    def __repr__(self):
        return (f"stackable_logical_data(shape={self._shape}, dtype={self._dtype}, "
                f"is_token={self._is_token}, symbol={self._symbol!r})")


cdef class stackable_task:
    cdef stf_task_handle _t
    cdef stf_ctx_handle _ctx
    cdef list _lds_args
    # Retain exec places and per-dep data-place overrides referenced by the task.
    cdef list _owners
    # Composite-place mapper states referenced by this task's exec place or deps.
    cdef list _mapper_states
    # Shared "alive" sentinel from the parent stackable_context. See
    # context._alive for the rationale.
    cdef _AliveFlag _alive

    def __cinit__(self, stackable_context ctx):
        with nogil:
            self._t = stf_stackable_task_create(ctx._ctx)
        if self._t == NULL:
            _raise_last_error("failed to create STF stackable task")
        self._ctx = ctx._ctx
        self._lds_args = []
        self._owners = []
        self._mapper_states = []
        self._alive = ctx._alive

    def __dealloc__(self):
        # See stackable_logical_data.__dealloc__ for why a None _alive must
        # be treated as "context already gone" rather than "no parent".
        if self._t != NULL and self._alive is not None and self._alive.alive:
            try:
                with nogil:
                    stf_task_destroy(self._t)
            except Exception as e:
                print(f"stf.stackable_task: cleanup failed: {e}")
        self._t = NULL

    def start(self):
        cdef stf_error_t err
        _check(stf_task_enable_capture(self._t), "stf_task_enable_capture")
        with nogil:
            err = stf_task_start(self._t)
        _check(err, "stf_task_start")
        if self._mapper_states:
            try:
                _raise_first_mapper_error(self._mapper_states)
            except BaseException:
                try:
                    with nogil:
                        err = stf_task_end(self._t)
                    _check(err, "stf_task_end")
                except Exception:
                    pass
                raise

    def end(self):
        cdef stf_error_t err
        with nogil:
            err = stf_task_end(self._t)
        _check(err, "stf_task_end")

    def add_dep(self, object d):
        cdef stf_error_t err
        if not isinstance(d, dep):
            raise TypeError("add_dep expects read(ld), write(ld) or rw(ld)")
        if not isinstance(d.ld, stackable_logical_data):
            raise TypeError(
                "dep payload must be a stackable_logical_data for stackable_context.task(); "
                "did you mix stackable and non-stackable deps?"
            )

        cdef stackable_logical_data ldata = <stackable_logical_data> d.ld
        cdef int mode_int = int(d.mode)
        cdef stf_access_mode mode_ce = <stf_access_mode> mode_int
        cdef data_place dp

        if ldata._ctx != self._ctx:
            raise ValueError("dep stackable_logical_data belongs to a different context")

        if d.dplace is None:
            with nogil:
                err = stf_stackable_task_add_dep(self._ctx, self._t, ldata._ld, mode_ce)
            _check(err, "stf_stackable_task_add_dep")
        else:
            if not isinstance(d.dplace, data_place):
                raise TypeError("dep data_place override must be a data_place")
            dp = <data_place> d.dplace
            with nogil:
                err = stf_stackable_task_add_dep_with_dplace(self._ctx, self._t, ldata._ld, mode_ce, dp._h)
            _check(err, "stf_stackable_task_add_dep_with_dplace")
            # Retain the override data place for the task's lifetime.
            self._owners.append(dp)
            _collect_mapper_states_from(dp, self._mapper_states, set())

        self._lds_args.append(ldata)

    def set_symbol(self, str name):
        _check(stf_task_set_symbol(self._t, name.encode()), "stf_task_set_symbol")

    def set_exec_place(self, object exec_p):
        if not isinstance(exec_p, exec_place):
            raise TypeError("set_exec_place expects an exec_place argument")
        cdef exec_place ep = <exec_place> exec_p
        _check(stf_task_set_exec_place(self._t, ep._h), "stf_task_set_exec_place")
        # Retain the exec place (and its owner chain) for the task's lifetime.
        self._owners.append(ep)
        _collect_mapper_states_from(ep, self._mapper_states, set())

    def stream_ptr(self):
        cdef CUstream s = stf_task_get_custream(self._t)
        return CudaStream(<uintptr_t>s)

    def get_arg(self, index) -> int:
        if self._lds_args[index]._is_token:
            raise RuntimeError("cannot materialize a token argument")
        cdef void *ptr = stf_task_get(self._t, index)
        return <uintptr_t>ptr

    def get_arg_cai(self, index):
        """Return the argument as a CUDA Array Interface v3 object.

        The view advertises no stream (CAI ``stream`` is ``None``). Launch your own
        work on the task stream(s); STF has already ordered those streams behind the
        data's producers, so no extra synchronization is required."""
        ptr = self.get_arg(index)
        # stream is intentionally left as None here; see _cai_from_pointer().
        return stf_cai(
            ptr, self._lds_args[index].shape, self._lds_args[index].dtype)

    def args_cai(self):
        non_token_cais = [self.get_arg_cai(i) for i in range(len(self._lds_args))
                          if not self._lds_args[i]._is_token]
        if len(non_token_cais) == 0:
            return None
        elif len(non_token_cais) == 1:
            return non_token_cais[0]
        return tuple(non_token_cais)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, object exc_type, object exc, object tb):
        self.end()
        return False


# Small cdef helpers so we can keep the C-typed locals out of the Python
# context-manager classes below.

cdef _push_graph_impl(stf_ctx_handle ctx):
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_push_graph(ctx)
    _check(err, "stf_stackable_push_graph")

cdef _pop_impl(stf_ctx_handle ctx):
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_pop(ctx)
    _check(err, "stf_stackable_pop")

cdef uintptr_t _push_while_impl(stf_ctx_handle ctx) except? 0:
    cdef stf_while_scope_handle scope
    with nogil:
        scope = stf_stackable_push_while(ctx)
    if scope == NULL:
        _raise_last_error("stf_stackable_push_while failed")
    return <uintptr_t>scope

cdef uint64_t _get_cond_handle_impl(uintptr_t scope_ptr):
    return stf_while_scope_get_cond_handle(<stf_while_scope_handle>scope_ptr)

cdef _pop_while_impl(uintptr_t scope_ptr):
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_pop_while(<stf_while_scope_handle>scope_ptr)
    _check(err, "stf_stackable_pop_while")

cdef uintptr_t _push_repeat_impl(stf_ctx_handle ctx, size_t count) except? 0:
    cdef stf_repeat_scope_handle scope
    with nogil:
        scope = stf_stackable_push_repeat(ctx, count)
    if scope == NULL:
        _raise_last_error("stf_stackable_push_repeat failed")
    return <uintptr_t>scope

cdef _pop_repeat_impl(uintptr_t scope_ptr):
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_pop_repeat(<stf_repeat_scope_handle>scope_ptr)
    _check(err, "stf_stackable_pop_repeat")

cdef _while_cond_multi_impl(stf_ctx_handle ctx, uintptr_t scope_ptr,
                             list leaves, str combiner_str):
    """Lower flattened condition leaves onto stf_stackable_while_cond_multi.

    ``leaves`` is a list of ``cond`` objects whose logical data the caller has
    already validated (type and context ownership).
    """
    cdef stf_while_cond_term terms[STF_WHILE_COND_MAX_TERMS]
    cdef int n = len(leaves)
    cdef int i
    cdef stackable_logical_data sld
    if n < 1 or n > STF_WHILE_COND_MAX_TERMS:
        raise ValueError(
            f"while conditions support 1 to {STF_WHILE_COND_MAX_TERMS} "
            "comparison terms")
    for i in range(n):
        leaf = leaves[i]
        sld = <stackable_logical_data>leaf._ld
        terms[i].ld = sld._ld
        terms[i].op = <stf_compare_op>_cond_op_code(leaf._op)
        terms[i].threshold = <double>leaf._threshold
        terms[i].dtype = <stf_dtype>_cond_dtype_code(sld._dtype)
        terms[i].negate = 1 if leaf._negate else 0
    cdef stf_cond_combiner combiner = STF_COND_ALL if combiner_str == "all" else STF_COND_ANY
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_while_cond_multi(ctx, <stf_while_scope_handle>scope_ptr, terms, n, combiner)
    _check(err, "stf_stackable_while_cond_multi")


cdef uintptr_t _pop_prologue_impl(stf_ctx_handle ctx) except? 0:
    cdef stf_launchable_graph_handle h
    with nogil:
        h = stf_stackable_pop_prologue(ctx)
    if h == NULL:
        _raise_last_error("stf_stackable_pop_prologue failed")
    return <uintptr_t>h

cdef _pop_epilogue_impl(stf_ctx_handle ctx):
    cdef stf_error_t err
    with nogil:
        err = stf_stackable_pop_epilogue(ctx)
    _check(err, "stf_stackable_pop_epilogue")

cdef _launchable_launch_impl(uintptr_t h):
    cdef stf_launchable_graph_handle handle = <stf_launchable_graph_handle>h
    cdef stf_error_t err
    with nogil:
        err = stf_launchable_graph_launch(handle)
    _check(err, "stf_launchable_graph_launch")

cdef uintptr_t _launchable_exec_impl(uintptr_t h):
    # The first call instantiates the graph.
    cdef cudaGraphExec_t exec_graph
    with nogil:
        exec_graph = stf_launchable_graph_exec(<stf_launchable_graph_handle>h)
    return <uintptr_t>exec_graph

cdef uintptr_t _launchable_stream_impl(uintptr_t h):
    return <uintptr_t>stf_launchable_graph_stream(<stf_launchable_graph_handle>h)

cdef uintptr_t _launchable_graph_impl(uintptr_t h):
    # The first call orders the support stream behind the scope's events.
    cdef cudaGraph_t graph
    with nogil:
        graph = stf_launchable_graph_graph(<stf_launchable_graph_handle>h)
    return <uintptr_t>graph

cdef _launchable_destroy_impl(uintptr_t h):
    cdef stf_error_t err
    with nogil:
        err = stf_launchable_graph_destroy(<stf_launchable_graph_handle>h)
    _check(err, "stf_launchable_graph_destroy")


# ---- Shared-ownership flavor -----------------------------------------------

cdef uintptr_t _pop_prologue_shared_impl(stf_ctx_handle ctx) except? 0:
    cdef stf_error_t err
    cdef stf_launchable_graph_shared h = NULL
    with nogil:
        err = stf_stackable_pop_prologue_shared(ctx, &h)
    _check(err, "stf_stackable_pop_prologue_shared")
    return <uintptr_t>h

cdef uintptr_t _launchable_shared_dup_impl(uintptr_t h) except? 0:
    cdef stf_launchable_graph_shared out = NULL
    _check(stf_launchable_graph_shared_dup(<stf_launchable_graph_shared>h, &out), "stf_launchable_graph_shared_dup")
    return <uintptr_t>out

cdef int _launchable_shared_valid_impl(uintptr_t h):
    return stf_launchable_graph_shared_valid(<stf_launchable_graph_shared>h)

cdef _launchable_shared_launch_impl(uintptr_t h):
    cdef stf_launchable_graph_shared handle = <stf_launchable_graph_shared>h
    cdef stf_error_t err
    with nogil:
        err = stf_launchable_graph_shared_launch(handle)
    _check(err, "stf_launchable_graph_shared_launch")

cdef uintptr_t _launchable_shared_exec_impl(uintptr_t h):
    # The first call instantiates the graph.
    cdef cudaGraphExec_t exec_graph
    with nogil:
        exec_graph = stf_launchable_graph_shared_exec(<stf_launchable_graph_shared>h)
    return <uintptr_t>exec_graph

cdef uintptr_t _launchable_shared_stream_impl(uintptr_t h):
    return <uintptr_t>stf_launchable_graph_shared_stream(<stf_launchable_graph_shared>h)

cdef uintptr_t _launchable_shared_graph_impl(uintptr_t h):
    # The first call orders the support stream behind the scope's events.
    cdef cudaGraph_t graph
    with nogil:
        graph = stf_launchable_graph_shared_graph(<stf_launchable_graph_shared>h)
    return <uintptr_t>graph


cdef class LaunchableGraph:
    """Shared-ownership, storable handle for a re-launchable stackable graph.

    Returned by :py:meth:`stackable_context.pop_prologue_shared`. Unlike the
    ``launchable_graph_scope`` context manager, a :class:`LaunchableGraph`
    can be stashed as a data member, placed in a ``list``/``dict``, or
    returned from a factory function -- making it the natural fit for a
    classic "build once, launch many times, release later" graph cache.

    Each Python :class:`LaunchableGraph` holds a single C-level shared
    reference. When the last Python reference dies (via normal refcounting
    or an explicit :py:meth:`reset`) the underlying STF ``pop_epilogue``
    runs automatically.

    Examples
    --------
    Stash graphs in a dict, launch at will::

        class Engine:
            def __init__(self):
                self.ctx = stf.stackable_context()
                self.graphs = {}

            def build(self, name, n, alpha):
                self.ctx.push()
                la = self.ctx.logical_data(np.zeros(n, dtype=np.float64))
                # ... submit parallel_for / task blocks ...
                self.graphs[name] = self.ctx.pop_prologue_shared()

            def step(self, name):
                self.graphs[name].launch()

            def drop(self, name):
                del self.graphs[name]   # last ref -> pop_epilogue

    Explicit ``reset()`` semantics::

        g = ctx.pop_prologue_shared()
        h = g                        # h and g are the SAME Python object
        g.reset()                    # releases the shared reference
        assert not h.valid           # h aliases g, so it is reset too

    (There is no Python-level handle-duplication API: assigning ``h = g``
    aliases the same object, so resetting one resets both.)

    Context-manager shorthand (distinct from
    :py:meth:`stackable_context.launchable_graph_scope`: the latter also
    runs ``push()`` for you and cannot be moved or stored)::

        with ctx.pop_prologue_shared() as g:
            for _ in range(100):
                g.launch()
    """
    cdef uintptr_t _h
    # When produced by pop_prologue_shared(), the owning stackable_context has
    # an open (split) scope whose epilogue runs when this handle is freed.
    # Retained so we can close that scope exactly once on reset/destruction.
    cdef stackable_context _owner_ctx

    def __cinit__(self):
        self._h = 0
        self._owner_ctx = None

    cdef void _release_scope(self):
        if self._owner_ctx is not None:
            self._owner_ctx._scope_closed()
            self._owner_ctx = None

    def __dealloc__(self):
        cdef uintptr_t h = self._h
        self._h = 0
        if h != 0:
            with nogil:
                stf_launchable_graph_shared_free(<stf_launchable_graph_shared>h)
        self._release_scope()

    def reset(self):
        """Drop this shared reference eagerly.

        When this was the last live reference to the underlying graph,
        ``stf_stackable_pop_epilogue`` runs now instead of at destruction
        time. Subsequent accessors / :py:meth:`launch` raise.
        Idempotent.
        """
        cdef uintptr_t h = self._h
        self._h = 0
        cdef stf_error_t err = STF_SUCCESS
        if h != 0:
            with nogil:
                err = stf_launchable_graph_shared_free(<stf_launchable_graph_shared>h)
        self._release_scope()
        _check(err, "stf_launchable_graph_shared_free")

    def _check_valid(self):
        if self._h == 0:
            raise RuntimeError("LaunchableGraph has been reset")

    @property
    def valid(self) -> bool:
        """True iff this handle still refers to a live graph.

        Returns ``False`` after :py:meth:`reset`, or after some other code
        path (e.g. a manual ``ctx.pop_epilogue()`` behind STF's back) has
        released the underlying state.
        """
        if self._h == 0:
            return False
        return bool(_launchable_shared_valid_impl(self._h))

    def launch(self):
        """Launch the graph once on its support stream."""
        self._check_valid()
        _launchable_shared_launch_impl(self._h)

    @property
    def exec_graph(self) -> int:
        """Raw ``cudaGraphExec_t`` as a plain Python ``int``."""
        self._check_valid()
        return _launchable_shared_exec_impl(self._h)

    @property
    def stream(self) -> int:
        """Raw ``cudaStream_t`` as a plain Python ``int``."""
        self._check_valid()
        return _launchable_shared_stream_impl(self._h)

    @property
    def graph(self) -> int:
        """Raw (non-executable) ``cudaGraph_t`` as a plain Python ``int``.

        Intended for embedding the nested graph as a child node into another
        graph (``cudaGraphAddChildGraphNode``). Unlike :py:attr:`exec_graph`,
        this property does NOT force ``cudaGraphInstantiate``.
        """
        self._check_valid()
        return _launchable_shared_graph_impl(self._h)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.reset()
        return False


class _GraphScope:
    """Context manager wrapping ``stf_stackable_push_graph`` / ``_pop``."""
    def __init__(self, ctx):
        self._ctx = ctx

    def __enter__(self):
        _push_graph_impl((<stackable_context>self._ctx)._ctx)
        (<stackable_context>self._ctx)._scope_opened()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            _pop_impl((<stackable_context>self._ctx)._ctx)
        finally:
            (<stackable_context>self._ctx)._scope_closed()
        return False


class _LaunchableGraphScope:
    """Context manager exposing the re-launchable ``pop_prologue`` API.

    On ``__enter__`` pushes a graph scope. ``stf_stackable_pop_prologue`` is
    called lazily on the first call to any of :py:meth:`launch`,
    :py:attr:`exec_graph`, :py:attr:`stream` or :py:attr:`graph`; that step
    only finalizes the nested ``cudaGraph_t``. Actual
    ``cudaGraphInstantiate`` is deferred until :py:meth:`launch` or
    :py:attr:`exec_graph` is used, so callers that only want the graph
    topology (via :py:attr:`graph`) pay no instantiation cost. ``__exit__``
    always runs ``stf_stackable_pop_epilogue`` so that the context unfreezes
    cleanly even when the user never launched the graph.

    Usage::

        with ctx.launchable_graph_scope() as scope:
            ctx.parallel_for(...)
            for _ in range(N):
                scope.launch()
    """
    def __init__(self, ctx):
        self._ctx = ctx
        self._h = 0

    def __enter__(self):
        _push_graph_impl((<stackable_context>self._ctx)._ctx)
        (<stackable_context>self._ctx)._scope_opened()
        return self

    def _ensure_prepared(self):
        if self._h == 0:
            self._h = _pop_prologue_impl((<stackable_context>self._ctx)._ctx)

    def launch(self):
        """Launch the instantiated graph once on its support stream."""
        self._ensure_prepared()
        _launchable_launch_impl(self._h)

    @property
    def exec_graph(self) -> int:
        """Raw ``cudaGraphExec_t`` as a plain Python ``int``."""
        self._ensure_prepared()
        return _launchable_exec_impl(self._h)

    @property
    def stream(self) -> int:
        """Raw ``cudaStream_t`` as a plain Python ``int``."""
        self._ensure_prepared()
        return _launchable_stream_impl(self._h)

    @property
    def graph(self) -> int:
        """Raw (non-executable) ``cudaGraph_t`` as a plain Python ``int``.

        Intended for embedding the nested graph as a child node into another
        graph (``cudaGraphAddChildGraphNode``). Unlike :py:attr:`exec_graph`,
        this property does NOT force ``cudaGraphInstantiate``. The graph
        stays valid only until the scope's ``__exit__`` runs; clone it with
        ``cudaGraphClone`` if you need a longer lifetime.
        """
        self._ensure_prepared()
        return _launchable_graph_impl(self._h)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # If the user never touched launch/exec/stream we still need to run
        # the prologue+epilogue pair so that data pushed in the scope gets
        # unfrozen (matches the default ``pop()`` semantics).
        if self._h == 0:
            self._h = _pop_prologue_impl((<stackable_context>self._ctx)._ctx)
        try:
            _pop_epilogue_impl((<stackable_context>self._ctx)._ctx)
        finally:
            _launchable_destroy_impl(self._h)
            self._h = 0
            (<stackable_context>self._ctx)._scope_closed()
        return False


# ---------------------------------------------------------------------------
# While-loop condition expressions
#
# ``cond(ld, op, threshold)`` is the canonical leaf constructor; the
# comparison operators on ``stackable_logical_data`` are sugar that lowers
# onto it.  Leaves combine with ``&`` / ``|`` (and negate with ``~``) into a
# flat compound — a single combiner (all-AND or all-OR) over up to
# ``STF_WHILE_COND_MAX_TERMS`` comparison terms, which maps 1:1 onto
# ``stf_stackable_while_cond_multi``.  Mixed nesting like ``(a & b) | c``
# is deliberately unsupported.
# ---------------------------------------------------------------------------

_COND_OP_STRINGS = (">", "<", ">=", "<=")


cdef int _cond_op_code(str op_str) except -1:
    if op_str == ">":
        return <int>STF_CMP_GT
    elif op_str == "<":
        return <int>STF_CMP_LT
    elif op_str == ">=":
        return <int>STF_CMP_GE
    elif op_str == "<=":
        return <int>STF_CMP_LE
    raise ValueError(
        f"Unsupported comparison operator: {op_str!r} "
        f"(expected one of {_COND_OP_STRINGS})")


cdef int _cond_dtype_code(object dt) except -1:
    if dt == np.float32:
        return <int>STF_DTYPE_FLOAT32
    elif dt == np.float64:
        return <int>STF_DTYPE_FLOAT64
    elif dt == np.int32:
        return <int>STF_DTYPE_INT32
    elif dt == np.int64:
        return <int>STF_DTYPE_INT64
    raise ValueError(f"Unsupported dtype for while condition: {dt}")


class _CondExprBase:
    """Common behavior for while-condition expressions (leaves and compounds)."""
    __slots__ = ()

    def __and__(self, other):
        return _combine_cond(self, other, "all")

    def __or__(self, other):
        return _combine_cond(self, other, "any")

    def __bool__(self):
        raise TypeError(
            "while-condition expressions have no Python truth value; combine "
            "them with & / | / ~ (not and / or / not) and pass the result to "
            "loop.continue_while(...)")


class cond(_CondExprBase):
    """One while-loop continuation term: ``continue while (ld <op> threshold)``.

    This is the canonical leaf of a condition expression; the comparison
    operators on ``stackable_logical_data`` (``ld > x`` etc.) are sugar that
    lowers onto it.  Terms combine with ``&`` (continue while all hold) or
    ``|`` (continue while any holds) and negate with ``~``::

        loop.continue_while(cond(lres, ">", tol) & cond(liter, "<", cap))
        loop.continue_while((lres > tol) & (liter < cap))   # equivalent

    Parameters
    ----------
    ld : stackable_logical_data
        Scalar logical data (1 element of a supported dtype) from the same
        stackable context as the enclosing while loop.
    op : str
        One of ``">"``, ``"<"``, ``">="``, ``"<="``.
    threshold : real scalar
        Host-side constant compared against the scalar.
    """
    __slots__ = ("_ld", "_op", "_threshold", "_negate")

    def __init__(self, ld, op, threshold, _negate=False):
        if not isinstance(ld, stackable_logical_data):
            raise TypeError(
                "cond expects a stackable logical_data, got "
                f"{type(ld).__name__}")
        _cond_op_code(op)  # validate eagerly, keep the string form
        if isinstance(threshold, _CondExprBase) or not isinstance(
                threshold, _numbers.Real):
            raise TypeError(
                "cond threshold must be a real scalar (int or float), got "
                f"{type(threshold).__name__}")
        self._ld = ld
        self._op = op
        self._threshold = float(threshold)
        self._negate = bool(_negate)

    def __invert__(self):
        return cond(self._ld, self._op, self._threshold, not self._negate)

    def __repr__(self):
        inner = f"cond({self._ld!r}, {self._op!r}, {self._threshold!r})"
        return f"~{inner}" if self._negate else inner


class _CondCompound(_CondExprBase):
    """Flat combination of ``cond`` leaves under a single combiner."""
    __slots__ = ("_combiner", "_terms")

    def __init__(self, combiner, terms):
        self._combiner = combiner  # "all" or "any"
        self._terms = tuple(terms)

    def __invert__(self):
        # De Morgan: ~(a & b) == ~a | ~b, so a flat compound stays flat.
        flipped = "any" if self._combiner == "all" else "all"
        return _CondCompound(flipped, [~t for t in self._terms])

    def __repr__(self):
        sep = " & " if self._combiner == "all" else " | "
        return "(" + sep.join(repr(t) for t in self._terms) + ")"


def _combine_cond(a, b, combiner):
    if not isinstance(a, _CondExprBase) or not isinstance(b, _CondExprBase):
        return NotImplemented
    terms = []
    for expr in (a, b):
        if isinstance(expr, cond):
            terms.append(expr)
            continue
        # A multi-term compound only merges into a combination of the same
        # kind: mixed nesting like (a & b) | c has no flat representation.
        if expr._combiner != combiner and len(expr._terms) > 1:
            raise NotImplementedError(
                "mixed &/| nesting is not supported in while conditions; "
                "use a single chain of & or a single chain of |")
        terms.extend(expr._terms)
    if len(terms) > STF_WHILE_COND_MAX_TERMS:
        raise ValueError(
            f"while conditions support at most {STF_WHILE_COND_MAX_TERMS} "
            "comparison terms")
    return _CondCompound(combiner, terms)


class _WhileLoop:
    """Context manager for a CUDA 12.4+ conditional while loop."""
    def __init__(self, ctx):
        self._ctx = ctx
        self._scope = 0
        self._cond_handle = 0

    def __enter__(self):
        self._scope = _push_while_impl((<stackable_context>self._ctx)._ctx)
        self._cond_handle = _get_cond_handle_impl(self._scope)
        (<stackable_context>self._ctx)._scope_opened()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            _pop_while_impl(self._scope)
        finally:
            (<stackable_context>self._ctx)._scope_closed()
        return False

    @property
    def cond_handle(self):
        """Raw ``cudaGraphConditionalHandle`` as ``uint64_t`` (custom kernels)."""
        return self._cond_handle

    def continue_while(self, *args):
        """Set the loop's built-in continuation condition.

        Accepts either a single scalar comparison::

            loop.continue_while(ld, ">", threshold)

        or a condition expression built from :class:`cond` leaves (directly
        or through the comparison operators on logical data), combined with
        ``&`` (continue while all hold) or ``|`` (continue while any holds)
        and optionally negated with ``~``::

            loop.continue_while(cond(lres, ">", tol) & cond(liter, "<", cap))
            loop.continue_while((lres > tol) & (liter < cap))  # equivalent

        A single combiner applies per condition: mixed nesting such as
        ``(a & b) | c`` is not supported.
        """
        if len(args) == 1:
            expr = args[0]
            if not isinstance(expr, _CondExprBase):
                raise TypeError(
                    "continue_while expects a condition expression (from "
                    "cond(...) or logical-data comparisons) or the "
                    "(logical_data, op_string, threshold) form")
        elif len(args) == 3:
            ld_obj, op_str, threshold = args
            expr = cond(ld_obj, op_str, threshold)
        else:
            raise ValueError(
                "continue_while expects a condition expression or "
                "(logical_data, op_string, threshold)")
        self._set_condition_expr(expr)

    def _set_condition_expr(self, expr):
        cdef stackable_logical_data sld
        if isinstance(expr, cond):
            leaves = [expr]
            combiner = "all"
        else:
            leaves = list((<object>expr)._terms)
            combiner = (<object>expr)._combiner
        # cond() already validated each leaf's type; the owning context can
        # only be checked here, where the loop's context is known.
        for leaf in leaves:
            sld = <stackable_logical_data>leaf._ld
            if sld._ctx != (<stackable_context>self._ctx)._ctx:
                raise ValueError(
                    "continue_while logical_data belongs to a different "
                    "stackable context")
        _while_cond_multi_impl(
            (<stackable_context>self._ctx)._ctx,
            self._scope,
            leaves,
            combiner)

    def condition_task(self, *args):
        """Return a ``stackable_task`` for manual condition setting (advanced)."""
        return self._ctx.task(*args)


class _RepeatScope:
    """Context manager for a fixed-iteration repeat scope (CUDA 12.4+)."""
    def __init__(self, ctx, count):
        self._ctx = ctx
        self._count = count
        self._scope = 0

    def __enter__(self):
        self._scope = _push_repeat_impl(
            (<stackable_context>self._ctx)._ctx, self._count)
        (<stackable_context>self._ctx)._scope_opened()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            _pop_repeat_impl(self._scope)
        finally:
            (<stackable_context>self._ctx)._scope_closed()
        return False


cdef class stackable_context:
    cdef stf_ctx_handle _ctx
    cdef _PrimaryContextPin _pin
    # Shared "alive" sentinel. See context._alive for the rationale.
    cdef _AliveFlag _alive
    # Captured host_launch callback exceptions (see context._callback_errors).
    cdef object _callback_errors
    # Number of stackable scopes (graph_scope / while_loop / repeat /
    # LaunchableGraph) currently open. finalize() is only legal at root
    # (i.e. when this count is zero), matching the C++ contract that every
    # push has a matching pop before the context is torn down.
    cdef int _open_scopes

    def __cinit__(self):
        cdef stf_ctx_handle h

        self._pin = None
        self._pin = _PrimaryContextPin()
        with nogil:
            self._ctx = stf_stackable_ctx_create()
        if self._ctx == NULL:
            self._pin.release()
            self._pin = None
            _raise_last_error("failed to create STF stackable context")
        self._alive = _AliveFlag()
        self._callback_errors = []
        self._open_scopes = 0

    cdef void _scope_opened(self):
        self._open_scopes += 1

    cdef void _scope_closed(self):
        if self._open_scopes > 0:
            self._open_scopes -= 1

    def check_errors(self):
        """Re-raise the first pending host_launch callback exception, if any.

        Callbacks run asynchronously on a CUDA host thread, so call this after
        establishing that the relevant work has completed (e.g. after
        synchronizing the caller stream). Each call surfaces and clears one
        pending error; returns ``None`` when there are none.
        """
        if self._callback_errors:
            raise self._callback_errors.pop(0)

    def __dealloc__(self):
        if self._ctx != NULL:
            if self._alive is not None:
                self._alive.alive = False
            try:
                warnings.warn(
                    "cuda.stf._experimental.stackable_context was garbage-collected without an explicit finalize(); "
                    "STF/CUDA resources were abandoned. Call finalize() explicitly or use "
                    "'with cuda.stf._experimental.stackable_context() as ctx:'.",
                    ResourceWarning,
                )
            except Exception:
                pass
            self._ctx = <stf_ctx_handle>NULL

    def __repr__(self):
        return f"stackable_context(handle={<uintptr_t>self._ctx})"

    def finalize(self):
        cdef _PrimaryContextPin pin = self._pin

        # finalize() is only valid at root: every graph_scope / while_loop /
        # repeat / LaunchableGraph scope must have been closed first. Reject
        # early (before flipping the alive sentinel) so the context stays
        # usable and the caller can close the open scopes.
        if self._ctx != NULL and self._open_scopes != 0:
            raise RuntimeError(
                f"cannot finalize stackable_context with {self._open_scopes} open "
                "scope(s); close every graph_scope/while_loop/repeat/LaunchableGraph first"
            )

        # Flip the shared sentinel first so every surviving child wrapper
        # turns its __dealloc__ into a no-op. Idempotent.
        if self._alive is not None:
            self._alive.alive = False

        cdef stf_ctx_handle h = self._ctx
        self._pin = None
        self._ctx = NULL
        cdef stf_error_t err = STF_SUCCESS
        if h != NULL:
            with nogil:
                err = stf_stackable_ctx_finalize(h)

        if pin is not None:
            pin.release()

        _check(err, "stf_stackable_ctx_finalize")

        # stf_stackable_ctx_finalize blocks, so any host_launch callback has
        # run by now; surface the first captured exception to the caller.
        self.check_errors()

    def __enter__(self):
        return self

    def __exit__(self, object exc_type, object exc, object tb):
        self.finalize()
        return False

    def fence(self):
        """Return the fence CUDA stream as a Python int. Must be at root level."""
        if self._ctx == NULL:
            raise STFError("stackable_context handle is NULL")
        cdef CUstream s
        with nogil:
            s = stf_stackable_ctx_fence(self._ctx)
        return <uintptr_t>s

    def logical_data(self, object buf, data_place dplace=None, str name=None):
        """Create stackable logical data from an existing buffer."""
        cdef stackable_logical_data out = stackable_logical_data.__new__(stackable_logical_data)
        out._ctx = self._ctx
        out._alive = self._alive
        out._source_buf = buf
        cdef int flags
        cdef uintptr_t cai_ptr

        if dplace is None:
            dplace = data_place.host()

        if hasattr(buf, '__cuda_array_interface__'):
            cai = buf.__cuda_array_interface__
            _sync_cai_producer_stream(cai)
            data_ptr, readonly = cai['data']
            out._readonly = bool(readonly)
            original_shape = cai['shape']
            out._dtype = _dtype_from_cai(cai)
            _validate_cai_c_contiguous(cai, out._dtype)
            out._shape = tuple(int(dim) for dim in original_shape)
            out._ndim = len(out._shape)
            itemsize = out._dtype.itemsize
            total_items = 1
            for dim in out._shape:
                total_items *= dim
            out._len = total_items * itemsize
            cai_ptr = <uintptr_t>data_ptr
            with nogil:
                out._ld = stf_stackable_logical_data_with_place(self._ctx, <void*>cai_ptr, out._len, dplace._h)
        else:
            # Require C-contiguous memory: STF registers view.buf/view.len as
            # a flat byte range interpreted with the stored (C-order) shape,
            # so a Fortran-ordered exporter would be read in the wrong
            # element order.
            flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS
            if PyObject_GetBuffer(buf, &out._view, flags) != 0:
                raise ValueError(
                    "object doesn't support the buffer protocol, is not C-contiguous, "
                    "or doesn't expose __cuda_array_interface__")
            # The export stays active until __dealloc__: STF may access
            # view.buf asynchronously, so releasing it here would let the
            # producer resize or free the backing store out from under STF.
            out._has_view = True
            try:
                out._ndim = out._view.ndim
                out._len = out._view.len
                out._shape = tuple(<Py_ssize_t>out._view.shape[i] for i in range(out._view.ndim))
                out._dtype = np.dtype(out._view.format)
                out._readonly = bool(out._view.readonly)
                with nogil:
                    out._ld = stf_stackable_logical_data_with_place(
                        self._ctx, out._view.buf, out._view.len, dplace._h)
            except:
                PyBuffer_Release(&out._view)
                out._has_view = False
                raise

        if out._ld == NULL:
            _raise_last_error("failed to create stackable_logical_data")

        # A read-only source can never be written, so mark it read-only at
        # the STF level too: nested scopes then auto-import it with READ
        # instead of an RW freeze, which both allows concurrent readers and
        # prevents a pop/finalize write-back into memory the exporter
        # declared immutable.
        if out._readonly:
            _check(stf_stackable_logical_data_set_read_only(out._ld), "stf_stackable_logical_data_set_read_only")

        if name is not None:
            out.set_symbol(name)
        return out

    def logical_data_empty(self, shape, dtype=None, str name=None, *, bint no_export=False):
        """Create stackable logical data with uninitialized values.

        If ``no_export=True``, the logical data is local to the current
        stackable scope (head context) and is not exported to parent scopes.
        Useful for temporaries inside ``while_loop`` / ``repeat_scope`` bodies
        so each iteration gets its own buffer instead of reusing one that
        escapes into the enclosing graph.
        """
        if dtype is None:
            dtype = np.float64

        cdef stackable_logical_data out = stackable_logical_data.__new__(stackable_logical_data)
        out._ctx = self._ctx
        out._alive = self._alive
        out._dtype = np.dtype(dtype)
        out._shape = _normalize_alloc_shape(shape)
        out._ndim = len(out._shape)
        cdef size_t total_items = 1
        for dim in out._shape:
            total_items *= dim
        out._len = total_items * out._dtype.itemsize
        if no_export:
            with nogil:
                out._ld = stf_stackable_logical_data_no_export_empty(self._ctx, out._len)
        else:
            with nogil:
                out._ld = stf_stackable_logical_data_empty(self._ctx, out._len)
        if out._ld == NULL:
            _raise_last_error("failed to create empty stackable_logical_data")

        if name is not None:
            out.set_symbol(name)
        return out

    def logical_data_full(
        self,
        shape,
        fill_value,
        dtype=None,
        where=None,
        exec_place=None,
        str name=None,
        *,
        bint no_export=False,
    ):
        """Create stackable logical data initialized with a constant value.

        This mirrors :meth:`context.logical_data_full` for stackable contexts.
        The allocation is created as stackable logical data, then initialized
        by an STF task in the current stackable scope. If ``no_export=True``,
        the logical data remains local to the head scope.
        """
        return _logical_data_full(self, shape, fill_value, dtype, where, exec_place, name, no_export=no_export)

    def logical_data_zeros(self, shape, dtype=None, where=None, exec_place=None, str name=None, *, bint no_export=False):
        """Create stackable logical data filled with zeros."""
        dtype = _logical_data_default_dtype(dtype)
        return self.logical_data_full(shape, 0.0, dtype, where, exec_place, name, no_export=no_export)

    def logical_data_ones(self, shape, dtype=None, where=None, exec_place=None, str name=None, *, bint no_export=False):
        """Create stackable logical data filled with ones."""
        dtype = _logical_data_default_dtype(dtype)
        return self.logical_data_full(shape, 1.0, dtype, where, exec_place, name, no_export=no_export)

    def allocate(self, size_t size, *, bint cached=False, data_place where=None):
        """Allocate ``size`` bytes through the allocator of the current
        (innermost) scope; returns the raw pointer as an ``int``.

        ``where`` is the :class:`data_place` to allocate on; ``None`` is the
        current device.

        At the root this is :meth:`context.allocate` on the root stream
        context (asynchronous with respect to the context, complete on the
        :meth:`fence` stream). Inside a scope the memory belongs to the scope: allocated on
        the scope's support stream outside the capture (no allocation node
        enters the graph), usable by every task recorded in the scope, and
        released when the scope is popped. External runtimes recording into a
        scope use it for their temporaries (e.g. Warp through
        ``wp.set_device_allocator``). Use ``cached=False`` for temporaries
        freed while the scope records: the scope's uncached allocator defers
        the release to the pop, a recycling allocator would hand the block to
        the next request at once."""
        if self._ctx == NULL:
            raise STFError("stackable_context handle is NULL")
        cdef data_place dp = _data_place_or_current_device(where)
        cdef void* p
        with nogil:
            p = stf_stackable_allocate(self._ctx, size, dp._h, 1 if cached else 0)
        if p == NULL:
            _raise_last_error("stf_stackable_allocate")
        return <size_t> p

    def deallocate(self, size_t ptr, size_t size, *, bint cached=False, data_place where=None):
        """Return memory from :meth:`allocate` to the current scope's
        allocator (same ``cached`` and ``where``). With the scope's uncached allocator
        the release is deferred to the pop, so this is safe while the graph is
        still being recorded; otherwise the memory must no longer be in use."""
        if self._ctx == NULL:
            raise STFError("stackable_context handle is NULL")
        cdef data_place dp = _data_place_or_current_device(where)
        cdef stf_error_t err
        with nogil:
            err = stf_stackable_deallocate(self._ctx, <void*> ptr, size, dp._h, 1 if cached else 0)
        _check(err, "stf_stackable_deallocate")

    def token(self):
        """Create a synchronization token."""
        cdef stackable_logical_data out = stackable_logical_data.__new__(stackable_logical_data)
        out._ctx = self._ctx
        out._alive = self._alive
        out._dtype = None
        out._shape = None
        out._ndim = 0
        out._len = 0
        out._is_token = True
        with nogil:
            out._ld = stf_stackable_token(self._ctx)
        if out._ld == NULL:
            _raise_last_error("failed to create stackable token")
        return out

    def set_scope_symbol(self, str name):
        """Name the current (innermost) scope for DOT output and diagnostics
        (the default is the source location of the push). Call it right
        after opening the scope."""
        _check(stf_stackable_set_scope_symbol(self._ctx, name.encode()), "stf_stackable_set_scope_symbol")

    def task(self, *args, symbol=None):
        """Create a task on the head (innermost) scope of this context."""
        exec_place_set = False
        t = stackable_task(self)
        if symbol is not None:
            t.set_symbol(symbol)
        for d in args:
            if isinstance(d, dep):
                t.add_dep(d)
            elif isinstance(d, exec_place):
                if exec_place_set:
                    raise ValueError("Only one exec_place can be given")
                t.set_exec_place(d)
                exec_place_set = True
            elif hasattr(d, "_as_stf_exec_place"):
                if exec_place_set:
                    raise ValueError("Only one exec_place can be given")
                converted = d._as_stf_exec_place()
                if not isinstance(converted, exec_place):
                    raise TypeError("_as_stf_exec_place() must return a cuda.stf exec_place")
                t.set_exec_place(converted)
                exec_place_set = True
            else:
                raise TypeError("Arguments must be dependency objects or an exec_place")
        return t

    def graph_scope(self):
        """Return a context manager that pushes/pops a nested graph scope."""
        return _GraphScope(self)

    def push(self):
        """Push a nested graph scope (decoupled from :meth:`pop`).

        Prefer :meth:`graph_scope` (RAII) whenever possible. This raw form
        only exists so that callers who want to build a graph and return a
        :class:`LaunchableGraph` from :meth:`pop_prologue_shared` can
        decouple the push from the final release.
        """
        _push_graph_impl(self._ctx)
        self._scope_opened()

    def pop(self):
        """Pop the innermost graph scope (matches an unmatched :meth:`push`)."""
        _pop_impl(self._ctx)
        self._scope_closed()

    def launchable_graph_scope(self):
        """Return a context manager exposing the re-launchable graph API.

        The returned scope behaves like :meth:`graph_scope` but instantiates
        the nested graph into a reusable ``cudaGraphExec_t`` that can be
        launched one or more times via :py:meth:`_LaunchableGraphScope.launch`
        (or directly via :py:attr:`_LaunchableGraphScope.exec_graph` /
        :py:attr:`_LaunchableGraphScope.stream`) before the scope exits.
        """
        return _LaunchableGraphScope(self)

    def pop_prologue_shared(self) -> LaunchableGraph:
        """Shared-ownership flavor of ``pop_prologue``.

        Runs the same prologue as :meth:`pop` on the innermost graph scope,
        but returns a :class:`LaunchableGraph` whose destructor runs
        ``pop_epilogue`` when the last shared reference dies. Use this when
        you want to **build a graph, store it** (as a data member, in a
        ``list`` / ``dict`` or returned across function boundaries) and
        **launch it many times before releasing**. For a purely lexical
        scope, prefer :meth:`launchable_graph_scope` which also handles the
        matching ``push`` for you.

        Usage::

            self.ctx.push()
            # ... submit tasks ...
            self.step_graph = self.ctx.pop_prologue_shared()

            for _ in range(1000):
                self.step_graph.launch()   # outside the originating scope
            # self.step_graph drops its last ref (or is explicitly .reset())
            # -> pop_epilogue runs automatically.
        """
        cdef LaunchableGraph g = LaunchableGraph.__new__(LaunchableGraph)
        g._h = _pop_prologue_shared_impl(self._ctx)
        # The preceding push() opened a scope whose epilogue is deferred until
        # this handle is released; transfer ownership of that open scope to the
        # LaunchableGraph so finalize() stays blocked until it runs pop_epilogue.
        g._owner_ctx = self
        return g

    def while_loop(self):
        """Return a context manager for a while loop (CUDA 12.4+)."""
        return _WhileLoop(self)

    def repeat(self, size_t count):
        """Return a context manager that repeats the body ``count`` times (CUDA 12.4+)."""
        return _RepeatScope(self, count)

    def host_launch(self, *deps, fn, args=None, symbol=None):
        """Schedule a host callback inside the current stackable scope.

        Mirrors :meth:`context.host_launch` but auto-pushes stackable
        logical data through ``stf_stackable_host_launch_add_dep``.
        """
        if args is None:
            user_args = ()
        else:
            user_args = tuple(args)

        cdef stackable_logical_data sldata
        dep_meta = []
        for d in deps:
            if not isinstance(d, dep):
                raise TypeError(
                    "Positional arguments must be dep objects "
                    "(use ld.read(), ld.write(), or ld.rw())")
            if not isinstance(d.ld, stackable_logical_data):
                raise TypeError(
                    "host_launch deps must come from stackable_logical_data "
                    "(stackable_context)"
                )
            sldata = <stackable_logical_data>d.ld
            if sldata._ctx != self._ctx:
                raise ValueError("dep stackable_logical_data belongs to a different context")
            dep_meta.append((sldata._shape, sldata._dtype, bool(sldata._is_token)))

        payload = (fn, user_args, dep_meta, self._callback_errors)
        Py_INCREF(payload)
        cdef PyObject* payload_ptr = <PyObject*>payload

        cdef stf_host_launch_handle h
        with nogil:
            h = stf_stackable_host_launch_create(self._ctx)
        if h == NULL:
            Py_XDECREF(<PyObject*>payload)
            _raise_last_error("failed to create stackable host_launch")

        cdef int mode_ce
        cdef stf_error_t err
        try:
            if symbol is not None:
                sym_bytes = symbol.encode("utf-8")
                _check(stf_host_launch_set_symbol(h, sym_bytes), "stf_host_launch_set_symbol")
            for d in deps:
                sldata = <stackable_logical_data>d.ld
                mode_ce = <int>d.mode
                with nogil:
                    err = stf_stackable_host_launch_add_dep(self._ctx, h, sldata._ld, <stf_access_mode>mode_ce)
                _check(err, "stf_stackable_host_launch_add_dep")
            _check(stf_host_launch_set_user_data(
                h, &payload_ptr, sizeof(PyObject*), _python_payload_destructor), "stf_host_launch_set_user_data")
            # See context.host_launch: submit must not hold the GIL.
            with nogil:
                err = stf_stackable_host_launch_submit(h, _host_launch_trampoline)
            _check(err, "stf_stackable_host_launch_submit")
        finally:
            with nogil:
                err = stf_stackable_host_launch_destroy(h)
            _check(err, "stf_stackable_host_launch_destroy")


# ---------------------------------------------------------------------------
# DLPack producer -- the C half of ``DeviceArray.__dlpack__``.
#
# DLPack is the OWNERSHIP-TRANSFERRING companion to the CUDA Array Interface
# (which describes memory but retains nothing): the exported capsule holds a
# strong reference to a Python owner object, and the DLManagedTensor deleter
# -- run by the consumer when the imported tensor's storage dies, or by the
# capsule destructor if the capsule is never consumed -- drops that
# reference. Deallocation itself stays with the owner's finalizer, so there
# is exactly ONE deallocation point regardless of how many protocols the
# buffer was exported through.
#
# Struct layout follows dlpack.h (DLTensor / DLManagedTensor, ABI v1,
# unversioned "dltensor" capsule -- accepted by every consumer including
# ones that negotiate ``max_version``).
# ---------------------------------------------------------------------------

cdef struct _DLDevice:
    int32_t device_type
    int32_t device_id

cdef struct _DLDataType:
    uint8_t code
    uint8_t bits
    uint16_t lanes

cdef struct _DLTensor:
    void* data
    _DLDevice device
    int32_t ndim
    _DLDataType dtype
    int64_t* shape
    int64_t* strides
    uint64_t byte_offset

cdef struct _DLManagedTensor:
    _DLTensor dl_tensor
    void* manager_ctx
    void (*deleter)(_DLManagedTensor*) noexcept


cdef void _dlpack_managed_deleter(_DLManagedTensor* dlm) noexcept with gil:
    # Consumers may invoke the deleter from a non-Python thread once the
    # imported tensor's storage dies -- hence ``with gil``.
    if dlm == NULL:
        return
    Py_XDECREF(<PyObject*> dlm.manager_ctx)
    dlm.manager_ctx = NULL
    free(dlm.dl_tensor.shape)
    free(dlm)


cdef void _dlpack_capsule_destructor(object capsule) noexcept:
    # A consumed capsule is renamed "used_dltensor" by the consumer, which
    # then owns the deleter call; only an UNCONSUMED capsule still answers
    # to "dltensor" and must be cleaned up here (no owner-reference leak).
    cdef _DLManagedTensor* dlm
    if PyCapsule_IsValid(capsule, "dltensor"):
        dlm = <_DLManagedTensor*> PyCapsule_GetPointer(capsule, "dltensor")
        if dlm != NULL and dlm.deleter != NULL:
            dlm.deleter(dlm)


# dlpack.h DLDataTypeCode values used by dlpack_export callers.
DLPACK_TYPE_CODES = {
    "int": 0,        # kDLInt
    "uint": 1,       # kDLUInt
    "float": 2,      # kDLFloat
    "bfloat": 4,     # kDLBfloat
    "complex": 5,    # kDLComplex
    "bool": 6,       # kDLBool
}
DLPACK_DEVICE_CUDA = 2  # kDLCUDA


def dlpack_export(owner, uintptr_t data_ptr, shape, int dtype_code,
                  int dtype_bits, int device_id):
    """Build a ``"dltensor"`` PyCapsule over *owner*'s device memory.

    *owner* is the Python object keeping the allocation alive (for a
    ``DeviceArray`` view, its root array): the capsule INCREFs it and the
    DLPack deleter DECREFs it -- the buffer is freed by *owner*'s own
    finalizer once every DLPack consumer and every direct reference is
    gone. ``shape`` is the exported C-order geometry (strides are compact
    C-contiguous by construction, encoded as NULL per the DLPack spec).
    """
    cdef int ndim = len(shape)
    cdef int i
    cdef _DLManagedTensor* dlm = <_DLManagedTensor*> malloc(sizeof(_DLManagedTensor))
    if dlm == NULL:
        raise MemoryError("dlpack_export: DLManagedTensor allocation failed")
    cdef int64_t* sh = NULL
    if ndim > 0:
        sh = <int64_t*> malloc(ndim * sizeof(int64_t))
        if sh == NULL:
            free(dlm)
            raise MemoryError("dlpack_export: shape allocation failed")
        for i in range(ndim):
            sh[i] = <int64_t> shape[i]
    dlm.dl_tensor.data = <void*> data_ptr
    dlm.dl_tensor.device.device_type = DLPACK_DEVICE_CUDA
    dlm.dl_tensor.device.device_id = <int32_t> device_id
    dlm.dl_tensor.ndim = <int32_t> ndim
    dlm.dl_tensor.dtype.code = <uint8_t> dtype_code
    dlm.dl_tensor.dtype.bits = <uint8_t> dtype_bits
    dlm.dl_tensor.dtype.lanes = 1
    dlm.dl_tensor.shape = sh
    dlm.dl_tensor.strides = NULL  # compact C-contiguous
    dlm.dl_tensor.byte_offset = 0
    Py_INCREF(owner)
    dlm.manager_ctx = <void*> owner
    dlm.deleter = _dlpack_managed_deleter
    return PyCapsule_New(<void*> dlm, "dltensor", _dlpack_capsule_destructor)
