# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Host buffers given to a graph context.

A context pins a host buffer that is not registered. A graph context only
records its copies, so it unpins the buffer once the graph has run, when it
finalizes. A graph context bound to a caller's stream finalizes
asynchronously and cannot do that: it refuses an unregistered buffer, and
accepts one the caller registered.
"""

import numpy as np
import pytest
from cuda.bindings import runtime as rt

import cuda.stf._experimental as stf

N = 4096


def _is_registered(array):
    err, _ = rt.cudaHostGetFlags(array.ctypes.data)
    if err != rt.cudaError_t.cudaSuccess:
        rt.cudaGetLastError()  # consume the sticky error
        return False
    return True


def test_graph_context_unpins_host_buffer_at_finalize():
    X = np.ones(N, dtype=np.float64)
    for _ in range(3):
        assert not _is_registered(X)
        ctx = stf.context(use_graph=True)
        lX = ctx.logical_data(X)
        with ctx.task(lX.rw()):
            pass
        del lX
        ctx.finalize()
        assert not _is_registered(X)


def test_caller_stream_graph_context_refuses_unregistered_host_buffer():
    err, stream = rt.cudaStreamCreate()
    assert err == rt.cudaError_t.cudaSuccess
    X = np.ones(N, dtype=np.float64)
    try:
        ctx = stf.context(use_graph=True, stream=int(stream))
        with pytest.raises(stf.STFError, match="not registered"):
            ctx.logical_data(X)
        assert not _is_registered(X)
        ctx.finalize()
        (err,) = rt.cudaStreamSynchronize(stream)
        assert err == rt.cudaError_t.cudaSuccess
    finally:
        rt.cudaStreamDestroy(stream)


def test_caller_stream_graph_context_accepts_registered_host_buffer():
    err, stream = rt.cudaStreamCreate()
    assert err == rt.cudaError_t.cudaSuccess
    X = np.ones(N, dtype=np.float64)
    (err,) = rt.cudaHostRegister(X.ctypes.data, X.nbytes, rt.cudaHostRegisterPortable)
    assert err == rt.cudaError_t.cudaSuccess
    try:
        ctx = stf.context(use_graph=True, stream=int(stream))
        lX = ctx.logical_data(X)
        with ctx.task(lX.rw()):
            pass
        del lX
        ctx.finalize()
        (err,) = rt.cudaStreamSynchronize(stream)
        assert err == rt.cudaError_t.cudaSuccess
        # the registration is the caller's: the context left it alone
        assert _is_registered(X)
    finally:
        rt.cudaHostUnregister(X.ctypes.data)
        rt.cudaStreamDestroy(stream)
