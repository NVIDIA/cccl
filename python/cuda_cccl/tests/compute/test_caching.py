# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Behavioral tests for the cached algorithm wrappers."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from _utils.device_array import DeviceArray
from cuda.core import Device

import cuda.compute
from cuda.compute import OpKind, TransformIterator, types

NUM_ITEMS = 1024


def _require_jit_backend():
    """Skip when the JIT backend is absent, as on the minimal extras."""
    pytest.importorskip(
        "numba_cuda_mlir",
        reason="Python-callable operators require numba-cuda-mlir",
    )


def _double(x):
    return x * 2


def _run_reduce_into():
    d_in = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.int32))
    d_out = DeviceArray.empty(1, np.int32)
    h_init = np.zeros(1, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=d_in, d_out=d_out, num_items=NUM_ITEMS, op=OpKind.PLUS, h_init=h_init
    )
    return [d_in, d_out]


def _run_reduce_into_transform_iterator():
    _require_jit_backend()
    d_in = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.int32))
    d_out = DeviceArray.empty(1, np.int32)
    h_init = np.zeros(1, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=TransformIterator(d_in, _double),
        d_out=d_out,
        num_items=NUM_ITEMS,
        op=OpKind.PLUS,
        h_init=h_init,
    )
    return [d_in, d_out]


def _run_reduce_into_transform_iterator_with_captured_array():
    _require_jit_backend()
    # A stateful transform op: the TransformIterator's cache key must not
    # embed the op adapter, which holds the function and its captured array.
    # Stateful ops cannot infer their return type, so it is given explicitly.
    scale = DeviceArray.from_numpy(np.array([3], dtype=np.int32))

    def scale_op(x):
        return x * scale[0]

    d_in = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.int32))
    d_out = DeviceArray.empty(1, np.int32)
    h_init = np.zeros(1, dtype=np.int32)
    cuda.compute.reduce_into(
        d_in=TransformIterator(d_in, scale_op, value_type=types.int32),
        d_out=d_out,
        num_items=NUM_ITEMS,
        op=OpKind.PLUS,
        h_init=h_init,
    )
    return [d_in, d_out, scale]


def _run_unary_transform_with_captured_array():
    _require_jit_backend()
    # ``scale`` is captured by the operator's closure, which makes this a
    # stateful operator. The operator is keyed in the caches through
    # CachableFunction, which must not keep the function, and with it the
    # captured array, alive.
    scale = DeviceArray.from_numpy(np.array([3], dtype=np.int32))

    def scale_op(x):
        return x * scale[0]

    d_in = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.int32))
    d_out = DeviceArray.empty(NUM_ITEMS, np.int32)
    cuda.compute.unary_transform(
        d_in=d_in, d_out=d_out, op=scale_op, num_items=NUM_ITEMS
    )
    return [d_in, d_out, scale]


def _run_unique_by_key():
    d_in_keys = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.int32) // 4)
    d_in_items = DeviceArray.from_numpy(np.arange(NUM_ITEMS, dtype=np.float32))
    d_out_keys = DeviceArray.empty(NUM_ITEMS, np.int32)
    d_out_items = DeviceArray.empty(NUM_ITEMS, np.float32)
    d_out_num_selected = DeviceArray.empty(1, np.int32)
    cuda.compute.unique_by_key(
        d_in_keys=d_in_keys,
        d_in_items=d_in_items,
        d_out_keys=d_out_keys,
        d_out_items=d_out_items,
        d_out_num_selected=d_out_num_selected,
        op=OpKind.EQUAL_TO,
        num_items=NUM_ITEMS,
    )
    return [d_in_keys, d_in_items, d_out_keys, d_out_items, d_out_num_selected]


@pytest.mark.parametrize(
    "run_algorithm",
    [
        _run_reduce_into,
        _run_reduce_into_transform_iterator,
        _run_reduce_into_transform_iterator_with_captured_array,
        _run_unary_transform_with_captured_array,
        _run_unique_by_key,
    ],
    ids=[
        "reduce_into",
        "reduce_into_transform_iterator",
        "reduce_into_transform_iterator_with_captured_array",
        "unary_transform_with_captured_array",
        "unique_by_key",
    ],
)
def test_cached_wrapper_does_not_retain_caller_arrays(run_algorithm):
    # The single-phase API caches the algorithm object it builds, keyed by
    # argument types, for the rest of the process. That object must not keep
    # the arrays of any particular call alive: a user iterating over many type
    # combinations would otherwise accumulate device memory that cannot be
    # released (NVIDIA/cccl#12187).
    arrays = run_algorithm()
    Device().sync()
    array_refs = [weakref.ref(array) for array in arrays]

    del arrays
    gc.collect()

    still_alive = [ref() for ref in array_refs if ref() is not None]
    assert still_alive == []


# Operators keyed for the caches must not collide once the user has dropped
# them. The key does not keep the operator alive, so anything it identifies by
# address would otherwise be free to be reused by a later, different operator.


def _make_helper_op(bias):
    def helper(x):
        return x + bias

    def op(x):
        return helper(x)

    return op


def _make_host_table_op(bias):
    table = np.array([bias], dtype=np.int32)

    def op(x):
        return x + table[0]

    return op


class _Opaque:
    def __init__(self, bias):
        self.bias = bias


def _make_opaque_op(bias):
    cfg = _Opaque(bias)

    def op(x):
        return x + cfg.bias

    return op


@pytest.mark.parametrize(
    "factory", [_make_helper_op, _make_host_table_op, _make_opaque_op]
)
def test_operator_cache_identity_does_not_collide_after_operator_is_dropped(factory):
    from cuda.compute._caching import CachableFunction

    batch_size = 512
    n_batches = 4

    seen = {}
    for batch_id in range(n_batches):
        for iter_id in range(batch_size):
            bias = batch_id * batch_size + iter_id
            op = factory(bias)
            key = CachableFunction(op)
            assert key not in seen, f"key for bias {bias} collided with {seen[key]}"
            seen[key] = bias
            del op
        gc.collect()


@pytest.mark.parametrize("factory", [_make_helper_op, _make_host_table_op])
def test_operator_cache_identity_is_content_based(factory):
    from cuda.compute._caching import CachableFunction

    assert CachableFunction(factory(1)) == CachableFunction(factory(1))
    assert CachableFunction(factory(1)) != CachableFunction(factory(2))


def _make_op_with_registered_helper(table):
    # A helper made callable from device code captures ``table``. The outer
    # operator captures no array itself, so it is stateless and the compiler
    # bakes the helper's array pointer into the kernel as a constant.
    from numba_cuda_mlir.extending import register_jitable

    from cuda.compute import _mlir

    @register_jitable(typing_registry=_mlir.typing_registry)
    def helper(x):
        return x + table[0]

    def op(x):
        return helper(x)

    return op


def test_operators_with_helper_captured_arrays_do_not_share_a_kernel():
    _require_jit_backend()
    from cuda.compute._caching import CachableFunction

    t1 = DeviceArray.from_numpy(np.array([100], dtype=np.int32))
    t2 = DeviceArray.from_numpy(np.array([200], dtype=np.int32))
    op1 = _make_op_with_registered_helper(t1)
    op2 = _make_op_with_registered_helper(t2)
    assert CachableFunction(op1) != CachableFunction(op2)

    d_in = DeviceArray.from_numpy(np.arange(4, dtype=np.int32))
    d_out = DeviceArray.empty(4, np.int32)
    cuda.compute.unary_transform(d_in=d_in, d_out=d_out, op=op1, num_items=4)
    Device().sync()
    np.testing.assert_array_equal(d_out.copy_to_host(), np.arange(4) + 100)
    cuda.compute.unary_transform(d_in=d_in, d_out=d_out, op=op2, num_items=4)
    Device().sync()
    np.testing.assert_array_equal(d_out.copy_to_host(), np.arange(4) + 200)


# A cache hit skips the build, so the layout checks made there must hold for
# cached algorithms too.


class _ArrayView:
    """View of ``base``; omit ``strides`` to leave it out of the interface."""

    def __init__(self, base, shape, **strides):
        interface = {**base.__cuda_array_interface__, "shape": shape}
        del interface["strides"]
        self._base = base
        self.dtype = base.dtype
        self.__cuda_array_interface__ = {**interface, **strides}


def _reduce(d_in):
    d_out = DeviceArray.empty(1, np.int32)
    cuda.compute.reduce_into(
        d_in=d_in,
        d_out=d_out,
        num_items=8,
        op=OpKind.PLUS,
        h_init=np.zeros(1, dtype=np.int32),
    )
    return d_out


def _exclusive_scan(d_in):
    cuda.compute.exclusive_scan(
        d_in=d_in,
        d_out=DeviceArray.empty(8, np.int32),
        op=OpKind.PLUS,
        init_value=np.zeros(1, dtype=np.int32),
        num_items=8,
    )


def _unary_transform(d_in):
    cuda.compute.unary_transform(
        d_in=d_in,
        d_out=DeviceArray.empty(8, np.int32),
        op=OpKind.NEGATE,
        num_items=8,
    )


def _merge_sort(d_in):
    cuda.compute.merge_sort(
        d_in_keys=d_in,
        d_out_keys=DeviceArray.empty(8, np.int32),
        num_items=8,
        op=OpKind.LESS,
    )


def _radix_sort(d_in):
    cuda.compute.radix_sort(
        d_in_keys=d_in,
        d_out_keys=DeviceArray.empty(8, np.int32),
        num_items=8,
        order=cuda.compute.SortOrder.ASCENDING,
    )


def _radix_sort_current_buffer(d_in):
    cuda.compute.radix_sort(
        d_in_keys=cuda.compute.DoubleBuffer(d_in, DeviceArray.empty(8, np.int32)),
        d_out_keys=None,
        num_items=8,
        order=cuda.compute.SortOrder.ASCENDING,
    )


def _radix_sort_alternate_buffer(d_in):
    d_keys = DeviceArray.from_numpy(np.arange(8, dtype=np.int32))
    cuda.compute.radix_sort(
        d_in_keys=cuda.compute.DoubleBuffer(d_keys, d_in),
        d_out_keys=None,
        num_items=8,
        order=cuda.compute.SortOrder.ASCENDING,
    )


def _segmented_reduce(d_in):
    cuda.compute.segmented_reduce(
        d_in=d_in,
        d_out=DeviceArray.empty(1, np.int32),
        start_offsets_in=DeviceArray.from_numpy(np.array([0], dtype=np.int32)),
        end_offsets_in=DeviceArray.from_numpy(np.array([8], dtype=np.int32)),
        op=OpKind.PLUS,
        h_init=np.zeros(1, dtype=np.int32),
        num_segments=1,
    )


def _lower_bound(d_in):
    cuda.compute.lower_bound(
        d_data=d_in,
        num_items=8,
        d_values=DeviceArray.from_numpy(np.arange(8, dtype=np.int32)),
        num_values=8,
        d_out=DeviceArray.empty(8, np.uintp),
    )


def _histogram_even(d_in):
    cuda.compute.histogram_even(
        d_samples=d_in,
        d_histogram=DeviceArray.empty(4, np.int32),
        num_output_levels=5,
        lower_level=np.int32(0),
        upper_level=np.int32(16),
        num_samples=8,
    )


@pytest.mark.parametrize(
    "run",
    [
        _reduce,
        _exclusive_scan,
        _unary_transform,
        _merge_sort,
        _radix_sort,
        _radix_sort_current_buffer,
        _radix_sort_alternate_buffer,
        _segmented_reduce,
        _lower_bound,
        _histogram_even,
    ],
)
def test_cached_algorithm_rejects_non_contiguous_array(run):
    base = DeviceArray.from_numpy(np.arange(16, dtype=np.int32))
    run(_ArrayView(base, (8,), strides=None))
    with pytest.raises(ValueError, match="Non-contiguous arrays are not supported."):
        run(_ArrayView(base, (8,), strides=(8,)))


@pytest.mark.thread_unsafe(
    reason="Clears the process-wide caches, which a concurrent instance may be using."
)
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize(
    "shape, strides",
    [((8,), {}), ((1, 8), {"strides": (64, 4)})],
    ids=["no-strides", "size-one-axis"],
)
def test_contiguous_array_layouts_are_accepted(shape, strides, warm):
    base = DeviceArray.from_numpy(np.arange(16, dtype=np.int32))
    cuda.compute.clear_all_caches()
    if warm:
        _reduce(_ArrayView(base, (8,), strides=None))
    d_out = _reduce(_ArrayView(base, shape, **strides))
    assert d_out.copy_to_host()[0] == 28


@pytest.mark.parametrize(
    "shape, strides, c_contiguous, f_contiguous",
    [
        ((), (), True, True),
        ((0, 3), (64, 64), True, True),
        ((1, 1), (64, 64), True, True),
        ((8, 1), (4, 64), True, True),
        ((2, 1, 4), (16, 64, 4), True, False),
        ((2, 1, 4), (4, 64, 8), False, True),
        ((2, 4), (32, 4), False, False),
        ((2, 4), (4, 16), False, False),
        ((8,), (0,), False, False),
        ((8,), (-4,), False, False),
    ],
)
def test_contiguity_of_strided_layouts(shape, strides, c_contiguous, f_contiguous):
    from cuda.compute._utils.protocols import is_c_contiguous, is_contiguous

    array = SimpleNamespace(
        dtype=np.dtype(np.int32),
        __cuda_array_interface__={"shape": shape, "strides": strides},
    )
    assert is_c_contiguous(array) == c_contiguous
    assert is_contiguous(array) == (c_contiguous or f_contiguous)
