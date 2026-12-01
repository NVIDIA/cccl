# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check payload ownership, explicit conversions and MLIR reconstruction.

Host-side cases cover initialization, copying and dtype preservation.
Small MLIR modules exercise register storage, SSA exports and control-flow
reconstruction without launching kernels. Those protocols must retain item
type, extent and alignment across newly built payloads.
"""

from copy import copy, deepcopy
from importlib import import_module
from types import SimpleNamespace

import cutlass.cute as cute
import numpy as np
import pytest

ir = import_module("cutlass._mlir.ir")
Int32 = import_module("cutlass.base_dsl.typing").Int32
_payload = import_module("cuda.coop.cutlass._thread_data")
_coerce_thread_payload = _payload._coerce_thread_payload
_make_rmem_tensor = _payload._make_rmem_tensor
_UNSET = _payload._UNSET
ThreadData = _payload.ThreadData

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


@pytest.mark.parametrize("alignment", [None, 1, 16, 32, 64, 128])
def test_payload_storage_and_copy(alignment):
    # Keep coverage of the supported positional count and dtype arguments.
    data = ThreadData(np.int64(3), np.int32, alignment=alignment)
    data[0] = 4
    data[-1] = 8
    assert data.items_per_thread == len(data) == 3
    assert data.dtype is np.int32
    assert data.alignment == alignment
    assert data[0] == 4
    assert data[2] == 8

    for cloned in (copy(data), deepcopy(data)):
        assert cloned.dtype is np.int32
        assert cloned.alignment == alignment
        assert cloned._values[1] is _UNSET
        with pytest.raises(ValueError, match="uninitialized"):
            cloned[1]

    for cloned in (copy(data), deepcopy(data)):
        cloned[0] = 42
        assert data[0] == 4
        cloned[1] = 6
        assert cloned.values("test") == (42, 6, 8)
        assert tuple(cloned) == (42, 6, 8)


@pytest.mark.parametrize(
    ("extent", "error"),
    [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)],
)
def test_extent_validation(extent, error):
    with pytest.raises(error, match="items_per_thread"):
        ThreadData(items_per_thread=extent)


@pytest.mark.parametrize(
    ("alignment", "error"),
    [
        (True, TypeError),
        (1.5, TypeError),
        (0, ValueError),
        (-2, ValueError),
        (3, ValueError),
    ],
)
def test_alignment_validation(alignment, error):
    with pytest.raises(error, match="alignment"):
        ThreadData(items_per_thread=2, alignment=alignment)


def test_payload_indices():
    data = ThreadData(items_per_thread=2)
    with pytest.raises(ValueError, match="initialized"):
        tuple(data)
    with pytest.raises(ValueError, match="initialized"):
        data.values("store")
    for index in (True, 1.0):
        with pytest.raises(TypeError, match="compile-time integer"):
            data[index]
        with pytest.raises(TypeError, match="compile-time integer"):
            data[index] = 1
    for index in (-3, 2):
        with pytest.raises(IndexError):
            data[index] = 1
    with pytest.raises(ValueError, match="values length"):
        ThreadData(items_per_thread=2, values=[1])


class _Vector:
    """Supply a shaped per-thread value without a memory address space."""

    dtype = np.int16
    shape = (3,)

    def __getitem__(self, index):
        return index + 2


def test_vector_conversion():
    data = ThreadData.from_vector(_Vector())
    assert data.dtype is np.int16
    assert data.values("test") == (2, 3, 4)
    assert all(isinstance(value, np.int16) for value in data)
    assert ThreadData.from_payload(data) is data
    assert ThreadData.from_payload(_Vector()).values("test") == (2, 3, 4)
    with pytest.raises(ValueError, match="does not match"):
        ThreadData.from_vector(_Vector(), items_per_thread=2)


def test_memory_payloads_require_explicit_register_conversion():
    global_tensor = SimpleNamespace(memspace=cute.AddressSpace.gmem, shape=(2,))
    with pytest.raises(TypeError, match="rmem"):
        ThreadData.from_register_tensor(global_tensor)
    with pytest.raises(TypeError, match="per-thread"):
        ThreadData.from_vector(global_tensor)
    with pytest.raises(TypeError, match="per-thread"):
        ThreadData.from_payload(np.array([1, 2], dtype=np.int32))


@pytest.mark.parametrize("value", [1, 2.0, np.int16(3), np.float64(4)])
def test_scalar_payloads_are_not_converted_to_vectors(value):
    assert (
        _coerce_thread_payload(
            value,
            scope="cuda.coop.cutlass",
            primitive_name="store",
            arg_name="value",
        )
        is value
    )


@pytest.mark.parametrize("alignment", [None, 1, 32, 64, 128])
def test_rmem_allocation_honors_minimum_alignment(alignment):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            tensor = _make_rmem_tensor(2, Int32, alignment)
        expected = max(32, alignment or 1)
        assert f"align<{expected}>" in str(tensor.type)
        assert module.operation.verify()


def test_cute_register_conversions_use_payload_dtype_and_alignment():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            data = ThreadData(
                items_per_thread=4,
                dtype=np.int32,
                values=[1, 3, 5, 7],
                alignment=128,
            )
            ssa = data.to_tensor_ssa(shape=(2, 2))
            assert ssa.dtype is Int32
            assert ssa.shape == (2, 2)
            tensor = data.to_register_tensor()
            assert "align<128>" in str(tensor.type)
            copied = ThreadData.from_register_tensor(tensor)
            assert copied.dtype is Int32
            assert copied.items_per_thread == 4
            assert all(isinstance(value, Int32) for value in copied)
            vector = ThreadData.from_vector(data.to_tensor_ssa())
            assert vector.dtype is Int32
            assert vector.items_per_thread == 4
        assert module.operation.verify()


@pytest.mark.parametrize("export", ["to_tensor_ssa", "to_register_tensor"])
def test_export_requires_a_dtype_token(export):
    with pytest.raises(
        TypeError, match="dtype must be a supported numeric type"
    ):
        getattr(ThreadData.from_values(1), export)(dtype=1)


def test_export_rejects_incomplete_or_inconsistent_payload():
    with pytest.raises(ValueError, match="initialized"):
        ThreadData(items_per_thread=2, dtype=Int32).to_tensor_ssa()
    with pytest.raises(ValueError, match="exactly"):
        ThreadData.from_values(1, 2, dtype=Int32).to_tensor_ssa(shape=(3,))
    with pytest.raises(ValueError, match="positive"):
        ThreadData.from_values(1, 2, dtype=Int32).to_tensor_ssa(shape=(2, 0))
    with pytest.raises(TypeError, match="requires dtype"):
        ThreadData.from_values(1, 2).to_tensor_ssa()


@pytest.mark.parametrize(
    "dtype",
    tuple(
        import_module("cuda.coop.cutlass._compiler._types").ALL_PROVIDER_TYPES
    ),
)
@pytest.mark.parametrize("inferred", (False, True))
def test_control_flow_roundtrip(dtype, inferred):
    """Rebuild a payload from MLIR values without changing its prototype.

    Exercise declared and inferred dtypes for every provider type. The rebuilt
    payload must retain shape and alignment, while extraction leaves the
    original value objects untouched.
    """

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            data = ThreadData(
                items_per_thread=2,
                dtype=None if inferred else dtype,
                values=[dtype(3), dtype(5)],
                alignment=128,
            )
            original = tuple(data._values)
            values = data.__extract_mlir_values__()
            assert len(values) == 3
            rebuilt = data.__new_from_mlir_values__(values)
            assert rebuilt is not data
            assert rebuilt.items_per_thread == 2
            assert rebuilt.dtype is dtype
            assert rebuilt.alignment == 128
            assert all(isinstance(item, dtype) for item in rebuilt)
            assert all(
                before is after for before, after in zip(original, data._values)
            )
        assert module.operation.verify()


def test_control_flow_rejects_unset():
    data = ThreadData(items_per_thread=3, dtype=Int32, values=[1, _UNSET, 3])
    with pytest.raises(ValueError, match=r"missing index\(es\): 1"):
        data.__extract_mlir_values__()
    with pytest.raises(ValueError, match="one value per item"):
        data.__new_from_mlir_values__([])


@pytest.mark.parametrize("dtype", (None, Int32))
def test_control_flow_checks_literals(dtype):
    with pytest.raises(ValueError, match="not representable"):
        ThreadData(
            items_per_thread=2, dtype=dtype, values=[1 << 40, 2]
        ).__extract_mlir_values__()


def test_control_flow_checks_lane_types():
    Uint32 = import_module("cutlass.base_dsl.typing").Uint32
    with pytest.raises(TypeError, match="homogeneous"):
        ThreadData(
            items_per_thread=2, values=[Int32(1), Uint32(2)]
        ).__extract_mlir_values__()


@pytest.mark.parametrize("selector", [np.int32, np.dtype("int32"), int])
def test_equivalent_dtype_selectors(selector):
    data = ThreadData.from_values(Int32(7), dtype=Int32)
    assert ThreadData.from_payload(data, dtype=selector) is data


@pytest.mark.parametrize("selector", [1, np.int32(7), "int32"])
def test_from_payload_rejects_numeric_values_as_dtype(selector):
    data = ThreadData.from_values(Int32(7), dtype=Int32)
    with pytest.raises(TypeError, match="dtype must be a scalar type"):
        ThreadData.from_payload(data, dtype=selector)


@pytest.mark.parametrize(
    "selector,item,expected", [(int, True, 1), (float, np.float64(1.5), 1.5)]
)
def test_casting_constructor_normalizes_scalar_subclasses(
    selector, item, expected
):
    data = ThreadData.from_fn(1, lambda _: item, dtype=selector)
    assert type(data[0]) is selector
    assert data[0] == expected


@pytest.mark.parametrize(
    "value,dtype,error",
    [(300, np.int8, ValueError), (1.5, np.int32, TypeError)],
)
def test_export_rejects_values_that_conflict_with_metadata(value, dtype, error):
    data = ThreadData.from_values(value, dtype=dtype)
    with pytest.raises(error, match="not representable|dtype does not match"):
        data.to_tensor_ssa()


def test_export_rejects_conflicting_typed_items():
    Float32 = import_module("cutlass.base_dsl.typing").Float32
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            data = ThreadData.from_values(Float32(2.75), dtype=Int32)
            with pytest.raises(TypeError, match="dtype does not match"):
                data.to_register_tensor(dtype=Float32)


def test_deepcopy_ir_values():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            value = Int32(Int32(7).ir_value())
            data = ThreadData.from_values(value, dtype=Int32)
            cloned = deepcopy(data)
            assert cloned[0] is value
            cloned[0] = Int32(9)
            assert data[0] is value
        assert module.operation.verify()


def test_aggregate_output_in_another_block_of_the_same_region():
    from cutlass._mlir.dialects import cf, scf

    from cuda.coop.cutlass._validation import _validate_output_region

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            region = scf.ExecuteRegionOp([]).regions[0]
            entry = region.blocks.append()
            successor = region.blocks.append()
            with ir.InsertionPoint(entry):
                output = ThreadData(1)
                cf.BranchOp([], successor)
            with ir.InsertionPoint(successor):
                _validate_output_region(output, name="aggregate_output")
                scf.YieldOp([])
        assert module.operation.verify()


class _PythonInt(int):
    pass


@pytest.mark.parametrize(
    "value",
    [
        -1,
        np.int32(-1),
        256,
        _PythonInt(256),
        np.longdouble(300),
        np.clongdouble(300),
    ],
)
@pytest.mark.parametrize(
    "factory", ["from_fn", "from_payload", "to_tensor_ssa"]
)
def test_checked_host_casts(factory, value):
    dtype = np.dtype(np.uint8)
    with pytest.raises(ValueError, match="not representable in Uint8"):
        if factory == "from_fn":
            ThreadData.from_fn(1, lambda _: value, dtype=dtype)
        elif factory == "from_payload":
            ThreadData.from_payload(ThreadData.from_values(value), dtype=dtype)
        else:
            ThreadData.from_values(value).to_tensor_ssa(dtype=dtype)


def test_constructors_narrow_typed_cute_constants():
    value = Int32(300)
    data = ThreadData.from_fn(1, lambda _: value, dtype=np.uint8)
    adapted = ThreadData.from_payload(
        ThreadData.from_values(value), dtype=np.uint8
    )
    assert int(data[0]) == 44
    assert int(adapted[0]) == 44


@pytest.mark.parametrize("export", ["to_tensor_ssa", "to_register_tensor"])
@pytest.mark.parametrize(
    "value,declared,output,diagnostic",
    [
        (-1, Int32, np.uint8, r"Uint8 \(payload declares Int32\)"),
        (np.int32(-1), Int32, np.uint8, r"Uint8 \(payload declares Int32\)"),
        (200, np.dtype("uint8"), np.int8, r"Int8 \(payload declares uint8\)"),
    ],
)
def test_declared_host_item_must_fit_explicit_export_dtype(
    export, value, declared, output, diagnostic
):
    data = ThreadData.from_values(value, dtype=declared)
    with pytest.raises(ValueError, match=f"not representable in {diagnostic}"):
        getattr(data, export)(dtype=output)


@pytest.mark.parametrize("selector", [123, 1.5, np.uint32(7), Int32(0)])
def test_scalar_values_are_not_dtype_selectors(selector):
    with pytest.raises(TypeError, match="dtype must be a scalar type"):
        ThreadData(1, dtype=selector)
    with pytest.raises(TypeError, match="dtype must be a scalar type"):
        ThreadData.from_payload(
            ThreadData.from_values(1, dtype=int), dtype=selector
        )
    with pytest.raises(
        TypeError, match="dtype must be a supported numeric type"
    ):
        ThreadData.from_values(1).to_tensor_ssa(dtype=selector)


@pytest.mark.parametrize("opaque", [object(), _Vector])
def test_unrecognized_producer_dtype_is_retained(opaque):
    data = ThreadData.from_vector(_Vector(), dtype=opaque)
    assert data.dtype is opaque
    assert data.values("test") == (2, 3, 4)


def test_explicit_cast_checks_finite_float_before_narrowing():
    value = np.longdouble(np.finfo(np.float32).max) * 2
    with pytest.raises(ValueError, match="not representable in Float32"):
        ThreadData.from_fn(1, lambda _: value, dtype=np.float32)


class _FailingReadable:
    items_per_thread = 2
    dtype = Int32

    def __len__(self):
        return 2

    def __getitem__(self, index):
        if index == 1:
            raise KeyError("boom")
        return Int32(index)


def test_snapshot_wraps_readable_item_errors():
    with pytest.raises(TypeError, match="merge_sort_keys keys") as info:
        _payload._snapshot_readable_payload(
            _FailingReadable(), name="keys", primitive="merge_sort_keys"
        )
    assert "item 1" in str(info.value)
    assert isinstance(info.value.__cause__, KeyError)
