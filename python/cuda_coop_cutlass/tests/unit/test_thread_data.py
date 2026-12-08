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
Float32 = import_module("cutlass.base_dsl.typing").Float32
Float16 = import_module("cutlass.base_dsl.typing").Float16
BFloat16 = import_module("cutlass.base_dsl.typing").BFloat16
Boolean = import_module("cutlass.base_dsl.typing").Boolean
_payload = import_module("cuda.coop.cutlass._thread_data")
_as_payload = _payload._as_payload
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


@pytest.mark.parametrize("clone", (copy, deepcopy))
def test_copy_partial_subclass_keeps_stored_items(clone):
    # ThreadData is not meant to be subclassed. Copies keep the stored
    # items rather than what an overridden __getitem__ returns.
    class WrappedItems(ThreadData):
        def __getitem__(self, index):
            return super().__getitem__(index)[0]

    shared = [7]
    source = WrappedItems(3, alignment=64)
    source[0] = (shared,)
    source[2] = (shared,)

    result = clone(source)
    assert result.items_per_thread == 3
    assert result.alignment == source.alignment
    assert result.dtype is source.dtype
    assert type(result) is ThreadData
    assert result[0] == ([7],)
    assert result[0][0] is result[2][0]
    assert (result[0][0] is shared) == (clone is copy)
    with pytest.raises(ValueError, match="item 1 is uninitialized"):
        result[1]


def test_convert_partial_subclass_reads_stored_items():
    class ScaledItems(ThreadData):
        def __getitem__(self, index):
            return super().__getitem__(index) * 10

    source = ScaledItems(2, alignment=64)
    source[0] = 3
    for target in (ThreadData, ScaledItems):
        result = target.from_payload(source, dtype=np.int32)
        assert type(result) is target
        assert result.items_per_thread == 2
        assert result.alignment == 64
        assert result.dtype is np.int32
        # The stored item converts; only a ScaledItems result scales it.
        assert result[0] == (30 if target is ScaledItems else 3)
        with pytest.raises(ValueError, match="item 1 is uninitialized"):
            result[1]

    with pytest.raises(ValueError, match=r"missing index\(es\): 1"):
        tuple(source)
    source[1] = 4
    assert tuple(source) == (3, 4)
    assert source.values("demo") == (3, 4)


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
        _as_payload(value, primitive="store", name="value", allow_scalar=True)
        is value
    )
    with pytest.raises(TypeError, match="store value must be a ThreadData"):
        _as_payload(value, primitive="store", name="value")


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


def _unread(*args):
    pytest.fail("read an item of a rejected payload argument")


class _StructuralPayload:
    """The removed duck-typed form: extent, dtype, length and indexing."""

    items_per_thread = 2
    dtype = Int32

    def __len__(self):
        return 2

    __getitem__ = _unread


class _ShapedVector:
    """Vector-like metadata without a CuTe class."""

    shape = (2,)
    dtype = Int32
    __getitem__ = _unread


class _PayloadList(list):
    items_per_thread = 2
    dtype = None


class _Proxy:
    """Forward attributes to a payload, with explicit indexing."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return getattr(self._target, name)

    __getitem__ = _unread


class _TransparentProxy(_Proxy):
    @property
    def __class__(self):
        return type(self._target)


@pytest.mark.parametrize("form", ["thread_data", "tensor_ssa"])
def test_explicit_proxy_conversion_reads_indexed_items(form):
    reads = []

    class View(_TransparentProxy):
        def __getitem__(self, index):
            reads.append(index)
            return self._target[index] * Int32(10)

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            data = ThreadData.from_values(Int32(1), Int32(2), dtype=Int32)
            target = data if form == "thread_data" else data.to_tensor_ssa()
            result = ThreadData.from_payload(View(target), items_per_thread=2)
            assert type(result) is ThreadData
            assert reads == [0, 1]
        assert module.operation.verify()


@pytest.mark.parametrize(
    "make",
    [
        _StructuralPayload,
        _ShapedVector,
        lambda: _PayloadList([1, 2]),
        lambda: (Int32(1), Int32(2)),
        lambda: _Proxy(ThreadData.from_values(1, 2)),
        lambda: _TransparentProxy(ThreadData.from_values(1, 2)),
    ],
    ids=[
        "structural",
        "shaped",
        "list-subclass",
        "tuple",
        "proxy",
        "transparent",
    ],
)
@pytest.mark.parametrize("allow_scalar", [False, True])
def test_item_containers_are_not_payloads(make, allow_scalar):
    with pytest.raises(TypeError) as info:
        _as_payload(
            make(),
            primitive="merge_sort_keys",
            name="keys",
            allow_scalar=allow_scalar,
        )
    message = str(info.value)
    assert "merge_sort_keys keys must be a ThreadData" in message
    assert "ThreadData.from_values or ThreadData.from_fn" in message


def test_memory_backed_argument_asks_for_a_load():
    for value in (
        np.array([1, 2], dtype=np.int32),
        SimpleNamespace(memspace=cute.AddressSpace.gmem),
    ):
        with pytest.raises(TypeError, match="group-first load"):
            _as_payload(
                value, primitive="scan", name="value", allow_scalar=True
            )


def test_thread_data_argument_is_used_without_a_copy():
    data = ThreadData.from_values(1, 2)
    assert _as_payload(data, primitive="topk_min_keys", name="keys") is data


def test_cute_register_forms_become_new_payloads():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            data = ThreadData.from_values(1, 2, 3, dtype=Int32)
            for value in (data.to_tensor_ssa(), data.to_register_tensor()):
                payload = _as_payload(
                    value, primitive="exchange", name="value", group_width=32
                )
                assert isinstance(payload, ThreadData)
                assert payload is not data
                assert payload.items_per_thread == 3
                assert payload.dtype is Int32
        assert module.operation.verify()


def test_vector_items_must_match_their_own_dtype():
    class Vector:
        shape = (2,)
        dtype = Int32

        def __getitem__(self, index):
            return (Int32(0), Float32(1.5))[index]

    with pytest.raises(TypeError, match="item 1 is Float32.*dtype Int32"):
        ThreadData.from_vector(Vector())
    converted = ThreadData.from_vector(Vector(), dtype=Int32)
    assert [type(item) for item in converted] == [Int32, Int32]


def test_vector_host_items_take_their_dtype():
    class Vector:
        shape = (2,)
        dtype = Int32

        def __getitem__(self, index):
            return (1, np.int64(2))[index]

    assert [type(item) for item in ThreadData.from_vector(Vector())] == [
        Int32,
        Int32,
    ]


@pytest.mark.parametrize(
    "metadata, make_item, expected_type",
    [
        (bool, lambda: Boolean(True), Boolean),
        (np.bool_, lambda: Boolean(True), Boolean),
        (np.float16, lambda: Float16(1.0), Float16),
        (Float16, lambda: Float16(1.0), Float16),
        (np.dtype(">i4"), lambda: Int32(1), Int32),
        (np.dtype(">f4"), lambda: Float32(1.0), Float32),
        (np.dtype("S4"), lambda: Int32(1), Int32),
    ],
    ids=["bool", "np.bool_", "np.float16", "Float16", ">i4", ">f4", "opaque"],
)
def test_vector_metadata_preserves_matching_items(
    metadata, make_item, expected_type
):
    value = make_item()

    class Vector:
        shape = (1,)
        dtype = metadata

        def __getitem__(self, index):
            return value

    result = ThreadData.from_vector(Vector())
    assert result.items_per_thread == 1
    assert type(result[0]) is expected_type


@pytest.mark.parametrize(
    "raw_type, metadata, matches",
    [
        ("i32", Int32, True),
        ("i32", np.uint32, True),
        ("si32", Int32, True),
        ("ui32", Int32, False),
        ("i64", Int32, False),
        ("f32", Int32, False),
        ("f32", Float32, True),
        ("bf16", Float16, False),
        ("f16", Float16, True),
    ],
)
def test_raw_ir_items_match_metadata(raw_type, metadata, matches):
    from cutlass._mlir.dialects import func

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp(
                "probe", ir.FunctionType.get([ir.Type.parse(raw_type)], [])
            )
            entry = fn.add_entry_block()
            with ir.InsertionPoint(entry):

                class Vector:
                    shape = (1,)
                    dtype = metadata

                    def __getitem__(self, index):
                        return entry.arguments[index]

                if matches:
                    result = ThreadData.from_vector(Vector())
                    assert result[0].ir_value().type == entry.arguments[0].type
                else:
                    with pytest.raises(
                        TypeError, match=f"item 0 is {raw_type}"
                    ):
                        ThreadData.from_vector(Vector())
                if raw_type in {"i64", "f32"} and metadata is Int32:
                    converted = ThreadData.from_vector(Vector(), dtype=Int32)
                    assert converted[0].ir_value().type == Int32.mlir_type

                func.ReturnOp([])
        assert module.operation.verify()


def test_traced_non_provider_vector_items_preserve_cutlass_type():
    from cutlass._mlir.dialects import func

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            fn_type = ir.FunctionType.get(
                [ir.IntegerType.get_signless(1), ir.F16Type.get()], []
            )
            fn = func.FuncOp("probe", fn_type)
            entry = fn.add_entry_block()
            with ir.InsertionPoint(entry):
                func.ReturnOp([])
                for metadata, item, expected in (
                    (bool, Boolean(entry.arguments[0]), Boolean),
                    (np.float16, Float16(entry.arguments[1]), Float16),
                ):

                    class Vector:
                        shape = (1,)
                        dtype = metadata

                        def __getitem__(self, index):
                            return item

                    result = ThreadData.from_vector(Vector())
                    assert type(result[0]) is expected
        assert module.operation.verify()


@pytest.mark.parametrize(
    "metadata, make_item, pattern",
    [
        (Float16, lambda: BFloat16(1.0), "item 0 is BFloat16.*dtype Float16"),
        (np.float16, lambda: Float32(1.5), "item 0 is Float32.*dtype Float16"),
        (bool, lambda: Float32(1.5), "item 0 is Float32.*dtype Boolean"),
        (np.bool_, lambda: Int32(0), "item 0 is Int32.*dtype Boolean"),
        (complex, lambda: Int32(1), "item 0 is Int32.*dtype complex"),
        (
            np.dtype(">i4"),
            lambda: Float32(1.5),
            "item 0 is Float32.*dtype Int32",
        ),
    ],
    ids=["Float16", "np.float16", "bool", "np.bool_", "complex", ">i4"],
)
def test_vector_items_of_another_cutlass_type_are_named(
    metadata, make_item, pattern
):
    class Vector:
        shape = (1,)
        dtype = metadata

        def __getitem__(self, index):
            return make_item()

    with pytest.raises(TypeError, match=pattern):
        ThreadData.from_vector(Vector())


def test_register_tensor_items_must_match_element_type():
    class Fragment:
        memspace = cute.AddressSpace.rmem
        shape = (2,)
        element_type = Int32

        def __getitem__(self, index):
            return (Int32(0), Float32(1.5))[index]

    with pytest.raises(TypeError, match="item 1 is Float32.*dtype Int32"):
        ThreadData.from_register_tensor(Fragment())
    with pytest.raises(TypeError, match="item 1 is Float32.*dtype Int32"):
        ThreadData.from_payload(Fragment())
    converted = ThreadData.from_register_tensor(Fragment(), dtype=Int32)
    assert [type(item) for item in converted] == [Int32, Int32]


def test_traced_scalar_is_a_scalar():
    from cutlass import Vector
    from cutlass.base_dsl.typing import Pointer

    assert not _payload._is_cutlass_dsl_dtype(Pointer)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            scalar = Int32(3).ir_value()
            assert (
                _as_payload(
                    scalar, primitive="scan", name="value", allow_scalar=True
                )
                is scalar
            )
            with pytest.raises(TypeError, match="got the scalar"):
                _as_payload(scalar, primitive="exchange", name="value")

            vector = Vector.from_elements([Int32(1), Int32(2)], Int32)
            for allow_scalar in (False, True):
                with pytest.raises(
                    TypeError,
                    match=(
                        "got Vector.*ThreadData.from_values"
                        " or ThreadData.from_fn"
                    ),
                ):
                    _as_payload(
                        vector,
                        primitive="scan",
                        name="value",
                        allow_scalar=allow_scalar,
                    )

            layout = cute.make_layout(2)
            with pytest.raises(TypeError, match="got _Layout"):
                _as_payload(layout, primitive="exchange", name="value")


def test_object_without_indexing_is_left_to_the_primitive():
    value = object()
    assert (
        _as_payload(value, primitive="scan", name="value", allow_scalar=True)
        is value
    )
    with pytest.raises(TypeError, match="exchange value must be a ThreadData"):
        _as_payload(value, primitive="exchange", name="value")


def test_unassigned_items_are_reported_with_the_argument():
    with pytest.raises(
        ValueError, match="merge_sort_keys keys requires"
    ) as info:
        _as_payload(ThreadData(2), primitive="merge_sort_keys", name="keys")
    assert "missing index(es): 0, 1" in str(info.value)


def test_public_annotations_evaluate():
    import inspect
    import typing

    import cuda.coop.cutlass as coop

    for name in coop.__all__:
        function = getattr(coop, name)
        if inspect.isfunction(function):
            typing.get_type_hints(function)


def test_primitive_annotations_accept_only_nominal_cute_register_forms():
    from typing import get_args, get_origin, get_type_hints

    from cutlass import Vector

    import cuda.coop.cutlass as coop

    for func, parameter in (
        (coop.store, "value"),
        (coop.merge_sort_keys, "keys"),
    ):
        hints = get_args(get_type_hints(func)[parameter])
        # Python 3.10 reports the alias ThreadData[T] as a class. Only a
        # plain class has no origin.
        register_classes = tuple(
            arg
            for arg in hints
            if isinstance(arg, type) and get_origin(arg) is None
        )
        assert set(register_classes) == {cute.Tensor, cute.TensorSSA}
        assert not issubclass(Vector, register_classes)
