import ctypes

import numpy as np
import pytest

import cuda.compute._bindings as bindings


@pytest.fixture(
    params=[
        "INT8",
        "INT16",
        "INT32",
        "INT64",
        "UINT8",
        "UINT16",
        "UINT32",
        "UINT64",
        "FLOAT32",
        "FLOAT64",
        "STORAGE",
    ]
)
def cccl_type_enum(request):
    return getattr(bindings.TypeEnum, request.param)


@pytest.fixture(params=["STATEFUL", "STATELESS"])
def cccl_op_kind(request):
    return getattr(bindings.OpKind, request.param)


@pytest.fixture(params=["POINTER", "ITERATOR"])
def cccl_iterator_kind(request):
    return getattr(bindings.IteratorKind, request.param)


def test_TypeEnum_positive(cccl_type_enum):
    assert isinstance(cccl_type_enum, bindings.TypeEnum)
    assert isinstance(cccl_type_enum.value, int)


def test_TypeEnum_negative(cccl_iterator_kind):
    assert not isinstance(cccl_iterator_kind, bindings.TypeEnum)


def test_OpKind_positive(cccl_op_kind):
    assert isinstance(cccl_op_kind, bindings.OpKind)
    assert isinstance(cccl_op_kind.value, int)


def test_OpKind_negative(cccl_iterator_kind):
    assert not isinstance(cccl_iterator_kind, bindings.OpKind)


def test_IteratorKind_positive(cccl_iterator_kind):
    assert isinstance(cccl_iterator_kind, bindings.IteratorKind)
    assert isinstance(cccl_iterator_kind.value, int)


def test_IteratorKind_negative(cccl_type_enum):
    assert not isinstance(cccl_type_enum, bindings.IteratorKind)


def test_Op_default():
    res = bindings.Op()
    assert isinstance(res, bindings.Op)


def test_Op_state_setter():
    res = bindings.Op()
    bytes = b"\x00" * 20
    res.state = bytes


def test_Op_state_getter():
    res = bindings.Op()
    assert isinstance(res.state, bytes)


def test_Op_params_stateless():
    fake_ltoir = b"\x00" * 127
    res = bindings.Op(
        name="fn", operator_type=bindings.OpKind.STATELESS, ltoir=fake_ltoir
    )

    assert isinstance(res, bindings.Op)


def test_Op_params_stateful():
    fake_ltoir = b"\x42" * 127
    fake_state = b"\x01" * 16
    res = bindings.Op(
        name="fn",
        operator_type=bindings.OpKind.STATEFUL,
        ltoir=fake_ltoir,
        state=fake_state,
        state_alignment=16,
    )

    assert isinstance(res, bindings.Op)
    assert res.state == fake_state
    assert res.ltoir == fake_ltoir


@pytest.mark.parametrize("state", [b"", b"\x42", b"\x01\x00\x02\x03"])
def test_Op_clone(state):
    op = bindings.Op(
        name="clone_test",
        operator_type=bindings.OpKind.STATEFUL if state else bindings.OpKind.STATELESS,
        ltoir=b"main\x00code",
        extra_ltoirs=[b"first\x00module", b"second module"],
        state=state,
        state_alignment=4,
    )

    cloned = op._clone()

    assert cloned is not op
    assert cloned.name == op.name
    assert cloned.operator_type == op.operator_type
    assert cloned.state_alignment == op.state_alignment
    assert cloned.code == op.code
    assert cloned.ltoir is op.ltoir
    assert cloned.extra_code == op.extra_code
    assert cloned.state == state
    if state:
        assert cloned.state is not op.state
        op.state = b"\xff" * len(state)
        assert cloned.state == state


def test_TypeInfo_ctor(cccl_type_enum):
    ti = bindings.TypeInfo(4, 1, cccl_type_enum)
    assert isinstance(ti, bindings.TypeInfo)


def test_TypeInfo_validate(cccl_type_enum):
    # size must positive
    with pytest.raises(ValueError):
        bindings.TypeInfo(0, 1, bindings.TypeEnum.FLOAT32)

    # alignment must be positive, power of two
    with pytest.raises(ValueError):
        bindings.TypeInfo(8, 3, bindings.TypeEnum.FLOAT32)


def test_Value_ctor():
    ti = bindings.TypeInfo(64, 64, bindings.TypeEnum.UINT64)
    state = bytearray(ctypes.c_uint64(2**63 + 17))
    v = bindings.Value(ti, state)
    assert isinstance(v, bindings.Value)


def test_Value_clone():
    type_info = bindings.TypeInfo(4, 2, bindings.TypeEnum.STORAGE)
    state = bytearray(b"abcd")
    value = bindings.Value(type_info, state)

    cloned = value._clone()

    assert cloned is not value
    assert cloned.type.size == type_info.size
    assert cloned.type.alignment == type_info.alignment
    assert cloned.type.typenum == type_info.typenum
    assert bytes(cloned.state) == bytes(value.state) == b"abcd"

    cloned.state[0] = ord("x")
    assert bytes(value.state) == b"abcd"
    state[1] = ord("y")
    assert bytes(cloned.state) == b"xbcd"


def test_Iterator_ctor1():
    fake_ptr = 42
    type_info = bindings.TypeInfo(32, 32, bindings.TypeEnum.INT32)
    cccl_it = bindings.Iterator(
        1,  # state alignment
        bindings.IteratorKind.POINTER,
        bindings.Op(),
        bindings.Op(),
        type_info,
        bindings.Pointer(fake_ptr),
    )
    assert isinstance(cccl_it, bindings.Iterator)


def test_Iterator_ctor2():
    fake_ptr = 42
    type_info = bindings.TypeInfo(32, 32, bindings.TypeEnum.INT32)
    cccl_it = bindings.Iterator(
        1,  # state alignment
        bindings.IteratorKind.ITERATOR,
        bindings.Op(),
        bindings.Op(),
        type_info,
        bindings.IteratorState(
            ctypes.c_void_p(fake_ptr),
        ),
    )
    assert isinstance(cccl_it, bindings.Iterator)


def test_make_pointer_iterator():
    type_info = bindings.TypeInfo(4, 4, bindings.TypeEnum.INT32)
    iterator = bindings.make_pointer_iterator(8, type_info, 0x1000)

    assert iterator.type == bindings.IteratorKind.POINTER
    assert iterator.alignment == 8
    assert iterator.value_type.size == type_info.size
    assert iterator.value_type.alignment == type_info.alignment
    assert iterator.value_type.typenum == type_info.typenum
    assert iterator.state == 0x1000
    assert iterator.host_advance_fn is None
    assert isinstance(iterator.advance_op, bindings.Op)
    assert isinstance(iterator.dereference_or_assign_op, bindings.Op)

    iterator.bind_pointer_state(0x2000)
    assert iterator.state == 0x2000


def test_make_pointer_iterator_rejects_invalid_alignment():
    type_info = bindings.TypeInfo(4, 4, bindings.TypeEnum.INT32)
    with pytest.raises(ValueError, match="[Aa]lignment"):
        bindings.make_pointer_iterator(3, type_info, 0x1000)


def test_make_null_pointer_iterator():
    iterator = bindings.make_null_pointer_iterator()

    assert iterator.type == bindings.IteratorKind.POINTER
    assert iterator.alignment == 1
    assert iterator.value_type.size == 1
    assert iterator.value_type.alignment == 1
    assert iterator.value_type.typenum == bindings.TypeEnum.UINT8
    assert iterator.state == 0
    assert iterator.host_advance_fn is None
    assert isinstance(iterator.advance_op, bindings.Op)
    assert isinstance(iterator.dereference_or_assign_op, bindings.Op)

    iterator.bind_pointer_state(0x1000)
    assert iterator.state == 0x1000
    assert bindings.make_null_pointer_iterator().state == 0


def test_Iterator_clone_custom_state():
    type_info = bindings.TypeInfo(4, 2, bindings.TypeEnum.STORAGE)
    advance = bindings.Op(
        name="advance",
        operator_type=bindings.OpKind.STATEFUL,
        ltoir=b"advance code",
        state=b"a",
    )
    dereference = bindings.Op(name="dereference", ltoir=b"dereference code")
    state = bytearray(b"abcd")
    iterator = bindings.Iterator(
        8,
        bindings.IteratorKind.ITERATOR,
        advance,
        dereference,
        type_info,
        bindings.IteratorState(state),
    )

    cloned = iterator._clone()

    assert cloned is not iterator
    assert cloned.type == bindings.IteratorKind.ITERATOR
    assert cloned.alignment == iterator.alignment
    assert cloned.value_type.size == type_info.size
    assert cloned.value_type.alignment == type_info.alignment
    assert cloned.value_type.typenum == type_info.typenum
    assert cloned.advance_op.code == advance.code
    assert cloned.dereference_or_assign_op.code == dereference.code
    assert cloned.advance_op.state == advance.state
    assert bytes(cloned.state) == bytes(iterator.state) == b"abcd"

    cloned.state[0] = ord("x")
    assert bytes(iterator.state) == b"abcd"
    state[1] = ord("y")
    assert bytes(cloned.state) == b"xbcd"

    cloned.advance_op.state = b"z"
    assert iterator.advance_op.state == b"a"


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(np.array(5, dtype=np.int64), id="scalar-int64"),
        pytest.param(
            np.array([[1, 2], [3, 4]], dtype=np.uint8, order="F"),
            id="fortran-contiguous",
        ),
    ],
)
def test_Iterator_clone_array_state(state):
    # Parallel test invocations share the parametrized arrays.
    state = state.copy(order="K")
    expected = state.tobytes(order="A")
    iterator = bindings.Iterator(
        8,
        bindings.IteratorKind.ITERATOR,
        bindings.Op(),
        bindings.Op(),
        bindings.TypeInfo(4, 4, bindings.TypeEnum.INT32),
        bindings.IteratorState(state),
    )

    cloned = iterator._clone()

    assert bytes(cloned.state) == expected
    state[...] = 0
    assert bytes(cloned.state) == expected


def test_Iterator_clone_pointer_starts_unbound():
    iterator = bindings.Iterator(
        8,
        bindings.IteratorKind.POINTER,
        bindings.Op(),
        bindings.Op(),
        bindings.TypeInfo(4, 4, bindings.TypeEnum.INT32),
        state=0x1000,
    )

    cloned = iterator._clone()

    assert cloned is not iterator
    assert cloned.type == bindings.IteratorKind.POINTER
    assert cloned.state == 0

    cloned.bind_pointer_state(0x2000)
    assert cloned.state == 0x2000
    assert iterator.state == 0x1000


def test_CommonData():
    cub_path = "/example/path/to/cub/includes"
    thrust_path = "/example/path/to/thrust/includes"
    libcudacxx_path = "/example/path/to/libcudacxx/includes"
    gtk_path = "/usr/local/cuda/include"
    common_data = bindings.CommonData(
        8, 6, cub_path, thrust_path, libcudacxx_path, gtk_path
    )
    assert isinstance(common_data, bindings.CommonData)
