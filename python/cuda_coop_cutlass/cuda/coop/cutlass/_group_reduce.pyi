# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe reduction shapes and root-only CUB options.

Overloads preserve the input element type and separate full-group payloads
from scalar valid prefixes. Structural callable types admit built-in aliases;
compiled device operators have an explicit descriptor type.
"""

from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeAlias, TypedDict, overload

import numpy as np
from typing_extensions import TypeVar, Unpack

from cuda.coop.cutlass._typing import (
    NumericScalar,
    ReduceAlgorithm,
    ReduceOperator,
    ValidItems,
)
from cutlass import Float32, Int32

from ._device_operator import DeviceOperator
from ._temp_storage import TempStorage
from ._thread_data import ThreadData
from ._thread_group import ThreadGroup
from ._typing import (
    BlockGroup,
    SingleThreadGroup,
    SumScanOperator,
    WarpGroup,
    _ExactScalar,
    _RegisterPayload,
)

_ItemT = TypeVar("_ItemT", bound=NumericScalar)
_IntItemT = TypeVar("_IntItemT", int, np.int32, Int32)
_PairItemT = TypeVar(
    "_PairItemT", int, float, np.int32, np.float32, Int32, Float32
)
_FloatItemT = TypeVar("_FloatItemT", float, np.float32, Float32)
_IntSeed: TypeAlias = np.int32 | Int32 | _ExactScalar[int]
_FloatSeed: TypeAlias = (
    np.float32 | Float32 | _ExactScalar[int] | _ExactScalar[float]
)

_NumpyReduceUfuncName: TypeAlias = Literal[
    "add",
    "multiply",
    "minimum",
    "maximum",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
]

class _ThreadSumControls(TypedDict, total=False):
    valid_items: None
    algorithm: None
    temp_storage: None

class _NumpyReduceUfunc(Protocol):
    """Describe NumPy binary ufunc metadata for built-in alias typing."""

    @property
    def __name__(self) -> _NumpyReduceUfuncName: ...
    @property
    def nin(self) -> Literal[2]: ...
    @property
    def nout(self) -> Literal[1]: ...

class _NumpyAdd(_NumpyReduceUfunc, Protocol):
    @property
    def __name__(self) -> Literal["add"]: ...

class _NumpyMaximum(_NumpyReduceUfunc, Protocol):
    @property
    def __name__(self) -> Literal["maximum"]: ...

# Built-in operator aliases have object-wide types. The compiler validates
# known callable identities; user callbacks need a DeviceOperator.
_OperatorReduceAlias: TypeAlias = Callable[[object, object], object]
_BuiltinReduceOperator: TypeAlias = (
    ReduceOperator | _OperatorReduceAlias | _NumpyReduceUfunc
)
_ReduceOperator: TypeAlias = _BuiltinReduceOperator | DeviceOperator
# Python types cannot distinguish operator.add by identity. The runtime
# admits that function and numpy.add as aliases for addition.
_ThreadSumOperator: TypeAlias = (
    SumScanOperator | _OperatorReduceAlias | _NumpyAdd
)
_PairReduceOperator: TypeAlias = (
    _ThreadSumOperator | Literal["max", "maximum"] | _NumpyMaximum
)

@overload
def reduce(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> Any:
    """Return a reduced scalar whose dtype is known during tracing."""

@overload
def reduce(
    group: WarpGroup,
    value: _RegisterPayload,
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> Any:
    """Return a reduced scalar whose dtype is known during tracing."""

@overload
def reduce(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def reduce(
    group: BlockGroup,
    value: _ItemT,
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: ValidItems | None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def reduce(
    group: WarpGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def reduce(
    group: WarpGroup,
    value: _ItemT,
    /,
    *,
    binary_op: _ReduceOperator | None = None,
    initial_value: None = None,
    valid_items: ValidItems | None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def reduce(
    group: ThreadGroup[Literal["warps_within_block"]],
    value: _ExactScalar[_PairItemT],
    /,
    *,
    binary_op: _PairReduceOperator | None = None,
    barrier_ids: tuple[int, ...],
) -> _PairItemT:
    """Return a scalar for the first thread of each pair of warps."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _RegisterPayload,
    /,
    *,
    binary_op: _ThreadSumOperator | None = None,
    initial_value: _IntSeed | _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> Any:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: ThreadData[_IntItemT],
    /,
    *,
    binary_op: _ThreadSumOperator | None = None,
    initial_value: _IntSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _ExactScalar[_IntItemT],
    /,
    *,
    binary_op: _ThreadSumOperator | None = None,
    initial_value: _IntSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: ThreadData[_FloatItemT],
    /,
    *,
    binary_op: _ThreadSumOperator | None = None,
    initial_value: _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _ExactScalar[_FloatItemT],
    /,
    *,
    binary_op: _ThreadSumOperator | None = None,
    initial_value: _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> Any:
    """Return a reduced scalar whose dtype is known during tracing."""

@overload
def sum(
    group: WarpGroup,
    value: _RegisterPayload,
    /,
    *,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> Any:
    """Return a reduced scalar whose dtype is known during tracing."""

@overload
def sum(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def sum(
    group: BlockGroup,
    value: _ItemT,
    /,
    *,
    initial_value: None = None,
    valid_items: ValidItems | None = None,
    algorithm: ReduceAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def sum(
    group: WarpGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    initial_value: None = None,
    valid_items: None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def sum(
    group: WarpGroup,
    value: _ItemT,
    /,
    *,
    initial_value: None = None,
    valid_items: ValidItems | None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def sum(
    group: ThreadGroup[Literal["warps_within_block"]],
    value: _ExactScalar[_PairItemT],
    /,
    *,
    barrier_ids: tuple[int, ...],
) -> _PairItemT:
    """Return a scalar for the first thread of each pair of warps."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _RegisterPayload,
    /,
    *,
    initial_value: _IntSeed | _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> Any:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: ThreadData[_IntItemT],
    /,
    *,
    initial_value: _IntSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _ExactScalar[_IntItemT],
    /,
    *,
    initial_value: _IntSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: ThreadData[_FloatItemT],
    /,
    *,
    initial_value: _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _ExactScalar[_FloatItemT],
    /,
    *,
    initial_value: _FloatSeed | None = None,
    **kwargs: Unpack[_ThreadSumControls],
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""
