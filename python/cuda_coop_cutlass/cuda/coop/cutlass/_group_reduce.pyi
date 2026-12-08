# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe reduction shapes and root-only CUB options.

Overloads preserve the input element type and separate full-group payloads
from scalar valid prefixes. Structural callable types admit built-in aliases;
compiled device operators have an explicit descriptor type.
"""

from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from cuda.coop.cutlass._typing import (
    NumericScalar,
    ReduceAlgorithm,
    ReduceOperator,
    ValidItems,
)

from ._device_operator import DeviceOperator
from ._scan_typing import (
    _CutlassFloat32,
    _CutlassInt32,
    _SeedFloat32,
    _SeedInt32,
)
from ._temp_storage import TempStorage
from ._thread_data import ThreadData
from ._typing import (
    BlockGroup,
    SingleThreadGroup,
    SumScanOperator,
    WarpGroup,
    _ExactScalar,
    _RegisterPayload,
)

_ItemT = TypeVar("_ItemT", bound=NumericScalar)
_IntItemT = TypeVar("_IntItemT", bound=int | np.int32 | _CutlassInt32)
_FloatItemT = TypeVar("_FloatItemT", bound=float | np.float32 | _CutlassFloat32)
_IntSeed: TypeAlias = _SeedInt32 | _CutlassInt32 | _ExactScalar[int]
_FloatSeed: TypeAlias = (
    _SeedFloat32 | _CutlassFloat32 | _ExactScalar[int] | _ExactScalar[float]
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

class _NumpyReduceUfunc(Protocol):
    """Describe NumPy binary ufunc metadata for built-in alias typing."""

    @property
    def __name__(self) -> _NumpyReduceUfuncName: ...
    @property
    def nin(self) -> Literal[2]: ...
    @property
    def nout(self) -> Literal[1]: ...

# Built-in operator aliases have object-wide types. The compiler validates
# known callable identities; user callbacks need a DeviceOperator.
_OperatorReduceAlias: TypeAlias = Callable[[object, object], object]
_BuiltinReduceOperator: TypeAlias = (
    ReduceOperator | _OperatorReduceAlias | _NumpyReduceUfunc
)
_ReduceOperator: TypeAlias = _BuiltinReduceOperator | DeviceOperator

@overload
def reduce(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    binary_op: _ReduceOperator | None = None,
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
    valid_items: ValidItems | None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _RegisterPayload,
    /,
    *,
    binary_op: SumScanOperator | _OperatorReduceAlias | None = None,
    initial_value: _IntSeed | _FloatSeed | None = None,
) -> Any:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _IntItemT | ThreadData[_IntItemT],
    /,
    *,
    binary_op: SumScanOperator | _OperatorReduceAlias | None = None,
    initial_value: _IntSeed | None = None,
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def reduce(
    group: SingleThreadGroup,
    value: _FloatItemT | ThreadData[_FloatItemT],
    /,
    *,
    binary_op: SumScanOperator | _OperatorReduceAlias | None = None,
    initial_value: _FloatSeed | None = None,
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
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
    valid_items: ValidItems | None = None,
    algorithm: None = None,
    temp_storage: None = None,
) -> _ItemT:
    """Return a reduced scalar defined only at group rank zero."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _RegisterPayload,
    /,
    *,
    initial_value: _IntSeed | _FloatSeed | None = None,
) -> Any:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _IntItemT | ThreadData[_IntItemT],
    /,
    *,
    initial_value: _IntSeed | None = None,
) -> _IntItemT:
    """Return the sum of the calling thread's items."""

@overload
def sum(
    group: SingleThreadGroup,
    value: _FloatItemT | ThreadData[_FloatItemT],
    /,
    *,
    initial_value: _FloatSeed | None = None,
) -> _FloatItemT:
    """Return the sum of the calling thread's items."""
