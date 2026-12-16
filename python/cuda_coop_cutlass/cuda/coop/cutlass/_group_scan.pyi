# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe CUTLASS Scan result shapes and compatible initial-value types.

Block payloads return writable ThreadData. Warp calls return scalars.
NumPy and CUTLASS spellings of the same dtype share a seeded overload.
``_ExactScalar`` makes the scalar input invariant, just like ``ThreadData``.
This keeps ``aggregate_output`` from widening the inferred result type.
Register-tensor overloads leave the element type to compiler validation.
Callable annotations admit built-in operator aliases. Compiled device
operators have an explicit descriptor type.
"""

from collections.abc import Callable
from typing import Any, Generic, Literal, Protocol, TypeAlias, overload

from typing_extensions import TypedDict, TypeVar, Unpack

from cuda.coop.cutlass._scan_typing import (
    _Float16T,
    _Float32T,
    _Float64T,
    _Int8T,
    _Int16T,
    _Int32T,
    _Int64T,
    _SeedFloat16,
    _SeedFloat32,
    _SeedFloat64,
    _SeedInt8,
    _SeedInt16,
    _SeedInt32,
    _SeedInt64,
    _SeedUint8,
    _SeedUint16,
    _SeedUint32,
    _SeedUint64,
    _Uint8T,
    _Uint16T,
    _Uint32T,
    _Uint64T,
)
from cuda.coop.cutlass._typing import (
    ContextualInitialValue,
    NonSumScanOperator,
    NumericScalar,
    ScanAlgorithm,
    ScanOperator,
    SumScanOperator,
    ValidItems,
)

from ._device_operator import DeviceOperator
from ._temp_storage import TempStorage
from ._thread_data import ThreadData
from ._typing import BlockGroup, WarpGroup, _ExactScalar, _RegisterPayload

_ItemT = TypeVar("_ItemT", bound=NumericScalar)
_ScalarT = TypeVar("_ScalarT", bound=NumericScalar)
_NumpyScanUfuncName: TypeAlias = Literal[
    "add",
    "multiply",
    "minimum",
    "maximum",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
]

class _NumpyScanUfunc(Protocol):
    @property
    def __name__(self) -> _NumpyScanUfuncName: ...
    @property
    def nin(self) -> Literal[2]: ...
    @property
    def nout(self) -> Literal[1]: ...

class _NumpySumScanUfunc(_NumpyScanUfunc, Protocol):
    @property
    def __name__(self) -> Literal["add"]: ...

# The compiler accepts known identities only, not arbitrary callbacks.
_OperatorScanAlias: TypeAlias = Callable[[object, object], object]
_ScanOperator: TypeAlias = (
    ScanOperator | _OperatorScanAlias | _NumpyScanUfunc | DeviceOperator
)
_SeededScanOperator: TypeAlias = (
    NonSumScanOperator | _OperatorScanAlias | _NumpyScanUfunc | DeviceOperator
)

class _BlockSeededScanOptions(TypedDict, Generic[_ItemT], total=False):
    scan_op: _ScanOperator | None
    algorithm: ScanAlgorithm | None
    temp_storage: TempStorage | None
    valid_items: None
    aggregate_output: ThreadData[_ItemT] | None

class _BlockSeededScanModeOptions(_BlockSeededScanOptions[_ItemT], total=False):
    mode: Literal["exclusive"]

class _WarpSeededScanOptions(TypedDict, Generic[_ItemT], total=False):
    scan_op: _ScanOperator | None
    algorithm: None
    temp_storage: None
    valid_items: ValidItems | None
    aggregate_output: ThreadData[_ItemT] | None

class _WarpSeededScanModeOptions(_WarpSeededScanOptions[_ItemT], total=False):
    mode: Literal["exclusive"]

@overload
def scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: NumericScalar | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: _SeededScanOperator,
    initial_value: NumericScalar,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    mode: Literal["inclusive"],
    scan_op: _ScanOperator | None = None,
    initial_value: None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ScalarT] | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ItemT] | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int8T]],
) -> _Int8T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint8T]],
) -> _Uint8T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int16T]],
) -> _Int16T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint16T]],
) -> _Uint16T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int32T]],
) -> _Int32T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint32T]],
) -> _Uint32T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int64T]],
) -> _Int64T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint64T]],
) -> _Uint64T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float16T]],
) -> _Float16T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float32T]],
) -> _Float32T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ExactScalar[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float64T]],
) -> _Float64T: ...
@overload
def scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ScalarT],
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["inclusive"],
    scan_op: _ScanOperator | None = None,
    initial_value: None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int8T]],
) -> ThreadData[_Int8T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint8T]],
) -> ThreadData[_Uint8T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int16T]],
) -> ThreadData[_Int16T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint16T]],
) -> ThreadData[_Uint16T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int32T]],
) -> ThreadData[_Int32T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint32T]],
) -> ThreadData[_Uint32T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Int64T]],
) -> ThreadData[_Int64T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Uint64T]],
) -> ThreadData[_Uint64T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float16T]],
) -> ThreadData[_Float16T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float32T]],
) -> ThreadData[_Float32T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_BlockSeededScanModeOptions[_Float64T]],
) -> ThreadData[_Float64T]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ItemT],
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    mode: Literal["inclusive"],
    scan_op: _ScanOperator | None = None,
    initial_value: None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ScalarT] | None = None,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Int8T]],
) -> _Int8T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Uint8T]],
) -> _Uint8T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Int16T]],
) -> _Int16T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Uint16T]],
) -> _Uint16T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Int32T]],
) -> _Int32T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Uint32T]],
) -> _Uint32T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Int64T]],
) -> _Int64T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Uint64T]],
) -> _Uint64T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Float16T]],
) -> _Float16T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Float32T]],
) -> _Float32T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ExactScalar[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_WarpSeededScanModeOptions[_Float64T]],
) -> _Float64T: ...
@overload
def scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["exclusive"] = "exclusive",
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ScalarT],
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    mode: Literal["inclusive"],
    scan_op: _ScanOperator | None = None,
    initial_value: None = None,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_sum(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def exclusive_sum(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_sum(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def exclusive_sum(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def inclusive_sum(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def inclusive_sum(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def inclusive_sum(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def inclusive_sum(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: NumericScalar | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    scan_op: _SeededScanOperator,
    initial_value: NumericScalar,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ScalarT] | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ItemT] | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int8T]],
) -> _Int8T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint8T]],
) -> _Uint8T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int16T]],
) -> _Int16T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint16T]],
) -> _Uint16T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int32T]],
) -> _Int32T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint32T]],
) -> _Uint32T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int64T]],
) -> _Int64T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint64T]],
) -> _Uint64T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float16T]],
) -> _Float16T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float32T]],
) -> _Float32T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ExactScalar[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float64T]],
) -> _Float64T: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ScalarT],
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int8T]],
) -> ThreadData[_Int8T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint8T]],
) -> ThreadData[_Uint8T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int16T]],
) -> ThreadData[_Int16T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint16T]],
) -> ThreadData[_Uint16T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int32T]],
) -> ThreadData[_Int32T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint32T]],
) -> ThreadData[_Uint32T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Int64T]],
) -> ThreadData[_Int64T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Uint64T]],
) -> ThreadData[_Uint64T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float16T]],
) -> ThreadData[_Float16T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float32T]],
) -> ThreadData[_Float32T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_BlockSeededScanOptions[_Float64T]],
) -> ThreadData[_Float64T]: ...
@overload
def exclusive_scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ItemT],
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: SumScanOperator | _NumpySumScanUfunc | None = None,
    initial_value: ContextualInitialValue[_ScalarT] | None = None,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Int8T],
    /,
    *,
    initial_value: _SeedInt8,
    **kwargs: Unpack[_WarpSeededScanOptions[_Int8T]],
) -> _Int8T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint8T],
    /,
    *,
    initial_value: _SeedUint8,
    **kwargs: Unpack[_WarpSeededScanOptions[_Uint8T]],
) -> _Uint8T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Int16T],
    /,
    *,
    initial_value: _SeedInt16,
    **kwargs: Unpack[_WarpSeededScanOptions[_Int16T]],
) -> _Int16T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint16T],
    /,
    *,
    initial_value: _SeedUint16,
    **kwargs: Unpack[_WarpSeededScanOptions[_Uint16T]],
) -> _Uint16T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Int32T],
    /,
    *,
    initial_value: _SeedInt32,
    **kwargs: Unpack[_WarpSeededScanOptions[_Int32T]],
) -> _Int32T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint32T],
    /,
    *,
    initial_value: _SeedUint32,
    **kwargs: Unpack[_WarpSeededScanOptions[_Uint32T]],
) -> _Uint32T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Int64T],
    /,
    *,
    initial_value: _SeedInt64,
    **kwargs: Unpack[_WarpSeededScanOptions[_Int64T]],
) -> _Int64T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Uint64T],
    /,
    *,
    initial_value: _SeedUint64,
    **kwargs: Unpack[_WarpSeededScanOptions[_Uint64T]],
) -> _Uint64T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Float16T],
    /,
    *,
    initial_value: _SeedFloat16,
    **kwargs: Unpack[_WarpSeededScanOptions[_Float16T]],
) -> _Float16T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Float32T],
    /,
    *,
    initial_value: _SeedFloat32,
    **kwargs: Unpack[_WarpSeededScanOptions[_Float32T]],
) -> _Float32T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ExactScalar[_Float64T],
    /,
    *,
    initial_value: _SeedFloat64,
    **kwargs: Unpack[_WarpSeededScanOptions[_Float64T]],
) -> _Float64T: ...
@overload
def exclusive_scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: _SeededScanOperator,
    initial_value: ContextualInitialValue[_ScalarT],
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def inclusive_scan(
    group: BlockGroup,
    value: _RegisterPayload,
    /,
    *,
    scan_op: _ScanOperator | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[Any] | None = None,
) -> ThreadData[Any]: ...
@overload
def inclusive_scan(
    group: BlockGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: _ScanOperator | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
@overload
def inclusive_scan(
    group: BlockGroup,
    value: ThreadData[_ItemT],
    /,
    *,
    scan_op: _ScanOperator | None = None,
    algorithm: ScanAlgorithm | None = None,
    temp_storage: TempStorage | None = None,
    valid_items: None = None,
    aggregate_output: ThreadData[_ItemT] | None = None,
) -> ThreadData[_ItemT]: ...
@overload
def inclusive_scan(
    group: WarpGroup,
    value: _ScalarT,
    /,
    *,
    scan_op: _ScanOperator | None = None,
    algorithm: None = None,
    temp_storage: None = None,
    valid_items: ValidItems | None = None,
    aggregate_output: ThreadData[_ScalarT] | None = None,
) -> _ScalarT: ...
