# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import ctypes
import sys
from enum import IntEnum
from typing import Any, Optional

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer

class OpKind(IntEnum):
    _value_: int
    STATELESS = ...
    STATEFUL = ...
    PLUS = ...
    MINUS = ...
    MULTIPLIES = ...
    DIVIDES = ...
    MODULUS = ...
    EQUAL_TO = ...
    NOT_EQUAL_TO = ...
    GREATER = ...
    LESS = ...
    GREATER_EQUAL = ...
    LESS_EQUAL = ...
    LOGICAL_AND = ...
    LOGICAL_OR = ...
    LOGICAL_NOT = ...
    BIT_AND = ...
    BIT_OR = ...
    BIT_XOR = ...
    BIT_NOT = ...
    IDENTITY = ...
    NEGATE = ...
    MINIMUM = ...
    MAXIMUM = ...

class TypeEnum(IntEnum):
    _value_: int
    INT8 = ...
    INT16 = ...
    INT32 = ...
    INT64 = ...
    UINT8 = ...
    UINT16 = ...
    UINT32 = ...
    UINT64 = ...
    FLOAT16 = ...
    FLOAT32 = ...
    FLOAT64 = ...
    STORAGE = ...
    BOOLEAN = ...
    BFLOAT16 = ...

class IteratorKind(IntEnum):
    _value_: int
    POINTER = ...
    ITERATOR = ...

class SortOrder(IntEnum):
    _value_: int
    ASCENDING = ...
    DESCENDING = ...

class InitKind(IntEnum):
    _value_: int
    NO_INIT = ...
    FUTURE_VALUE_INIT = ...
    VALUE_INIT = ...

class Determinism(IntEnum):
    _value_: int
    NOT_GUARANTEED = ...
    RUN_TO_RUN = ...
    GPU_TO_GPU = ...

class BinarySearchMode(IntEnum):
    _value_: int
    LOWER_BOUND = ...
    UPPER_BOUND = ...

class Op:
    def __init__(
        self,
        name: Optional[str] = ...,
        operator_type: OpKind = ...,
        ltoir=None,
        state=None,
        state_alignment: int = 1,
        extra_ltoirs=None,
    ): ...
    @property
    def state(self) -> bytes: ...
    @state.setter
    def state(self, new_value: bytes) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def ltoir(self) -> bytes: ...
    @property
    def state_alignment(self) -> int: ...
    @property
    def operator_type(self) -> OpKind: ...
    @property
    def code(self) -> Any: ...
    @property
    def extra_code(self) -> list: ...

class TypeInfo:
    def __init__(self, size: int, alignment: int, type_enum: TypeEnum): ...
    @property
    def size(self) -> int: ...
    @property
    def alignment(self) -> int: ...
    @property
    def typenum(self) -> int: ...
    def as_bytes(self) -> bytes: ...

class Value:
    def __init__(self, type: TypeInfo, state: memoryview): ...
    @property
    def type(self) -> TypeInfo: ...
    @property
    def state(self) -> memoryview: ...
    @state.setter
    def state(self, new_value: memoryview) -> None: ...
    def as_bytes(self) -> bytes: ...

class Pointer:
    def __init__(self, arg): ...
    def rebind(self, ptr: int) -> None: ...

class IteratorState(Buffer):
    def __init__(self, arg): ...
    def __buffer__(self, flags: int, /) -> memoryview: ...
    @property
    def size(self) -> int: ...

class Iterator:
    def __init__(
        self,
        alignment: int,
        iterator_type: IteratorKind,
        advance_fn: Op,
        dereference_fn: Op,
        value_type: TypeInfo,
        state=None,
        host_advance_fn=None,
    ):
        pass

    @property
    def advance_op(self) -> Op: ...
    @property
    def dereference_op(self) -> Op: ...
    @property
    def dereference_or_assign_op(self) -> Op: ...
    @property
    def state(self): ...
    @state.setter
    def state(self, value) -> None: ...
    @property
    def type(self) -> IteratorKind: ...
    @property
    def alignment(self) -> int: ...
    @property
    def value_type(self) -> TypeInfo: ...
    def as_bytes(self) -> bytes: ...
    @property
    def is_ptr_kind(self) -> bool: ...
    def bind_pointer_state(self, ptr: int | ctypes.c_void_p) -> None: ...
    @property
    def host_advance_fn(self): ...
    @host_advance_fn.setter
    def host_advance_fn(self, value) -> None: ...

def make_pointer_iterator(alignment: int, info: TypeInfo, state: int) -> Iterator: ...
def make_null_pointer_iterator() -> Iterator: ...

class CommonData:
    def __init__(
        self,
        cc_major: int,
        cc_minor: int,
        cub_path: str,
        thrust_path: str,
        libcudacxx_path: str,
        ctk_path: str,
    ): ...
    @property
    def compute_capability(self) -> tuple[int, int]: ...
    @property
    def cub_path(self) -> str: ...
    @property
    def thrust_path(self) -> str: ...
    @property
    def libcudacxx_path(self) -> str: ...
    @property
    def ctk_path(self) -> str: ...

# ------------
# DeviceReduce
# ------------

class DeviceReduceBuildResult:
    def __init__(
        self,
        d_in: Iterator,
        d_out: Iterator,
        binary_op: Op,
        init_type: TypeInfo,
        init_kind: InitKind,
        determinism: Determinism,
        info: CommonData,
    ): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Value | None,
        stream,
    ) -> int: ...
    def compute_nondeterministic(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Value,
        stream,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceReduceBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceReduceBuildResult: ...
    def load(self) -> None: ...
    @property
    def determinism(self) -> int: ...

# ----------
# DeviceScan
# ----------

class DeviceScanBuildResult:
    def __init__(
        self,
        d_in: Iterator,
        d_out: Iterator,
        binary_op: Op,
        init_type: TypeInfo,
        force_inclusive: bool,
        init_kind: InitKind,
        info: CommonData,
    ): ...
    def compute_inclusive(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Value,
        stream,
    ) -> int: ...
    def compute_exclusive(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Value,
        stream,
    ) -> int: ...
    def compute_inclusive_future_value(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Iterator,
        stream,
    ) -> int: ...
    def compute_exclusive_future_value(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: Iterator,
        stream,
    ) -> int: ...
    def compute_inclusive_no_init(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        binary_op: Op,
        h_init: None,
        stream,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceScanBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceScanBuildResult: ...
    def load(self) -> None: ...

# ---------------------
# DeviceSegmentedReduce
# ---------------------

class DeviceSegmentedReduceBuildResult:
    def __init__(
        self,
        d_in: Iterator,
        d_out: Iterator,
        start_offsets: Iterator,
        end_offsets: Iterator,
        binary_op: Op,
        h_init: Value,
        info: CommonData,
    ): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        start_offsets: Iterator,
        end_offsets: Iterator,
        binary_op: Op,
        h_init: Value,
        max_segment_size: int | None = None,
        stream=None,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceSegmentedReduceBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceSegmentedReduceBuildResult: ...
    def load(self) -> None: ...

# ---------------
# DeviceMergeSort
# ---------------

class DeviceMergeSortBuildResult:
    def __init__(
        self,
        d_in_keys: Iterator,
        d_in_items: Iterator,
        d_out_keys: Iterator,
        d_out_items: Iterator,
        binary_op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in_keys: Iterator,
        d_in_items: Iterator,
        d_out_keys: Iterator,
        d_out_items: Iterator,
        num_items: int,
        binary_op: Op,
        stream,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceMergeSortBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceMergeSortBuildResult: ...
    def load(self) -> None: ...

# -----------------
# DeviceUniqueByKey
# -----------------

class DeviceUniqueByKeyBuildResult:
    def __init__(
        self,
        d_keys_in: Iterator,
        d_values_in: Iterator,
        d_keys_out: Iterator,
        d_values_out: Iterator,
        d_num_selected_out: Iterator,
        binary_op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_keys_in: Iterator,
        d_values_in: Iterator,
        d_keys_out: Iterator,
        d_values_out: Iterator,
        d_num_selected_out: Iterator,
        binary_op: Op,
        num_items: int,
        stream,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceUniqueByKeyBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceUniqueByKeyBuildResult: ...
    def load(self) -> None: ...

# -----------------
# DeviceRadixSort
# -----------------

class DeviceRadixSortBuildResult:
    def __init__(self): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_keys_in: Iterator,
        d_keys_out: Iterator,
        d_values_in: Iterator,
        d_values_out: Iterator,
        decomposer_op: Op,
        num_items: int,
        begin_bit: int,
        end_bit: int,
        is_overwrite_okay: bool,
        selector: int,
        stream,
    ) -> tuple[int, int]: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceRadixSortBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceRadixSortBuildResult: ...
    def load(self) -> None: ...

# --------------------
# DeviceUnaryTransform
# --------------------

class DeviceUnaryTransform:
    def __init__(
        self,
        d_in: Iterator,
        d_out: Iterator,
        op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        d_in: Iterator,
        d_out: Iterator,
        num_items: int,
        stream,
    ) -> None: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceUnaryTransform: ...
    @staticmethod
    def compile(*args) -> DeviceUnaryTransform: ...
    def load(self) -> None: ...

# ---------------------
# DeviceBinaryTransform
# ---------------------

class DeviceBinaryTransform:
    def __init__(
        self,
        d_in1: Iterator,
        d_in2: Iterator,
        d_out: Iterator,
        op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        d_in1: Iterator,
        d_in2: Iterator,
        d_out: Iterator,
        num_items: int,
        stream,
    ) -> None: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceBinaryTransform: ...
    @staticmethod
    def compile(*args) -> DeviceBinaryTransform: ...
    def load(self) -> None: ...

# ---------------
# DeviceHistogram
# ---------------

class DeviceHistogramBuildResult:
    def __init__(
        self,
        num_channels: int,
        num_active_channels: int,
        d_samples: Iterator,
        num_levels: int,
        d_histogram: Iterator,
        level_type: TypeInfo,
        num_rows: int,
        row_stride_samples: int,
        is_evenly_segmented: bool,
        info: CommonData,
    ): ...
    def compute_even(
        self,
        d_samples: Iterator,
        d_histogram: Iterator,
        h_num_output_levels: Value,
        h_lower_level: Value,
        h_upper_level: Value,
        num_row_items: int,
        num_rows: int,
        row_stride_samples: int,
        stream,
    ) -> None: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceHistogramBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceHistogramBuildResult: ...
    def load(self) -> None: ...

# -------------------
# DeviceBinarySearch
# -------------------

class DeviceBinarySearchBuildResult:
    def __init__(
        self,
        mode: BinarySearchMode,
        d_data: Iterator,
        d_values: Iterator,
        d_out: Iterator,
        comparison_op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        d_data: Iterator,
        num_items: int,
        d_values: Iterator,
        num_values: int,
        d_out: Iterator,
        comparison_op: Op,
        stream,
    ) -> None: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceBinarySearchBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceBinarySearchBuildResult: ...
    def load(self) -> None: ...

# -----------------
# DeviceSegmentedSort
# -----------------

class DeviceSegmentedSortBuildResult:
    def __init__(self): ...
    def compute(
        self,
        temp_storage_ptr: int | None,
        temp_storage_nbytes: int,
        d_in_keys: Iterator,
        d_out_keys: Iterator,
        d_in_values: Iterator,
        d_out_values: Iterator,
        num_items: int,
        num_segments: int,
        d_begin_offsets: Iterator,
        d_end_offsets: Iterator,
        is_overwrite_okay: bool,
        selector: int,
        stream,
    ) -> tuple[int, int]: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceSegmentedSortBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceSegmentedSortBuildResult: ...
    def load(self) -> None: ...

# ---------------------
# DeviceThreeWayPartition
# ---------------------

class DeviceThreeWayPartitionBuildResult:
    def __init__(
        self,
        d_in: Iterator,
        d_first_part_out: Iterator,
        d_second_part_out: Iterator,
        d_unselected_out: Iterator,
        d_num_selected_out: Iterator,
        select_first_part_op: Op,
        select_second_part_op: Op,
        info: CommonData,
    ): ...
    def compute(
        self,
        d_in: Iterator,
        d_first_part_out: Iterator,
        d_second_part_out: Iterator,
        d_unselected_out: Iterator,
        d_num_selected_out: Iterator,
        num_items: int,
        stream,
    ) -> int: ...
    def serialize(self) -> bytes: ...
    @staticmethod
    def deserialize(
        blob: bytes, load: bool = ..., check_cc: bool = ...
    ) -> DeviceThreeWayPartitionBuildResult: ...
    @staticmethod
    def compile(*args) -> DeviceThreeWayPartitionBuildResult: ...
    def load(self) -> None: ...
