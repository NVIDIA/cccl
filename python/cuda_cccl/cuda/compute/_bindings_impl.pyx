# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# distutils: language = c++
# cython: language_level=3
# cython: linetrace=True
# cython: freethreading_compatible=True

# Python signatures are declared in the companion Python stub file _bindings.pyi
# Make sure to update PYI with change to Python API to ensure that Python
# static type checker tools like mypy green-lights cuda.compute

from libc.string cimport memset, memcpy
from libc.stdint cimport uint8_t, uint32_t, uint64_t, int64_t, uintptr_t
from cpython.bytearray cimport PyByteArray_FromStringAndSize
from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AsStringAndSize
from cpython.mem cimport PyMem_Malloc, PyMem_Free

from cpython.buffer cimport (
    Py_buffer, PyBUF_SIMPLE, PyBUF_ANY_CONTIGUOUS,
    PyBuffer_Release, PyObject_CheckBuffer, PyObject_GetBuffer
)
from cpython.pycapsule cimport (
    PyCapsule_CheckExact, PyCapsule_IsValid, PyCapsule_GetPointer
)

import ctypes
import threading
from enum import IntEnum

# Serializes the one-time transition of a build result to "loaded". The backend
# loader runs under `with nogil` (releasing the GIL), so without this lock two
# concurrent first-time __call__s on the same build result could both pass the
# `_loaded` guard and load the same handle twice.
_LOAD_LOCK = threading.Lock()


def _load_once(build_result, loader):
    with _LOAD_LOCK:
        if build_result._loaded:
            return
        loader(build_result)
        build_result._loaded = True


cdef extern from "<cuda.h>":
    cdef struct OpaqueCUstream_st
    cdef struct OpaqueCUkernel_st
    cdef struct OpaqueCUlibrary_st

    ctypedef int CUresult
    ctypedef OpaqueCUstream_st *CUstream
    ctypedef OpaqueCUkernel_st *CUkernel
    ctypedef OpaqueCUlibrary_st *CUlibrary


# Backend-conditional cccl_op_code_type enum + _parse_code_type helper.
# CMake configures the v1 or v2 variant of `_bindings_op_code_type.pxi` into
# the build dir. v2 declares the extra CCCL_OP_LLVM_IR value that v1's
# types.h does not define.
include "_bindings_op_code_type.pxi"

# Backend-conditional cccl_build_config + _get_build_config / _pch_cache_dir_impl.
# Every build entry point below takes a fresh per-build config from
# `_get_build_config()`, holds it in a local, and passes its pointer into the
# `_build_ex` call; what that config carries is the one thing that differs
# between backends. v2 enables precompiled headers at the current cache
# directory; v1 leaves it zeroed (NVRTC has no PCH cache, and cuda.compute wants
# none of v1's other fields).
include "_bindings_build_config.pxi"


cdef extern from "cccl/c/types.h":
    cpdef enum cccl_type_enum:
        INT8 "CCCL_INT8"
        INT16 "CCCL_INT16"
        INT32 "CCCL_INT32"
        INT64 "CCCL_INT64"
        UINT8 "CCCL_UINT8"
        UINT16 "CCCL_UINT16"
        UINT32 "CCCL_UINT32"
        UINT64 "CCCL_UINT64"
        FLOAT16 "CCCL_FLOAT16"
        FLOAT32 "CCCL_FLOAT32"
        FLOAT64 "CCCL_FLOAT64"
        STORAGE "CCCL_STORAGE"
        BOOLEAN "CCCL_BOOLEAN"
        BFLOAT16 "CCCL_BFLOAT16"

    cpdef enum cccl_op_kind_t:
       STATELESS "CCCL_STATELESS"
       STATEFUL "CCCL_STATEFUL"
       PLUS "CCCL_PLUS"
       MINUS "CCCL_MINUS"
       MULTIPLIES "CCCL_MULTIPLIES"
       DIVIDES "CCCL_DIVIDES"
       MODULUS "CCCL_MODULUS"
       EQUAL_TO "CCCL_EQUAL_TO"
       NOT_EQUAL_TO "CCCL_NOT_EQUAL_TO"
       GREATER "CCCL_GREATER"
       LESS "CCCL_LESS"
       GREATER_EQUAL "CCCL_GREATER_EQUAL"
       LESS_EQUAL "CCCL_LESS_EQUAL"
       LOGICAL_AND "CCCL_LOGICAL_AND"
       LOGICAL_OR "CCCL_LOGICAL_OR"
       LOGICAL_NOT "CCCL_LOGICAL_NOT"
       BIT_AND "CCCL_BIT_AND"
       BIT_OR "CCCL_BIT_OR"
       BIT_XOR "CCCL_BIT_XOR"
       BIT_NOT "CCCL_BIT_NOT"
       IDENTITY "CCCL_IDENTITY"
       NEGATE "CCCL_NEGATE"
       MINIMUM "CCCL_MINIMUM"
       MAXIMUM "CCCL_MAXIMUM"

    cpdef enum cccl_iterator_kind_t:
       POINTER "CCCL_POINTER"
       ITERATOR "CCCL_ITERATOR"

    cdef struct cccl_type_info:
        size_t size
        size_t alignment
        cccl_type_enum type

    cdef struct cccl_op_t:
        cccl_op_kind_t type
        const char* name
        const char* code
        size_t code_size
        cccl_op_code_type code_type
        size_t size
        size_t alignment
        void *state
        const char** extra_ltoirs
        size_t* extra_ltoir_sizes
        size_t num_extra_ltoirs
        cccl_op_code_type* extra_code_types

    cdef struct cccl_value_t:
        cccl_type_info type
        void *state

    cdef union cccl_increment_t:
        int64_t signed_offset
        uint64_t unsigned_offset

    ctypedef void (*cccl_host_op_fn_ptr_t)(void *, cccl_increment_t) nogil

    cdef struct cccl_iterator_t:
        size_t size
        size_t alignment
        cccl_iterator_kind_t type
        cccl_op_t advance
        cccl_op_t dereference
        cccl_type_info value_type
        void *state
        cccl_host_op_fn_ptr_t host_advance

    cpdef enum cccl_sort_order_t:
        ASCENDING "CCCL_ASCENDING"
        DESCENDING "CCCL_DESCENDING"

    cpdef enum cccl_init_kind_t:
        VALUE_INIT "CCCL_VALUE_INIT"
        FUTURE_VALUE_INIT "CCCL_FUTURE_VALUE_INIT"
        NO_INIT "CCCL_NO_INIT"

    cpdef enum cccl_determinism_t:
        NOT_GUARANTEED "CCCL_NOT_GUARANTEED"
        RUN_TO_RUN "CCCL_RUN_TO_RUN"
        GPU_TO_GPU "CCCL_GPU_TO_GPU"

    cpdef enum cccl_binary_search_mode_t:
        LOWER_BOUND "CCCL_BINARY_SEARCH_LOWER_BOUND"
        UPPER_BOUND "CCCL_BINARY_SEARCH_UPPER_BOUND"

cdef void arg_type_check(
    str arg_name,
    object expected_type,
    object arg
) except *:
    if not isinstance(arg, expected_type):
        raise TypeError(
            f"Expected {arg_name} to have type '{expected_type}', "
            f"got '{type(arg)}'"
        )

OpKind = cccl_op_kind_t
TypeEnum = cccl_type_enum
IteratorKind = cccl_iterator_kind_t
SortOrder = cccl_sort_order_t
InitKind = cccl_init_kind_t
Determinism = cccl_determinism_t
BinarySearchMode = cccl_binary_search_mode_t

cdef void _validate_alignment(int alignment) except *:
    """
    Alignment must be positive integer and a power of two
    that can be represented by uint32_t type.
    """
    cdef uint32_t val = 0
    if alignment < 1:
        raise ValueError(
            "Alignment must be non-negative, "
            f"got {alignment}."
        )
    val = <uint32_t>alignment
    if (val & (val - 1)) != 0:
        raise ValueError(
            "Alignment must be a power of two, "
            f"got {alignment}"
        )


cdef class Op:
    """
    Represents CCCL Operation

    Args:
        name (str):
            Name of the operation
        operator_type (OpKind):
            Whether operator is stateless or stateful
        ltoir (bytes):
            The LTOIR for the operation compiled for device
        state (bytes, optional):
            State for the stateful operation.
        state_alignment (int, optional):
            Alignment of the state struct. Default: `1`.
        extra_ltoirs (list of bytes, optional):
            Additional LTOIR modules to link with this operation.
    """
    # need Python owner of memory used for operator name
    cdef bytes op_encoded_name
    cdef bytes code_bytes
    cdef bytes state_bytes
    cdef tuple extra_ltoirs_tuple  # Python tuple to keep bytes alive
    cdef tuple extra_code_types_tuple  # Python tuple of code_type strings; kept alive in parallel with extra_ltoirs_tuple
    cdef const char** extra_ltoirs_ptrs
    cdef size_t* extra_ltoir_sizes_arr
    cdef cccl_op_code_type* extra_code_types_arr
    cdef cccl_op_t op_data

    def __cinit__(self):
        self.extra_ltoirs_ptrs = NULL
        self.extra_ltoir_sizes_arr = NULL
        self.extra_code_types_arr = NULL
        memset(&self.op_data, 0, sizeof(cccl_op_t))
        self.op_data.type = OpKind.STATELESS
        self.op_data.code_type = cccl_op_code_type.CCCL_OP_LTOIR
        self.op_data.alignment = 1

    def __dealloc__(self):
        if self.extra_ltoirs_ptrs != NULL:
            PyMem_Free(self.extra_ltoirs_ptrs)
            self.extra_ltoirs_ptrs = NULL
        if self.extra_ltoir_sizes_arr != NULL:
            PyMem_Free(self.extra_ltoir_sizes_arr)
            self.extra_ltoir_sizes_arr = NULL
        if self.extra_code_types_arr != NULL:
            PyMem_Free(self.extra_code_types_arr)
            self.extra_code_types_arr = NULL

    cdef void _set_members(self, cccl_op_kind_t op_type, str name, bytes code_bytes, str code_kind, bytes state, int state_alignment, list extra_bytes, list extra_kinds):
        cdef size_t num_extra = 0
        cdef size_t i = 0
        cdef char* bytes_ptr = NULL
        cdef Py_ssize_t bytes_size = 0
        if self.op_encoded_name is not None:
            # prevent double initialization
            return
        # zero-initialize op_t struct storage
        memset(&self.op_data, 0, sizeof(cccl_op_t))
        # Reference Python objects in the class to ensure lifetime.
        self.op_encoded_name = name.encode("utf-8")
        self.code_bytes = code_bytes
        self.state_bytes = state
        self.extra_ltoirs_tuple = tuple(extra_bytes)
        self.extra_code_types_tuple = tuple(extra_kinds)
        # set fields of op_data struct
        self.op_data.type = op_type
        self.op_data.name = <const char *>self.op_encoded_name
        self.op_data.code = <const char *>code_bytes
        self.op_data.code_size = len(code_bytes)
        self.op_data.code_type = _parse_code_type(code_kind)
        self.op_data.size = len(state)
        self.op_data.alignment = state_alignment
        self.op_data.state = <void *><const char *>state

        # Handle extras (parallel arrays on the C side).
        num_extra = len(extra_bytes)
        if num_extra > 0:
            self.extra_ltoirs_ptrs = <const char**>PyMem_Malloc(num_extra * sizeof(const char*))
            if self.extra_ltoirs_ptrs == NULL:
                raise MemoryError()
            self.extra_ltoir_sizes_arr = <size_t*>PyMem_Malloc(num_extra * sizeof(size_t))
            if self.extra_ltoir_sizes_arr == NULL:
                raise MemoryError()
            self.extra_code_types_arr = <cccl_op_code_type*>PyMem_Malloc(num_extra * sizeof(cccl_op_code_type))
            if self.extra_code_types_arr == NULL:
                raise MemoryError()
            for i in range(num_extra):
                # Cython automatically raises if call return -1
                PyBytes_AsStringAndSize(extra_bytes[i], &bytes_ptr, &bytes_size)
                self.extra_ltoirs_ptrs[i] = <const char*>bytes_ptr
                self.extra_ltoir_sizes_arr[i] = <size_t>bytes_size
                self.extra_code_types_arr[i] = _parse_code_type(extra_kinds[i])
            self.op_data.extra_ltoirs = self.extra_ltoirs_ptrs
            self.op_data.extra_ltoir_sizes = self.extra_ltoir_sizes_arr
            self.op_data.extra_code_types = self.extra_code_types_arr
            self.op_data.num_extra_ltoirs = num_extra
        else:
            self.extra_ltoirs_ptrs = NULL
            self.extra_ltoir_sizes_arr = NULL
            self.extra_code_types_arr = NULL
            self.op_data.extra_ltoirs = NULL
            self.op_data.extra_ltoir_sizes = NULL
            self.op_data.extra_code_types = NULL
            self.op_data.num_extra_ltoirs = 0

    def __init__(self, /, *, name = None, operator_type = None, ltoir = None, state = None, state_alignment = 1, extra_ltoirs = None):
        cdef bytes code_bytes
        cdef str code_kind
        # ltoir accepts either raw `bytes` (legacy — treated as LTO-IR) or a
        # DeviceCode instance (carries its own format tag via .kind / .op_bytes).
        # extra_ltoirs accepts a list of either form, mixable.
        if name is None and ltoir is None:
            name = ""
            ltoir = b""
        if state is None:
            state = b""
        if operator_type is None:
            operator_type = OpKind.STATELESS
        if extra_ltoirs is None:
            extra_ltoirs = []
        arg_type_check(arg_name="name", expected_type=str, arg=name)
        arg_type_check(arg_name="state", expected_type=bytes, arg=state)
        arg_type_check(arg_name="state_alignment", expected_type=int, arg=state_alignment)
        arg_type_check(arg_name="extra_ltoirs", expected_type=list, arg=extra_ltoirs)
        if not isinstance(operator_type, OpKind):
            raise TypeError(
                f"The operator_type argument should be an enumerator of operator kinds"
            )

        # Unpack ltoir → (bytes, kind). DeviceCode duck-typed via attributes
        # to avoid importing it here.
        if isinstance(ltoir, bytes):
            code_bytes = <bytes>ltoir
            code_kind = "ltoir"
        elif hasattr(ltoir, "op_bytes") and hasattr(ltoir, "kind"):
            if not isinstance(ltoir.op_bytes, bytes) or not isinstance(ltoir.kind, str):
                raise TypeError(
                    f"DeviceCode.op_bytes must be bytes and .kind must be str; "
                    f"got {type(ltoir.op_bytes)} and {type(ltoir.kind)}"
                )
            code_bytes = <bytes>ltoir.op_bytes
            code_kind = <str>ltoir.kind
        else:
            raise TypeError(
                f"ltoir must be bytes or DeviceCode-like (with op_bytes and kind "
                f"attributes); got {type(ltoir)}"
            )

        # Unpack each extra entry the same way.
        extra_bytes = []
        extra_kinds = []
        for i, el in enumerate(extra_ltoirs):
            if isinstance(el, bytes):
                extra_bytes.append(el)
                extra_kinds.append("ltoir")
            elif hasattr(el, "op_bytes") and hasattr(el, "kind"):
                if not isinstance(el.op_bytes, bytes) or not isinstance(el.kind, str):
                    raise TypeError(
                        f"extra_ltoirs[{i}].op_bytes must be bytes and .kind must be str; "
                        f"got {type(el.op_bytes)} and {type(el.kind)}"
                    )
                extra_bytes.append(el.op_bytes)
                extra_kinds.append(el.kind)
            else:
                raise TypeError(
                    f"extra_ltoirs[{i}] must be bytes or DeviceCode-like; got {type(el)}"
                )

        _validate_alignment(state_alignment)
        self._set_members(
            <cccl_op_kind_t> operator_type.value,
            <str> name,
            code_bytes,
            code_kind,
            <bytes> state,
            <int> state_alignment,
            <list> extra_bytes,
            <list> extra_kinds,
        )

    cdef void set_state(self, bytes state):
        cdef Py_ssize_t state_nbytes = 0
        cdef char* state_ptr = NULL
        # Cython automatically raises if call returns -1
        PyBytes_AsStringAndSize(state, &state_ptr, &state_nbytes)
        self.state_bytes = state
        self.op_data.state = <void *>(state_ptr)
        self.op_data.size = <size_t>(state_nbytes)

    @property
    def state(self):
       """
       Operator's runtime state bytes.

       The state supports assignment of new bytes object. The caller must ensure
       that the new buffer's size and layout match what the operator code expects,
       including when the operator is used with an existing compiled executor.
       Assigning new state does not rebuild or validate the compiled code.
       """
       return self.state_bytes

    @state.setter
    def state(self, bytes new_value):
        self.set_state(<bytes>new_value)

    @property
    def name(self):
        "Name of the operator"
        return self.op_encoded_name.decode("utf-8")

    @property
    def ltoir(self):
        # Backward compatibility property
        return self.code_bytes

    @property
    def state_alignment(self):
        "Alignment of state storage"
        return self.op_data.alignment

    @property
    def operator_type(self):
        """Return the op kind (stateless/stateful) for serialization."""
        return OpKind(<int>self.op_data.type)

    @property
    def code(self):
        """Return a DeviceCode wrapping this op's main code blob + its kind."""
        from cuda.compute._device_code import DeviceCode
        return DeviceCode(op_bytes=self.code_bytes, kind=self._code_kind())

    @property
    def extra_code(self):
        """Return DeviceCode instances for each extra blob."""
        from cuda.compute._device_code import DeviceCode
        return [
            DeviceCode(op_bytes=b, kind=k)
            for b, k in zip(self.extra_ltoirs_tuple, self.extra_code_types_tuple)
        ]

    cdef str _code_kind(self):
        cdef cccl_op_code_type t = self.op_data.code_type
        return _repr_code_type(t)

    def _clone(self):
        "Create a copy with disjoint storage for state, while sharing code data"
        cdef size_t i, num_extra_ltoirs = 0
        cdef size_t state_size = 0
        cdef Op op_clone = Op.__new__(Op)
        op_clone.op_encoded_name = self.op_encoded_name
        op_clone.code_bytes = self.code_bytes
        op_clone.extra_ltoirs_tuple = self.extra_ltoirs_tuple
        op_clone.extra_code_types_tuple = self.extra_code_types_tuple
        op_clone.op_data.type = self.op_data.type
        op_clone.op_data.name = self.op_data.name
        op_clone.op_data.code = self.op_data.code
        op_clone.op_data.code_size = self.op_data.code_size
        op_clone.op_data.code_type = self.op_data.code_type
        state_size = self.op_data.size
        op_clone.op_data.size = state_size
        op_clone.op_data.alignment = self.op_data.alignment
        op_clone.op_data.state = NULL
        if state_size > 0:
            # allocate new bytes and copy of content into it
            op_clone.state_bytes = PyBytes_FromStringAndSize(NULL, state_size)
            op_clone.op_data.state = <void *>(<const char*>(op_clone.state_bytes))
            memcpy(op_clone.op_data.state, self.op_data.state, state_size)
        else:
            op_clone.state_bytes = b""
        op_clone.op_data.extra_ltoirs = NULL
        op_clone.op_data.extra_ltoir_sizes = NULL
        num_extra_ltoirs = self.op_data.num_extra_ltoirs
        op_clone.op_data.num_extra_ltoirs = num_extra_ltoirs
        op_clone.op_data.extra_code_types = NULL
        if num_extra_ltoirs > 0:
            op_clone.extra_ltoirs_ptrs = <const char**>PyMem_Malloc(num_extra_ltoirs * sizeof(const char*))
            if op_clone.extra_ltoirs_ptrs == NULL:
                raise MemoryError()
            op_clone.extra_ltoir_sizes_arr = <size_t*>PyMem_Malloc(num_extra_ltoirs * sizeof(size_t))
            if op_clone.extra_ltoir_sizes_arr == NULL:
                raise MemoryError()
            op_clone.extra_code_types_arr = <cccl_op_code_type*>PyMem_Malloc(num_extra_ltoirs * sizeof(cccl_op_code_type))
            if op_clone.extra_code_types_arr == NULL:
                raise MemoryError()
            for i in range(num_extra_ltoirs):
                op_clone.extra_ltoirs_ptrs[i] = self.extra_ltoirs_ptrs[i]
                op_clone.extra_ltoir_sizes_arr[i] = self.extra_ltoir_sizes_arr[i]
                op_clone.extra_code_types_arr[i] = self.extra_code_types_arr[i]
            op_clone.op_data.extra_ltoirs = op_clone.extra_ltoirs_ptrs
            op_clone.op_data.extra_ltoir_sizes = op_clone.extra_ltoir_sizes_arr
            op_clone.op_data.extra_code_types = op_clone.extra_code_types_arr
        return op_clone


cdef Op _make_default_op():
    "Create default-argument Op()"
    cdef Op res = Op.__new__(Op)
    cdef bytes empty = b""
    cdef tuple empty_tuple = ()
    # set Python members
    res.op_encoded_name = empty
    res.code_bytes = empty
    res.state_bytes = empty
    res.extra_ltoirs_tuple = empty_tuple
    res.extra_code_types_tuple = empty_tuple
    # set native pointers accordingly
    res.op_data.name = <const char *>res.op_encoded_name
    res.op_data.code = <const char *>res.code_bytes
    res.op_data.state = <void *><const char *>res.state_bytes
    return res


cdef class TypeInfo:
    """
    Represents CCCL type info structure

    Args:
        size (int):
            Size of the type in bytes.
        alignment (int):
            Alignment of the type in bytes.
        type_enum (TypeEnum):
            Enumeration member identifying the type.
    """
    cdef cccl_type_info type_info

    def __cinit__(self, int size, int alignment, cccl_type_enum type_enum):
        if size < 1:
            raise ValueError("Size argument must be positive")
        _validate_alignment(alignment)
        self.type_info.size = size
        self.type_info.alignment = alignment
        self.type_info.type = type_enum

    @property
    def size(self):
        "Size of the type's storage"
        return self.type_info.size

    @property
    def alignment(self):
        "Alignment of the type's storage"
        return self.type_info.alignment

    @property
    def typenum(self):
        "Enum encoding mapping of this type to native types"
        return self.type_info.type

    def as_bytes(self):
        "Debugging utility to view memory content of library struct"
        cdef uint8_t[:] mem_view = bytearray(sizeof(self.type_info))
        memcpy(&mem_view[0], &self.type_info, sizeof(self.type_info))
        return bytes(mem_view)


cdef class Value:
    """
    Represents CCCL value structure

    Args:
        value_type (TypeInfo):
            type descriptor
        state (object):
            state of the value type. Object is expected to
            implement Python buffer protocol and be able to provide
            simple contiguous array of type `uint8_t`.
    """
    cdef uint8_t[::1] state_obj
    cdef TypeInfo value_type
    cdef cccl_value_t value_data;

    def __cinit__(self, TypeInfo value_type, uint8_t[::1] state):
        self.state_obj = state
        self.value_type = value_type
        self.value_data.type = value_type.type_info
        self.value_data.state = <void *>&state[0]

    @property
    def type(self):
        return self.value_type

    @property
    def state(self):
        """
        Storage holding the value.

        Supports assignment with new storage of the same size.
        """
        return self.state_obj

    @state.setter
    def state(self, uint8_t[::1] new_value):
        if (len(self.state_obj) == len(new_value)):
            self.state_obj = new_value
            self.value_data.state = <void *>&self.state_obj[0]
        else:
            raise ValueError("Size mismatch")

    def as_bytes(self):
        "Debugging utility to view memory of native struct"
        cdef uint8_t[:] mem_view = bytearray(sizeof(self.value_data))
        memcpy(&mem_view[0], &self.value_data, sizeof(self.value_data))
        return bytes(mem_view)

    def _clone(self):
        state_copy = bytearray(self.state_obj)
        return Value(self.value_type, state_copy)


cdef void ensure_buffer(object o) except *:
    if not PyObject_CheckBuffer(o):
        raise TypeError(
            "Object with buffer protocol expected, "
            f"got {type(o)}"
        )


cdef void * get_buffer_pointer(object o, size_t *size):
    cdef int status = 0
    cdef void *ptr = NULL
    cdef Py_buffer view

    status = PyObject_GetBuffer(o, &view, PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS)
    if status != 0:  # pragma: no cover
        size[0] = 0
        raise RuntimeError(
            "Can not access simple contiguous buffer"
        )

    ptr = view.buf
    if size is not NULL:
        size[0] = <size_t>view.len
    PyBuffer_Release(&view)

    return ptr


cdef void * ctypes_typed_pointer_payload_ptr(object ctypes_typed_ptr):
    "Get pointer to the value buffer represented by ctypes.pointer(ctypes_val)"
    cdef size_t size = 0
    cdef size_t *ptr_ref = NULL
    ensure_buffer(ctypes_typed_ptr)
    ptr_ref = <size_t *>get_buffer_pointer(ctypes_typed_ptr, &size)
    return <void *>(ptr_ref[0])


cdef void * ctypes_value_ptr(object ctypes_cdata):
    "Get pointer to the value buffer behind ctypes_val"
    cdef size_t size = 0
    ensure_buffer(ctypes_cdata)
    return get_buffer_pointer(ctypes_cdata, &size)


cdef inline void * int_as_ptr(size_t ptr_val):
    return <void *>(ptr_val)


cdef class Pointer():
    "Represents the pointer value"
    cdef void* ptr

    def __cinit__(self, arg):

        if isinstance(arg, int):
            self.ptr = int_as_ptr(arg)
        else:
            raise TypeError(
                "Expected an integer holding pointer value, "
                f"got type {type(arg)}"
            )

    @property
    def pointer(self):
        return <size_t>self.ptr

    def rebind(self, ptr):
        """Update the ptr in place from a raw address.

        Clears ``ref``: a raw address has no Python object to keep alive, and
        recording one here (e.g. the device array the address came from) would
        keep it alive for as long as this Pointer does, which for the Pointer
        cached on an Iterator is for as long as the algorithm's wrapper cache
        entry lives.
        """
        if isinstance(ptr, int):
            self.ptr = int_as_ptr(ptr)
        else:
            raise TypeError(
                "Argument must be an integer holding pointer value, "
                f"got {type(ptr)}"
            )


cdef class IteratorState:
    "Represents blob referenced by pointer"
    cdef void *ptr
    cdef object ref
    cdef size_t state_nbytes

    def __cinit__(self, arg):
        cdef size_t buffer_size = 0

        super().__init__()
        if isinstance(arg, ctypes._Pointer):
            self.ptr = ctypes_typed_pointer_payload_ptr(arg)
            self.ref = arg.contents
            self.state_nbytes = ctypes.sizeof(self.ref)
        elif PyObject_CheckBuffer(arg):
            self.ptr = get_buffer_pointer(arg, &buffer_size)
            self.ref = arg
            self.state_nbytes = buffer_size
        else:
            raise TypeError(
                "Expected a ctypes pointer with content, or object of type bytes or bytearray, "
                f"got type {type(arg)}"
            )

    cdef inline size_t get_size(self):
        return self.state_nbytes

    @property
    def pointer(self):
        return <size_t>self.ptr

    @property
    def reference(self):
        return self.ref

    @property
    def size(self):
        return self.state_nbytes

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        cdef Py_ssize_t cast_size = <Py_ssize_t>self.state_nbytes
        buffer.buf = <char *>self.ptr
        buffer.obj = self
        buffer.len = cast_size
        buffer.readonly = 0
        buffer.itemsize = 1
        buffer.format = "B"  # unsigned char
        buffer.ndim = 1
        buffer.shape = <Py_ssize_t *>&self.state_nbytes
        buffer.strides = &buffer.itemsize
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer *buffer):
        pass


cdef const char *function_ptr_capsule_name = "void (void *, cccl_increment_t)";

cdef bint is_function_pointer_capsule(object o) noexcept:
    """
    Returns non-zero if input is a valid capsule with
    name 'void (void *, cccl_increment_t)'.
    """
    return (
        PyCapsule_CheckExact(o) and
        PyCapsule_IsValid(o, function_ptr_capsule_name)
    )


cdef inline void* get_function_pointer_from_capsule(object cap) except *:
    return PyCapsule_GetPointer(cap, function_ptr_capsule_name)


cdef cccl_host_op_fn_ptr_t unbox_host_advance_fn(object host_fn_obj) except *:
    cdef void *fn_ptr = NULL
    if isinstance(host_fn_obj, ctypes._CFuncPtr):
        # the _CFuncPtr object encapsulates a pointer to the function pointer
        fn_ptr = ctypes_typed_pointer_payload_ptr(host_fn_obj)
        return <cccl_host_op_fn_ptr_t>fn_ptr

    if isinstance(host_fn_obj, int):
        fn_ptr = <void *><uintptr_t>host_fn_obj
        return <cccl_host_op_fn_ptr_t>fn_ptr

    if isinstance(host_fn_obj, ctypes.c_void_p):
        fn_ptr = <void *><uintptr_t>host_fn_obj.value
        return <cccl_host_op_fn_ptr_t>fn_ptr

    if is_function_pointer_capsule(host_fn_obj):
        fn_ptr = get_function_pointer_from_capsule(host_fn_obj)
        return <cccl_host_op_fn_ptr_t>fn_ptr

    raise TypeError(
        "Expected ctypes function pointer, ctypes.c_void_p, integer or a named capsule, "
        f"got {type(host_fn_obj)}"
    )


cdef object _clone_iterator_state(bint is_ptr_kind, size_t size, object state):
    cdef Py_buffer view
    cdef bytearray copied_state
    if is_ptr_kind or (state is None) or (size == 0):
        return None
    # Copy the contiguous buffer in memory order, including for objects with __index__.
    PyObject_GetBuffer(state, &view, PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS)
    try:
        copied_state = PyByteArray_FromStringAndSize(<char *>view.buf, view.len)
    finally:
        PyBuffer_Release(&view)
    return IteratorState(copied_state)


cdef class Iterator:
    """
    Represents CCCL iterator.

    Args:
        alignment (int):
            Alignment of the iterator state
        iterator_type (IteratorKind):
            The type of iterator, `IteratorKind.POINTER` or
            `IteratorKind.ITERATOR`
        advance_fn (Op):
            Descriptor for user-defined `advance` function
            compiled for device
        dereference_fn (Op):
            Descriptor for user-defined `dereference` or `assign`
            function compiled for device
        value_type (TypeInfo):
            Descriptor of the type addressed by the iterator
        state (object, optional):
            Python object for the state of the iterator. For iterators of
            type `ITERATOR` the state object is expected to implement Python
            buffer protocol for SIMPLE 1d buffer of type unsigned byte.
            For iterators of type `POINTER` the state may be an integer convertible
            to `uintptr_t`, or a `ctypes` pointer (typed or untyped).
            Value `None` represents absence of iterator state.
        host_advance_fn (object, optional):
            Python object for host callable function to advance state by a given
            increment. The argument may only be set for iterators of type
            `IteratorKind.ITERATOR` and raise an exception otherwise. Supported
            types are `int` or `ctypes.c_void_p` (raw pointer), ctypes function
            pointer, or a Python capsule with name `"void *(void *, cccl_increment_t)"`.
    """
    cdef Op advance
    cdef Op dereference
    cdef object state_obj
    cdef object host_advance_obj
    cdef cccl_iterator_t iter_data

    cdef readonly bint is_ptr_kind

    def __cinit__(self):
        memset(&self.iter_data, 0, sizeof(cccl_iterator_t))
        self.iter_data.alignment = 1

    def __init__(self,
        int alignment,
        cccl_iterator_kind_t iterator_type,
        Op advance_fn,
        Op dereference_fn,
        TypeInfo value_type,
        state=None,
        host_advance_fn=None
    ):
        cdef cccl_iterator_kind_t it_kind
        _validate_alignment(alignment)
        it_kind = iterator_type
        if it_kind == cccl_iterator_kind_t.POINTER:
            if state is None:
                self.iter_data.state = NULL
            elif isinstance(state, int):
                self.iter_data.state = int_as_ptr(state)
            elif isinstance(state, Pointer):
                self.iter_data.state = (<Pointer>state).ptr
            else:
                raise TypeError(
                    "Expect for Iterator of kind POINTER, state must have type Pointer or int, "
                    f"got {type(state)}"
                )
            if host_advance_fn is not None:
                raise ValueError(
                    "host_advance_fn must be set to None for iterators of kind POINTER"
                )
            # Pointer is stateless, can be advanced on host directly,
            # hence no custom host_advance function
            self.state_obj = None
            self.iter_data.size = 0
            self.iter_data.host_advance = NULL
            self.host_advance_obj = None
        elif it_kind == cccl_iterator_kind_t.ITERATOR:
            if state is None:
                self.state_obj = None
                self.iter_data.size = 0
                self.iter_data.state = NULL
            elif isinstance(state, IteratorState):
                self.state_obj = state.reference
                self.iter_data.size = (<IteratorState>state).size
                self.iter_data.state = (<IteratorState>state).ptr
            else:
                raise TypeError(
                    "For Iterator of kind ITERATOR, state must have type IteratorState, "
                    f"got type {type(state)}"
                )
            if host_advance_fn is not None:
                self.iter_data.host_advance = unbox_host_advance_fn(host_advance_fn)
                self.host_advance_obj = host_advance_fn
            else:
                self.iter_data.host_advance = NULL
                self.host_advance_obj = None
        else:  # pragma: no cover
            raise ValueError("Unrecognized iterator kind")
        self.advance = advance_fn
        self.dereference = dereference_fn
        self.iter_data.alignment = alignment
        self.iter_data.type = <cccl_iterator_kind_t> it_kind
        self.iter_data.advance = self.advance.op_data
        self.iter_data.dereference = self.dereference.op_data
        self.iter_data.value_type = value_type.type_info
        self.is_ptr_kind = (it_kind == cccl_iterator_kind_t.POINTER)

    def bind_pointer_state(self, ptr):
        """Set state from a raw pointer, reusing a cached Pointer instead
        of allocating one each call. Only valid when is_ptr_kind is True.
        """
        if not self.is_ptr_kind:
            raise ValueError(
                "bind_pointer_state method should only be called on pointer-like Iterator"
            )
        if isinstance(ptr, int):
            self.iter_data.state = int_as_ptr(ptr)
        elif isinstance(ptr, ctypes.c_void_p):
            self.iter_data.state = int_as_ptr(ptr.value)
        else:
            raise TypeError(
                "Argument must be an integer, or ctypes.c_void_p, "
                f"got {type(ptr)}"
            )
        self.iter_data.size = 0
        self.state_obj = None

    @property
    def advance_op(self):
        return self.advance

    @property
    def dereference_or_assign_op(self):
        return self.dereference

    @property
    def state(self):
        if self.iter_data.type == cccl_iterator_kind_t.POINTER:
            # return the pointer value
            return <size_t>self.iter_data.state
        else:
            return self.state_obj

    @state.setter
    def state(self, new_value):
        cdef cccl_iterator_kind_t it_kind = self.iter_data.type
        if it_kind == cccl_iterator_kind_t.POINTER:
            if isinstance(new_value, Pointer):
                self.iter_data.state = (<Pointer>new_value).ptr
            elif isinstance(new_value, int):
                self.iter_data.state = int_as_ptr(new_value)
            elif new_value is None:
                self.iter_data.state = NULL
            else:
                raise TypeError(
                    "For iterator with type POINTER, state value must have type int or type Pointer, "
                    f"got type {type(new_value)}"
                )
            self.iter_data.size = 0
            self.state_obj = None
        elif it_kind == cccl_iterator_kind_t.ITERATOR:
            if isinstance(new_value, IteratorState):
                self.state_obj = new_value.reference
                self.iter_data.size = (<IteratorState>new_value).size
                self.iter_data.state = (<IteratorState>new_value).ptr
            elif PyObject_CheckBuffer(new_value):
                self.iter_data.state = get_buffer_pointer(new_value, &self.iter_data.size)
                self.state_obj = new_value
            elif new_value is None:
                self.state_obj = None
                self.iter_data.size = 0
                self.iter_data.state = NULL
            else:
                raise TypeError(
                    "For iterator with type ITERATOR, state value must have type IteratorState or type bytes, "
                    f"got type {type(new_value)}"
                )
        else:
            raise TypeError("The new value should be an integer for iterators of POINTER kind, and bytes for ITERATOR kind")

    @property
    def type(self):
        cdef cccl_iterator_kind_t it_kind = self.iter_data.type
        if it_kind == cccl_iterator_kind_t.POINTER:
            return IteratorKind.POINTER
        else:
            return IteratorKind.ITERATOR

    @property
    def value_type(self):
        cdef cccl_type_info type_info = self.iter_data.value_type
        return TypeInfo(type_info.size, type_info.alignment, type_info.type)

    @property
    def alignment(self):
        """Return the iterator state alignment for serialization."""
        return self.iter_data.alignment

    def as_bytes(self):
        "Debugging ulitity to get memory view into library struct"
        cdef uint8_t[:] mem_view = bytearray(sizeof(self.iter_data))
        memcpy(&mem_view[0], &self.iter_data, sizeof(self.iter_data))
        return bytes(mem_view)

    @property
    def host_advance_fn(self):
        return self.host_advance_obj

    @host_advance_fn.setter
    def host_advance_fn(self, func):
        if (self.iter_data.type == cccl_iterator_kind_t.ITERATOR):
            if func is not None:
                self.iter_data.host_advance = unbox_host_advance_fn(func)
                self.host_advance_obj = func
            else:
                self.iter_data.host_advance = NULL
                self.host_advance_obj = None
        else:
            raise ValueError

    cdef object _clone_ptr(self):
        cdef Iterator _clone = Iterator.__new__(Iterator)
        _clone.iter_data = self.iter_data
        _clone.iter_data.state = NULL
        _clone.is_ptr_kind = True
        _clone.advance = self.advance
        _clone.dereference = self.dereference
        return _clone

    cdef object _clone_iter(self):
        cdef Iterator _clone = Iterator.__new__(Iterator)
        _clone.iter_data = self.iter_data
        _clone.advance = self.advance._clone()
        _clone.iter_data.advance = _clone.advance.op_data
        _clone.dereference = self.dereference._clone()
        _clone.iter_data.dereference = _clone.dereference.op_data
        _clone.host_advance_obj = self.host_advance_obj
        _clone.state = _clone_iterator_state(self.is_ptr_kind, self.iter_data.size, self.state_obj)
        return _clone

    def _clone(self):
        if self.is_ptr_kind:
            return self._clone_ptr()
        else:
            return self._clone_iter()


def make_pointer_iterator(int alignment, TypeInfo info not None, uintptr_t state):
    cdef Iterator res
    _validate_alignment(alignment)
    res = Iterator.__new__(Iterator)
    res.iter_data.type = cccl_iterator_kind_t.POINTER
    res.is_ptr_kind = True
    res.iter_data.alignment = alignment
    res.iter_data.state = <void *>(state)
    res.iter_data.value_type = info.type_info
    res.advance = _make_default_op()
    res.iter_data.advance = res.advance.op_data
    res.dereference = _make_default_op()
    res.iter_data.dereference = res.dereference.op_data
    return res


def make_null_pointer_iterator():
    cdef Iterator res = Iterator.__new__(Iterator)
    res.iter_data.type = cccl_iterator_kind_t.POINTER
    res.is_ptr_kind = True
    res.iter_data.alignment = 1
    res.iter_data.value_type.size = 1
    res.iter_data.value_type.alignment = 1
    res.iter_data.value_type.type = cccl_type_enum.UINT8
    res.advance = _make_default_op()
    res.iter_data.advance = res.advance.op_data
    res.dereference = _make_default_op()
    res.iter_data.dereference = res.dereference.op_data
    return res


cdef class CommonData:
    cdef int cc_major
    cdef int cc_minor
    cdef bytes encoded_cub_path
    cdef bytes encoded_thrust_path
    cdef bytes encoded_libcudacxx_path
    cdef bytes encoded_ctk_path

    def __cinit__(self, int cc_major, int cc_minor, str cub_path, str thrust_path, str libcudacxx_path, str ctk_path):
        self.cc_major = cc_major
        self.cc_minor = cc_minor
        self.encoded_cub_path = cub_path.encode("utf-8")
        self.encoded_thrust_path = thrust_path.encode("utf-8")
        self.encoded_libcudacxx_path = libcudacxx_path.encode("utf-8")
        self.encoded_ctk_path = ctk_path.encode("utf-8")

    cdef inline int get_cc_major(self):
        return self.cc_major

    cdef inline int get_cc_minor(self):
        return self.cc_minor

    cdef inline const char * cub_path_get_c_str(self):
        return <const char *>self.encoded_cub_path if self.encoded_cub_path else NULL

    cdef inline const char * thrust_path_get_c_str(self):
        return <const char *>self.encoded_thrust_path if self.encoded_thrust_path else NULL

    cdef inline const char * libcudacxx_path_get_c_str(self):
        return <const char *>self.encoded_libcudacxx_path if self.encoded_libcudacxx_path else NULL

    cdef inline const char * ctk_path_get_c_str(self):
        return <const char *>self.encoded_ctk_path if self.encoded_ctk_path else NULL

    @property
    def compute_capability(self):
        return (self.cc_major, self.cc_minor)

    @property
    def cub_path(self):
        return self.encoded_cub_path.decode("utf-8")

    @property
    def ctk_path(self):
        return self.encoded_ctk_path.decode("utf-8")

    @property
    def thrust_path(self):
        return self.encoded_thrust_path.decode("utf-8")

    @property
    def libcudacxx_path(self):
        return self.encoded_libcudacxx_path.decode("utf-8")




def pch_cache_dir():
    """The on-disk precompiled-header cache directory, or None.

    Reports the path last supplied via ``set_pch_cache_dir()``. The resolution
    chain (CCCL_PCH_CACHE_DIR, XDG_CACHE_HOME, the home cache, a uid-scoped temp
    directory) lives in ``cuda.compute._pch.resolve_cache_dir()``, not here.
    Returns None on the v1 (NVRTC) backend, which has no PCH cache, and until a
    build has configured one.
    """
    return _pch_cache_dir_impl()


# --------------
#   DeviceReduce
# --------------

cdef extern from "cccl/c/reduce.h":
    cdef struct cccl_device_reduce_build_result_t 'cccl_device_reduce_build_result_t':
        const char* payload
        size_t payload_size
        cccl_determinism_t determinism

    cdef CUresult cccl_device_reduce_build_ex(
        cccl_device_reduce_build_result_t*,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_op_t,
        cccl_type_info,
        cccl_init_kind_t,
        cccl_determinism_t,
        int, int, const char*, const char*, const char*, const char*,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_reduce(
        cccl_device_reduce_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_value_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_reduce_nondeterministic(
        cccl_device_reduce_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_value_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_reduce_cleanup(
        cccl_device_reduce_build_result_t*
    ) nogil


cdef class DeviceReduceBuildResult:
    cdef cccl_device_reduce_build_result_t build_data
    # Whether cuLibraryLoadData + cuLibraryGetKernel have populated the
    # library/kernel handles.
    cdef public bint _loaded

    def __cinit__(self):
        # Always zero the C struct so that __dealloc__ + cccl_device_reduce_cleanup
        # is safe regardless of which initialization path is taken (regular build,
        # alternate factory like deserialize, or a build that raises mid-way).
        memset(&self.build_data, 0, sizeof(cccl_device_reduce_build_result_t))
        self._loaded = False

    def __init__(
        DeviceReduceBuildResult self,
        Iterator d_in,
        Iterator d_out,
        Op op,
        TypeInfo init_type,
        cccl_init_kind_t init_kind,
        cccl_determinism_t determinism,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_reduce_build_ex(
                &self.build_data,
                d_in.iter_data,
                d_out.iter_data,
                op.op_data,
                init_type.type_info,
                init_kind,
                determinism,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building reduce, error code: {status}"
            )

    def __dealloc__(DeviceReduceBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_reduce_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during reduce result cleanup")

    cpdef size_t compute(
        DeviceReduceBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Value h_init,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        # h_init is None for CCCL_NO_INIT builds; the C entry point ignores the
        # init argument for those, so pass a zero-initialized value.
        cdef cccl_value_t h_init_data
        memset(&h_init_data, 0, sizeof(cccl_value_t))
        if h_init is not None:
            h_init_data = h_init.value_data

        with nogil:
            status = cccl_device_reduce(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                h_init_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing reduce, error code: {status}"
            )
        return storage_sz

    cpdef size_t compute_nondeterministic(
        DeviceReduceBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Value h_init,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_reduce_nondeterministic(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                h_init.value_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing reduce not guaranteed determinism, error code: {status}"
            )
        return storage_sz

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    @property
    def determinism(DeviceReduceBuildResult self):
        return <int>self.build_data.determinism

    def serialize(DeviceReduceBuildResult self):
        return _reduce_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _reduce_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _reduce_compile(*args)

    def load(DeviceReduceBuildResult self):
        # Idempotent: the fused build and a prior load() both set _loaded, so
        # this is a cheap no-op after the first successful load. The guard also
        # keeps the (unsupported) v2 backend's load stub from firing on an
        # already-loaded result.
        if self._loaded:
            return
        _load_once(self, _reduce_load)

# ------------
#   DeviceScan
# ------------


cdef extern from "cccl/c/scan.h":
    ctypedef bint _Bool

    cdef struct cccl_device_scan_build_result_t 'cccl_device_scan_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_scan_build_ex(
        cccl_device_scan_build_result_t*,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_op_t,
        cccl_type_info,
        _Bool,
        cccl_init_kind_t,
        int, int, const char*, const char*, const char*, const char*,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_exclusive_scan(
        cccl_device_scan_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_value_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_inclusive_scan(
        cccl_device_scan_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_value_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_exclusive_scan_future_value(
        cccl_device_scan_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_iterator_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_inclusive_scan_future_value(
        cccl_device_scan_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        cccl_iterator_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_inclusive_scan_no_init(
        cccl_device_scan_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_scan_cleanup(
        cccl_device_scan_build_result_t*
    ) nogil


cdef class DeviceScanBuildResult:
    cdef cccl_device_scan_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_scan_build_result_t))
        self._loaded = False

    def __init__(
        DeviceScanBuildResult self,
        Iterator d_in,
        Iterator d_out,
        Op op,
        TypeInfo init_type,
        bint force_inclusive,
        cccl_init_kind_t init_kind,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_scan_build_ex(
                &self.build_data,
                d_in.iter_data,
                d_out.iter_data,
                op.op_data,
                init_type.type_info,
                force_inclusive,
                init_kind,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(f"Error {status} building scan")

    def __dealloc__(DeviceScanBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_scan_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during scan result cleanup")

    cpdef size_t compute_inclusive(
        DeviceScanBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Value init_value,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_inclusive_scan(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                init_value.value_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing inclusive scan, error code: {status}"
            )
        return storage_sz

    cpdef size_t compute_exclusive(
        DeviceScanBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Value init_value,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_exclusive_scan(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                init_value.value_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing exclusive scan, error code: {status}"
            )
        return storage_sz

    cpdef size_t compute_inclusive_future_value(
        DeviceScanBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Iterator init_value,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_inclusive_scan_future_value(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                init_value.iter_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing inclusive scan, error code: {status}"
            )
        return storage_sz

    cpdef size_t compute_exclusive_future_value(
        DeviceScanBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        Iterator init_value,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_exclusive_scan_future_value(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                init_value.iter_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing exclusive scan, error code: {status}"
            )
        return storage_sz

    cpdef size_t compute_inclusive_no_init(
        DeviceScanBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        object init_value,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_inclusive_scan_no_init(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing inclusive scan, error code: {status}"
            )
        return storage_sz

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceScanBuildResult self):
        return _scan_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _scan_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _scan_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _scan_load)

# -----------------------
#   DeviceSegmentedReduce
# -----------------------


cdef extern from "cccl/c/segmented_reduce.h":
    cdef struct cccl_device_segmented_reduce_build_result_t 'cccl_device_segmented_reduce_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_segmented_reduce_build_ex(
        cccl_device_segmented_reduce_build_result_t*,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_op_t,
        cccl_value_t,
        int, int, const char*, const char*, const char*, const char*,
        const cccl_build_config*
    ) nogil

    # `cccl_device_segmented_reduce` (the execute entry point) is declared in the
    # generated _bindings_segmented_reduce_backend.pxi included below, because its
    # signature differs between the v1 and v2 backends.


    cdef CUresult cccl_device_segmented_reduce_cleanup(
        cccl_device_segmented_reduce_build_result_t* bld_ptr
    ) nogil


# v1 and v2 disagree on whether `cccl_device_segmented_reduce` takes a
# `size_t max_segment_size` argument. The .pxi pulled in here declares the
# extern and a uniform `_call_segmented_reduce()` helper that hides the
# difference; CMake configure_file picks the right backend variant.
include "_bindings_segmented_reduce_backend.pxi"


cdef class DeviceSegmentedReduceBuildResult:
    cdef cccl_device_segmented_reduce_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_segmented_reduce_build_result_t))
        self._loaded = False

    def __init__(
        DeviceSegmentedReduceBuildResult self,
        Iterator d_in,
        Iterator d_out,
        Iterator start_offsets,
        Iterator end_offsets,
        Op op,
        Value h_init,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_segmented_reduce_build_ex(
                &self.build_data,
                d_in.iter_data,
                d_out.iter_data,
                start_offsets.iter_data,
                end_offsets.iter_data,
                op.op_data,
                h_init.value_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building segmented_reduce, error code: {status}"
            )

    def __dealloc__(DeviceSegmentedReduceBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_segmented_reduce_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during segmented_reduce result cleanup")

    cpdef size_t compute(
        DeviceSegmentedReduceBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Iterator start_offsets,
        Iterator end_offsets,
        Op op,
        Value h_init,
        size_t max_segment_size=0,  # accepted for v1 API compat; v2 ignores
        stream=None
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = _call_segmented_reduce(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                start_offsets.iter_data,
                end_offsets.iter_data,
                op.op_data,
                h_init.value_data,
                max_segment_size,
                c_stream,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing segmented_reduce, error code: {status}"
            )
        return storage_sz

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceSegmentedReduceBuildResult self):
        return _segmented_reduce_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _segmented_reduce_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _segmented_reduce_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _segmented_reduce_load)

# -----------------
#   DeviceMergeSort
# -----------------


cdef extern from "cccl/c/merge_sort.h":
    cdef struct cccl_device_merge_sort_build_result_t 'cccl_device_merge_sort_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_merge_sort_build_ex(
        cccl_device_merge_sort_build_result_t *bld_ptr,
        cccl_iterator_t d_in_keys,
        cccl_iterator_t d_in_items,
        cccl_iterator_t d_out_keys,
        cccl_iterator_t d_out_items,
        cccl_op_t,
        int, int, const char*, const char*, const char*, const char*,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_merge_sort(
        cccl_device_merge_sort_build_result_t,
        void *,
        size_t *,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_iterator_t,
        uint64_t,
        cccl_op_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_merge_sort_cleanup(
        cccl_device_merge_sort_build_result_t* bld_ptr
    ) nogil


cdef class DeviceMergeSortBuildResult:
    cdef cccl_device_merge_sort_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_merge_sort_build_result_t))
        self._loaded = False

    def __init__(
        DeviceMergeSortBuildResult self,
        Iterator d_in_keys,
        Iterator d_in_items,
        Iterator d_out_keys,
        Iterator d_out_items,
        Op op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_merge_sort_build_ex(
                &self.build_data,
                d_in_keys.iter_data,
                d_in_items.iter_data,
                d_out_keys.iter_data,
                d_out_items.iter_data,
                op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building merge_sort, error code: {status}"
            )

    def __dealloc__(DeviceMergeSortBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_merge_sort_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during merge_sort result cleanup")

    cpdef size_t compute(
        DeviceMergeSortBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in_keys,
        Iterator d_in_items,
        Iterator d_out_keys,
        Iterator d_out_items,
        size_t num_items,
        Op op,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL
        with nogil:
            status = cccl_device_merge_sort(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in_keys.iter_data,
                d_in_items.iter_data,
                d_out_keys.iter_data,
                d_out_items.iter_data,
                <uint64_t>num_items,
                op.op_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing merge_sort, error code: {status}"
            )
        return storage_sz


    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceMergeSortBuildResult self):
        return _merge_sort_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _merge_sort_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _merge_sort_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _merge_sort_load)


# -------------------
#   DeviceUniqueByKey
# -------------------

cdef extern from "cccl/c/unique_by_key.h":
    cdef struct cccl_device_unique_by_key_build_result_t 'cccl_device_unique_by_key_build_result_t':
        const char* payload
        size_t payload_size


    cdef CUresult cccl_device_unique_by_key_build_ex(
        cccl_device_unique_by_key_build_result_t *build_ptr,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_values_in,
        cccl_iterator_t d_keys_out,
        cccl_iterator_t d_values_out,
        cccl_iterator_t d_num_selected_out,
        cccl_op_t comparison_op,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_unique_by_key(
        cccl_device_unique_by_key_build_result_t build,
        void *d_storage_ptr,
        size_t *d_storage_nbytes,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_values_in,
        cccl_iterator_t d_keys_out,
        cccl_iterator_t d_values_out,
        cccl_iterator_t d_num_selected_out,
        cccl_op_t comparison_op,
        size_t num_items,
        CUstream stream
    ) nogil

    cdef CUresult cccl_device_unique_by_key_cleanup(
        cccl_device_unique_by_key_build_result_t *build_ptr,
    ) nogil


cdef class DeviceUniqueByKeyBuildResult:
    cdef cccl_device_unique_by_key_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_unique_by_key_build_result_t))
        self._loaded = False

    def __init__(
        DeviceUniqueByKeyBuildResult self,
        Iterator d_keys_in,
        Iterator d_values_in,
        Iterator d_keys_out,
        Iterator d_values_out,
        Iterator d_num_selected_out,
        Op comparison_op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_unique_by_key_build_ex(
                &self.build_data,
                d_keys_in.iter_data,
                d_values_in.iter_data,
                d_keys_out.iter_data,
                d_values_out.iter_data,
                d_num_selected_out.iter_data,
                comparison_op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building unique_by_key, error code: {status}"
            )

    def __dealloc__(DeviceUniqueByKeyBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_unique_by_key_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during unique_by_key result cleanup")

    cpdef size_t compute(
        DeviceUniqueByKeyBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_keys_in,
        Iterator d_values_in,
        Iterator d_keys_out,
        Iterator d_values_out,
        Iterator d_num_selected_out,
        Op comparison_op,
        size_t num_items,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_unique_by_key(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_keys_in.iter_data,
                d_values_in.iter_data,
                d_keys_out.iter_data,
                d_values_out.iter_data,
                d_num_selected_out.iter_data,
                comparison_op.op_data,
                <uint64_t>num_items,
                c_stream
            )

        if status != 0:
            raise RuntimeError(
                f"Failed executing unique_by_key, error code: {status}"
            )
        return storage_sz

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceUniqueByKeyBuildResult self):
        return _unique_by_key_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _unique_by_key_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _unique_by_key_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _unique_by_key_load)

# -----------------
# DeviceRadixSort
# -----------------

cdef extern from "cccl/c/radix_sort.h":
    cdef struct cccl_device_radix_sort_build_result_t 'cccl_device_radix_sort_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_radix_sort_build_ex(
        cccl_device_radix_sort_build_result_t *build_ptr,
        cccl_sort_order_t sort_order,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_values_in,
        cccl_op_t decomposer,
        const char* decomposer_return_type,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_radix_sort(
        cccl_device_radix_sort_build_result_t build,
        void *d_storage_ptr,
        size_t *d_storage_nbytes,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_keys_out,
        cccl_iterator_t d_values_in,
        cccl_iterator_t d_values_out,
        cccl_op_t decomposer,
        size_t num_items,
        int begin_bit,
        int end_bit,
        bint is_overwrite_okay,
        int* selector,
        CUstream stream
    ) nogil

    cdef CUresult cccl_device_radix_sort_cleanup(
        cccl_device_radix_sort_build_result_t *build_ptr,
    ) nogil


cdef class DeviceRadixSortBuildResult:
    cdef cccl_device_radix_sort_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_radix_sort_build_result_t))
        self._loaded = False

    def __dealloc__(DeviceRadixSortBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_radix_sort_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during radix_sort result cleanup")

    def __init__(
        DeviceRadixSortBuildResult self,
        cccl_sort_order_t order,
        Iterator d_keys_in,
        Iterator d_values_in,
        Op decomposer_op,
        const char* decomposer_return_type,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_radix_sort_build_ex(
                &self.build_data,
                order,
                d_keys_in.iter_data,
                d_values_in.iter_data,
                decomposer_op.op_data,
                decomposer_return_type,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building radix_sort, error code: {status}"
            )

    cpdef tuple compute(
        DeviceRadixSortBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_keys_in,
        Iterator d_keys_out,
        Iterator d_values_in,
        Iterator d_values_out,
        Op decomposer_op,
        size_t num_items,
        int begin_bit,
        int end_bit,
        bint is_overwrite_okay,
        selector,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><size_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef int selector_int = <int>selector
        cdef CUstream c_stream = <CUstream><size_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_radix_sort(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_keys_in.iter_data,
                d_keys_out.iter_data,
                d_values_in.iter_data,
                d_values_out.iter_data,
                decomposer_op.op_data,
                <uint64_t>num_items,
                begin_bit,
                end_bit,
                is_overwrite_okay,
                &selector_int,
                c_stream
            )

        if status != 0:
            raise RuntimeError(
                f"Failed executing radix_sort, error code: {status}"
            )
        return <object>storage_sz, <object>selector_int


    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceRadixSortBuildResult self):
        return _radix_sort_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _radix_sort_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _radix_sort_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _radix_sort_load)

# --------------------------------------------
#   DeviceUnaryTransform/DeviceBinaryTransform
# --------------------------------------------
cdef extern from "cccl/c/transform.h":
    cdef struct cccl_device_transform_build_result_t:
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_unary_transform_build_ex(
        cccl_device_transform_build_result_t *build_ptr,
        cccl_iterator_t d_in,
        cccl_iterator_t d_out,
        cccl_op_t op,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_unary_transform(
      cccl_device_transform_build_result_t build,
      cccl_iterator_t d_in,
      cccl_iterator_t d_out,
      uint64_t num_items,
      cccl_op_t op,
      CUstream stream) nogil

    cdef CUresult cccl_device_binary_transform_build_ex(
      cccl_device_transform_build_result_t* build_ptr,
      cccl_iterator_t d_in1,
      cccl_iterator_t d_in2,
      cccl_iterator_t d_out,
      cccl_op_t op,
      int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_binary_transform(
      cccl_device_transform_build_result_t build,
      cccl_iterator_t d_in1,
      cccl_iterator_t d_in2,
      cccl_iterator_t d_out,
      uint64_t num_items,
      cccl_op_t op,
      CUstream stream) nogil

    cdef CUresult cccl_device_transform_cleanup(
        cccl_device_transform_build_result_t *build_ptr,
    ) nogil


cdef class DeviceUnaryTransform:
    cdef cccl_device_transform_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_transform_build_result_t))
        self._loaded = False

    def __init__(
        self,
        Iterator d_in,
        Iterator d_out,
        Op op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_unary_transform_build_ex(
                &self.build_data,
                d_in.iter_data,
                d_out.iter_data,
                op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError("Failed to build unary transform")

    def __dealloc__(DeviceUnaryTransform self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_transform_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during unary transform result cleanup")

    cpdef void compute(
        DeviceUnaryTransform self,
        Iterator d_in,
        Iterator d_out,
        size_t num_items,
        Op op,
        stream
    ):
        cdef CUresult status = -1
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL
        with nogil:
            status = cccl_device_unary_transform(
                self.build_data,
                d_in.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                c_stream
            )
        if (status != 0):
            raise RuntimeError("Failed to compute unary transform")


    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceUnaryTransform self):
        return _unary_transform_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _unary_transform_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _unary_transform_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _unary_transform_load)


cdef class DeviceBinaryTransform:
    cdef cccl_device_transform_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_transform_build_result_t))
        self._loaded = False

    def __init__(
        self,
        Iterator d_in1,
        Iterator d_in2,
        Iterator d_out,
        Op op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_binary_transform_build_ex(
                &self.build_data,
                d_in1.iter_data,
                d_in2.iter_data,
                d_out.iter_data,
                op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError("Failed to build binary transform")

    def __dealloc__(DeviceBinaryTransform self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_transform_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during binary transform result cleanup")

    cpdef void compute(
        DeviceBinaryTransform self,
        Iterator d_in1,
        Iterator d_in2,
        Iterator d_out,
        size_t num_items,
        Op op,
        stream
    ):
        cdef CUresult status = -1
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL
        with nogil:
            status = cccl_device_binary_transform(
                self.build_data,
                d_in1.iter_data,
                d_in2.iter_data,
                d_out.iter_data,
                <uint64_t>num_items,
                op.op_data,
                c_stream
            )
        if (status != 0):
            raise RuntimeError("Failed to compute binary transform")

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceBinaryTransform self):
        return _binary_transform_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _binary_transform_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _binary_transform_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _binary_transform_load)


# -----------------
#   DeviceHistogram
# -----------------
cdef extern from "cccl/c/histogram.h":
    cdef struct cccl_device_histogram_build_result_t 'cccl_device_histogram_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_histogram_build_ex(
        cccl_device_histogram_build_result_t *build_ptr,
        int num_channels,
        int num_active_channels,
        cccl_iterator_t d_samples,
        int num_output_levels_val,
        cccl_iterator_t d_output_histograms,
        cccl_type_info level_type,
        int64_t num_rows,
        int64_t row_stride_samples,
        bint is_evenly_segmented,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_histogram_even(
        cccl_device_histogram_build_result_t build,
        void *d_storage_ptr,
        size_t *d_storage_nbytes,
        cccl_iterator_t d_samples,
        cccl_iterator_t d_output_histograms,
        cccl_value_t num_output_levels,
        cccl_value_t lower_level,
        cccl_value_t upper_level,
        int64_t num_row_items,
        int64_t num_rows,
        int64_t row_stride_samples,
        CUstream stream
    ) nogil

    cdef CUresult cccl_device_histogram_cleanup(
        cccl_device_histogram_build_result_t *build_ptr,
    ) nogil


cdef class DeviceHistogramBuildResult:
    cdef cccl_device_histogram_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_histogram_build_result_t))
        self._loaded = False

    def __dealloc__(DeviceHistogramBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_histogram_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during histogram result cleanup")


    def __init__(
        DeviceHistogramBuildResult self,
        int num_channels,
        int num_active_channels,
        Iterator d_samples,
        int num_levels,
        Iterator d_histogram,
        TypeInfo level_type,
        int num_rows,
        int row_stride_samples,
        bint is_evenly_segmented,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_histogram_build_ex(
                &self.build_data,
                num_channels,
                num_active_channels,
                d_samples.iter_data,
                num_levels,
                d_histogram.iter_data,
                level_type.type_info,
                num_rows,
                row_stride_samples,
                is_evenly_segmented,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building histogram, error code: {status}"
            )

    cpdef size_t compute_even(
        DeviceHistogramBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_samples,
        Iterator d_histogram,
        Value h_num_output_levels,
        Value h_lower_level,
        Value h_upper_level,
        int64_t num_row_items,
        int64_t num_rows,
        int64_t row_stride_samples,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><size_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><size_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_histogram_even(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_samples.iter_data,
                d_histogram.iter_data,
                h_num_output_levels.value_data,
                h_lower_level.value_data,
                h_upper_level.value_data,
                num_row_items,
                num_rows,
                row_stride_samples,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing histogram, error code: {status}"
            )
        return storage_sz


    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceHistogramBuildResult self):
        return _histogram_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _histogram_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _histogram_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _histogram_load)


# -------------------
#   DeviceBinarySearch
# -------------------
# Backend-specific struct decl + cubin-extract helper.
include "_bindings_binary_search_backend.pxi"

cdef extern from "cccl/c/binary_search.h":

    cdef CUresult cccl_device_binary_search_build_ex(
        cccl_device_binary_search_build_result_t*,
        cccl_binary_search_mode_t,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_iterator_t,
        cccl_op_t,
        int, int, const char*, const char*, const char*, const char*,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_binary_search(
        cccl_device_binary_search_build_result_t,
        cccl_iterator_t,
        uint64_t,
        cccl_iterator_t,
        uint64_t,
        cccl_iterator_t,
        cccl_op_t,
        CUstream
    ) nogil

    cdef CUresult cccl_device_binary_search_cleanup(
        cccl_device_binary_search_build_result_t *build_ptr
    ) nogil


cdef class DeviceBinarySearchBuildResult:
    cdef cccl_device_binary_search_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_binary_search_build_result_t))
        self._loaded = False

    def __dealloc__(DeviceBinarySearchBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_binary_search_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during binary_search result cleanup")

    def __init__(
        DeviceBinarySearchBuildResult self,
        cccl_binary_search_mode_t mode,
        Iterator d_data,
        Iterator d_values,
        Iterator d_out,
        Op op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_binary_search_build_ex(
                &self.build_data,
                mode,
                d_data.iter_data,
                d_values.iter_data,
                d_out.iter_data,
                op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building binary_search, error code: {status}"
            )

    cpdef void compute(
        DeviceBinarySearchBuildResult self,
        Iterator d_data,
        size_t num_items,
        Iterator d_values,
        size_t num_values,
        Iterator d_out,
        Op op,
        stream
    ):
        cdef CUresult status = -1
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_binary_search(
                self.build_data,
                d_data.iter_data,
                <uint64_t>num_items,
                d_values.iter_data,
                <uint64_t>num_values,
                d_out.iter_data,
                op.op_data,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing binary_search, error code: {status}"
            )

    def _get_cubin(self):
        return _binary_search_cubin_bytes(&self.build_data)

    def serialize(DeviceBinarySearchBuildResult self):
        return _binary_search_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _binary_search_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _binary_search_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _binary_search_load)


# ----------------------------------
# DeviceThreeWayPartitionBuildResult
# ----------------------------------
cdef extern from "cccl/c/three_way_partition.h":
    cdef struct cccl_device_three_way_partition_build_result_t 'cccl_device_three_way_partition_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_three_way_partition_build_ex(
        cccl_device_three_way_partition_build_result_t *build_ptr,
        cccl_iterator_t d_in,
        cccl_iterator_t d_first_part_out,
        cccl_iterator_t d_second_part_out,
        cccl_iterator_t d_unselected_out,
        cccl_iterator_t d_num_selected_out,
        cccl_op_t select_first_part_op,
        cccl_op_t select_second_part_op,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    CUresult cccl_device_three_way_partition(
        cccl_device_three_way_partition_build_result_t build,
        void* d_temp_storage,
        size_t* temp_storage_bytes,
        cccl_iterator_t d_in,
        cccl_iterator_t d_first_part_out,
        cccl_iterator_t d_second_part_out,
        cccl_iterator_t d_unselected_out,
        cccl_iterator_t d_num_selected_out,
        cccl_op_t select_first_part_op,
        cccl_op_t select_second_part_op,
        int64_t num_items,
        CUstream stream
    ) nogil

    cdef CUresult cccl_device_three_way_partition_cleanup(
        cccl_device_three_way_partition_build_result_t *build_ptr
    ) nogil


cdef class DeviceThreeWayPartitionBuildResult:
    cdef cccl_device_three_way_partition_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_three_way_partition_build_result_t))
        self._loaded = False

    def __dealloc__(DeviceThreeWayPartitionBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_three_way_partition_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during three_way_partition result cleanup")


    def __init__(
        DeviceThreeWayPartitionBuildResult self,
        Iterator d_in,
        Iterator d_first_part_out,
        Iterator d_second_part_out,
        Iterator d_unselected_out,
        Iterator d_num_selected_out,
        Op select_first_part_op,
        Op select_second_part_op,
        CommonData common_data
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_three_way_partition_build_ex(
                &self.build_data,
                d_in.iter_data,
                d_first_part_out.iter_data,
                d_second_part_out.iter_data,
                d_unselected_out.iter_data,
                d_num_selected_out.iter_data,
                select_first_part_op.op_data,
                select_second_part_op.op_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building three_way_partition, error code: {status}"
            )

    cpdef size_t compute(
        DeviceThreeWayPartitionBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_in,
        Iterator d_first_part_out,
        Iterator d_second_part_out,
        Iterator d_unselected_out,
        Iterator d_num_selected_out,
        Op select_first_part_op,
        Op select_second_part_op,
        size_t num_items,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><uintptr_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef CUstream c_stream = <CUstream><uintptr_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_three_way_partition(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_in.iter_data,
                d_first_part_out.iter_data,
                d_second_part_out.iter_data,
                d_unselected_out.iter_data,
                d_num_selected_out.iter_data,
                select_first_part_op.op_data,
                select_second_part_op.op_data,
                <uint64_t>num_items,
                c_stream
            )
        if status != 0:
            raise RuntimeError(
                f"Failed executing three_way_partition, error code: {status}"
            )
        return storage_sz

    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceThreeWayPartitionBuildResult self):
        return _three_way_partition_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _three_way_partition_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _three_way_partition_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _three_way_partition_load)


# -------------------
# DeviceSegmentedSort
# -------------------

cdef extern from "cccl/c/segmented_sort.h":
    cdef struct cccl_device_segmented_sort_build_result_t 'cccl_device_segmented_sort_build_result_t':
        const char* payload
        size_t payload_size

    cdef CUresult cccl_device_segmented_sort_build_ex(
        cccl_device_segmented_sort_build_result_t *build_ptr,
        cccl_sort_order_t sort_order,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_keys_out,
        cccl_iterator_t begin_offset_in,
        cccl_iterator_t end_offset_in,
        int, int, const char *, const char *, const char *, const char *,
        const cccl_build_config*
    ) nogil

    cdef CUresult cccl_device_segmented_sort(
        cccl_device_segmented_sort_build_result_t build,
        void* d_temp_storage,
        size_t* temp_storage_bytes,
        cccl_iterator_t d_keys_in,
        cccl_iterator_t d_keys_out,
        cccl_iterator_t d_values_in,
        cccl_iterator_t d_values_out,
        int64_t num_items,
        int64_t num_segments,
        cccl_iterator_t start_offset_in,
        cccl_iterator_t end_offset_in,
        bint is_overwrite_okay,
        int* selector,
        CUstream stream
    ) nogil

    cdef CUresult cccl_device_segmented_sort_cleanup(
        cccl_device_segmented_sort_build_result_t* build_ptr
    ) nogil

cdef class DeviceSegmentedSortBuildResult:
    cdef cccl_device_segmented_sort_build_result_t build_data
    cdef public bint _loaded

    def __cinit__(self):
        memset(&self.build_data, 0, sizeof(cccl_device_segmented_sort_build_result_t))
        self._loaded = False

    def __dealloc__(DeviceSegmentedSortBuildResult self):
        cdef CUresult status = -1
        with nogil:
            status = cccl_device_segmented_sort_cleanup(&self.build_data)
        if (status != 0):
            print(f"Return code {status} encountered during segmented_sort result cleanup")

    def __init__(
        DeviceSegmentedSortBuildResult self,
        cccl_sort_order_t order,
        Iterator d_keys_in,
        Iterator d_values_in,
        Iterator begin_offset_in,
        Iterator end_offset_in,
        CommonData common_data,
    ):
        cdef CUresult status = -1
        cdef int cc_major = common_data.get_cc_major()
        cdef int cc_minor = common_data.get_cc_minor()
        cdef const char *cub_path = common_data.cub_path_get_c_str()
        cdef const char *thrust_path = common_data.thrust_path_get_c_str()
        cdef const char *libcudacxx_path = common_data.libcudacxx_path_get_c_str()
        cdef const char *ctk_path = common_data.ctk_path_get_c_str()

        cdef _BuildConfig _bc = _get_build_config()
        cdef cccl_build_config* _cfg = _bc.ptr()
        with nogil:
            status = cccl_device_segmented_sort_build_ex(
                &self.build_data,
                order,
                d_keys_in.iter_data,
                d_values_in.iter_data,
                begin_offset_in.iter_data,
                end_offset_in.iter_data,
                cc_major,
                cc_minor,
                cub_path,
                thrust_path,
                libcudacxx_path,
                ctk_path,
                _cfg,
            )
        if status != 0:
            raise RuntimeError(
                f"Failed building segmented_sort, error code: {status}"
            )

    cpdef tuple compute(
        DeviceSegmentedSortBuildResult self,
        temp_storage_ptr,
        temp_storage_bytes,
        Iterator d_keys_in,
        Iterator d_keys_out,
        Iterator d_values_in,
        Iterator d_values_out,
        size_t num_items,
        size_t num_segments,
        Iterator start_offset_in,
        Iterator end_offset_in,
        bint is_overwrite_okay,
        selector,
        stream
    ):
        cdef CUresult status = -1
        cdef void *storage_ptr = (<void *><size_t>temp_storage_ptr) if temp_storage_ptr else NULL
        cdef size_t storage_sz = <size_t>temp_storage_bytes
        cdef int selector_int = <int>selector
        cdef CUstream c_stream = <CUstream><size_t>(stream) if stream else NULL

        with nogil:
            status = cccl_device_segmented_sort(
                self.build_data,
                storage_ptr,
                &storage_sz,
                d_keys_in.iter_data,
                d_keys_out.iter_data,
                d_values_in.iter_data,
                d_values_out.iter_data,
                <uint64_t>num_items,
                <uint64_t>num_segments,
                start_offset_in.iter_data,
                end_offset_in.iter_data,
                is_overwrite_okay,
                &selector_int,
                c_stream
            )

        if status != 0:
            raise RuntimeError(
                f"Failed executing segmented_sort, error code: {status}"
            )
        return <object>storage_sz, <object>selector_int


    def _get_cubin(self):
        return PyBytes_FromStringAndSize(
            <const char*>self.build_data.payload,
            self.build_data.payload_size
        )

    def serialize(DeviceSegmentedSortBuildResult self):
        return _segmented_sort_serialize(self)

    @staticmethod
    def deserialize(blob, load=True, check_cc=True):
        return _segmented_sort_deserialize(blob, load, check_cc)

    @staticmethod
    def compile(*args):
        return _segmented_sort_compile(*args)

    def load(self):
        if self._loaded:
            return
        _load_once(self, _segmented_sort_load)

include "_bindings_serialization.pxi"
