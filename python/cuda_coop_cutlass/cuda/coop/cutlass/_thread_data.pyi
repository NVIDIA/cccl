# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Type per-thread payloads and their CuTe register conversions.

Structural samples describe the CuTe attributes used by conversion methods.
Matching a protocol does not establish register address space, static extent,
or compiler support; runtime tracing checks those requirements.
"""

from collections.abc import Callable, Iterator
from typing import Any, Generic, Protocol, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from cutlass import Numeric

_ItemT = TypeVar("_ItemT", default=Any)
_ValueT = TypeVar("_ValueT")
_DeviceT = TypeVar("_DeviceT", bound=Numeric)
_NumpyT = TypeVar("_NumpyT", bound=np.generic)
_SourceT_co = TypeVar("_SourceT_co", covariant=True, default=Any)
_ProducerT = TypeVar("_ProducerT")

class CutlassTensorSample(Protocol[_SourceT_co]):
    """Describe the attributes read from a mutable CuTe tensor.

    Each operation checks whether register or global memory is required.
    """

    @property
    def element_type(self) -> object: ...
    @property
    def shape(self) -> object: ...
    @property
    def memspace(self) -> object: ...
    def __getitem__(self, index: int, /) -> _SourceT_co: ...
    def load(self) -> object: ...

class CutlassTensorSSASample(Protocol):
    """Describe an immutable register value for payload conversion."""

    @property
    def dtype(self) -> object: ...
    @property
    def shape(self) -> object: ...
    def __getitem__(self, index: int, /) -> Any: ...
    def ir_value(self) -> object: ...

class _ThreadDataVectorSource(Protocol[_SourceT_co]):
    """Integer-indexable register payload accepted by ``ThreadData``."""

    def __getitem__(self, index: int, /) -> _SourceT_co:
        """Return one register value."""

class _ThreadDataSizedVectorSource(
    _ThreadDataVectorSource[_SourceT_co],
    Protocol[_SourceT_co],
):
    """Indexable register payload with a statically inferable shape."""

    @property
    def shape(self) -> object:
        """Return static payload-shape metadata."""

class _ThreadDataNumelVectorSource(
    _ThreadDataVectorSource[_SourceT_co],
    Protocol[_SourceT_co],
):
    """Indexable register payload with a statically inferable element count."""

    def numel(self) -> object:
        """Return the trace-static payload item count."""

_ThreadDataStaticallySizedVectorSource: TypeAlias = (
    _ThreadDataSizedVectorSource[_SourceT_co]
    | _ThreadDataNumelVectorSource[_SourceT_co]
)

class ThreadDataLoadSource(Protocol[_ProducerT]):
    """Producer of a payload whose static extent can be inferred."""

    def __cuda_coop_thread_data_load__(
        self,
    ) -> (
        ThreadData[_ProducerT]
        | _ThreadDataStaticallySizedVectorSource[_ProducerT]
    ):
        """Return one producer-owned register payload exactly once."""

class _ThreadDataIndexableLoadSource(Protocol[_SourceT_co]):
    """Producer of an indexable payload requiring an explicit item count."""

    def __cuda_coop_thread_data_load__(
        self,
    ) -> ThreadData[_SourceT_co] | _ThreadDataVectorSource[_SourceT_co]:
        """Return one producer-owned register payload exactly once."""

class ThreadDataTensorMetadata(Protocol):
    """Static shape and dtype used to reconstruct a CUTLASS register tensor."""

    @property
    def shape(self) -> object:
        """Return the static register-payload shape."""

    @property
    def dtype(self) -> object:
        """Return the CUTLASS element-type token."""

class ThreadDataSource(
    ThreadDataLoadSource[_ProducerT],
    ThreadDataTensorMetadata,
    Protocol[_ProducerT],
):
    """Producer supporting both register loading and tensor reconstruction."""

class ThreadData(Generic[_ItemT]):
    """Fixed-size per-thread payload with CuTe register conversions."""

    items_per_thread: int
    dtype: object | None
    alignment: int | None

    @overload
    def __init__(
        self,
        items_per_thread: int,
        dtype: type[Any] | np.dtype[Any] | None = None,
        *,
        values: tuple[_ItemT, ...] | list[_ItemT],
        alignment: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        items_per_thread: int,
        dtype: type[_ItemT] | None = None,
        *,
        values: None = None,
        alignment: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: ThreadData[_NumpyT],
        items_per_thread: int,
        dtype: np.dtype[_NumpyT],
        *,
        values: None = None,
        alignment: int | None = None,
    ) -> None: ...
    @classmethod
    def from_values(
        cls,
        first: _ValueT,
        /,
        *rest: _ValueT,
        dtype: type[Any] | np.dtype[Any] | None = None,
    ) -> ThreadData[_ValueT]: ...
    # A NumPy selector constructs NumPy scalars for host inputs. A device
    # expression instead converts to the corresponding CUTLASS scalar.
    # Opaque class metadata leaves each source item unchanged.
    @overload
    @classmethod
    def from_fn(
        cls,
        items_per_thread: int,
        fn: Callable[[int], _ProducerT],
        *,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT | _DeviceT]: ...
    @overload
    @classmethod
    def from_fn(
        cls,
        items_per_thread: int,
        fn: Callable[[int], _ProducerT],
        *,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT | _ValueT | Numeric]: ...
    @overload
    @classmethod
    def from_fn(
        cls,
        items_per_thread: int,
        fn: Callable[[int], object],
        *,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_NumpyT | Numeric]: ...
    @overload
    @classmethod
    def from_fn(
        cls,
        items_per_thread: int,
        fn: Callable[[int], _ValueT],
        *,
        dtype: None = None,
    ) -> ThreadData[_ValueT]: ...
    @overload
    @classmethod
    def from_register_tensor(
        cls,
        fragment: CutlassTensorSample[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT | _DeviceT]: ...
    @overload
    @classmethod
    def from_register_tensor(
        cls,
        fragment: CutlassTensorSample[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT | _ValueT | Numeric]: ...
    @overload
    @classmethod
    def from_register_tensor(
        cls,
        fragment: CutlassTensorSample,
        *,
        items_per_thread: int | None = None,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_NumpyT | Numeric]: ...
    @overload
    @classmethod
    def from_register_tensor(
        cls,
        fragment: CutlassTensorSample,
        *,
        items_per_thread: int | None = None,
        dtype: None = None,
    ) -> ThreadData[Any]: ...
    @overload
    @classmethod
    def from_vector(
        cls,
        vector: _ThreadDataVectorSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT | _DeviceT]: ...
    @overload
    @classmethod
    def from_vector(
        cls,
        vector: _ThreadDataVectorSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT | _ValueT | Numeric]: ...
    @overload
    @classmethod
    def from_vector(
        cls,
        vector: object,
        *,
        items_per_thread: int | None = None,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_NumpyT | Numeric]: ...
    @overload
    @classmethod
    def from_vector(
        cls,
        vector: object,
        *,
        items_per_thread: int | None = None,
        dtype: type[Any] | None = None,
    ) -> ThreadData[Any]: ...
    @overload
    @classmethod
    def from_payload(
        cls,
        payload: ThreadData[_ValueT],
        *,
        items_per_thread: int | None = None,
        dtype: None = None,
    ) -> ThreadData[_ValueT]: ...
    # An indexable value can be an existing ThreadData. Its dtype metadata
    # decides whether conversion casts the items or preserves the object.
    @overload
    @classmethod
    def from_payload(
        cls,
        payload: _ThreadDataVectorSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT] | ThreadData[_DeviceT]: ...
    @overload
    @classmethod
    def from_payload(
        cls,
        payload: _ThreadDataVectorSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT] | ThreadData[_ValueT | Numeric]: ...
    @overload
    @classmethod
    def from_payload(
        cls,
        payload: _ThreadDataVectorSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_ProducerT] | ThreadData[_NumpyT | Numeric]: ...
    @overload
    @classmethod
    def from_payload(
        cls,
        payload: object,
        *,
        items_per_thread: int | None = None,
        dtype: type[Any] | np.dtype[Any] | None = None,
    ) -> ThreadData[Any]: ...
    @overload
    @classmethod
    def load(
        cls,
        source: ThreadDataLoadSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT] | ThreadData[_DeviceT]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: ThreadDataLoadSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT] | ThreadData[_ValueT | Numeric]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: ThreadDataLoadSource[_ProducerT],
        *,
        items_per_thread: int | None = None,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_ProducerT] | ThreadData[_NumpyT | Numeric]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: _ThreadDataIndexableLoadSource[_ProducerT],
        *,
        items_per_thread: int,
        dtype: type[_DeviceT],
    ) -> ThreadData[_ProducerT] | ThreadData[_DeviceT]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: _ThreadDataIndexableLoadSource[_ProducerT],
        *,
        items_per_thread: int,
        dtype: type[_ValueT],
    ) -> ThreadData[_ProducerT] | ThreadData[_ValueT | Numeric]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: _ThreadDataIndexableLoadSource[_ProducerT],
        *,
        items_per_thread: int,
        dtype: np.dtype[_NumpyT],
    ) -> ThreadData[_ProducerT] | ThreadData[_NumpyT | Numeric]:
        """Preserve matching payloads or cast loaded register values."""

    @overload
    @classmethod
    def load(
        cls,
        source: ThreadDataLoadSource[_ValueT],
        *,
        items_per_thread: int | None = None,
        dtype: None = None,
    ) -> ThreadData[_ValueT]:
        """Load registers and preserve the producer's declared item type."""

    @overload
    @classmethod
    def load(
        cls,
        source: _ThreadDataIndexableLoadSource[_ValueT],
        *,
        items_per_thread: int,
        dtype: None = None,
    ) -> ThreadData[_ValueT]:
        """Load an indexable producer payload using an explicit item count."""

    def to_tensor_ssa(
        self,
        *,
        dtype: type[Any] | np.dtype[Any] | None = None,
        shape: object | None = None,
        like: ThreadDataTensorMetadata | None = None,
    ) -> CutlassTensorSSASample: ...
    def to_register_tensor(
        self,
        *,
        dtype: type[Any] | np.dtype[Any] | None = None,
        shape: object | None = None,
    ) -> CutlassTensorSample: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> _ItemT: ...
    def __setitem__(self, index: int, value: _ItemT) -> None: ...
    def __iter__(self) -> Iterator[_ItemT]: ...
    def __copy__(self) -> ThreadData[_ItemT]: ...
    def __deepcopy__(self, memo: dict[int, Any]) -> ThreadData[_ItemT]: ...
    def values(self, primitive_name: str) -> tuple[_ItemT, ...]: ...
