# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A histogram counts how many of a block's samples fall in each bin.

Each sample is itself a bin index: a sample with value ``b`` adds one to bin
``b``. To count values of another kind, such as floats in a range, compute
each value's bin index first.

.. figure:: visualizations/histogram.svg
   :alt: Eight threads hold two samples each, sixteen bin indices from 0 to
         12. A row of thirteen bins shows the counts 2, 1, 1, 2, 1, 1, 2,
         0, 1, 2, 1, 1, 1. Below it each thread holds two counters. Thread
         0 holds the counts of bins 0 and 8, and thread 4 those of bins 4
         and 12. Threads 5, 6 and 7 each hold the count of one bin and a
         zero marked as padding.
   :width: 100%

   ``histogram`` with ``bins=13`` and ``bins_per_thread=2`` on a block of
   eight threads with two samples each. Thread 0 receives the counts of
   bins 0 and 8, which are 2 and 1. The second counters of threads 5, 6 and
   7 stand for bins 13, 14 and 15, which are past the last bin, and hold
   zero.

Each :func:`~cuda.coop.cutlass.histogram` call counts one tile from zero.
To accumulate several tiles in shared memory, call
:func:`~cuda.coop.cutlass.histogram_init` once before the loop, then call
:func:`~cuda.coop.cutlass.histogram_composite` for each tile.

``histogram`` takes no ``valid_items``, so zeros that fill a partial tile
add to bin 0. To count a partial tile or skip sentinel indices, fill those
items with ``-1`` or ``bins`` and pass ``ignore_oob=True``, as in
:ref:`this FAQ <coop-faq-histogram-padding>`.
"""

# Implementation notes.
#
# Count block-wide integer samples into bins for CuTe kernels.
#
# Check the group, bin count, output extent, algorithm, and scratch here.
# These controls are fixed at compile time. ``_as_payload`` passes a
# ThreadData through and converts a CuTe register tensor or TensorSSA. The
# lowering provider then resolves the dtypes and emits the call.

from __future__ import annotations

from typing import TypeVar

from cuda.coop.cutlass._planning.block._common import normalize_positive_int
from cuda.coop.cutlass._planning.block.histogram import (
    normalize_histogram_algorithm,
    validate_histogram_ignore_oob,
)
from cuda.coop.cutlass._planning.thread_group import ThreadGroup
from cuda.coop.cutlass._typing import CompilerIntegerLike

from ._temp_storage import TempStorage
from ._thread_data import ThreadData, _as_payload
from ._typing import BlockGroup, _cute, _RegisterPayload
from ._validation import _validate_temp_storage

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
from typing import Literal

_SampleT = TypeVar(
    "_SampleT",
    bound=(
        "int | np.uint8 | np.int32 | np.uint32 | np.int64 | np.uint64"
        " | CompilerIntegerLike"
    ),
)
_Counter = TypeVar(
    "_Counter",
    "np.int32",
    "np.uint32",
    "np.int64",
    "np.uint64",
    "CompilerIntegerLike",
)


def histogram(
    group: BlockGroup,
    samples: ThreadData[_SampleT] | _RegisterPayload,
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[int | _Counter] | np.dtype | None = None,
    algorithm: Literal["atomic", "sort"] = "atomic",
    ignore_oob: bool = False,
    temp_storage: TempStorage | None = None,
) -> ThreadData:
    """Count how many of a block's samples equal each bin index.

    Parameters
    ----------
    group : ThreadGroup
        ``this_block()``, on a one-dimensional block of any size. Every
        thread of the block makes the call, on every trip of a loop that
        contains it. Any other group is rejected when the kernel is
        compiled, and so is a block with two or three dimensions.
    samples : ThreadData, CuTe register tensor or TensorSSA
        The bin indices, one in each item of a payload. The element type is
        ``Uint8``, ``Int32``, ``Uint32``, ``Int64`` or ``Uint64``. Another
        type is rejected when the kernel is compiled, and
        :meth:`~cuda.coop.cutlass.ThreadData.from_fn` converts a payload to
        one of the five. For one sample per thread, pass a payload of one
        item. A register tensor or ``TensorSSA`` is read as a payload.

        A Python ``int`` in a payload without a declared dtype is inferred
        as ``Int32``. A Python or NumPy integer outside the range of the
        sample type, such as ``1 << 40`` for ``Int32``, raises ``ValueError``
        when the kernel is compiled.

        With ``ignore_oob=False``, the default, each sample must be at
        least 0 and less than ``bins``. A Python or NumPy integer outside
        this range raises ``ValueError`` when the kernel is compiled.
        Nothing checks a value computed at run time. It is still used as
        an index. With ``"atomic"`` it adds one to memory outside the
        counters. With ``"sort"`` it can change the counts of other bins or
        overwrite other memory. With ``ignore_oob=True``, a sample below 0
        or at least ``bins`` adds to no bin.
    bins : int
        The number of bins, a positive Python integer.
    bins_per_thread : int, optional
        The number of counters each thread receives, a positive Python
        integer. The default is 1. The block size times ``bins_per_thread``
        must be at least ``bins``, so the default needs a block of at least
        ``bins`` threads. A smaller product is rejected when the kernel is
        compiled. ``bins_per_thread`` can differ from the number of samples
        per thread.
    counter_dtype : type, optional
        The element type of the counters: ``Int32``, ``Uint32``, ``Int64``
        or ``Uint64``, given as a CUTLASS type, the matching NumPy type or
        a NumPy ``dtype``. The default is ``Int32``, and Python ``int``
        means ``Int32`` too. Another type is rejected when the kernel is
        compiled. The choice is independent of the element type of
        ``samples``. The counts of one call fit all four types. To add the
        counts of several tiles, use
        :func:`~cuda.coop.cutlass.histogram_composite`, whose counters take
        a type that holds the totals. Passing a number such as
        ``counter_dtype=1`` raises ``TypeError`` when the kernel is
        compiled.
    algorithm : {"atomic", "sort"}, optional
        A Python string. ``"atomic"``, the default, adds one to a bin's
        counter for each sample with an atomic addition. ``"sort"``
        radix-sorts a copy of the samples and counts each run of equal
        values. Both give the same counts. With ``"sort"``, the block size
        times the item count of ``samples`` is at most 65,535. A larger tile
        is rejected when the kernel is compiled. CUB's documentation says
        that ``"sort"`` has consistent throughput for any distribution of
        the samples, and that ``"atomic"`` can slow down when many samples
        fall in the same bin. CUB's own default is ``"sort"``.
    ignore_oob : bool, optional
        A Python ``bool``. The default is ``False``. With ``True``, both
        algorithms skip samples below 0 or at least ``bins`` and use
        ``bins`` counters in shared memory. Any value other than ``True``
        or ``False`` raises ``TypeError`` when the kernel is compiled.
    temp_storage : TempStorage, optional
        Both algorithms keep one counter per bin in shared memory. The
        ``"sort"`` algorithm also uses scratch to radix-sort the samples,
        then reuses that space to find the start and end of each bin's run.
        Leave this out and the compiler provides the scratch and a barrier
        after the call. Pass a :ref:`TempStorage <coop-temp-storage>` to
        share the bytes with other calls. A barrier then follows the call
        only if the ``TempStorage`` was created with ``auto_sync=True``.

    Returns
    -------
    cuda.coop.cutlass.ThreadData
        This thread's counters, a new payload of ``bins_per_thread`` items
        of the CuTe scalar type selected by ``counter_dtype``. They are in
        :term:`striped` order: on a block of ``G`` threads, item ``i`` of
        the thread with rank ``t`` holds the count of bin ``t + i * G``.
        Every item is defined, and an item whose bin index is ``bins`` or
        more holds zero. ``samples`` keeps its values. When ``samples`` is a
        ``ThreadData``, the result has its alignment.

        :func:`~cuda.coop.cutlass.store` with ``algorithm="striped"`` writes
        the counters to memory in bin order. It writes ``bins_per_thread``
        elements for each thread of the block, the zeros included. Pass it
        ``valid_items=bins`` to write the counts alone.

    Notes
    -----
    This runs CUB's ``Histogram`` method. Each call returns fresh counts,
    including calls that share a ``TempStorage``.

    See Also
    --------
    :cpp:struct:`cub::BlockHistogram`
        The CUB class behind the call.

    Examples
    --------
    Count one tile into 70 bins, once with each algorithm.
    ``atomic_counts`` and ``sort_counts`` hold the same counts. The block
    has 64 threads and each thread receives two counters, so each ``store``
    writes 128 elements: the 70 counts in bin order, then 58 zeros.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_histogram_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_histogram_documentation.py
        :language: python
        :start-after: # cutlass-histogram-example-begin
        :end-before: # cutlass-histogram-example-end
        :dedent: 4

    """
    if not isinstance(group, ThreadGroup):
        raise TypeError(
            "cuda.coop.cutlass.histogram group must be a ThreadGroup"
        )
    if group.kind != "block":
        raise NotImplementedError(
            "cuda.coop.cutlass.histogram requires a block group"
        )
    bins = normalize_positive_int("bins", bins)
    bins_per_thread = normalize_positive_int("bins_per_thread", bins_per_thread)
    algorithm = normalize_histogram_algorithm(algorithm)
    ignore_oob = validate_histogram_ignore_oob(ignore_oob)
    if temp_storage is not None:
        _validate_temp_storage("histogram", temp_storage)
    samples = _as_payload(samples, primitive="histogram", name="samples")
    from ._compiler._launch import current_kernel_launch_facts
    from ._lowering._histogram import provider_histogram

    return provider_histogram(
        group=group,
        launch=current_kernel_launch_facts(),
        samples=samples,
        bins=bins,
        bins_per_thread=bins_per_thread,
        counter_dtype=counter_dtype,
        algorithm=algorithm,
        ignore_oob=ignore_oob,
        temp_storage=temp_storage,
    )


def _require_block(group, primitive):
    if not isinstance(group, ThreadGroup):
        raise TypeError(f"{primitive} group must be a ThreadGroup")
    if group.kind != "block":
        raise NotImplementedError(f"{primitive} requires a block group")


def histogram_init(
    group: BlockGroup,
    counters: _cute.Tensor | None = None,
    /,
    *,
    bins: int | None = None,
    counter_dtype: type[int | _Counter] | np.dtype | None = None,
) -> _cute.Tensor:
    """Zero the shared counters of a one-dimensional block.

    Parameters
    ----------
    group : ThreadGroup
        Every thread in ``this_block()`` participates.
    counters : CuTe tensor, optional
        An existing contiguous, naturally aligned shared tensor with one
        counter per bin. Its length must be a positive compile-time integer.
        Pass this tensor to clear it in place, or pass ``bins`` to allocate
        a tensor.
    bins : int, optional
        The number of bins to allocate. Each call site gets its own shared
        memory. A call inside a runtime loop clears the same bytes each trip.
    counter_dtype : type, optional
        The element type to allocate. The default is ``Int32``. The accepted
        types are the same as for :func:`~cuda.coop.cutlass.histogram`.

    Returns
    -------
    CuTe tensor
        The supplied or newly allocated tensor. All counters are zero and
        every thread in the block has reached a barrier before return.

    Notes
    -----
    Before clearing counters already in use, synchronize the block after
    the last read or update. The barrier in this call follows the writes.
    """
    _require_block(group, "histogram_init")
    if counters is None:
        if bins is None:
            raise TypeError("histogram_init requires counters or bins")
        bins = normalize_positive_int("bins", bins)
    elif bins is not None or counter_dtype is not None:
        raise TypeError(
            "histogram_init takes either counters or bins and counter_dtype"
        )
    from ._lowering._histogram_init import initialize_counters

    return initialize_counters(group, counters, bins, counter_dtype)


def histogram_composite(
    group: BlockGroup,
    samples: ThreadData[_SampleT] | _RegisterPayload,
    counters: _cute.Tensor,
    /,
    *,
    algorithm: Literal["atomic", "sort"] = "atomic",
    ignore_oob: bool = False,
    temp_storage: TempStorage | None = None,
) -> None:
    """Add one block tile's samples to existing shared counters in place.

    Parameters
    ----------
    group : ThreadGroup
        Every thread in a one-dimensional block participates.
    samples : ThreadData, CuTe register tensor or TensorSSA
        One bin index per item. The sample types, ``ignore_oob`` range
        rules and algorithms follow :func:`~cuda.coop.cutlass.histogram`.
    counters : CuTe tensor
        A contiguous, naturally aligned shared tensor with one 32- or
        64-bit integer counter per bin. Its static length gives the bin
        count. Each counter starts from its current value. Choose a type
        that holds the accumulated totals. To reserve counters and supply
        sort scratch from the same :class:`TempStorage`, use
        ``sharing="exclusive"`` so each gets its own slice. With the
        default ``sharing="shared"``, reserve counters from a different
        object or use CuTe's ``SmemAllocator``. This rule also applies to
        slices and other views of a reservation. The compiler rejects views
        it can trace to the shared scratch object. For a pointer
        selected or computed at runtime, the caller must ensure every
        possible counter region is separate from scratch.
    algorithm : {"atomic", "sort"}, optional
        The counting algorithm. The default is ``"atomic"``.
    ignore_oob : bool, optional
        A Python ``bool``. The default is ``False``. With ``True``, both
        algorithms skip samples below 0 or at least ``bins``, as in
        :func:`~cuda.coop.cutlass.histogram`.
    temp_storage : TempStorage, optional
        Optional scratch for ``algorithm="sort"``, separate from the live
        counters. The default atomic algorithm increments the counters
        directly. The compiler rejects explicit scratch with atomic.
        With ``temp_storage=None``, the block synchronizes after either
        algorithm. With explicit sort scratch, ``auto_sync=True`` gives
        the same barrier. With ``auto_sync=False``, synchronize before
        reading or resetting the counters, changing the algorithm, or
        reusing scratch.

    Notes
    -----
    Call :func:`~cuda.coop.cutlass.histogram_init` to start from zero.
    After directly seeding or otherwise writing counts, synchronize before
    calling this function. Keep the counters separate from any overlapping
    scratch or reservation throughout accumulation. Samples keep their
    values. The counts stay in shared memory until the kernel reads them.

    Examples
    --------
    Accumulate successive tiles in a shared histogram with 70 bins on a
    block of 64 threads.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_histogram_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_histogram_documentation.py
        :language: python
        :start-after: # cutlass-histogram-tiles-example-begin
        :end-before: # cutlass-histogram-tiles-example-end
        :dedent: 4
    """
    _require_block(group, "histogram_composite")
    algorithm = normalize_histogram_algorithm(algorithm)
    ignore_oob = validate_histogram_ignore_oob(ignore_oob)
    if temp_storage is not None:
        _validate_temp_storage("histogram_composite", temp_storage)
    if temp_storage is not None and algorithm == "atomic":
        raise ValueError(
            'histogram_composite with algorithm="atomic" updates counters '
            "directly. Omit temp_storage or select "
            'algorithm="sort" to supply scratch.'
        )
    from ._compiler._launch import current_kernel_launch_facts
    from ._lowering._histogram import provider_histogram_composite
    from ._lowering._histogram_init import counter_extent

    bins = counter_extent(counters, temp_storage)
    samples = _as_payload(
        samples, name="samples", primitive="histogram_composite"
    )
    provider_histogram_composite(
        group=group,
        launch=current_kernel_launch_facts(),
        samples=samples,
        counters=counters,
        bins=bins,
        algorithm=algorithm,
        ignore_oob=ignore_oob,
        temp_storage=temp_storage,
    )


__all__ = ["histogram", "histogram_composite", "histogram_init"]
