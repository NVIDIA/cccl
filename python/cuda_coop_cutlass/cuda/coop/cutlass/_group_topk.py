# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A top-k call selects the smallest or largest keys of a group's tile.

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Group
     - Layout
     - Order of selected keys
   * - Block
     - :term:`Blocked <blocked>`
     - Unspecified
   * - Warp or group of lanes
     - :term:`Striped <striped>`
     - Ascending for min, descending for max

Each group selects independently. The winners occupy the first positions
of its result. The inputs keep their values. The first figure shows a block.

.. figure:: visualizations/topk.svg
   :alt: Eight threads hold two keys each, with a tile position from 0 to
         15 under every key. Threads 6 and 7 are grey and marked ignored.
         In the result, thread 0 holds keys 11 and 14 with positions 8 and
         6, thread 1 holds keys 9 and 12 with positions 4 and 2, and every
         item of threads 2 to 7 is a question mark.
   :width: 100%

   ``topk_max_pairs`` with ``k=4`` and ``valid_items=12`` on eight threads
   with two items each. The value under each key is its position in the
   tile. The four largest of the first twelve keys are 14, 12, 11 and 9.
   They fill the first four positions of the result, here in the order 11,
   14, 9, 12, each with its value. The last four keys, 15 and 13 among
   them, are at or past ``valid_items`` and take no part. ``?`` marks a
   position that holds no selected key.

The four functions differ in which keys they select and in what they
return:

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 30 30 40

   * - Selects
     - Returns the keys
     - Returns the keys and their values
   * - The smallest keys
     - ``topk_min_keys``
     - ``topk_min_pairs``
   * - The largest keys
     - ``topk_max_keys``
     - ``topk_max_pairs``

``topk_min_pairs`` and ``topk_max_pairs`` take a second payload with one
value for each key. The four functions take these controls:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Control
     - What it does
   * - ``k``
     - Sets the number of keys to select.
   * - ``max_k``
     - Bounds ``k`` for a warp or a group of lanes at compile time.
   * - ``valid_items``
     - Selects from the first ``valid_items`` positions of the tile only.
   * - ``temp_storage``
     - Puts a block call's scratch in a :ref:`TempStorage <coop-temp-storage>`.

The number of keys selected is ``k``, or ``valid_items`` when that is
smaller. To sort a block's result, use block merge sort. It requires a
power-of-two thread count, such as ``block=64``. Pass the result of
``topk_min_keys`` or ``topk_max_keys`` to
:func:`~cuda.coop.cutlass.merge_sort_keys` with ``valid_items`` set to that
number and an ``oob_default`` that sorts after them. After ``topk_min_pairs`` or
``topk_max_pairs``, pass both payloads to
:func:`~cuda.coop.cutlass.merge_sort_pairs` in the same way, and each value
moves with its key. This kernel stores the seven smallest keys of a block
in ascending order:

`Full example and test on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

.. literalinclude::
    ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
    :language: python
    :start-after: # cutlass-topk-sorted-example-begin
    :end-before: # cutlass-topk-sorted-example-end
    :dedent: 4

.. figure:: visualizations/warp-topk.svg
   :alt: In group 0 the three winners are 7:A, 6:F and 3:E. In group 1
         they are 5:C, 4:H and 1:G. The third pair in each group
         returns to its first lane.
   :width: 408px

   Each group of two lanes selects its three largest pairs. Read one
   item across the lanes in a group before moving to the next item.
   The letter stays with its key. A question mark marks an unspecified
   output slot.

This kernel selects the largest 16 of 64 key/value pairs for each group
of 16 lanes. Each lane reads four striped items and writes one winner.

`Full example and test on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

.. literalinclude::
    ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
    :language: python
    :start-after: # cutlass-warp-topk-example-begin
    :end-before: # cutlass-warp-topk-example-end
    :dedent: 4
"""

# Implementation notes.
#
# Adapt payload inputs for TopK selection.
#
# ``_as_payload`` passes ThreadData through and converts CuTe register
# tensors and TensorSSA values. Selection never writes its inputs and returns
# new ThreadData. Keys and values keep independent
# element types and need matching extents.
#
# A runtime k or valid_items is widened to 64 bits and compared with the tile
# size before it is narrowed to CUB's int count, so a count such as 2**32
# traps and does not wrap to 0. A zero count skips the CUB call.

from __future__ import annotations

from typing import TypeVar

from cuda.coop.cutlass._planning.thread_group import ThreadGroup
from cuda.coop.cutlass._typing import IntegralScalar

from ._temp_storage import TempStorage
from ._thread_data import (
    ThreadData,
    _as_payload,
)
from ._typing import (
    MemoryGroup,
    NumericScalar,
    TraceInteger,
    _RegisterPayload,
)
from ._validation import _validate_temp_storage

_ValueT = TypeVar("_ValueT", bound=NumericScalar)

_KeyT = TypeVar("_KeyT", bound=NumericScalar)


def _topk(
    group, keys, values, *, selection, k, max_k, valid_items, temp_storage
):
    """Validate the group and adapt each input before lowering.

    Check explicit scratch type and matching pair extents here. The shared
    planner checks launch shape and static counts; the
    provider resolves numeric dtypes and emits the checked C++ call.
    """

    primitive = f"topk_{selection}_{'keys' if values is None else 'pairs'}"
    if not isinstance(group, ThreadGroup):
        raise TypeError(
            f"cuda.coop.cutlass.{primitive} group must be a ThreadGroup"
        )
    if group.kind not in {"block", "warp", "threads_within_warp"}:
        raise NotImplementedError(
            "TopK requires this_block(), this_warp(), or "
            "this_warp().group_by(n)"
        )
    if temp_storage is not None:
        if group.kind != "block":
            raise ValueError("TopK temp_storage applies only to block groups")
        _validate_temp_storage(primitive, temp_storage)
    keys = _as_payload(keys, primitive=primitive, name="keys")
    if values is not None:
        values = _as_payload(values, primitive=primitive, name="values")
        if keys.items_per_thread != values.items_per_thread:
            raise ValueError(
                "TopK keys and values must have matching items_per_thread"
            )

    from ._compiler._launch import current_kernel_launch_facts
    from ._lowering._topk import provider_topk

    return provider_topk(
        group=group,
        launch=current_kernel_launch_facts(),
        keys=keys,
        values=values,
        selection=selection,
        k=k,
        max_k=max_k,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )


def topk_min_keys(
    group: MemoryGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    /,
    *,
    k: IntegralScalar,
    max_k: TraceInteger | None = None,
    valid_items: IntegralScalar | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData:
    """Select the smallest keys of a group's tile.

    Parameters
    ----------
    group : ThreadGroup
        ``this_block()`` for a one-dimensional block, ``this_warp()`` for
        a warp, or ``this_warp().group_by(n)`` for each group of ``n``
        neighboring lanes. The supported widths are 1, 2, 4, 8, 16 and
        32. Every thread of the group makes the call, including threads
        whose keys are all at or past ``valid_items``.
    keys : ThreadData, CuTe register tensor or TensorSSA
        This thread's keys. In a block, item ``i`` of rank ``t`` is at
        position ``t * items_per_thread + i`` in the tile. In a warp or
        group of lanes, it is at position ``i * group_width + t``, where
        both width and rank refer to that group. A key has one of the twelve
        element types listed under :ref:`ThreadData <coop-thread-data>`.

        A register tensor or ``TensorSSA`` is read as a payload, and the
        result is a ``ThreadData`` that ``to_register_tensor`` or
        ``to_tensor_ssa`` converts back. With one key per thread, pass a
        payload of one item, such as the one ``load`` returns with
        ``items_per_thread=1``. A scalar such as ``keys[0]`` is rejected
        when the kernel is compiled.
    k : int or CuTe integer
        The number of keys to select across the group, from zero to the
        tile size (group size times items per thread). For a warp call
        with explicit ``max_k``, the upper limit is ``max_k``. Zero selects
        nothing. Every thread of the group passes the same count.

        A Python or NumPy integer is fixed when the kernel is compiled, and
        one out of range is rejected then. A CuTe integer, such as a kernel
        argument declared ``cutlass.Int32``, is read while the kernel runs,
        and one out of range traps on the device. Its type is ``Int8`` to
        ``Int64`` or ``Uint8`` to ``Uint32``.
    max_k : int, optional
        The largest ``k`` this warp call can select. It is fixed when the
        kernel is compiled and must be a positive multiple of the group
        width, up to the tile size. A smaller bound reduces the work for
        a runtime ``k``. With a constant ``k``, the default is the smallest
        positive multiple of the group width that covers ``k``. With a
        runtime ``k``, the default is the tile size. Block calls omit
        ``max_k``.
    valid_items : int or CuTe integer, optional
        The number of keys that take part, from zero to the whole tile.
        The first ``valid_items`` positions follow the group's layout.
        When ``k`` is at least ``valid_items``, every valid key is selected.
        The default, ``None``, is the whole tile.

        As with ``k``, the count can be a Python, NumPy or CuTe integer.
        Every thread of the group passes the same ``valid_items``.
    temp_storage : TempStorage, optional
        Block calls use scratch. Leave this out and the compiler provides
        the scratch and a barrier after the call. Pass a
        :ref:`TempStorage <coop-temp-storage>` to share the bytes with
        other calls. A barrier then follows the call only if the
        ``TempStorage`` was created with ``auto_sync=True``. Warp calls
        operate in registers and omit this argument.

    Returns
    -------
    cuda.coop.cutlass.ThreadData
        A new payload with the element type, item count and alignment of
        ``keys``, which keeps its values. Read only the first
        ``min(k, valid_items)`` positions in the group's layout. The
        other positions hold unspecified values.

        A block places the selected keys in its blocked prefix in no
        defined order. For example, with seven winners and four items per
        thread, thread 0 holds four winners and thread 1 holds three.

        A warp places the keys in ascending order in its striped prefix.
        With a group width of 16 and 20 winners, each lane holds one winner
        in item 0, and lanes 0 through 3 hold a second in item 1.

    Notes
    -----
    Equal keys may occur in any relative order. At a tied cutoff, which
    of the equivalent keys are selected is unspecified. For a particular
    input and warp configuration the result is deterministic.

    Floating-point keys must be free of NaNs for warp selection. For block
    selection a NaN has no defined rank. Positive and negative zero compare
    equal, and a selected zero keeps its sign.

    Examples
    --------
    ``select_extremes`` selects the seven smallest and the seven largest
    keys of a block of 64 threads from one payload, ``keys``. Each ``store``
    writes the seven selected positions.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
        :language: python
        :start-after: # cutlass-topk-keys-example-begin
        :end-before: # cutlass-topk-keys-example-end
        :dedent: 4
    """
    return _topk(
        group,
        keys,
        None,
        selection="min",
        k=k,
        max_k=max_k,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )


def topk_max_keys(
    group: MemoryGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    /,
    *,
    k: IntegralScalar,
    max_k: TraceInteger | None = None,
    valid_items: IntegralScalar | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData:
    """Select the largest keys of a group's tile.

    The same as :func:`~cuda.coop.cutlass.topk_min_keys` with the largest
    keys selected. It takes the same parameters.

    Returns
    -------
    cuda.coop.cutlass.ThreadData
        A new payload. A warp places the selected keys in descending
        order in its striped prefix. A block places them in its blocked
        prefix in no defined order. ``keys`` keeps its values.

    Examples
    --------
    ``high`` below holds the seven largest keys. The kernel in
    :doc:`tensor_memory_topk` makes this call with a ``k`` that it reads
    while it runs.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
        :language: python
        :start-after: # cutlass-topk-keys-example-begin
        :end-before: # cutlass-topk-keys-example-end
        :dedent: 4
    """
    return _topk(
        group,
        keys,
        None,
        selection="max",
        k=k,
        max_k=max_k,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )


def topk_min_pairs(
    group: MemoryGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    values: ThreadData[_ValueT] | _RegisterPayload,
    /,
    *,
    k: IntegralScalar,
    max_k: TraceInteger | None = None,
    valid_items: IntegralScalar | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData, ThreadData]:
    """Select the smallest keys of a group's tile, each with its value.

    The same as :func:`~cuda.coop.cutlass.topk_min_keys` with a second
    payload, ``values``. The other parameters are described there.

    Parameters
    ----------
    values : ThreadData, CuTe register tensor or TensorSSA
        This thread's values, one for each key: item ``i`` of ``values``
        belongs to item ``i`` of ``keys``. The two payloads have the same
        item count, and a call with different counts is rejected when the
        kernel is compiled. A value has one of the twelve element types listed
        under :ref:`ThreadData <coop-thread-data>`. The value type can
        differ from the key type.

        ``values`` takes the same forms as ``keys``, and a scalar is
        rejected when the kernel is compiled. The two can have different
        forms, such as a register tensor and a ``TensorSSA``.

    Returns
    -------
    tuple of cuda.coop.cutlass.ThreadData
        The selected keys and their values, as two new payloads. The keys
        are placed as ``topk_min_keys`` places them, and each value is at
        the position of its key. Each payload has the element type, item
        count and alignment of its input. The positions after the selected
        keys hold unspecified values in both payloads. ``keys`` and
        ``values`` keep their values.

    Examples
    --------
    ``select_pairs`` gives each key its position in the tile as its value
    and leaves the last three positions out with ``valid_items``.
    ``low_indices`` then says where each of the seven smallest of the other
    keys came from, and ``high_indices`` does the same for the seven
    largest. Each of the four ``store`` calls writes the seven selected
    positions.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
        :language: python
        :start-after: # cutlass-topk-pairs-example-begin
        :end-before: # cutlass-topk-pairs-example-end
        :dedent: 4
    """
    if values is None:
        raise TypeError("TopK values must be a numeric ThreadData payload")
    return _topk(
        group,
        keys,
        values,
        selection="min",
        k=k,
        max_k=max_k,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )


def topk_max_pairs(
    group: MemoryGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    values: ThreadData[_ValueT] | _RegisterPayload,
    /,
    *,
    k: IntegralScalar,
    max_k: TraceInteger | None = None,
    valid_items: IntegralScalar | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData, ThreadData]:
    """Select the largest keys of a group's tile, each with its value.

    The same as :func:`~cuda.coop.cutlass.topk_min_pairs` with the largest
    keys selected. It takes the same parameters.

    Returns
    -------
    tuple of cuda.coop.cutlass.ThreadData
        The selected keys and their values, as two new payloads. Each value
        is at the position of its key. The positions after the selected
        keys hold unspecified values in both payloads. ``keys`` and
        ``values`` keep their values.

    Examples
    --------
    ``select_pairs`` below leaves the last three positions of the tile out
    with ``valid_items``. ``high`` and ``high_indices`` hold the seven
    largest of the other keys and the position each one came from.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_topk_documentation.py
        :language: python
        :start-after: # cutlass-topk-pairs-example-begin
        :end-before: # cutlass-topk-pairs-example-end
        :dedent: 4
    """
    if values is None:
        raise TypeError("TopK values must be a numeric ThreadData payload")
    return _topk(
        group,
        keys,
        values,
        selection="max",
        k=k,
        max_k=max_k,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )


__all__ = ["topk_max_keys", "topk_max_pairs", "topk_min_keys", "topk_min_pairs"]
