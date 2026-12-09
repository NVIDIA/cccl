# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A bitonic sort orders the keys of one warp or group of lanes in registers.

For a group of 16 lanes with two items per lane, the sorted positions are
distributed in :term:`striped` order:

.. list-table::
   :header-rows: 1

   * - Lane
     - First item
     - Second item
   * - 0
     - 0
     - 16
   * - 1
     - 1
     - 17
   * - 15
     - 15
     - 31

:func:`~cuda.coop.cutlass.bitonic_sort_keys` returns the keys.
:func:`~cuda.coop.cutlass.bitonic_sort_pairs` also returns the value that
belongs to each key.
"""

from __future__ import annotations

from typing import TypeVar

from ._thread_data import _PAYLOAD_FORMS, ThreadData, _as_payload
from ._thread_group import (
    ThreadGroup,
    _require_complete_warp_partition,
    _resolve_primitive_group_from_launch,
)
from ._typing import IntegerValue, NumericScalar, WarpGroup, _RegisterPayload

_KeyT = TypeVar("_KeyT", bound=NumericScalar)
_ValueT = TypeVar("_ValueT", bound=NumericScalar)


def _bitonic_sort(group, keys, values, *, descending, valid_items):
    """Adapt a warp's operands and resolve the group against the launch."""
    primitive = "bitonic_sort_keys" if values is None else "bitonic_sort_pairs"
    if not isinstance(group, ThreadGroup):
        raise TypeError(
            f"cuda.coop.cutlass.{primitive} group must be a ThreadGroup"
        )
    if group.kind not in {"warp", "threads_within_warp"}:
        raise NotImplementedError(
            f"cuda.coop.cutlass.{primitive} requires a warp group"
        )
    if not isinstance(descending, bool):
        raise TypeError(
            f"cuda.coop.cutlass.{primitive} descending must be "
            "a compile-time bool"
        )
    keys = _as_payload(keys, primitive=primitive, name="keys")
    if values is not None:
        values = _as_payload(values, primitive=primitive, name="values")
        if values.items_per_thread != keys.items_per_thread:
            raise ValueError(
                "Bitonic Sort keys and values must have matching "
                "items_per_thread extents"
            )

    from ._compiler._launch import current_kernel_launch_facts
    from ._lowering._bitonic_sort import provider_bitonic_sort

    launch = current_kernel_launch_facts()
    group = _resolve_primitive_group_from_launch(
        group, launch, feature=primitive
    )
    _require_complete_warp_partition(
        group, feature=primitive, exact_block_dim=launch.exact_block_dim
    )
    return provider_bitonic_sort(
        group=group,
        launch=launch,
        keys=keys,
        values=values,
        descending=descending,
        valid_items=valid_items,
    )


def bitonic_sort_keys(
    group: WarpGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    /,
    *,
    descending: bool = False,
    valid_items: IntegerValue | None = None,
) -> ThreadData:
    """Sort the keys of a warp or group of lanes in striped order.

    Parameters
    ----------
    group : ThreadGroup
        ``this_warp()`` or ``this_warp().group_by(n)`` with ``n`` of 1, 2, 4,
        8, 16 or 32. Each group sorts its own tile. Every lane in the group
        participates, even when the lane has no valid items. The block size
        must be a compile-time multiple of 32 threads.
    keys : ThreadData, CuTe register tensor or TensorSSA
        Each lane's keys, with the same positive item count and element
        type in every lane. In a group of width ``w``, item ``i`` of lane
        ``r`` has position ``i * w + r`` in both the input and the result.
        Integer and floating-point keys support the element types of
        :ref:`ThreadData <coop-thread-data>`. Floating-point keys in the
        valid prefix must be free of NaNs.
    descending : bool, optional
        A Python ``bool``. Ascending order is the default. Pass ``True`` to
        sort from largest to smallest. Equal keys can appear in any order.
    valid_items : int or CuTe integer, optional
        Sort the first ``valid_items`` striped positions. The default sorts
        the whole tile. The count ranges from zero through the tile size
        and is the same for every lane in a group. A Python or NumPy
        integer is checked when the kernel is compiled. A CuTe integer
        can be signed up to 64 bits or unsigned up to 32 bits. An
        out-of-range CuTe count traps on the device.

        To read and write just the valid prefix, use ``algorithm="striped"``
        and the same ``valid_items`` for both :func:`~cuda.coop.cutlass.load`
        and :func:`~cuda.coop.cutlass.store`. Initialize the other input
        positions with ``oob_default`` on the load.

    Returns
    -------
    cuda.coop.cutlass.ThreadData
        A new payload with the input's element type and item count.
        Only the first ``valid_items`` positions of a partial tile have
        defined results. The input keeps its original items.
    """
    return _bitonic_sort(
        group, keys, None, descending=descending, valid_items=valid_items
    )


def bitonic_sort_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT] | _RegisterPayload,
    values: ThreadData[_ValueT] | _RegisterPayload,
    /,
    *,
    descending: bool = False,
    valid_items: IntegerValue | None = None,
) -> tuple[ThreadData, ThreadData]:
    """Sort a warp's striped keys and carry each key's value with it.

    The group, keys, sort order and valid prefix follow
    :func:`~cuda.coop.cutlass.bitonic_sort_keys`.

    Parameters
    ----------
    values : ThreadData, CuTe register tensor or TensorSSA
        One value per key, in the same striped positions. Keys and values
        can have different element types.

    Returns
    -------
    tuple of cuda.coop.cutlass.ThreadData
        Two new payloads, ``(sorted_keys, sorted_values)``. Each has the
        element type and item count of its input. Both inputs keep their
        original items. Positions after the valid prefix are unspecified
        in both results.

    Examples
    --------
    Each group of 16 lanes sorts its own key/value pairs.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_bitonic_sort_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_bitonic_sort_documentation.py
        :language: python
        :start-after: # cutlass-bitonic-sort-example-begin
        :end-before: # cutlass-bitonic-sort-example-end
        :dedent: 4
    """
    if values is None:
        raise TypeError(
            "cuda.coop.cutlass.bitonic_sort_pairs values must be "
            f"{_PAYLOAD_FORMS}; got None"
        )
    return _bitonic_sort(
        group, keys, values, descending=descending, valid_items=valid_items
    )


__all__ = ["bitonic_sort_keys", "bitonic_sort_pairs"]
