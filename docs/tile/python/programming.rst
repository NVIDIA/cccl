.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Programming guide
=================

The :doc:`first program <index>` scans counts into offsets. The other
primitives are called the same way, on a tile the kernel has loaded.

Choose the result you need
--------------------------

**A prefix for each element.** Set a starting offset with ``prefix_value``.
For other operations, choose inclusive or exclusive scan. These calls use a
loaded integer tile, with ``block_prefix`` supplied by the caller.

.. code-block:: python

   exclusive = coop.exclusive_sum(values, prefix_value=block_prefix)
   maximum = coop.inclusive_scan(values, scan_op="max")
   product = coop.exclusive_scan(values, scan_op="*", initial_value=1)

The :ref:`Scan reference <tile-python-scan>` describes starting values,
operation names and algorithms, and the :doc:`Scan page </tile/primitives/scan>`
shows the starting values and operations in an explorer.

**One result per row.** On an ``(8, 128)`` matrix,
``coop.sum(matrix, axis=1)`` returns eight sums in a tile of shape ``(8,)``.
Use ``keepdims=True`` to keep shape ``(8, 1)`` for row-wise broadcasting.
For example,
``matrix - coop.reduce(matrix, axis=1, keepdims=True, binary_op="min")``
subtracts each row's minimum from that row. See the
:ref:`Reduce reference <tile-python-reduce>` for the shape of every result.

**Selected keys and their original positions.** Pass a tile of column indices
alongside the keys to :py:func:`cuda.coop.tile.topk_max_pairs`. Read the
selected prefix from each output tile. The :ref:`MMA and TopK example
<tile-python-mma-topk>` uses the indices to identify which matrix columns
produced the highest scores.
