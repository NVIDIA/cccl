.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _coop-visualization-bitonic-sort:

Warp Bitonic Sort
=================

A bitonic sorting network orders the keys in each warp or group of lanes.

.. coop-visualization:: bitonic-sort

   .. only:: html

      .. figure:: bitonic-sort.svg
         :alt: Four lanes sort eight pairs in ascending order. Lane 0 starts
               with 7:A and 3:E and receives 0:D and 4:H. The values D and
               H originally belonged to lane 3.
         :width: 100%

         Each column shows one lane's two key/value pairs. A letter
         identifies the value that moves with its key.

   .. code-block:: text

      Lane               0          1          2          3
      Input pairs     7:A  3:E   2:B  6:F   5:C  1:G   0:D  4:H
      Sorted pairs    0:D  4:H   1:G  5:C   2:B  6:F   3:E  7:A

Read the first item of every lane, then the second. Across four lanes the
sorted keys are 0 through 7. Lane 0 holds sorted positions 0 and 4.
With a whole warp, lane 0 holds positions 0 and 32.

Choose :func:`~cuda.coop.cutlass.bitonic_sort_keys` to follow the keys or
:func:`~cuda.coop.cutlass.bitonic_sort_pairs` to see which value travels
with each key. The stages show runs that alternate in direction before the
final merge. Set the group width to two to sort two independent tiles.
Reducing ``valid_items`` sorts only the striped prefix in each tile.
