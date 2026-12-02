.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-python-api:

``cuda.coop.tile`` API Reference
================================

.. py:module:: cuda.coop.tile

.. automodule:: cuda.coop.tile
   :no-members:
   :no-special-members:
   :no-index:

.. currentmodule:: cuda.coop.tile

The :doc:`primitives table </tile/primitives/index>` lists the nine families
and what each returns. A family has a section below or, until it moves here, a
page of its own.

For Python helpers that locate the installed C++ headers, the CMake package
and the TileLib, the file ``cuda_coop_tile.tilelib`` that holds the
primitives, see :doc:`host_api`.

.. toctree::
   :hidden:
   :glob:

   primitives/*
   host_api

.. _tile-python-scan:

Scan
----

A scan gives each position of a tile the running result of the positions
before it. The :doc:`Scan page </tile/primitives/scan>` shows one in an
explorer and in a tested kernel. ``scan`` takes every choice as an argument,
and the four other functions make some of the choices for you:

.. list-table::
   :header-rows: 1
   :widths: 24 24 24 28

   * - Function
     - Mode
     - Operation
     - Starts from
   * - ``scan``
     - ``mode``, exclusive by default
     - ``scan_op``, addition by default
     - As ``exclusive_scan`` or ``inclusive_scan``, by ``mode``
   * - ``exclusive_scan``
     - Exclusive
     - ``scan_op``, addition by default
     - ``initial_value`` or ``prefix_value``, zero by default for addition
   * - ``inclusive_scan``
     - Inclusive
     - ``scan_op``, addition by default
     - The first value, or ``prefix_value``
   * - ``exclusive_sum``
     - Exclusive
     - Addition
     - Zero, or ``prefix_value``
   * - ``inclusive_sum``
     - Inclusive
     - Addition
     - The first value, or ``prefix_value``

.. autofunction:: scan

.. autofunction:: exclusive_scan

.. autofunction:: inclusive_scan

.. autofunction:: exclusive_sum

.. autofunction:: inclusive_sum

.. _tile-python-reduce:

Reduce
------

A reduction combines the values of a tile into one result, or into one result
for each row. The :doc:`Reduce page </tile/primitives/reduce>` shows one in
an explorer and in a tested kernel. ``sum`` adds, and ``reduce`` takes the
operation as an argument.

.. autofunction:: reduce

.. autofunction:: sum

.. The Exchange and shuffle section goes here.

.. The Adjacent difference and discontinuity section goes here.

.. The Histogram section goes here.

.. The Run-length decode section goes here.

.. The Merge sort section goes here.

.. The Radix sort and rank section goes here.

.. _tile-python-topk:

TopK
----

A TopK selects the ``k`` largest or smallest keys of a tile, alone or each
with a value. The :doc:`TopK page </tile/primitives/topk>` shows one in an
explorer and in a tested kernel. ``topk_max_keys`` has the rules that the
four functions share.

.. autofunction:: topk_max_keys

.. autofunction:: topk_min_keys

.. autofunction:: topk_max_pairs

.. autofunction:: topk_min_pairs
