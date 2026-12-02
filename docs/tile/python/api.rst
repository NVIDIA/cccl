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

Each family of primitives has a section below or, until it moves here, a page
of its own:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Result
     - Primitive family
   * - A running total or a prefix per element
     - :ref:`Scan <tile-python-scan>`
   * - An aggregate for a whole tile or for each row
     - :doc:`primitives/reduce`
   * - A new element order, a shift, or a rotation
     - :doc:`primitives/exchange_shuffle`
   * - Differences between neighbors or flags at run boundaries
     - :doc:`primitives/adjacent_discontinuity`
   * - A count for each byte value
     - :doc:`primitives/histogram`
   * - A window of expanded runs, optionally with the position within each run
     - :doc:`primitives/run_length_decode`
   * - Keys or key/value pairs ordered by comparison
     - :doc:`primitives/merge_sort`
   * - Keys ordered by radix bits, or a destination rank per input
     - :doc:`primitives/radix_sort_rank`
   * - The largest or smallest keys, optionally with their payloads
     - :doc:`primitives/topk`

For Python helpers that locate the installed C++ headers, CMake package and
TileLib, see :doc:`host_api`.

.. toctree::
   :hidden:

   primitives/scan
   primitives/reduce
   primitives/exchange_shuffle
   primitives/adjacent_discontinuity
   primitives/histogram
   primitives/run_length_decode
   primitives/merge_sort
   primitives/radix_sort_rank
   primitives/topk
   host_api

.. _tile-python-scan:

Scan
----

A scan gives each position of a tile the running result of the positions
before it. ``scan`` takes every choice as an argument, and the four other
functions make some of the choices for you:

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
     - ``initial_value`` or ``prefix_value``
   * - ``exclusive_scan``
     - Exclusive
     - ``scan_op``, addition by default
     - ``initial_value`` or ``prefix_value``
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
