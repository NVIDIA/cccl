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

The last section, :ref:`Locating the C++ files <tile-python-host-api>`, has
the functions that return the paths of the installed C++ header, CMake
package and TileLib.

.. toctree::
   :hidden:
   :glob:

   primitives/*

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

.. _tile-python-exchange-shuffle:

Exchange and shuffle
--------------------

An exchange regroups the values of a tile, and a shuffle shifts or rotates
them. The
:doc:`Exchange and shuffle page </tile/primitives/exchange_shuffle>` shows
each in an explorer and in tested kernels. ``exchange_striped_to_blocked``
has the rules of both exchanges, ``shuffle_up`` those of a shift by one
position, and ``shuffle_offset`` those of a ``distance``.

.. autofunction:: exchange_striped_to_blocked

.. autofunction:: exchange_blocked_to_striped

.. autofunction:: shuffle_up

.. autofunction:: shuffle_down

.. autofunction:: shuffle_offset

.. autofunction:: shuffle_rotate

.. _tile-python-adjacent-discontinuity:

Adjacent difference and discontinuity
-------------------------------------

An adjacent difference subtracts from each value of a tile the value before
or after it, and a discontinuity flag is 1 where a run of equal values begins
or ends. The
:doc:`Adjacent difference and discontinuity page </tile/primitives/adjacent_discontinuity>`
shows them in an explorer and in a tested kernel.
``adjacent_difference_subtract_left`` has the rules that the two differences
share, and ``discontinuity_flag_heads`` those of the three flag functions.

.. autofunction:: adjacent_difference_subtract_left

.. autofunction:: adjacent_difference_subtract_right

.. autofunction:: discontinuity_flag_heads

.. autofunction:: discontinuity_flag_tails

.. autofunction:: discontinuity_flag_heads_and_tails

.. _tile-python-histogram:

Histogram
---------

A histogram counts how many samples of a tile hold each value. The
:doc:`Histogram page </tile/primitives/histogram>` shows one in an explorer
and in a tested kernel. ``histogram`` has the rules that the two functions
share.

.. autofunction:: histogram

.. autofunction:: histogram_256

.. _tile-python-run-length-decode:

Run-length decode
-----------------

A run-length decode expands runs, each a value and the number of times it
repeats, and returns a window of the sequence they stand for. The
:doc:`Run-length decode page </tile/primitives/run_length_decode>` shows one
in an explorer and in a tested kernel. ``run_length_decode`` has the rules
that the two functions share.

.. autofunction:: run_length_decode

.. autofunction:: run_length_decode_with_offsets

.. _tile-python-merge-sort:

Merge sort
----------

A merge sort returns the keys of a tile in order, alone or each with a
value. The :doc:`Merge sort page </tile/primitives/merge_sort>` shows one in
an explorer and in a tested kernel. ``merge_sort_keys`` has the rules that
the two functions share.

.. autofunction:: merge_sort_keys

.. autofunction:: merge_sort_pairs

.. _tile-python-radix-sort-rank:

Radix sort and rank
-------------------

A radix sort returns the keys of a tile in order, alone or each with a value,
and a radix rank returns the position each key has in that order. The
:doc:`Radix sort and rank page </tile/primitives/radix_sort_rank>` shows them
in an explorer and in tested kernels. ``radix_sort_keys`` has the rules that
the three functions share.

.. autofunction:: radix_sort_keys

.. autofunction:: radix_sort_pairs

.. autofunction:: radix_rank_keys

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

Registration
------------

Registering needs the ``cuda-tile`` version that the
:doc:`installation page </tile/python/installation>` lists.

.. autofunction:: register

.. _tile-python-host-api:

Locating the C++ files
----------------------

The Python package also installs the C++ files of Tile: the header
``cuda/coop/tile.cuh``, the CCCL headers it includes, a CMake package and the
TileLib, the file ``cuda_coop_tile.tilelib`` that holds the primitives. These
functions return their paths, so a build script can compile C++ kernels
against the installed package. The :ref:`C++ guide <tile-cpp-guide>` shows a
CMake project that uses the CMake package.

.. autofunction:: get_cpp_config

.. autoclass:: CppTileConfig
   :members: include_paths, nvcc_options
   :no-special-members:
   :no-undoc-members:

.. autofunction:: get_cmake_dir

.. autofunction:: get_cpp_include_path

.. autofunction:: get_cpp_tile_library_path

.. autofunction:: get_cpp_interface_path
