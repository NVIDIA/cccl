.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-primitives:

Primitives
==========

A primitive is one call in a kernel that takes tiles and returns new ones.
There are nine families:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Family
     - What comes back
     - Functions
   * - :doc:`Scan <scan>`
     - A running result at each position
     - ``exclusive_sum``, ``inclusive_sum``, ``exclusive_scan``,
       ``inclusive_scan``, ``scan``
   * - Reduce
       (:doc:`Python </tile/python/primitives/reduce>`,
       :doc:`C++ </tile/cpp/primitives/reduce>`)
     - The sum, or another aggregate, of a whole tile or of each row
     - ``sum``, ``reduce``
   * - Exchange and shuffle
       (:doc:`Python </tile/python/primitives/exchange_shuffle>`,
       :doc:`C++ </tile/cpp/primitives/exchange_shuffle>`)
     - The same values in a new order, shifted or rotated
     - ``exchange_striped_to_blocked``, ``exchange_blocked_to_striped``,
       ``shuffle_up``, ``shuffle_down``, ``shuffle_offset``,
       ``shuffle_rotate``
   * - Adjacent difference and discontinuity
       (:doc:`Python </tile/python/primitives/adjacent_discontinuity>`,
       :doc:`C++ </tile/cpp/primitives/adjacent_discontinuity>`)
     - Differences between neighbors, or flags where runs begin and end
     - ``adjacent_difference_subtract_left``,
       ``adjacent_difference_subtract_right``,
       ``discontinuity_flag_heads``, ``discontinuity_flag_tails``,
       ``discontinuity_flag_heads_and_tails``
   * - Histogram
       (:doc:`Python </tile/python/primitives/histogram>`,
       :doc:`C++ </tile/cpp/primitives/histogram>`)
     - A count for each bin
     - ``histogram``, ``histogram_256``
   * - Run-length decode
       (:doc:`Python </tile/python/primitives/run_length_decode>`,
       :doc:`C++ </tile/cpp/primitives/run_length_decode>`)
     - A window of expanded runs, with or without the position inside each
       run
     - ``run_length_decode``, ``run_length_decode_with_offsets``
   * - Merge sort
       (:doc:`Python </tile/python/primitives/merge_sort>`,
       :doc:`C++ </tile/cpp/primitives/merge_sort>`)
     - Keys or key-value pairs in comparison order
     - ``merge_sort_keys``, ``merge_sort_pairs``
   * - Radix sort and rank
       (:doc:`Python </tile/python/primitives/radix_sort_rank>`,
       :doc:`C++ </tile/cpp/primitives/radix_sort_rank>`)
     - Keys or pairs ordered by a range of bits, or the rank of each key
     - ``radix_sort_keys``, ``radix_sort_pairs``, ``radix_rank_keys``
   * - TopK
       (:doc:`Python </tile/python/primitives/topk>`,
       :doc:`C++ </tile/cpp/primitives/topk>`)
     - The largest or smallest keys, with or without their values
     - ``topk_max_keys``, ``topk_min_keys``, ``topk_max_pairs``,
       ``topk_min_pairs``

The :doc:`Python </tile/python/api>` and :doc:`C++ </tile/cpp/api>` references
list every argument of every function.

.. toctree::
   :hidden:

   scan
