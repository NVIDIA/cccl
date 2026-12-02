.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Glossary
========

These are the words the Tile pages use for the parts of a kernel.
:doc:`Concepts </tile/concepts>` introduces most of them with an example and
a picture.

.. glossary::
   :sorted:

   block
      One of the copies of a kernel that a launch starts. ``ct.bid(0)`` in
      Python or ``ct::bid().x`` in C++ is the index of the block that is
      running, which the kernel uses to pick its tile.

   exchange
      A call that regroups a tile for the threads of the kernel, so the call
      states the kernel's thread count. With 256 values and 128 threads each
      thread owns two values, and on a tile that counts from 0 to 255 the
      result of ``exchange_striped_to_blocked`` begins ``0, 128, 1, 129``.
      ``exchange_blocked_to_striped`` puts the values back.

   extent
      The length of a tile along one axis, a power of two that is fixed when
      the kernel is compiled. The extents of a tile make up its shape.

   key-value pair
      A key and the value that travels with it. The functions whose names
      end in ``_pairs`` take a tile of keys and a tile of values of the same
      shape, and each value ends up at the position of its key.

   one-element tile
      A one-dimensional tile with one element: shape ``(1,)`` in Python and
      ``ct::shape<1>`` in C++. ``coop::sum<0>`` returns one for a
      one-dimensional tile, and a scan takes one as the value to start from
      in both languages. Python TopK rejects one for ``k``.

   option
      A choice that picks what a call does and is fixed when the kernel is
      compiled: the operation of a scan, the number of bins of a histogram,
      the thread count of an exchange.

   partial tile
      The last tile of an array when the array fills only part of it. The
      guides call it a partly filled tile. It is loaded with padding and
      takes a block of its own, as in the
      :ref:`Python <tile-python-partial-tile>` and
      :ref:`C++ <tile-cpp-partial-tile>` guides.

   partition
      An array divided into tiles of one shape, which a kernel loads and
      stores by tile coordinate. In C++ it is a ``ct::partition_view``, and
      in Python ``ct.load`` takes the shape and the coordinate.

   policy
      A C++ type, passed as the last argument of a call, whose template
      arguments select options.
      ``coop::scan_policy<coop::scan_algorithm::warp_scans>{}`` picks the
      algorithm of a scan, and ``coop::exchange_policy<128>{}`` the thread
      count of an exchange.

   primitive
      One call in a kernel that takes tiles and returns new ones. The
      :doc:`primitives table </tile/primitives/index>` lists the nine
      families.

   rank-zero tile
      A tile of shape ``()``, which holds one value. A Python reduction of a
      whole tile returns one, and Python TopK takes one for ``k``.

   run
      A stretch of equal values that follow one another. Run-length decode
      takes each run as a value and a length, in the tiles ``run_values``
      and ``run_lengths``.

   runtime value
      A value that a call computes with and that can be set at each launch:
      the value a scan starts from, or the number of keys a TopK selects.
      The kernel receives it as an argument or computes it.

   scratch space
      Temporary storage that a primitive needs while it runs. The compiler
      provides it, and a kernel declares none.

   selection
      The keys that a TopK selects, held in the first
      ``min(k, valid_items)`` positions of its result in no particular
      order. The other positions of the result are undefined.

   thread count
      The number of threads that run each block of a kernel, 128 with CUDA
      13.5 unless the kernel carries a worker hint. Every call in the kernel
      has to accept that number.

   tile
      One block's piece of an array, or the result of a primitive: a
      ``cuda.tile.Tile`` in Python and a ``cuda::tiles::tile`` in C++. Its
      shape and element type are fixed when the kernel is compiled.

   tile coordinate
      The index of a tile in its array, counted in tiles. With tiles of 256
      values, coordinate 1 is elements 256 to 511.

   TileLib
      The file ``cuda_coop_tile.tilelib`` that holds the primitives. Python
      and C++ kernels are compiled with the same file, and
      :ref:`Configuration <tile-configuration-tilelib>` says how to choose
      another.

   valid items
      The number of positions at the start of a tile that hold data, which a
      merge sort and a TopK take as ``valid_items``. Only the keys in those
      positions take part.

   worker hint
      A setting on a kernel that gives its thread count as a number of
      worker warps: 1, 2, 4, 8, 16 or 32.
      ``@ct.kernel(num_worker_warps=2)`` in Python and
      ``[[cutile::hint(0, num_worker_warps_per_cta = 2)]]`` in C++ give a
      kernel 64 threads.

   worker warp
      A group of 32 threads that run a kernel. A worker hint counts in
      worker warps.

The :ref:`developer guide <tile-development-vocabulary>` defines the words
of the implementation.
