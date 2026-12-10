.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _cuda-coop-tile:

``cuda.coop.tile``: CUB Primitives for Tile Kernels
===================================================

``cuda.coop.tile`` brings CUB's block primitives to Tile kernels, in Python
with `cuTile <https://docs.nvidia.com/cuda/cutile-python/>`__ and in CUDA
C++. A kernel loads a tile of an array, calls a primitive to scan, reduce,
sort, select or rearrange it, and stores the tile that comes back. The
compiler chooses the threads that run the kernel and the scratch space each
call needs.

This kernel turns counts into starting offsets, 256 counts at a time:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/block_scan.py
         :language: python
         :start-at: import cuda.tile as ct
         :end-at: ct.store(offsets

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/block_scan.cu
         :language: cpp
         :start-at: namespace ct
         :end-before: bool check
         :prepend: #include <cuda/coop/tile.cuh>

Counts that begin ``0, 1, 2, 3`` give offsets that begin ``0, 0, 1, 3``. Each
block sums its own tile, so the offsets of the next tile start again from
zero.

The :doc:`Python guide <python/index>` and the :doc:`C++ guide <cpp/index>`
show the whole program and explain each line. :doc:`Concepts <concepts>`
introduces the ideas behind every kernel.

Requirements
------------

* CUDA Toolkit 13.5.
* For Python: Python 3.11 through 3.15, with ``cuda-tile`` 1.8.0 and
  ``cuda-tile-preview`` 1.8.0.
* For C++: the toolkit's ``nvcc``, and CMake 3.25.2 or later to build against
  the installed package.

Building either frontend from source uses the bundled Tile/SIMT interoperation
sources and requires the CUDA 13.5 ``cuda-tile-translate`` executable. See the
:doc:`Python <python/installation>` and :doc:`C++ <cpp/installation>`
installation pages.

Documentation
-------------

.. toctree::
   :maxdepth: 1

   python/index
   cpp/index
   concepts
   primitives/index
   composition
   examples
   faq
   glossary
   configuration
   development
