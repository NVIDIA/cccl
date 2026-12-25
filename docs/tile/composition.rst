.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-composition:

Composing primitives
====================

A kernel has one :ref:`thread count <tile-concepts-workers>`, and every call
in it has to accept that count. This kernel scans a tile of 64 values and a
tile of 512 values. Its worker hint gives it 64 threads, which both scans
accept:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/worker_hint.py
         :language: python
         :start-after: # tile-compose-hint-begin
         :end-before: # tile-compose-hint-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/guide/worker_hint.cu
         :language: cpp
         :start-after: // tile-compose-hint-begin
         :end-before: // tile-compose-hint-end
         :force:

* A worker hint sets the thread count in worker warps of 32 threads. The
  ``2`` in this kernel gives it 64. With CUDA 13.5 a kernel with no hint has
  128.
* A scan takes a tile whose length is a multiple of the thread count. 512 is
  a multiple of 128 and 64 is not, so this kernel needs the hint. Both
  lengths are multiples of 64.
  :ref:`A shorter tile <tile-scan-shorter-tile>` on the Scan page is the
  same case with one call.
* A hint is 1, 2, 4, 8, 16 or 32. For any other value Python raises
  ``ValueError`` when the decorator runs, and ``nvcc`` warns, ignores the
  hint and leaves the kernel at 128 threads.
* In C++ the attribute stands directly before ``__tile_global__``, and its
  first argument has to be ``0``. With another value there, such as ``120``,
  ``nvcc`` warns that it does not recognize the architecture value and
  ignores the hint.
* The hint decides how the work is divided, so the last bits of a
  floating-point scan and the order of a TopK selection can change with it.

The thread counts each call accepts
-----------------------------------

The thread counts a call accepts depend on its family:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Calls
     - Thread counts
   * - Reductions and adjacent differences
     - Any
   * - Scans, TopK, discontinuity flags, merge sorts, radix sorts and ranks,
       ``shuffle_up`` and ``shuffle_down``
     - Those that divide the tile length
   * - Histograms
     - Those that divide the tile length and the number of bins
   * - Run-length decodes
     - Those that divide the length of the tile of runs and of the decoded
       tile
   * - Exchanges
     - The one the call names
   * - ``shuffle_offset`` and ``shuffle_rotate``
     - The tile length

A merge sort of 32 keys and a radix rank of 32 or 64 keys accept any
thread count. A keys-only merge sort of 64 or 128 keys also accepts any
thread count with the CUB warp shuffle sort header. A TopK of 32 keys
accepts any thread count with the CUB warp bitonic TopK header.

When the kernel's count does not fit one of its calls, the kernel does not
compile. In Python ``ct.launch`` raises ``CompilerExecutionError``, and in
C++ ``nvcc`` stops with an error. Both say ``failed to compile Tile IR
program``, and neither names the call or the count, so check each call
against the table. :ref:`Configuration <tile-configuration-tracing>` shows
how to record a trace, which lists the thread counts each call can be
compiled for.

A kernel for each thread count
------------------------------

An exchange names its thread count in the call, and the kernel's count has
to equal it, so two exchanges that name different counts cannot share a
kernel. A Python function and a C++ template make one kernel for each count
and derive its hint from the count:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/worker_hint.py
         :language: python
         :start-after: # tile-compose-threads-begin
         :end-before: # tile-compose-threads-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/guide/worker_hint.cu
         :language: cpp
         :start-after: // tile-compose-threads-begin
         :end-before: // tile-compose-threads-end
         :force:

* ``regroup_kernel(64)`` in Python and ``regroup_kernel<64>`` in C++ are
  kernels of 64 threads, and with 256 they are kernels of 256.
* In a C++ template the attribute follows ``template <...>``, and its value
  can be computed from the template parameters.
* When ``source`` holds 0 to 511, ``blocked`` begins ``0, 64, 128`` for 64
  threads and ``0, 256, 1`` for 256, and ``restored`` holds ``source``
  again. :doc:`Exchange and shuffle </tile/primitives/exchange_shuffle>`
  says where each value goes.

:download:`worker_hint.py <../../python/cuda_coop_tile/examples/worker_hint.py>`
and :download:`worker_hint.cu <../../tile/cpp/examples/guide/worker_hint.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels above and checks their results.

Algorithms
----------

A scan has the algorithms ``raking``, ``raking_memoize`` and ``warp_scans``,
and a reduction has ``warp_reductions``, ``raking`` and
``raking_commutative_only``. The first of each is the default, and these
four calls name the others. Python takes the name as ``algorithm``, and C++
takes a policy as the last argument. ``first`` is an integer the kernel
receives as an argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/algorithms.py
         :language: python
         :start-after: # tile-compose-algorithms-begin
         :end-before: # tile-compose-algorithms-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/guide/algorithms.cu
         :language: cpp
         :start-after: // tile-compose-algorithms-begin
         :end-before: // tile-compose-algorithms-end
         :dedent: 2

* The result keeps its shape and element type, and the call accepts the
  same thread counts. An integer result is the same with every algorithm.
* A floating-point result can differ in its last bits between ``warp_scans``
  and the two raking scans, and between the default sum and a raking one.
* The default reduction computes each result on 32 of the kernel's threads,
  and the two raking ones use all of them. With CUDA 13.5,
  :ref:`row reductions in C++ <tile-multirow-reduction-workaround>` need a
  raking one.

Where more than one algorithm fits, time the whole kernel with each.

:download:`algorithms.py <../../python/cuda_coop_tile/examples/algorithms.py>`
and :download:`algorithms.cu <../../tile/cpp/examples/guide/algorithms.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each makes these four calls and the same four with the
default algorithms, and checks that the results are equal.

.. _tile-python-mma-topk:

A matrix product and a TopK
---------------------------

:download:`mma_topk.py <../../python/cuda_coop_tile/examples/mma_topk.py>`
finds the eight largest scores in each row of a matrix product with 512
columns, and the column of each, without storing the product. It is a Python
program with no C++ twin. Each block computes 16 rows by 128 columns of the
product with ``ct.mma``, cuTile's matrix multiply-accumulate, and keeps
eight candidates from each row:

.. literalinclude:: ../../python/cuda_coop_tile/examples/mma_topk.py
   :language: python
   :start-at:     global_columns =
   :end-before:         global_row =
   :dedent: 4

* ``ct.extract`` and ``ct.reshape`` turn one row of ``accumulator`` into the
  one-dimensional tile that :py:func:`~cuda.coop.tile.topk_max_pairs` takes.
* ``tile_n`` is ``ct.bid(1)``, the block's tile coordinate along the
  columns, so ``global_columns`` gives each score its column in the whole
  matrix. ``M_TILE``, ``N_TILE`` and ``TOPK`` are 16, 128 and 8.
* The first eight positions of each result hold the selection, in no
  particular order, and the kernel stores those.

A row spans four of these tiles of 128 columns, which leaves 32 candidates
for it. A second kernel selects the final eight:

.. literalinclude:: ../../python/cuda_coop_tile/examples/mma_topk.py
   :language: python
   :start-at: candidate_scores = ct.reshape(
   :end-at:     final_columns = ct.extract
   :dedent: 4

* Each of a row's best eight scores is among the best eight of its own
  tile, so all of them are among the 32 candidates.
* With the 128 threads a kernel has with no hint, a TopK takes a tile whose
  length is a multiple of 128, so the second kernel loads its 32 candidates
  into a tile of 128 with zero padding.
* ``valid_items=partial_scores.shape[1]`` keeps the 96 padded positions out
  of the selection, where a zero would beat every negative score.

After :doc:`Installation <python/installation>`, run it with PyTorch on a
GPU:

.. code-block:: console

   $ python mma_topk.py
   Checked 8 scores and column indices for each of 16 rows.

The program gives each row 512 distinct negative scores with the best eight
spread over all four tiles, and compares the scores and columns it gets with
``torch.topk`` of the whole product, in any order. The
:doc:`TopK page </tile/primitives/topk>` says which positions of a result are
defined and what happens to equal scores.

Calls from another library
--------------------------

A kernel can also call the primitives of another library written for Tile
kernels. This package does not test such a kernel. The kernel still has one
thread count, so the combination can fail to compile although each library
compiles in a kernel of its own. The count that an exchange names applies to
the other library's calls as well.

Every argument and rule is in the :doc:`Python </tile/python/api>` and
:doc:`C++ </tile/cpp/api>` references, and the
:doc:`primitives table </tile/primitives/index>` leads to each family.
