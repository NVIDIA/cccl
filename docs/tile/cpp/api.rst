.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

C++ API reference
=================

Include ``<cuda/coop/tile.cuh>`` to call these functions in a
``__tile_global__`` kernel. The :doc:`C++ guide <index>`
shows how to compile and launch one.

The :doc:`primitives table </tile/primitives/index>` lists the nine families
and what each returns.

Trying the examples
-------------------

The examples work on tiles returned by ``partition_view::load``. To try a
call, start with :download:`block_scan.cu <../../../tile/cpp/examples/block_scan.cu>`
and its :download:`CMakeLists.txt <../../../tile/cpp/examples/CMakeLists.txt>`.
The :doc:`C++ guide <index>` gives the build and run commands.
In that kernel ``values`` is the loaded tile and ``input`` is its partition
view. The family examples use their own names for their tiles.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Variable
     - Contents in the family examples
   * - ``input``
     - 256 integers for neighbor comparisons.
   * - ``keys``, ``values``
     - 256 integer keys and 256 associated integer values for sorting or selection.
   * - ``samples``
     - 256 unsigned bytes for the histogram.

To try the inclusive sum, change the call in the downloaded kernel to
``coop::inclusive_sum(values)``. In ``offsets_match``, move
``expected += counts[i]`` above the comparison with ``offsets[i]``. Rebuild
and run. The program prints
``PASS: offsets begin 0 1 3 6 and 256 513 771 1030``.

For a primitive with two inputs, load each tile from its own partition view.
Store each result through a view of its own shape and element type, and check
its defined positions against the same calculation on the host.
:download:`A complete scan and reduction program
<../../../tile/cpp/test/support/tile_cpp_scan_reduce.cu>` shows three
results stored and checked separately.

.. _tile-cpp-conventions:

C++ conventions
---------------

In the declarations, ``ct`` names ``cuda::tiles`` and ``cte`` names
``cuda::tiles::experimental``. Each entry shows one declaration from the
public header and lists the other ways to call the function. The
:download:`header <../../../tile/cpp/include/cuda/coop/tile.cuh>` has every
overload.

A primitive takes its tiles by value and returns a new tile, or a pair of
tiles. The element type
``T`` is a signed or unsigned 8-, 16-, 32- or 64-bit integer, ``__half``,
``__nv_bfloat16``, ``float`` or ``double``. ``bool`` and class types are
rejected when the kernel is compiled. A call that takes keys and values
takes two tiles of the same extent.

Every ``ct::tile`` has extents that are powers of two. The reductions take
tiles of rank one or more. Every other primitive takes a one-dimensional
tile whose extent ``N`` is a multiple of 32, and each entry gives the extents
it takes.

Most calls end with a policy, a type whose template arguments select
options that are fixed when the kernel is compiled. Each family's section
documents its policy. A call that returns two tiles returns a
``cte::multi_outputs``, which a structured binding takes apart.

A kernel has one thread count, and every call in it must accept that count.
Each entry says what it needs. :ref:`Workers <tile-concepts-workers>` on
the Concepts page introduces it.

.. cpp:namespace:: cuda::coop::tile

Scan and reduction
------------------

.. _tile-cpp-scan-declarations:
.. _tile-cpp-scan:

Scans
~~~~~

A scan gives each position of a tile the running result of the positions
before it. The :doc:`Scan page </tile/primitives/scan>` shows one in an
explorer and in a tested kernel. ``scan`` takes every choice as an argument,
and the four other functions make some of the choices for you:

.. list-table::
   :header-rows: 1
   :widths: 22 22 28 28

   * - Function
     - Mode
     - Operation
     - Starts from
   * - ``scan``
     - ``Mode``, exclusive by default
     - A function object, addition by default
     - As ``exclusive_scan`` or ``inclusive_scan``, by ``Mode``
   * - ``exclusive_scan``
     - Exclusive
     - A function object, addition by default
     - A starting value, zero by default for addition
   * - ``inclusive_scan``
     - Inclusive
     - A function object, addition by default
     - The first value, or a starting value
   * - ``exclusive_sum``
     - Exclusive
     - Addition
     - Zero, or a starting value
   * - ``inclusive_sum``
     - Inclusive
     - Addition
     - The first value, or a starting value

These four calls scan one tile of 256 counts. ``first_offset`` is an ``int``
the kernel receives as an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/scan.cu
   :language: cpp
   :start-after: tile-scan-calls-begin
   :end-before: tile-scan-calls-end
   :dedent: 2

.. cpp:function:: template <scan_mode Mode = scan_mode::exclusive, typename T, size_t N, scan_algorithm Algorithm = scan_algorithm::raking> ct::tile<T, ct::shape<N>> scan(ct::tile<T, ct::shape<N>> input, scan_policy<Algorithm> policy = {}) noexcept

   Give each position the running result of the positions before it.

   Exclusive mode leaves a position's own value out of its result, and
   inclusive mode includes it. ``Mode`` is the first template argument:
   ``scan(input)`` is exclusive and ``scan<scan_mode::inclusive>(input)`` is
   inclusive.

   .. list-table::
      :header-rows: 1
      :widths: 46 54

      * - Call
        - What it computes
      * - ``scan<Mode>(input)``
        - Sums. An exclusive sum starts from zero.
      * - ``scan<Mode>(input, operation)``
        - The operation named by a function object. In exclusive mode only
          ``cuda::std::plus`` can be used without a starting value.
      * - ``scan<Mode>(input, operation, value)``
        - The operation, starting from ``value``. In exclusive mode ``value``
          is the result at position 0. In inclusive mode it is combined with
          the first value.
      * - ``scan<Mode>(input, value)``
        - Sums that start from ``value``.

   Every form takes a ``scan_policy`` as its last argument.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is a multiple
   of the kernel's thread count, the number of threads that run each block.
   With CUDA 13.5 that count is 128 unless the kernel carries a worker hint:
   ``[[cutile::hint(0, num_worker_warps_per_cta=W)]]`` before the kernel
   gives it ``W`` warps of 32 threads. So a tile of 256 values needs no hint,
   a tile of 64 needs a hint of 2 or 1, and a tile of 32 needs a hint of 1.
   :ref:`A shorter tile <tile-scan-shorter-tile>` on the Scan page shows such
   a kernel, and :doc:`advanced` explains the hint's first argument.

   **operation** is an object of ``cuda::std::plus``,
   ``cuda::std::multiplies``, ``cuda::minimum``, ``cuda::maximum``,
   ``cuda::std::bit_and``, ``cuda::std::bit_or`` or ``cuda::std::bit_xor``,
   written either as ``cuda::maximum<>{}`` or with the element type, as
   ``cuda::maximum<T>{}``. Its type selects the operation, and the object is
   never called. The three bitwise operations need an integer element type.

   **value** is a scalar that converts to ``T``, or a
   ``ct::tile<T, ct::shape<1>>``. A scalar is converted as C++ converts any
   argument, so ``2.9`` starts a scan of ``int`` from 2. It can be computed
   while the kernel runs.

   The result has the element type and extent of ``input``, and every
   position is defined. Each call starts again from its own starting value,
   so the scans of two tiles are independent.

   Results are computed in ``T``, with no wider type along the way, so
   choose an element type wide enough for the largest result. On a
   floating-point tile the last bits of a result can differ from a
   sequential loop, between ``warp_scans`` and the two raking algorithms,
   and between kernels with different numbers of worker warps.

   A tile whose extent is not a multiple of 32 stops at a ``static_assert``
   that says ``scan expects a positive tile size divisible by 32``. A
   multiple of 32 that is not a multiple of the kernel's thread count stops
   ``nvcc`` with ``error: failed to compile Tile IR program``, and that
   message does not name the call.

   .. seealso::

      :cpp:class:`cub::BlockScan`
         The CUB class behind the call.

.. cpp:function:: template <typename T, size_t N, scan_algorithm Algorithm = scan_algorithm::raking> ct::tile<T, ct::shape<N>> exclusive_scan(ct::tile<T, ct::shape<N>> input, scan_policy<Algorithm> policy = {}) noexcept

   Combine the values before each position of a tile, starting from a
   value.

   Position 0 holds the starting value. Position ``i`` combines it with the
   values at positions 0 to ``i - 1``. The same as ``scan`` in exclusive
   mode, with the same rules for each argument.

   .. list-table::
      :header-rows: 1
      :widths: 46 54

      * - Call
        - What it computes
      * - ``exclusive_scan(input)``
        - Sums that start from zero.
      * - ``exclusive_scan(input, value)``
        - Sums that start from ``value``.
      * - ``exclusive_scan(input, cuda::std::plus<>{})``
        - Sums that start from zero.
      * - ``exclusive_scan(input, operation, value)``
        - The operation, starting from ``value``.

   Every form takes a ``scan_policy`` as its last argument.

.. cpp:function:: template <typename T, size_t N, scan_algorithm Algorithm = scan_algorithm::raking> ct::tile<T, ct::shape<N>> inclusive_scan(ct::tile<T, ct::shape<N>> input, scan_policy<Algorithm> policy = {}) noexcept

   Combine each value of a tile with the values before it.

   Position ``i`` combines the values at positions 0 to ``i``, after the
   starting value when one is given. The same as ``scan`` in inclusive mode, with
   the same rules for each argument.

   .. list-table::
      :header-rows: 1
      :widths: 46 54

      * - Call
        - What it computes
      * - ``inclusive_scan(input)``
        - Sums.
      * - ``inclusive_scan(input, value)``
        - Sums, with ``value`` added to each.
      * - ``inclusive_scan(input, operation)``
        - The operation.
      * - ``inclusive_scan(input, operation, value)``
        - The operation, with ``value`` combined in before the first value.

   Every form takes a ``scan_policy`` as its last argument.

.. cpp:function:: template <typename T, size_t N, scan_algorithm Algorithm = scan_algorithm::raking> ct::tile<T, ct::shape<N>> exclusive_sum(ct::tile<T, ct::shape<N>> input, scan_policy<Algorithm> = {}) noexcept

   Sum the values before each position of a tile.

   Position 0 holds zero. Position ``i`` holds the sum of the values at
   positions 0 to ``i - 1``. ``exclusive_sum(input, value)`` starts from
   ``value``. Both forms take a ``scan_policy`` as their last argument.
   The rules for each argument are those of ``scan``.

.. cpp:function:: template <typename T, size_t N, scan_algorithm Algorithm = scan_algorithm::raking> ct::tile<T, ct::shape<N>> inclusive_sum(ct::tile<T, ct::shape<N>> input, scan_policy<Algorithm> = {}) noexcept

   Sum each value of a tile with the values before it.

   Position ``i`` holds the sum of the values at positions 0 to ``i``.
   ``inclusive_sum(input, value)`` adds ``value`` to each sum. Both forms
   take a ``scan_policy`` as their last argument. The rules for each
   argument are those of ``scan``.

.. cpp:enum-class:: scan_mode

   .. cpp:enumerator:: exclusive

      A position's own value is left out of its result.

   .. cpp:enumerator:: inclusive

      A position's own value is part of its result.

.. cpp:enum-class:: scan_algorithm

   The three algorithms of ``cub::BlockScan``.

   .. cpp:enumerator:: raking

      The default.

   .. cpp:enumerator:: raking_memoize

      ``raking`` with fewer shared-memory reads and more registers.

   .. cpp:enumerator:: warp_scans

      A scan inside each warp, then across the warps.

.. cpp:struct:: template<scan_algorithm Algorithm = scan_algorithm::raking> scan_policy

   Selects the algorithm of a scan. Pass one as the last argument:
   ``exclusive_sum(input, scan_policy<scan_algorithm::warp_scans>{})``.

.. _tile-cpp-reduce-declarations:
.. _tile-cpp-reduce:

Reductions
~~~~~~~~~~

A reduction combines the values of a tile into one result, or into one result
for each row. The :doc:`Reduce page </tile/primitives/reduce>` shows one in
an explorer and in a tested kernel. ``sum`` adds, and ``reduce`` takes the
operation as an argument.

These four calls reduce a tile of 256 values and an 8 by 128 matrix:

.. literalinclude:: ../../../tile/cpp/examples/primitives/reduce.cu
   :language: cpp
   :start-after: tile-reduce-calls-begin
   :end-before: tile-reduce-calls-end
   :dedent: 2

.. cpp:function:: template <size_t Axis, typename T, typename Shape, reduce_algorithm Algorithm = reduce_algorithm::warp_reductions> ct::reduction_result_t<ct::tile<T, Shape>, Axis> reduce(ct::tile<T, Shape> input, reduce_policy<Algorithm> policy = {}) noexcept

   Combine the values of a tile along one axis, or the whole of a
   one-dimensional tile.

   .. list-table::
      :header-rows: 1
      :widths: 42 58

      * - Call
        - What it returns
      * - ``reduce<Axis>(input, operation)``
        - One result for each position of the other axes. The result keeps
          axis ``Axis`` with extent one: for a ``ct::shape<8, 128>`` tile,
          ``reduce<1>`` returns ``ct::shape<8, 1>`` and ``reduce<0>`` returns
          ``ct::shape<1, 128>``.
      * - ``reduce(input, operation)``
        - For a one-dimensional tile, the result of the whole tile at every
          position of a tile with the shape of ``input``.
      * - ``reduce<Axis>(input)``, ``reduce(input)``
        - Sums: the same as ``sum``.

   Every form takes a ``reduce_policy`` as its last argument.

   **input** is a tile of rank one or more in the forms with an axis, and a
   one-dimensional tile in the forms without. Its size is independent of
   the kernel's thread count.

   **Axis** is the first template argument, from 0 to one less than the rank
   of ``input``. A call reduces one axis. Reduce a result again to reduce
   another: with the ``matrix`` and ``raking`` of the calls above,
   ``sum<0>(sum<1>(matrix, raking))`` has ``ct::shape<1, 1>``.

   **operation** is an object of ``cuda::std::plus``,
   ``cuda::std::multiplies``, ``cuda::minimum``, ``cuda::maximum``,
   ``cuda::std::bit_and``, ``cuda::std::bit_or`` or ``cuda::std::bit_xor``,
   written either as ``cuda::minimum<>{}`` or with the element type, as
   ``cuda::minimum<T>{}``. Its type selects the operation, and the object is
   never called. The three bitwise operations need an integer element type.

   The result has the element type of ``input``, and every position is
   defined. A result with an extent of one combines with the tile it came
   from, so ``matrix - reduce<1>(matrix, cuda::minimum<>{}, raking)``
   subtracts each row's minimum from that row.

   Results are computed in ``T``, with no wider type along the way, so
   choose an element type wide enough for the largest result. On a
   floating-point tile the last bits of a sum or a product can differ from a
   sequential loop, from ``ct::sum`` and between algorithms. A sum follows
   floating-point addition, so a NaN in the tile gives NaN. A minimum or
   maximum compares two values at a time and keeps the first when neither is
   smaller. The result for a tile that holds a NaN, or both ``+0.0`` and
   ``-0.0``, therefore depends on where those values are.

   With CUDA 13.5.37 on SM120, ``sum<1>`` of a tile with eight rows of 64,
   128 or 256 values, called with the default policy in a kernel with no
   worker hint, stores outside the kernel's shared memory. Compute Sanitizer
   reports the stores, and the sums were correct in every run. No store was
   reported with ``reduce_policy<reduce_algorithm::raking>``, for tiles of
   2, 4 or 16 rows, or for the 8 by 128 tile with a worker hint of 1 or 8.
   Pass the raking policy to a call that reduces the rows of a matrix.

   A tile of ``bool``, and an operation other than the seven above, match no
   overload, and the compiler reports ``no matching function``.

   .. seealso::

      :cpp:class:`cub::WarpReduce`
         The CUB class behind the default policy.

      :cpp:class:`cub::WarpReduceBatched`
         The CUB class behind the default policy for the ``double`` tiles
         that ``warp_reductions`` names.

      :cpp:class:`cub::BlockReduce`
         The CUB class behind the two raking policies.

.. cpp:function:: template <size_t Axis, typename T, typename Shape, reduce_algorithm Algorithm = reduce_algorithm::warp_reductions> ct::reduction_result_t<ct::tile<T, Shape>, Axis> sum(ct::tile<T, Shape> input, reduce_policy<Algorithm> = {}) noexcept

   Sum the values of a tile along one axis, or the whole of a
   one-dimensional tile.

   ``sum<Axis>(input)`` returns one sum for each position of the other axes
   and keeps axis ``Axis`` with extent one. ``sum(input)`` takes a
   one-dimensional tile and returns its sum at every position of a tile with
   the shape of ``input``. Both forms take a ``reduce_policy`` as their last
   argument. The rules for each argument are those of ``reduce``.

.. cpp:enum-class:: reduce_algorithm

   .. cpp:enumerator:: warp_reductions

      The default. Each result is computed on one warp with
      ``cub::WarpReduce``. For ``double``, an even number of results of 2,
      4, 8 or 16 values each is computed in pairs with
      ``cub::WarpReduceBatched``.

   .. cpp:enumerator:: raking

      ``cub::BlockReduce`` on all the threads of the kernel.

   .. cpp:enumerator:: raking_commutative_only

      The variant of ``raking`` that CUB offers for commutative operations.

.. cpp:struct:: template<reduce_algorithm Algorithm = reduce_algorithm::warp_reductions> reduce_policy

   Selects the algorithm of a reduction. Pass one as the last argument:
   ``sum<1>(matrix, reduce_policy<reduce_algorithm::raking>{})``.

Movement and neighbors
----------------------

.. _tile-cpp-exchange-shuffle-declarations:
.. _tile-cpp-exchange-shuffle:

Exchange and shuffle
~~~~~~~~~~~~~~~~~~~~

An exchange regroups the values of a tile, and a shuffle shifts or rotates
them. The
:doc:`Exchange and shuffle page </tile/primitives/exchange_shuffle>` shows
each in an explorer and in tested kernels. ``exchange_striped_to_blocked``
has the rules of both exchanges, ``shuffle_up`` those of a shift by one
position, and ``shuffle_offset`` those of a ``distance``.

These two calls regroup a tile of 256 values in a kernel with no worker
hint:

.. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
   :language: cpp
   :start-at: const auto blocked = coop::exchange_striped_to_blocked(values, coop::exchange_policy<128>
   :end-at: const auto striped
   :dedent: 2

These four shift a tile of 128 values. ``distance`` is an ``int`` the kernel
receives as an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
   :language: cpp
   :start-after: tile-exchange_shuffle-calls-begin
   :end-before: tile-exchange_shuffle-calls-end
   :dedent: 2

.. cpp:function:: template <typename T, size_t N, size_t BlockThreads> ct::tile<T, ct::shape<N>> exchange_striped_to_blocked(ct::tile<T, ct::shape<N>> input, exchange_policy<BlockThreads> = {}) noexcept

   Regroup a tile so values ``BlockThreads`` apart become neighbors.

   With ``B = BlockThreads`` the result holds ``B`` groups of ``N / B``
   values. Group ``t`` holds the values from positions ``t``, ``t + B``,
   ``t + 2 * B`` and so on. On a tile that holds 0 to 255,
   ``exchange_policy<128>{}`` gives ``0, 128, 1, 129`` and so on.
   ``exchange_blocked_to_striped`` does the opposite.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is a multiple
   of ``B``. With ``exchange_policy<128>{}`` a tile of 8192 ``long long``
   values compiles, and a tile of 16384 does not.

   The policy carries ``B``, the kernel's thread count: the number of
   threads that run each block. With CUDA 13.5 that count is 128 unless the
   kernel carries a worker hint:
   ``[[cutile::hint(0, num_worker_warps_per_cta = W)]]`` before the kernel
   makes it ``32 * W``. Write the policy after the tile, as
   ``exchange_policy<128>{}``. The parameter's default cannot supply ``B``,
   so ``exchange_striped_to_blocked(input)`` matches no function.

   The result has the shape and element type of ``input``. With
   ``I = N / B``, position ``t * I + j`` holds ``input[j * B + t]`` for
   ``t`` from 0 to ``B - 1`` and ``j`` from 0 to ``I - 1``. Every position
   is defined, each value appears once, and ``input`` keeps its values.

   ``B`` changes the result. On the same 256 values,
   ``exchange_policy<64>{}`` in a kernel with a hint of 2 gives
   ``0, 64, 128, 192, 1, 65`` and so on. When ``B`` is ``N``, the result
   holds the values in their own order.

   A ``B`` that does not divide ``N`` fails a ``static_assert``:
   ``cuda::coop::tile Exchange tile extent must be divisible by the
   requested block_threads``. A ``B`` that divides ``N`` and is not the
   kernel's thread count stops ``nvcc`` with ``error: failed to compile
   Tile IR program``, and so does a tile that is too long. That message
   does not name the call.

   .. seealso::

      :cpp:class:`cub::BlockExchange`
         The CUB class behind the call.

.. cpp:function:: template <typename T, size_t N, size_t BlockThreads> ct::tile<T, ct::shape<N>> exchange_blocked_to_striped(ct::tile<T, ct::shape<N>> input, exchange_policy<BlockThreads> = {}) noexcept

   Regroup a tile so neighbors end up ``BlockThreads`` apart.

   The opposite of ``exchange_striped_to_blocked``: with the same policy
   each of the two undoes the other. On a tile that holds 0 to 255,
   ``exchange_policy<128>{}`` gives ``0, 2, 4, 6`` and so on, and position
   128 holds 1.

   With ``B = BlockThreads`` and ``I = N / B``, position ``j * B + t`` of
   the result holds ``input[t * I + j]`` for ``t`` from 0 to ``B - 1`` and
   ``j`` from 0 to ``I - 1``. The rules for each argument are those of
   ``exchange_striped_to_blocked``.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> shuffle_up(ct::tile<T, ct::shape<N>> input, shuffle_policy<> = {}) noexcept

   Give each position of a tile the value before it.

   Position 0 holds ``input[0]``, and position ``i`` holds
   ``input[i - 1]``. The last value of the tile is not in the result, and
   the first is in it twice.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is a multiple
   of the kernel's thread count, as for :ref:`a scan <tile-cpp-scan>`. With
   CUDA 13.5 a tile of 256 values needs no worker hint, a tile of 64 needs a
   hint of 2 or 1, and a tile of 32 needs a hint of 1.

   The call takes a ``shuffle_policy<>`` as its last argument, and the
   policy changes nothing. Leave it out or write ``shuffle_policy<>{}``.

   The result has the shape and element type of ``input``. Every position
   is defined, and ``input`` keeps its values. A call shifts the values of
   one tile. In a kernel that runs on several tiles, position 0 of each
   tile keeps its own value.

   A tile of fewer than 32 values fails a ``static_assert``:
   ``cuda::coop::tile Shuffle expects a positive tile size divisible by
   32``. A longer tile that is not a multiple of the kernel's thread count
   stops ``nvcc`` with ``error: failed to compile Tile IR program``, and
   that message does not name the call.

   .. seealso::

      :cpp:class:`cub::BlockShuffle`
         The CUB class behind the call.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> shuffle_down(ct::tile<T, ct::shape<N>> input, shuffle_policy<> = {}) noexcept

   Give each position of a tile the value after it.

   Position ``i`` holds ``input[i + 1]``, and the last position holds the
   last value. The first value of the tile is not in the result, and the
   last is in it twice. The rules for each argument are those of
   ``shuffle_up``.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> shuffle_offset(ct::tile<T, ct::shape<N>> input, int distance = 1, shuffle_policy<> = {}) noexcept

   Give each position of a tile the value ``distance`` positions after it.

   Position ``i`` holds ``input[i + distance]`` when
   ``0 <= i + distance < N``, and ``input[i]`` otherwise, so nothing wraps
   around. A negative ``distance`` takes the value that many positions
   before.

   .. list-table::
      :header-rows: 1
      :widths: 46 54

      * - Call
        - The distance
      * - ``shuffle_offset(input)``
        - 1, the default.
      * - ``shuffle_offset(input, distance)``
        - An ``int``, written in the source or computed while the kernel
          runs.
      * - ``shuffle_offset(input, one)``
        - The element of ``one``, a ``ct::tile<int, ct::shape<1>>``.

   The two forms with a distance take a ``shuffle_policy<>`` after it, and
   the policy changes nothing.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is the
   kernel's thread count. With CUDA 13.5 a tile of 128 values needs no
   worker hint, and a tile of 32, 64, 256, 512 or 1024 values needs a hint
   of ``N / 32``.

   **distance** is greater than ``-N`` and less than ``N``. With a
   ``distance`` the kernel receives as an argument, one compiled kernel
   shifts by a different distance at each launch.
   ``ct::reshape(ct::tile{d}, ct::shape<1>{})`` makes the one-element tile
   from an ``int`` ``d``.

   The compiler does not check the distance: ``shuffle_offset(input, 300)``
   on a tile of 128 values compiles. A distance outside its range stops the
   kernel with a trap. ``cudaDeviceSynchronize`` then returns
   ``unspecified launch failure``, and so does every later launch in the
   same process.

   A positive ``distance`` moves the values toward position 0 and a negative
   one toward the end. A distance of 0 returns the values in their own
   order. ``shuffle_offset(input, 1)`` gives the result of ``shuffle_down``
   and ``shuffle_offset(input, -1)`` that of ``shuffle_up``. Those two take
   more tile lengths.

   The result has the shape and element type of ``input``. Every position
   is defined, and ``input`` keeps its values.

   A tile of fewer than 32 or more than 1024 values fails a
   ``static_assert``:
   ``cuda::coop::tile shuffle_offset and shuffle_rotate require one item
   per thread and an extent that is a multiple of 32 in [32, 1024]``. A
   tile of 32 to 1024 values whose length is not the kernel's thread count
   stops ``nvcc`` with ``error: failed to compile Tile IR program``, and
   that message does not name the call.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> shuffle_rotate(ct::tile<T, ct::shape<N>> input, int distance = 1, shuffle_policy<> = {}) noexcept

   Rotate the values of a tile by ``distance`` positions.

   Position ``i`` holds ``input[(i + distance) % N]``. After the last
   position the count goes on from position 0, so every value stays in the
   result.

   **distance** is at least 0 and less than ``N``, and 1 when left out. The
   values move toward position 0, and no negative distance is in range. To
   move them ``r`` positions toward the end, pass ``N - r``.

   The call forms, the tile lengths and what a distance outside its range
   does are those of ``shuffle_offset``.

.. cpp:struct:: template<size_t BlockThreads> exchange_policy

   Carries the thread count of an exchange. Pass one after the tile:
   ``exchange_striped_to_blocked(values, exchange_policy<128>{})``.
   ``BlockThreads`` is a multiple of 32 from 32 to 1024. Any other number
   fails a ``static_assert``: ``cuda::coop::tile Exchange requires explicit
   block_threads that are a multiple of 32 in [32, 1024]``.

.. cpp:struct:: template<typename... Options> shuffle_policy

   An empty policy, written ``shuffle_policy<>``. It has no options, and a
   shuffle is the same with or without it.

.. _tile-cpp-adjacent-discontinuity-declarations:
.. _tile-cpp-adjacent-discontinuity:

Adjacent difference and discontinuity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An adjacent difference subtracts from each value of a tile the value before
or after it, and a discontinuity flag is 1 where a run of equal values begins
or ends. The
:doc:`Adjacent difference and discontinuity page </tile/primitives/adjacent_discontinuity>`
shows them in an explorer and in a tested kernel.
``adjacent_difference_subtract_left`` has the rules that the two differences
share, and ``discontinuity_flag_heads`` those of the three flag functions.

These three calls take one tile of 256 readings:

.. literalinclude:: ../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu
   :language: cpp
   :start-after: tile-adjacent_discontinuity-calls-begin
   :end-before: tile-adjacent_discontinuity-calls-end
   :dedent: 2

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> adjacent_difference_subtract_left(ct::tile<T, ct::shape<N>> input, adjacent_difference_policy<> = {}) noexcept

   Subtract from each value of a tile the value before it.

   Position 0 has no value before it and holds ``input[0]``. Position ``i``
   holds ``input[i] - input[i - 1]``.

   The call takes the tile and, optionally, an
   ``adjacent_difference_policy<>{}``, which changes nothing.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is a power of
   two from 32 up. The kernel's worker hint does not limit it: a tile of 32
   or 64 values compiles with no hint and with a hint of 4.

   The result has the element type and extent of ``input``, and every
   position holds a result. ``input`` keeps its values.

   The call sees one tile. Position 0 holds ``input[0]`` whatever the tile
   before it in the array holds.

   A difference is computed in ``T``, with no wider type along the way. An
   unsigned difference wraps around: with ``unsigned int``, ``3 - 5`` is
   4294967294. A signed difference that does not fit ``T`` has no defined
   value, so choose an element type wide enough for the largest difference.
   A floating-point difference is rounded to ``T``. It is NaN when either
   value is NaN, and for infinity minus infinity.

   The subtraction is fixed. No overload takes a function object or a value
   to subtract from position 0.

   A tile of fewer than 32 values fails a ``static_assert``:
   ``cuda::coop::tile Adjacent Difference expects a positive tile size
   divisible by 32``.

   .. seealso::

      :cpp:class:`cub::BlockAdjacentDifference`
         The CUB class whose ``SubtractLeft`` gives the same result.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> adjacent_difference_subtract_right(ct::tile<T, ct::shape<N>> input, adjacent_difference_policy<> = {}) noexcept

   Subtract from each value of a tile the value after it.

   Position ``i`` holds ``input[i] - input[i + 1]``. The last position has
   no value after it and holds its own value. The same as
   ``adjacent_difference_subtract_left`` with the value after each position
   in place of the value before it.

   The last position holds its own value whatever the next tile in the
   array holds. When a tile is loaded past the end of its array, the padding
   takes part like any value. The result at the last position that holds
   data is then its value minus the first padding value.

.. cpp:function:: template <typename T, size_t N> ct::tile<int, ct::shape<N>> discontinuity_flag_heads(ct::tile<T, ct::shape<N>> input, discontinuity_policy<> = {}) noexcept

   Flag where each run of equal values begins in a tile.

   A flag is 1 at position 0 and wherever a value differs from the value
   before it, and 0 elsewhere.

   The call takes the tile and, optionally, a ``discontinuity_policy<>{}``,
   which changes nothing.

   **input** is a one-dimensional tile of ``N`` values. ``N`` is a multiple
   of the kernel's thread count, as for :ref:`a scan <tile-cpp-scan>`. With
   CUDA 13.5 a tile of 256 values needs no worker hint, a tile of 64 needs a
   hint of 2 or 1, and a tile of 32 needs a hint of 1.

   The result is a ``ct::tile<int, ct::shape<N>>`` whatever ``T`` is. Every
   position holds 0 or 1, and ``input`` keeps its values.

   The call sees one tile. Position 0 is flagged whatever the tile before it
   in the array holds, so no run continues from one tile into the next.

   Two values are in one run when they compare equal. ``-0.0`` equals
   ``0.0``. A NaN equals no value, another NaN included, so each NaN is a
   run of its own.

   The sum of the flags is the number of runs in the tile, and
   ``inclusive_sum`` of the flags numbers the runs from 1.

   The comparison is fixed. No overload takes a function object or a value
   to compare position 0 with.

   A tile of fewer than 32 values fails a ``static_assert``:
   ``cuda::coop::tile Discontinuity expects a positive tile size divisible
   by 32``. A multiple of 32 that is not a multiple of the kernel's thread
   count stops ``nvcc`` with ``error: failed to compile Tile IR program``,
   and that message does not name the call.

   .. seealso::

      :cpp:class:`cub::BlockDiscontinuity`
         The CUB class behind the call.

.. cpp:function:: template <typename T, size_t N> ct::tile<int, ct::shape<N>> discontinuity_flag_tails(ct::tile<T, ct::shape<N>> input, discontinuity_policy<> = {}) noexcept

   Flag where each run of equal values ends in a tile.

   A flag is 1 at the last position and wherever a value differs from the
   value after it, and 0 elsewhere. The same as ``discontinuity_flag_heads``
   with the value after each position in place of the value before it.

   The last position is flagged whatever the next tile in the array holds.
   When a tile is loaded past the end of its array, the padding takes part
   like any value. The flag at the last position that holds data then
   compares the value there with the first padding value.

.. cpp:function:: template <typename T, size_t N> discontinuity_pair_result<N> discontinuity_flag_heads_and_tails(ct::tile<T, ct::shape<N>> input, discontinuity_policy<> = {}) noexcept

   Flag where each run of equal values begins and where it ends.

   One call returns the flags of ``discontinuity_flag_heads`` and those of
   ``discontinuity_flag_tails``, under the rules of
   ``discontinuity_flag_heads``.

   The result holds two tiles, the head flags and then the tail flags, and a
   structured binding names them:
   ``auto [heads, tails] = discontinuity_flag_heads_and_tails(input);``.
   Each holds what its own function returns for the same tile.

.. cpp:struct:: template<typename... Options> adjacent_difference_policy

   An empty policy, written ``adjacent_difference_policy<>``. It has no
   options, and a difference is the same with or without it. A policy
   written with a template argument does not compile.

.. cpp:struct:: template<typename... Options> discontinuity_policy

   An empty policy, written ``discontinuity_policy<>``. It has no options,
   and the flags are the same with or without it. A policy written with a
   template argument does not compile.

.. cpp:type:: template<size_t N> discontinuity_pair_result = cte::multi_outputs<ct::tile<int, ct::shape<N>>, ct::tile<int, ct::shape<N>>>

   What ``discontinuity_flag_heads_and_tails`` returns: the head flags, then
   the tail flags.

Histogram and decoding
----------------------

.. _tile-cpp-histogram-declarations:
.. _tile-cpp-histogram:

Histogram
~~~~~~~~~

A histogram counts how many samples of a tile hold each value. The
:doc:`Histogram page </tile/primitives/histogram>` shows one in an explorer
and in a tested kernel. ``histogram`` has the rules that the two functions
share.

The first two lines count a tile of 256 characters in 256 bins and return
equal tiles. The third counts two tiles in 128 bins and adds the results:

.. literalinclude:: ../../../tile/cpp/examples/primitives/histogram.cu
   :language: cpp
   :start-after: tile-histogram-calls-begin
   :end-before: tile-histogram-calls-end
   :dedent: 2

.. cpp:function:: template <size_t Bins = 256, typename T, size_t N> ct::tile<int, ct::shape<Bins>> histogram(ct::tile<T, ct::shape<N>> input, histogram_policy<> = {}) noexcept

   Count how many samples of a tile hold each value.

   Position ``b`` of the result is the number of samples equal to ``b``.
   The result has one position for each bin, so its extent is ``Bins``
   whatever ``N`` is.

   .. list-table::
      :header-rows: 1
      :widths: 46 54

      * - Call
        - What it returns
      * - ``histogram<Bins>(input)``
        - ``Bins`` counts.
      * - ``histogram(input)``
        - 256 counts.

   Both forms take a ``histogram_policy<>`` as their last argument, and the
   policy changes nothing. Leave it out or write ``histogram_policy<>{}``.

   **input** is a one-dimensional tile of ``N`` samples of type
   ``unsigned char``. Every position is a sample, and no argument leaves
   positions out. Each sample must be less than ``Bins``.

   **Bins** is the first template argument: 32, 64, 128 or 256.

   The result is a new tile of ``Bins`` counts of type ``int``. When every
   sample is less than ``Bins``, every position is defined: a value that no
   sample holds has a count of 0, and the counts add up to ``N``. ``input``
   keeps its values.

   With 256 bins every sample has a bin. With fewer, a sample of ``Bins``
   or more has no bin. Nothing checks the samples, and a kernel that passes
   such a sample has undefined behavior.

   Each call starts from zero and counts one tile. To count several tiles
   together, add their results, as the last line above does. In a partly
   filled tile the padding is counted too: ``load_masked`` fills the
   positions past the end of the array with zeros, and each of them adds
   one to bin 0.

   Both ``N`` and ``Bins`` are multiples of the kernel's thread count, the
   number of threads that run each block. With CUDA 13.5 that count is 128
   unless the kernel carries a worker hint:
   ``[[cutile::hint(0, num_worker_warps_per_cta=W)]]`` before the kernel
   gives it ``W`` warps of 32 threads.

   .. list-table::
      :header-rows: 1
      :widths: 22 18 32 28

      * - Worker hint
        - Threads
        - ``Bins``
        - Smallest ``N``
      * - None
        - 128
        - 128, 256
        - 128
      * - 1
        - 32
        - 32, 64, 128, 256
        - 32
      * - 2
        - 64
        - 64, 128, 256
        - 64
      * - 4
        - 128
        - 128, 256
        - 128
      * - 8
        - 256
        - 256
        - 256

   A kernel with a hint of 16 or 32 can hold no histogram. Every call in a
   kernel runs with the kernel's one thread count, so ``histogram<32>``
   beside ``histogram_256`` needs a hint of 1. A call whose ``N`` or
   ``Bins`` is not a multiple of the kernel's thread count stops ``nvcc``
   with ``error: failed to compile Tile IR program``, and that message does
   not name the call. :ref:`Fewer bins and shorter tiles <tile-histogram-fewer>`
   on the Histogram page shows a kernel with a hint.

   Another number of bins matches no declaration, and ``nvcc`` reports
   ``no instance of function template "cuda::coop::tile::histogram" matches
   the argument list``. Another element type fails a ``static_assert``:
   ``cuda::coop::tile Histogram input dtype must be unsigned char (u8)``.
   So does a tile of fewer than 32 samples: ``cuda::coop::tile Histogram
   expects a positive input tile size divisible by 32``.

   .. seealso::

      :cpp:class:`cub::BlockHistogram`
         The CUB class behind the call. A histogram uses its
         ``BLOCK_HISTO_ATOMIC`` algorithm, and no option selects another.

.. cpp:function:: template <typename T, size_t N> ct::tile<int, ct::shape<256>> histogram_256(ct::tile<T, ct::shape<N>> input, histogram_policy<> = {}) noexcept

   Count how many samples of a tile hold each of the 256 values of a byte.

   This call is the same as ``histogram<256>(input)``. The two return
   equal tiles, and the rules of ``histogram`` for ``input`` and for the
   kernel's thread count apply. The two ``static_assert`` messages say
   ``Histogram-256`` in place of ``Histogram``.

.. cpp:struct:: template<typename... Options> histogram_policy

   An empty policy, written ``histogram_policy<>``. It has no options, and
   a histogram is the same with or without it. A type between the angle
   brackets fails a ``static_assert``: ``cuda::coop::tile histogram_policy
   accepts no options``.

.. _tile-cpp-run-length-decode-declarations:
.. _tile-cpp-run-length-decode:

Run-length decode
~~~~~~~~~~~~~~~~~

A run-length decode expands runs, each a value and the number of times it
repeats, and returns a window of the sequence they stand for. The
:doc:`Run-length decode page </tile/primitives/run_length_decode>` shows one
in an explorer and in a tested kernel. ``run_length_decode`` has the rules
that the two functions share.

These two calls decode the same 128 runs into 256 values each. ``start`` is
an ``unsigned int`` the kernel receives as an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/run_length_decode.cu
   :language: cpp
   :start-after: tile-run_length_decode-calls-begin
   :end-before: tile-run_length_decode-calls-end
   :dedent: 2

.. cpp:function:: template <size_t DecodedN, typename ValueT, typename LengthT, size_t ValueRunN, size_t LengthRunN> ct::tile<ValueT, ct::shape<DecodedN>> run_length_decode(ct::tile<ValueT, ct::shape<ValueRunN>> run_values, ct::tile<LengthT, ct::shape<LengthRunN>> run_lengths, run_length_decode_policy<> = {}) noexcept

   Decode a window of the sequence that runs of values stand for.

   Run ``i`` is the value ``run_values[i]`` repeated ``run_lengths[i]``
   times, and the runs follow one another in the order of the tiles: the
   values 7, 4, 9 with the lengths 3, 1, 2 stand for 7, 7, 7, 4, 9, 9. The
   result has ``DecodedN`` positions and holds that sequence from the start
   of the window on.

   .. list-table::
      :header-rows: 1
      :widths: 66 34

      * - Call
        - Where the result starts
      * - ``run_length_decode<DecodedN>(run_values, run_lengths)``
        - At the first item.
      * - ``run_length_decode<DecodedN>(run_values, run_lengths,
          decoded_window_offset)``
        - At item ``decoded_window_offset``.

   Both forms take a ``run_length_decode_policy<>`` as their last argument,
   and the policy changes nothing.

   **DecodedN** is the length of the result. It is the first template
   argument, and every call writes it:
   ``run_length_decode<256>(run_values, run_lengths)``. It is a power of
   two, at least 32, and it can be smaller or larger than the extent of the
   run tiles. A call with any other number matches no declaration.

   **run_values** is a one-dimensional tile of ``N`` values, one for each
   run.

   **run_lengths** is a tile of the same extent that holds how many times
   each value repeats. Its element type ``LengthT`` is ``unsigned int``,
   ``unsigned long`` or ``unsigned long long``. A run of length 0 adds
   nothing to the sequence, so a tile with fewer runs than positions ends
   with runs of length 0. Two rules are not checked: runs of length 0 come
   after every other run, and the lengths add up to a number that fits
   ``LengthT``.

   ``N`` and ``DecodedN`` are both multiples of the kernel's thread count,
   as for :ref:`a scan <tile-cpp-scan>`. With CUDA 13.5, extents of 128 or
   more need no worker hint. When either extent is 64 the kernel needs a
   hint of 2 or 1, and when either is 32 it needs a hint of 1. The longest
   run tiles depend on the sizes of ``ValueT`` and ``LengthT``. With ``int``
   values and ``unsigned int`` lengths, tiles of 8192 runs compile and tiles
   of 16384 runs do not. With ``double`` values and ``unsigned long long``
   lengths, tiles of 4096 runs compile and tiles of 8192 runs do not. A
   ``DecodedN`` of 16384 compiles.

   **decoded_window_offset** is the item of the sequence that position 0 of
   the result holds, counted from 0. It is an integer of any type, or a
   ``ct::tile<LengthT, ct::shape<1>>``. It can be computed while the kernel
   runs: with an offset the kernel receives as an argument, one compiled
   kernel decodes a different window at each launch. An integer is converted
   to ``LengthT`` with ``static_cast`` and nothing checks its value, so
   ``-1`` becomes the largest value of ``LengthT``. A floating-point number,
   a tile of rank zero and a tile of another element type match no
   declaration.

   The result has the element type of ``run_values``. Position ``p`` holds
   item ``decoded_window_offset + p`` of the sequence. A position past the
   last item holds 0, so the whole result is zeros when the window starts
   after the last item or when every run has length 0. Every position is
   defined, and both inputs keep their values.

   With a run of length 0 before a longer run, or with lengths that add up
   to more than ``LengthT`` holds, the kernel still runs, and the values of
   its result are not specified. No offset stops the kernel.

   Calls with the offsets 0, ``DecodedN``, ``2 * DecodedN`` and so on return
   consecutive pieces of the sequence. Each block decodes the tiles it
   loaded, and nothing carries over from one block to the next.

   Run tiles of two different extents fail a ``static_assert``:
   ``cuda::coop::tile Run-Length Decode value and length tiles must have
   matching extents``. Run tiles of fewer than 32 runs fail
   ``cuda::coop::tile Run-Length Decode expects a positive run tile size
   divisible by 32``, and lengths of another element type fail
   ``cuda::coop::tile Run-Length Decode length dtype must be u32 or u64``.
   An extent that is not a multiple of the kernel's thread count stops
   ``nvcc`` with ``error: failed to compile Tile IR program``, and that
   message does not name the call. Run tiles that are too long stop it with
   the same message.

   .. seealso::

      :cpp:class:`cub::BlockRunLengthDecode`
         The CUB class behind the call.

.. cpp:function:: template <size_t DecodedN, typename ValueT, typename LengthT, size_t ValueRunN, size_t LengthRunN> run_length_decode_with_offsets_result<ValueT, LengthT, DecodedN> run_length_decode_with_offsets(ct::tile<ValueT, ct::shape<ValueRunN>> run_values, ct::tile<LengthT, ct::shape<LengthRunN>> run_lengths, run_length_decode_policy<> = {}) noexcept

   Decode a window of the sequence, with each item's offset in its run.

   The same as ``run_length_decode``, in the same two forms, with a second
   result: the offset of each item, which counts the items of its run that
   come before it. The values 7, 4, 9 with the lengths 3, 1, 2 stand for
   7, 7, 7, 4, 9, 9, whose offsets are 0, 1, 2, 0, 0, 1.

   The result holds two tiles of extent ``DecodedN``, the decoded values and
   then their offsets, and a structured binding names them:
   ``auto [values, offsets] = run_length_decode_with_offsets<256>(run_values,
   run_lengths);``. The values are those that ``run_length_decode`` returns.
   The offsets have the element type ``LengthT``. An offset counts from the
   first item of the run, also when the window starts inside that run. A
   position past the last item holds the value 0 and, as its offset, the
   largest value of ``LengthT``: 4294967295 for ``unsigned int`` and
   18446744073709551615 for ``unsigned long long``.

   No item has that offset. The number of items in a result is therefore the
   position of the first such offset, and a result without one holds an item
   at every position. Two neighboring runs with the same value stay two
   runs, and the offsets start again at 0 at the second.

.. cpp:struct:: template<typename... Options> run_length_decode_policy

   An empty policy, written ``run_length_decode_policy<>``. It has no
   options, and a call is the same with or without it.

.. cpp:type:: template<typename ValueT, typename LengthT, size_t N> run_length_decode_with_offsets_result = cte::multi_outputs<ct::tile<ValueT, ct::shape<N>>, ct::tile<LengthT, ct::shape<N>>>

   What ``run_length_decode_with_offsets`` returns: the decoded values, then
   their offsets.

Ordering and selection
----------------------

.. _tile-cpp-merge-sort-declarations:
.. _tile-cpp-merge-sort:

Merge sort
~~~~~~~~~~

A merge sort returns the keys of a tile in order, alone or each with a
value. The :doc:`Merge sort page </tile/primitives/merge_sort>` shows one in
an explorer and in a tested kernel. ``merge_sort_keys`` has the rules that
the two functions share.

``keys`` is a tile of 256 scores between 0 and 511, and ``values`` holds
their ids. These two calls sort the first ``count`` scores: alone from the
smallest to the largest, then with their ids from the largest to the
smallest. Every later position of ``first`` holds 2147483647, and every
later position of ``ranked`` holds -1. ``count`` is an ``int`` the kernel
receives as an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/merge_sort.cu
   :language: cpp
   :start-after: tile-merge_sort-partial-begin
   :end-before: tile-merge_sort-partial-end
   :dedent: 2

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> merge_sort_keys(ct::tile<T, ct::shape<N>> keys, merge_sort_policy<> policy = {}) noexcept

   Sort the keys of a tile.

   .. list-table::
      :header-rows: 1
      :widths: 58 42

      * - Call
        - The result holds
      * - ``merge_sort_keys(keys)``
        - Every key, from the smallest to the largest.
      * - ``merge_sort_keys(keys, compare)``
        - Every key, in the order of ``compare``.
      * - ``merge_sort_keys(keys, valid_items, oob_default)``
        - The first ``valid_items`` keys and ``oob_default`` for each other
          position, from the smallest to the largest.
      * - ``merge_sort_keys(keys, compare, valid_items, oob_default)``
        - The same keys, in the order of ``compare``.

   Every form takes a ``merge_sort_policy<>`` as its last argument, and the
   policy changes nothing. Leave it out or write ``merge_sort_policy<>{}``.
   A bare ``{}`` after ``valid_items`` is read as an ``oob_default`` of
   zero.

   **keys** is a one-dimensional tile of ``N`` keys. A tile of 32 keys sorts
   in any kernel. The extent of a longer tile is a multiple of the kernel's
   thread count, as for :ref:`a scan <tile-cpp-scan>`. With CUDA 13.5 a tile
   of 128 or 256 keys needs no worker hint, and a tile of 64 needs a hint of
   2 or 1. The longest tile a sort takes depends on the size of its keys in
   bytes. A tile whose keys take 65536 bytes compiles, which is 8192
   ``long long`` keys or 16384 ``int`` keys. A tile of twice that size does
   not compile, and the message is ``failed to compile Tile IR program``.

   **compare** is ``cuda::std::less<>{}`` or ``cuda::std::greater<>{}``.
   ``less`` sorts from the smallest key to the largest, as the forms without
   it do, and ``greater`` sorts from the largest to the smallest. Its type
   selects the order when the kernel is compiled. Written with an argument
   type, it names ``T``: ``cuda::std::greater<int>{}`` for a tile of
   ``int``. Another argument type fails a ``static_assert``:
   ``cuda::coop::tile functor value_type must be void or exactly match the
   Tile dtype``. No other comparison is accepted: a lambda or
   ``std::less<>{}`` does not compile.

   **valid_items** is how many keys the sort reads, from 0 to ``N``. The
   sort reads the keys at positions 0 to ``valid_items - 1`` and reads
   ``oob_default`` at every later position. ``valid_items`` is an ``int``
   or a ``ct::tile<int, ct::shape<1>>``.

   **oob_default** is the key the sort reads at each position from
   ``valid_items`` on. It is a value that converts to ``T`` or a
   ``ct::tile<T, ct::shape<1>>``. A value is converted as C++ converts it,
   and nothing checks that it fits: -1 for a tile of ``unsigned`` keys is
   4294967295.

   The two are passed together, written in the source or computed while the
   kernel runs. A tile of rank zero, which ``ct::tile{count}`` makes, is not
   accepted. ``ct::reshape(ct::tile{count}, ct::shape<1>{})`` gives it one
   dimension.

   The compiler checks neither value: ``merge_sort_keys(keys, 300, -1)`` on
   a tile of 256 keys compiles. A ``valid_items`` below 0 or above ``N``
   stops the kernel with a trap. ``cudaDeviceSynchronize`` then returns
   ``unspecified launch failure``, and so does every later launch in the
   same process.

   The result has the shape and element type of ``keys``, and every position
   is defined. ``keys`` keeps its values.

   The ``N - valid_items`` copies of ``oob_default`` are sorted with the
   keys. Pass a value that sorts after every key the sort reads: larger than
   each of them, or smaller than each of them with ``cuda::std::greater``.
   The first ``valid_items`` positions of the result then hold those keys in
   order, and every later position holds ``oob_default``. A value that sorts
   before a key comes before that key in the result. With a ``valid_items``
   of 0, every position of the result holds ``oob_default``.

   Floating-point keys are compared in numeric order, with ``-0.0`` equal to
   ``+0.0``. Negative infinity is smaller than every other key, and positive
   infinity is larger. A tile that holds a NaN has no defined result: its
   other keys can come back out of order or changed.

   A tile whose extent is not a multiple of 32 fails a ``static_assert``:
   ``cuda::coop::tile Merge Sort expects a positive tile size divisible by
   32``.

.. cpp:function:: template <typename KeyT, typename ValueT, size_t KeyN, size_t ValueN> merge_sort_pair_result<KeyT, ValueT, KeyN> merge_sort_pairs(ct::tile<KeyT, ct::shape<KeyN>> keys, ct::tile<ValueT, ct::shape<ValueN>> values, merge_sort_policy<> policy = {}) noexcept

   Sort the keys of a tile, each with its value.

   ``values`` holds one value for each key, such as the key's id. The
   arguments after it are those of ``merge_sort_keys``, in the same four
   forms, from ``merge_sort_pairs(keys, values)`` to
   ``merge_sort_pairs(keys, values, compare, valid_items, oob_default)``.

   **values** is a tile with the extent of ``keys``. Its element type can
   differ from that of ``keys``. A different extent fails a
   ``static_assert``: ``cuda::coop::tile Merge Sort key and value tiles must
   have matching extents``. The size limit of ``keys`` holds for ``values``
   as well. A tile of 16384 ``int`` keys compiles with ``int`` values and
   does not compile with ``long long`` values.

   **oob_default** is a key, so it converts to ``KeyT``. The value the sort
   reads at each position from ``valid_items`` on is 0.

   The result holds two tiles, the keys in order and then their values, and
   a structured binding names them:
   ``auto [ordered_keys, ordered_values] = merge_sort_pairs(keys, values);``.
   Every position of both is defined. Position ``i`` of the second holds the
   value that came with the key at position ``i`` of the first, and 0 where
   that key is a copy of ``oob_default``. ``keys`` and ``values`` keep their
   values.

   Keys that are equal come with their values in an order that is not
   specified. An ``oob_default`` equal to a key the sort reads is one more
   copy of that key, so its value of 0 can come before or after the value
   that the key came with. Pass an ``oob_default`` that no such key equals
   to keep the zeros apart from the values that came with keys.

.. cpp:struct:: template<typename... Options> merge_sort_policy

   An empty policy, written ``merge_sort_policy<>``. It has no options, and
   a sort is the same with or without it.

.. cpp:type:: template<typename KeyT, typename ValueT, size_t N> merge_sort_pair_result = cte::multi_outputs<ct::tile<KeyT, ct::shape<N>>, ct::tile<ValueT, ct::shape<N>>>

   What ``merge_sort_pairs`` returns: the keys in order, then their values.

.. _tile-cpp-radix-sort-rank-declarations:
.. _tile-cpp-radix-sort-rank:

Radix sort and rank
~~~~~~~~~~~~~~~~~~~

A radix sort returns the keys of a tile in order, alone or each with a value,
and a radix rank returns the position each key has in that order. The
:doc:`Radix sort and rank page </tile/primitives/radix_sort_rank>` shows them
in an explorer and in tested kernels. ``radix_sort_keys`` has the rules that
the three functions share.

These calls sort a tile of 256 scores from the largest down, each with its
id, then sort a tile of 256 grid cells by column and by row. A cell is
``row * 16 + column``, and ``row_bit`` is an ``int`` the kernel receives as
an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
   :language: cpp
   :start-after: tile-radix_sort_rank-calls-begin
   :end-before: tile-radix_sort_rank-calls-end
   :dedent: 2

These two rank the same cells by column, then by row from the last row down:

.. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
   :language: cpp
   :start-after: tile-radix_sort_rank-rank-begin
   :end-before: tile-radix_sort_rank-rank-end
   :dedent: 2

.. cpp:function:: template <typename T, size_t N, size_t RadixBits = 4, bool MemoizeOuterScan = true, scan_algorithm InnerScanAlgorithm = scan_algorithm::warp_scans, radix_smem_config SmemConfig = radix_smem_config::four_byte> ct::tile<T, ct::shape<N>> radix_sort_keys(ct::tile<T, ct::shape<N>> keys, radix_sort_policy<RadixBits, MemoizeOuterScan, InnerScanAlgorithm, SmemConfig> policy = {}) noexcept

   Sort the keys of a tile.

   .. list-table::
      :header-rows: 1
      :widths: 56 44

      * - Call
        - The order of the result
      * - ``radix_sort_keys(keys)``
        - From the smallest key to the largest.
      * - ``radix_sort_keys(keys, begin_bit, end_bit)``
        - From the smallest up, by bits ``begin_bit`` to ``end_bit - 1``.
      * - ``radix_sort_keys(keys, cuda::std::greater<>{})``
        - From the largest key to the smallest.
      * - ``radix_sort_keys(keys, cuda::std::greater<>{}, begin_bit, end_bit)``
        - From the largest down, by those bits.

   Every form takes a ``radix_sort_policy`` as its last argument. Leave it
   out, or write it with its type: ``radix_sort_policy<5>{}``. A bare ``{}``
   after one bound is read as an ``end_bit`` of 0:
   ``radix_sort_keys(keys, 0, {})`` compares no bit, and
   ``radix_rank_keys(keys, 4, {})`` stops the kernel.

   **keys** is a one-dimensional tile of ``N`` keys. ``N`` is a multiple of
   the kernel's thread count, as for :ref:`a scan <tile-cpp-scan>`. With
   CUDA 13.5 a tile of 256 keys needs no worker hint, a tile of 64 needs a
   hint of 2 or 1, and a tile of 32 needs a hint of 1. How long a tile can
   be depends on the key type. With CUDA 13.5 and no worker hint, 8192
   ``long long`` keys, 16384 ``int`` keys and 32768 ``short`` keys compile,
   and 16384 ``long long`` keys and 32768 ``int`` keys do not.

   **The comparison** comes after ``keys`` and before the bounds. It is
   ``cuda::std::greater<>{}`` for a sort from the largest key down.
   ``cuda::std::less<>{}`` asks for the default order. Either can name the
   key type, as ``cuda::std::greater<T>{}``, and another type fails a
   ``static_assert``: ``cuda::coop::tile functor value_type must be void or
   exactly match the Tile dtype``. Its type selects the direction, and the
   object is never called.

   **begin_bit** and **end_bit** sort by bits ``begin_bit`` to
   ``end_bit - 1`` of each key, counting from the lowest bit. A sort takes
   both or neither, and the forms without them sort by whole keys.
   ``begin_bit`` is at least 0 and at most ``end_bit``, and ``end_bit`` is at
   most the width of ``T`` in bits. Each is an ``int`` or a
   ``ct::tile<int, ct::shape<1>>``, written in the source or computed while
   the kernel runs.

   The compiler checks neither bound: ``radix_sort_keys(keys, 8, 4)``
   compiles. A bound outside its range stops the kernel with a trap.
   ``cudaDeviceSynchronize`` then returns ``unspecified launch failure``,
   and so does every later launch in the same process.

   The result has the shape and element type of ``keys`` and holds the keys
   in order. ``keys`` keeps its values.

   Keys that are equal in the compared bits keep the order they have in
   ``keys``, in an ascending sort and in a descending one. A sort by some of
   the bits returns whole keys. When ``begin_bit`` equals ``end_bit`` no bit
   is compared, and the result is a copy of ``keys``.

   Integer keys sort by value, so the negative keys of a signed type come
   first in an ascending sort. Floating-point keys sort by value, with
   ``-0.0`` equal to ``+0.0``. In an ascending sort a NaN whose sign bit is
   set comes before every other key, and a NaN whose sign bit is clear comes
   after every other key. Each key of the result has the bit pattern it had
   in ``keys``.

   ``begin_bit`` and ``end_bit`` count the bits of CUB's radix order. For an
   unsigned key those are the key's own bits. A signed integer has its sign
   bit flipped. A floating-point key has its sign bit flipped when that bit
   is clear and every bit flipped when it is set, with ``-0.0`` taken as
   ``+0.0``.

   A tile of fewer than 32 keys fails a ``static_assert``:
   ``cuda::coop::tile Radix Sort expects a positive tile size divisible by
   32``. A tile of more than 65535 keys fails another:
   ``cuda::coop::tile Radix Sort tile extent must be at most 65535``.

   .. seealso::

      :cpp:class:`cub::BlockRadixSort`
         The CUB class behind the call.

.. cpp:function:: template <typename KeyT, typename ValueT, size_t KeyN, size_t ValueN, size_t RadixBits = 4, bool MemoizeOuterScan = true, scan_algorithm InnerScanAlgorithm = scan_algorithm::warp_scans, radix_smem_config SmemConfig = radix_smem_config::four_byte> radix_sort_pair_result<KeyT, ValueT, KeyN> radix_sort_pairs(ct::tile<KeyT, ct::shape<KeyN>> keys, ct::tile<ValueT, ct::shape<ValueN>> values, radix_sort_policy<RadixBits, MemoizeOuterScan, InnerScanAlgorithm, SmemConfig> policy = {}) noexcept

   Sort the keys of a tile, and move a value with each key.

   ``values`` holds one value for each key, such as the key's id. The
   arguments after it are those of ``radix_sort_keys``, in the same four
   forms, from ``radix_sort_pairs(keys, values)`` to
   ``radix_sort_pairs(keys, values, cuda::std::greater<>{}, begin_bit,
   end_bit)``.

   **values** is a tile with the extent of ``keys``. Its element type can
   differ from that of ``keys``. A different extent fails a
   ``static_assert``: ``cuda::coop::tile Radix Sort key and value tiles must
   have matching extents``.

   The result holds two tiles, the sorted keys and then their values, and a
   structured binding names them:
   ``auto [sorted, sorted_values] = radix_sort_pairs(keys, values);``.
   Position
   ``i`` of the second holds the value that came with the key at position
   ``i`` of the first. The values of keys that are equal in the compared
   bits come out in the order they have in ``values``. ``keys`` and
   ``values`` keep their values.

.. cpp:function:: template <typename T, size_t N, size_t RadixBits = 4, bool Descending = false, bool MemoizeOuterScan = true, scan_algorithm InnerScanAlgorithm = scan_algorithm::warp_scans, radix_smem_config SmemConfig = radix_smem_config::four_byte> ct::tile<int, ct::shape<N>> radix_rank_keys(ct::tile<T, ct::shape<N>> keys, radix_rank_policy<RadixBits, Descending, MemoizeOuterScan, InnerScanAlgorithm, SmemConfig> = {}) noexcept

   Return the position each key of a tile has in sorted order.

   No key moves. Position ``i`` of the result holds the position that
   ``radix_sort_keys`` gives ``keys[i]`` in a sort by the same bits and in
   the same direction. A rank compares at most ``RadixBits`` bits of each
   key, four by default.

   .. list-table::
      :header-rows: 1
      :widths: 56 44

      * - Call
        - The bits compared
      * - ``radix_rank_keys(keys)``
        - ``RadixBits`` bits from bit 0 up.
      * - ``radix_rank_keys(keys, begin_bit)``
        - ``RadixBits`` bits from ``begin_bit`` up.
      * - ``radix_rank_keys(keys, begin_bit, end_bit)``
        - Bits ``begin_bit`` to ``end_bit - 1``.

   A range that would pass the top of the key ends there. Every form takes a
   ``radix_rank_policy`` as its last argument, and the policy holds the
   direction: ``radix_rank_keys(keys, radix_rank_policy<4, true>{})`` ranks
   the keys from the largest down.

   **keys** is a one-dimensional tile of ``N`` keys with an integer element
   type. Another element type fails a ``static_assert``: ``cuda::coop::tile
   Radix Rank key dtype must be a non-bool integer``. A tile of 32 or 64
   keys compiles with any worker hint and with none. A longer tile is a
   multiple of the kernel's thread count, as for ``radix_sort_keys``. With
   CUDA 13.5 and no worker hint, a rank of 32768 ``long long`` keys
   compiles. A tile of more than 65535 keys fails a ``static_assert``:
   ``cuda::coop::tile Radix Rank tile extent must be at most 65535``.

   **begin_bit** and **end_bit** bound the bits to compare, as in a sort.
   ``begin_bit`` is at least 0 and less than ``end_bit``, ``end_bit`` is at
   most the width of ``T`` in bits, and the two are at most ``RadixBits``
   apart. Each takes the forms that the bounds of ``radix_sort_keys`` take,
   and the compiler checks neither. A bound outside its range stops the
   kernel as it does for a sort.

   The result is a ``ct::tile<int, ct::shape<N>>`` that holds each of the
   positions 0 to ``N - 1`` once. When ``ranks`` is the result and
   ``ordered`` is the sort of the same keys by the same bits and in the same
   direction, ``ordered[ranks[i]]`` is ``keys[i]``. Keys that are equal in
   the compared bits get neighboring positions, in the order they have in
   ``keys``. ``keys`` keeps its values.

   To order keys by more than ``RadixBits`` bits, sort them. The bounds
   count the bits of CUB's radix order, as they do for a sort: a signed key
   has its sign bit flipped.

   .. seealso::

      :cpp:class:`cub::BlockRadixRank`
         The CUB class behind the call.

.. cpp:enum-class:: radix_smem_config

   The width of the shared-memory banks that CUB lays its digit counters
   out for. It changes how much scratch space a call uses. The result is
   the same with either.

   .. cpp:enumerator:: four_byte

      Four-byte banks, the default.

   .. cpp:enumerator:: eight_byte

      Eight-byte banks.

.. cpp:struct:: template<size_t RadixBits = 4, bool MemoizeOuterScan = true, scan_algorithm InnerScanAlgorithm = scan_algorithm::warp_scans, radix_smem_config SmemConfig = radix_smem_config::four_byte> radix_sort_policy

   The options of a sort, fixed when the kernel is compiled. Pass one as the
   last argument: ``radix_sort_keys(keys, radix_sort_policy<5>{})``.

   ``RadixBits`` is how many bits the sort handles in each pass over the
   keys, from 1 to 8. The sort makes as many passes as the range of bits
   needs. :ref:`Radix scratch capacity <tile-radix-capacity>` gives the
   values that compile. A value outside 1 to 8 fails a ``static_assert``:
   ``cuda::coop::tile Radix Sort radix_bits must be in [1, 8]``.

   ``MemoizeOuterScan``, ``InnerScanAlgorithm`` and ``SmemConfig`` choose
   how CUB does the work. The result is the same for every value of the four
   parameters.

.. cpp:struct:: template<size_t RadixBits = 4, bool Descending = false, bool MemoizeOuterScan = true, scan_algorithm InnerScanAlgorithm = scan_algorithm::warp_scans, radix_smem_config SmemConfig = radix_smem_config::four_byte> radix_rank_policy

   The options of a rank, fixed when the kernel is compiled. Pass one as the
   last argument: ``radix_rank_keys(keys, radix_rank_policy<8>{})``.

   ``RadixBits`` is the largest number of bits a call can compare, from 1
   to 16. :ref:`Radix scratch capacity <tile-radix-capacity>` gives the
   values that compile. A value outside 1 to 16 fails a ``static_assert``:
   ``cuda::coop::tile Radix Rank radix_bits must be in [1, 16]``.

   ``Descending`` ranks the keys from the largest down. ``MemoizeOuterScan``,
   ``InnerScanAlgorithm`` and ``SmemConfig`` choose how CUB does the work and
   change no result.

.. _tile-radix-capacity:

.. rubric:: Radix scratch capacity

The scratch space a sort or a rank needs about doubles with each added bit
of ``RadixBits`` (``radix_bits`` in Python), and it grows with the kernel's
thread count. The scratch space of a rank of 32 keys does not grow with
``RadixBits``, and neither does that of a rank of 64 keys unless the worker
hint is 2. A value in the accepted range can need more than the compiler
provides, and the kernel then fails to compile with ``failed to compile Tile
IR program``. With CUDA 13.5:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Call
     - Largest ``RadixBits`` that compiles
   * - A sort of 128 keys with no worker hint
     - 8
   * - A sort of 256 keys with a hint of 8
     - 7
   * - A sort of 1024 keys with a hint of 32
     - 5
   * - A rank of 128 keys with no worker hint
     - 8
   * - A rank of 32 or 64 keys with no worker hint
     - 16

.. cpp:type:: template<typename KeyT, typename ValueT, size_t N> radix_sort_pair_result = cte::multi_outputs<ct::tile<KeyT, ct::shape<N>>, ct::tile<ValueT, ct::shape<N>>>

   What ``radix_sort_pairs`` returns: the sorted keys, then their values.

.. _tile-cpp-topk-declarations:
.. _tile-cpp-topk:

TopK
~~~~

A TopK selects the ``k`` largest or smallest keys of a tile, alone or each
with a value. The :doc:`TopK page </tile/primitives/topk>` shows one in an
explorer and in a tested kernel. ``topk_max_keys`` has the rules that the
four functions share.

These two calls select the 16 smallest keys of a tile of 256, then the
``count`` largest of its first 193 keys. ``count`` is an ``int`` the kernel
receives as an argument:

.. literalinclude:: ../../../tile/cpp/examples/primitives/topk.cu
   :language: cpp
   :start-after: tile-topk-calls-begin
   :end-before: tile-topk-calls-end
   :dedent: 2

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> topk_max_keys(ct::tile<T, ct::shape<N>> keys, int k, topk_policy<> policy = {}) noexcept

   Select the ``k`` largest keys of a tile.

   .. list-table::
      :header-rows: 1
      :widths: 56 44

      * - Call
        - What takes part
      * - ``topk_max_keys(keys, k)``
        - Every key, compared whole.
      * - ``topk_max_keys(keys, k, valid_items)``
        - The first ``valid_items`` keys.
      * - ``topk_max_keys(keys, k, begin_bit, end_bit)``
        - Every key, compared by bits ``begin_bit`` to ``end_bit - 1``.
      * - ``topk_max_keys(keys, k, valid_items, begin_bit, end_bit)``
        - The first ``valid_items`` keys, compared by those bits.

   Every form takes a ``topk_policy<>`` as its last argument, and the policy
   changes nothing. Leave it out or write ``topk_policy<>{}``. A bare ``{}``
   is read as the next ``int`` when a longer form has one:
   ``topk_max_keys(keys, 8, {})`` has a ``valid_items`` of 0 and selects
   nothing.

   **keys** is a one-dimensional tile of ``N`` keys. ``N`` is a multiple of
   the kernel's thread count, as for :ref:`a scan <tile-cpp-scan>`. With
   CUDA 13.5 a tile of 256 keys needs no worker hint, a tile of 64 needs a
   hint of 2 or 1, and a tile of 32 needs a hint of 1. The longest tile a
   TopK takes depends on the size of its keys in bytes. A tile whose
   keys take 65536 bytes compiles, which is 8192 ``long long`` keys or 16384
   ``int`` keys. A tile of twice that size does not compile, and the message
   is ``failed to compile Tile IR program``.

   **k** is how many keys to select, from 0 to ``N``.

   **valid_items** is how many keys take part, from 0 to ``N``. Only the
   keys at positions 0 to ``valid_items - 1`` can be selected. All ``N``
   take part in the forms without it.

   **begin_bit** and **end_bit** compare the keys by bits ``begin_bit`` to
   ``end_bit - 1`` only, counting from the lowest bit. ``begin_bit`` is at
   least 0 and less than ``end_bit``, and ``end_bit`` is at most the width
   of ``T`` in bits. The forms without them compare whole keys.

   The four are ``int`` values, written in the source or computed while the
   kernel runs. With a ``k`` the kernel receives as an argument, one
   compiled kernel selects a different number of keys at each launch. A
   one-element tile is converted first: ``static_cast<int>(k_tile)`` takes
   a tile of ``ct::shape<1>`` or ``ct::shape<>`` that is not ``const``.

   The compiler checks none of the four values: ``topk_max_keys(keys, 300)``
   on a tile of 256 keys compiles. A value outside its range stops the
   kernel with a trap. ``cudaDeviceSynchronize`` then returns
   ``unspecified launch failure``, and so does every later launch in the
   same process.

   The result has the shape and element type of ``keys``. Its first
   ``min(k, valid_items)`` positions hold the selected keys, and the other
   positions are undefined. ``ct::extract(result, ct::shape<16>{}, 0)``
   takes the first 16 positions. ``keys`` keeps its values.

   The order of the selected keys is not specified, and it changes with the
   kernel's thread count. When equal keys compete for the last places, the
   result still holds exactly ``min(k, valid_items)`` keys, and which of the
   equal keys it holds is not specified. A ``k`` larger than ``valid_items``
   selects every valid key. A ``k`` or a ``valid_items`` of zero selects
   nothing, and no position of the result is defined.

   Floating-point keys are compared in numeric order, with ``-0.0`` equal
   to ``+0.0``. A NaN whose sign bit is clear ranks above every other key,
   and a NaN whose sign bit is set ranks below every other key.

   ``begin_bit`` and ``end_bit`` count the bits of CUB's radix order. For an
   unsigned key those are the key's own bits. A signed integer has its sign
   bit flipped. A floating-point key has its sign bit flipped when that bit
   is clear and every bit flipped when it is set, with ``-0.0`` taken as
   ``+0.0``. Keys that agree on the compared bits count as equal.

   A tile of fewer than 32 keys fails a ``static_assert``:
   ``cuda::coop::tile TopK expects a positive tile size divisible by 32``.

.. cpp:function:: template <typename T, size_t N> ct::tile<T, ct::shape<N>> topk_min_keys(ct::tile<T, ct::shape<N>> keys, int k, topk_policy<> policy = {}) noexcept

   Select the ``k`` smallest keys of a tile.

   The same as ``topk_max_keys`` with the smallest keys in place of the
   largest, in the same four forms.

.. cpp:function:: template <typename KeyT, typename ValueT, size_t N, size_t ValueN> topk_pair_result<KeyT, ValueT, N> topk_max_pairs(ct::tile<KeyT, ct::shape<N>> keys, ct::tile<ValueT, ct::shape<ValueN>> values, int k, topk_policy<> = {}) noexcept

   Select the ``k`` largest keys of a tile, each with its value.

   ``values`` holds one value for each key, such as the key's id. The
   arguments after it are those of ``topk_max_keys``, in the same four
   forms, from ``topk_max_pairs(keys, values, k)`` to
   ``topk_max_pairs(keys, values, k, valid_items, begin_bit, end_bit)``.

   **values** is a tile with the extent of ``keys``. Its element type can
   differ from that of ``keys``. A different extent fails a
   ``static_assert``: ``cuda::coop::tile TopK key and value tiles must have
   matching extents``. The size limit of ``keys`` holds for ``values`` as
   well. A tile of 16384 ``int`` keys compiles with ``int`` values and does
   not compile with ``long long`` values.

   The result holds two tiles, the selected keys and then their values, and
   a structured binding names them:
   ``auto [top_keys, top_values] = topk_max_pairs(keys, values, 16);``. The
   first ``min(k, valid_items)`` positions of each are defined. Position
   ``i`` of the second holds the value that came with the key at position
   ``i`` of the first. ``keys`` and ``values`` keep their values.

   Each selected key comes with its own value, and no input position is
   selected twice.

.. cpp:function:: template <typename KeyT, typename ValueT, size_t N, size_t ValueN> topk_pair_result<KeyT, ValueT, N> topk_min_pairs(ct::tile<KeyT, ct::shape<N>> keys, ct::tile<ValueT, ct::shape<ValueN>> values, int k, topk_policy<> = {}) noexcept

   Select the ``k`` smallest keys of a tile, each with its value.

   The same as ``topk_max_pairs`` with the smallest keys in place of the
   largest.

.. cpp:struct:: template<typename... Options> topk_policy

   An empty policy, written ``topk_policy<>``. It has no options, and a
   TopK is the same with or without it.

.. cpp:type:: template<typename KeyT, typename ValueT, size_t N> topk_pair_result = cte::multi_outputs<ct::tile<KeyT, ct::shape<N>>, ct::tile<ValueT, ct::shape<N>>>

   What ``topk_max_pairs`` and ``topk_min_pairs`` return: the selected keys,
   then their values.

.. toctree::
   :hidden:
   :maxdepth: 1
   :glob:

   primitives/*
