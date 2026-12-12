# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""CUB's block primitives for kernels written with cuTile.

Import the package next to ``cuda.tile`` and call its functions inside a
kernel:

.. code-block:: python

    import cuda.tile as ct

    import cuda.coop.tile as coop

    TILE_ITEMS = 256


    @ct.kernel
    def offsets_kernel(counts, offsets):
        tile_index = ct.bid(0)
        values = ct.load(counts, index=(tile_index,), shape=(TILE_ITEMS,))
        sums = coop.exclusive_sum(values)
        ct.store(offsets, index=(tile_index,), tile=sums)

Every primitive is called the same way:

* The tiles it reads are passed by position.
* Its other arguments follow by keyword.
* It returns a new tile, or a pair of tiles, and its inputs keep their values.

A primitive takes the shape and the element type from the tile it is given,
and both are fixed when the kernel is compiled. ``ct.load`` takes shapes whose
extents are powers of two. The reductions take tiles of any rank. Every other
primitive takes one-dimensional tiles whose length is a multiple of 32. The
lengths a primitive takes can depend on the kernel's thread count.

The compiler chooses the threads that run the kernel and provides the scratch
space each call needs. Only the two exchanges pass a thread count,
``block_threads``.

The numeric element types are ``int8``, ``uint8``, ``int16``, ``uint16``,
``int32``, ``uint32``, ``int64``, ``uint64``, ``float16``, ``bfloat16``,
``float32`` and ``float64``.

Options that select code are Python values, fixed when the kernel is
compiled: names such as ``scan_op`` and ``algorithm``, booleans such as
``descending``, and sizes such as ``bins``, ``decoded_items`` and
``block_threads``. An unsupported value is rejected when the kernel is
compiled.

Keywords that hold a value of the tile, such as a scan's ``prefix_value``, can
also be runtime values, which the kernel computes or receives as an argument.
Such a keyword takes one of three forms:

* A Python number. It is checked when the kernel is compiled, and ``True`` and
  ``False`` are rejected. For a tile of integers it must be an integer that
  fits the element type, so ``1.0`` is rejected. For a floating-point tile it
  can be an integer or a float, and a finite number too large for the element
  type is rejected.
* A runtime scalar. It is converted to the element type of the tile, and its
  value is not checked.
* A runtime tile of one element, converted the same way.

Counts, distances and bit positions, such as ``valid_items``, ``k``,
``distance`` and ``begin_bit``, are integers: a Python integer, or a runtime
value with an integer type, which is converted to a signed 32-bit integer.

Where a primitive checks the range of a runtime value in the kernel, a value
outside that range stops the kernel with a trap.

``methods`` passes options as a flat tuple of names and values. The tuple is a
Python value, fixed when the kernel is compiled:

.. code-block:: python

    largest = coop.inclusive_scan(values, methods=("scan_op", "max"))

Keywords are the form to prefer. A keyword that is a Python value other than
``None`` takes precedence over the same name in ``methods``. A runtime value
is passed by keyword, because the tuple holds only Python values, and the same
name in ``methods`` is then an error. A name the function does not take is an
error too.

The documentation of each function gives the tile lengths and the element
types it takes. It also gives the forms each keyword takes, the range a
runtime value must stay in, and the names it takes in ``methods``.

cuTile is loaded at the first use of a primitive. The functions that locate
the installed C++ files, such as ``get_cpp_config``, run without it. Compiling
a kernel needs ``cuda-tile`` and ``cuda-tile-preview`` in versions that match
this package.
"""

from typing import TypeAlias

from cuda.tile import Tile as _Tile

from ._cpp import CppTileConfig as CppTileConfig
from ._cpp import get_cmake_dir as get_cmake_dir
from ._cpp import get_cpp_config as get_cpp_config
from ._cpp import get_cpp_include_path as get_cpp_include_path
from ._cpp import get_cpp_interface_path as get_cpp_interface_path
from ._cpp import get_cpp_tile_library_path as get_cpp_tile_library_path
from ._register import register as register

_Methods: TypeAlias = tuple[object, ...]
_RuntimeInt: TypeAlias = int | _Tile
_RuntimeNumber: TypeAlias = float | int | _Tile

def exclusive_sum(
    value: _Tile,
    /,
    *,
    prefix_value: _RuntimeNumber | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Sum the values before each position of a tile.

    Position 0 holds zero, or ``prefix_value`` when one is given. Position
    ``i`` holds that plus the values at positions 0 to ``i - 1``. The same as
    :func:`~cuda.coop.tile.scan` in exclusive mode with addition.

    Parameters
    ----------
    value : Tile
        The tile to scan.
    prefix_value : int, float or Tile, optional
        The sum to start from, zero by default.
    algorithm : str, optional
        ``"raking"``, the default, ``"raking_memoize"`` or ``"warp_scans"``.
    methods : tuple, optional
        ``prefix_value`` and ``algorithm`` as a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position is defined, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.scan` has the rules for each parameter, including
    the tile lengths a scan takes.

    See Also
    --------
    :cpp:class:`cub::BlockScan`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of counts loaded in a ``cuda.tile`` kernel, and
    ``first_offset`` is an integer the kernel receives as an argument:

    .. code-block:: python

        sums = coop.exclusive_sum(values)
        shifted = coop.exclusive_sum(values, prefix_value=first_offset)
    """

def inclusive_sum(
    value: _Tile,
    /,
    *,
    prefix_value: _RuntimeNumber | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Sum each value of a tile with the values before it.

    Position ``i`` holds the sum of the values at positions 0 to ``i``, plus
    ``prefix_value`` when one is given. The same as
    :func:`~cuda.coop.tile.scan` in inclusive mode with addition.

    Parameters
    ----------
    value : Tile
        The tile to scan.
    prefix_value : int, float or Tile, optional
        A value added to every sum. Left out, the first sum is the first
        value.
    algorithm : str, optional
        ``"raking"``, the default, ``"raking_memoize"`` or ``"warp_scans"``.
    methods : tuple, optional
        ``prefix_value`` and ``algorithm`` as a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position is defined, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.scan` has the rules for each parameter, including
    the tile lengths a scan takes.

    See Also
    --------
    :cpp:class:`cub::BlockScan`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of counts loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        running = coop.inclusive_sum(values)
    """

def scan(
    value: _Tile,
    /,
    *,
    mode: str = "exclusive",
    scan_op: str | None = None,
    initial_value: _RuntimeNumber | None = None,
    prefix_value: _RuntimeNumber | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Give each position the running result of the positions before it.

    Exclusive mode leaves a position's own value out of its result, and
    inclusive mode includes it. ``scan_op`` names the operation that
    combines the values. :func:`~cuda.coop.tile.exclusive_scan` and
    :func:`~cuda.coop.tile.inclusive_scan` fix the mode in their names, and
    :func:`~cuda.coop.tile.exclusive_sum` and
    :func:`~cuda.coop.tile.inclusive_sum` also fix the operation.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a multiple of the
        kernel's thread count, the number of threads that run each block.
        With CUDA 13.5 that count is 128 unless the kernel carries a worker
        hint: ``@ct.kernel(num_worker_warps=W)`` makes it ``32 * W``. So a
        tile of 256 values needs no hint, a tile of 64 needs
        ``num_worker_warps=2`` or ``num_worker_warps=1``, and a tile of 32
        needs ``num_worker_warps=1``.
    mode : str, optional
        ``"exclusive"``, the default, or ``"inclusive"``. A Python string,
        fixed when the kernel is compiled.
    scan_op : str, optional
        The operation, a Python string fixed when the kernel is compiled:
        ``"+"`` (the default), ``"*"``, ``"min"``, ``"max"``, ``"&"``,
        ``"|"`` or ``"^"``. The three bitwise operations need an integer
        element type. ``"sum"``, ``"mul"``, ``"multiplies"``, ``"bit_and"``,
        ``"bit_or"`` and ``"bit_xor"`` are longer names for the same
        operations.
    initial_value : int, float or Tile, optional
        The value an exclusive scan starts from. It is the result at
        position 0, and every later result includes it: with ``"max"`` and
        an initial value of 10, every result is at least 10. An exclusive
        sum starts from zero when no starting value is given. An exclusive
        scan with any other operation needs ``initial_value`` or
        ``prefix_value``. Leave ``initial_value`` out in inclusive mode.
    prefix_value : int, float or Tile, optional
        A value that comes before the first value of the tile. In exclusive
        mode it is the result at position 0, as ``initial_value`` is, and a
        call passes at most one of the two. In inclusive mode the result at
        position 0 combines it with the first value. Either starting value
        is a Python number, a runtime scalar or a runtime tile of one
        element. :mod:`cuda.coop.tile` says how each form is checked and
        converted.
    algorithm : str, optional
        ``"raking"``, the default, ``"raking_memoize"`` or ``"warp_scans"``:
        the three algorithms of ``cub::BlockScan``. A Python string, fixed
        when the kernel is compiled.
    methods : tuple, optional
        ``scan_op``, ``initial_value``, ``prefix_value`` and ``algorithm`` as
        a tuple of names and values. ``mode`` is passed by keyword.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position is defined, and ``value`` keeps its values. Each call
        starts again from its own starting value, so the scans of two tiles
        are independent.

    Notes
    -----
    Results are computed in the element type of ``value``. No wider type is
    used along the way, so choose an element type wide enough for the
    largest result.

    On a floating-point tile the last bits of a result can differ from a
    sequential loop. They can also differ between ``"warp_scans"`` and the
    two raking algorithms, between kernels with different thread counts, and
    between ``initial_value`` and ``prefix_value``.

    A tile whose length is not a multiple of 32 is rejected when the kernel
    is compiled, with a message that says ``does not support tile size``. A
    multiple of 32 that is not a multiple of the kernel's thread count stops
    ``ct.launch`` with a ``CompilerExecutionError`` that says ``failed to
    compile Tile IR program``, and that message does not name the call.

    See Also
    --------
    :cpp:class:`cub::BlockScan`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of integers loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        totals = coop.scan(values, mode="inclusive")
        smallest_before = coop.scan(values, scan_op="min", initial_value=4)
    """

def exclusive_scan(
    value: _Tile,
    /,
    *,
    scan_op: str | None = None,
    initial_value: _RuntimeNumber | None = None,
    prefix_value: _RuntimeNumber | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Combine the values before each position of a tile, starting from a value.

    Position 0 holds the starting value. Position ``i`` combines it with the
    values at positions 0 to ``i - 1``. The same as
    :func:`~cuda.coop.tile.scan` with ``mode="exclusive"``.

    Parameters
    ----------
    value : Tile
        The tile to scan.
    scan_op : str, optional
        The operation, ``"+"`` by default.
    initial_value : int, float or Tile, optional
        The starting value.
    prefix_value : int, float or Tile, optional
        Another way to give the starting value. A call passes at most one
        of the two.
    algorithm : str, optional
        ``"raking"``, the default, ``"raking_memoize"`` or ``"warp_scans"``.
    methods : tuple, optional
        ``scan_op``, ``initial_value``, ``prefix_value`` and ``algorithm`` as
        a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position is defined, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.scan` has the rules for each parameter, including
    the tile lengths a scan takes.

    See Also
    --------
    :cpp:class:`cub::BlockScan`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of counts loaded in a ``cuda.tile`` kernel. Each
    position gets the largest count before it:

    .. code-block:: python

        largest_before = coop.exclusive_scan(
            values, scan_op="max", initial_value=0
        )
    """

def inclusive_scan(
    value: _Tile,
    /,
    *,
    scan_op: str | None = None,
    initial_value: None = None,
    prefix_value: _RuntimeNumber | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Combine each value of a tile with the values before it.

    Position ``i`` combines the values at positions 0 to ``i``, after
    ``prefix_value`` when one is given. The same as
    :func:`~cuda.coop.tile.scan` with ``mode="inclusive"``.

    Parameters
    ----------
    value : Tile
        The tile to scan.
    scan_op : str, optional
        The operation, ``"+"`` by default.
    initial_value : None
        Left out or ``None``. An inclusive scan starts from ``prefix_value``.
    prefix_value : int, float or Tile, optional
        A value that comes before the first value of the tile. Left out, the
        first result is the first value.
    algorithm : str, optional
        ``"raking"``, the default, ``"raking_memoize"`` or ``"warp_scans"``.
    methods : tuple, optional
        ``scan_op``, ``prefix_value`` and ``algorithm`` as a tuple of names
        and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position is defined, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.scan` has the rules for each parameter, including
    the tile lengths a scan takes.

    See Also
    --------
    :cpp:class:`cub::BlockScan`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of counts loaded in a ``cuda.tile`` kernel. Each
    position gets the largest count so far:

    .. code-block:: python

        largest = coop.inclusive_scan(values, scan_op="max")
    """

def reduce(
    value: _Tile,
    /,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    *,
    binary_op: str | None = None,
    algorithm: str | None = None,
    methods: _Methods | None = None,
    broadcast: bool = False,
) -> _Tile:
    """Combine the values of a tile, or of each row or column, into one result.

    ``binary_op`` names the operation, a sum by default. ``axis`` chooses
    what is combined: the whole tile by default, or the values along one or
    more axes, which leaves a result for each position of the other axes.
    :func:`~cuda.coop.tile.sum` is the same call with addition. Every option
    is a Python value, fixed when the kernel is compiled.

    Parameters
    ----------
    value : Tile
        A tile of any rank, in any of the twelve numeric element types of
        :mod:`cuda.coop.tile`. Addition also takes a tile of ``bool`` and
        counts its true values as ``int32``. The size of the tile is
        independent of the kernel's thread count.
    axis : int or tuple of int, optional
        The axis or axes to combine along. Left out or ``None``, the whole
        tile is combined. A negative axis counts from the last one. An axis
        out of range, or the same axis twice, is rejected when the kernel is
        compiled. An empty tuple combines nothing and returns the values of
        ``value``.
    keepdims : bool, optional
        ``True`` keeps each combined axis in the result, with extent one.
        ``False``, the default, drops it.
    binary_op : str, optional
        ``"+"`` (the default), ``"*"``, ``"min"``, ``"max"``, ``"&"``,
        ``"|"`` or ``"^"``. The three bitwise operations need an integer
        element type. ``"sum"``, ``"mul"``, ``"multiplies"``, ``"bit_and"``,
        ``"bit_or"`` and ``"bit_xor"`` are longer names for the same
        operations. Pass it by keyword: the second positional argument is
        ``axis``.
    algorithm : str, optional
        The default is ``"raking"`` for eight results of 64, 128 or 256
        elements each and ``"warp_reductions"`` otherwise.
        ``"warp_reductions"`` computes each result on 32 of
        the kernel's threads with ``cub::WarpReduce``. For ``float64``, an
        even number of results of 2, 4, 8 or 16 values each is computed in
        pairs with ``cub::WarpReduceBatched``. ``"raking"`` uses
        ``cub::BlockReduce`` on all the threads of the kernel, and
        ``"raking_commutative_only"`` is the variant of it that CUB offers
        for commutative operations.
    methods : tuple, optional
        ``binary_op`` and ``algorithm`` as a tuple of names and values.
    broadcast : bool, optional
        ``True`` returns a tile with the shape of ``value`` that repeats each
        result along the combined axes. ``keepdims`` then changes nothing.

    Returns
    -------
    Tile
        A new tile with the element type of ``value``, or ``int32`` for a sum
        of ``bool``. Every position is defined, and ``value`` keeps its
        values. For a tile of shape ``(8, 128)``:

        ========================================  ============
        Call                                      Result shape
        ========================================  ============
        ``reduce(value)``                         ``()``
        ``reduce(value, keepdims=True)``          ``(1, 1)``
        ``reduce(value, axis=1)``                 ``(8,)``
        ``reduce(value, axis=1, keepdims=True)``  ``(8, 1)``
        ``reduce(value, axis=0)``                 ``(128,)``
        ``reduce(value, axis=0, keepdims=True)``  ``(1, 128)``
        Any of these with ``broadcast=True``      ``(8, 128)``
        ========================================  ============

        A result of shape ``()`` is one value. ``ct.store`` writes it to one
        position of an array, and in an expression it combines with every
        value of another tile.

    Notes
    -----
    Results are computed in the element type of ``value``. No wider type is
    used along the way, so choose an element type wide enough for the
    largest result.

    On a floating-point tile the last bits of a sum or a product can differ
    from a sequential loop, from ``ct.sum`` and between algorithms. A sum
    follows floating-point addition, so a NaN in the tile gives NaN.
    ``"min"`` and ``"max"`` compare two values at a time and keep the first
    when neither is smaller. The result for a tile that holds a NaN, or both
    ``+0.0`` and ``-0.0``, therefore depends on where those values are.

    ``axis`` and ``keepdims`` mean what they mean for ``ct.sum``, and both
    functions sum ``bool`` as ``int32``. The rounding and NaN options of
    ``ct.sum``, ``ct.min`` and ``ct.max`` (``rounding_mode``,
    ``flush_to_zero`` and ``propagate_nan``) have no counterpart here.

    See Also
    --------
    :cpp:class:`cub::WarpReduce`
        The CUB class behind the default algorithm.
    :cpp:class:`cub::WarpReduceBatched`
        The CUB class behind the default algorithm for the ``float64`` tiles
        that ``algorithm`` names.
    :cpp:class:`cub::BlockReduce`
        The CUB class behind the two raking algorithms.

    Examples
    --------
    ``values`` is a tile loaded in a ``cuda.tile`` kernel, and ``matrix`` is
    a tile of shape ``(8, 128)``:

    .. code-block:: python

        minimum = coop.reduce(values, binary_op="min")
        row_minimum = coop.reduce(
            matrix, axis=1, keepdims=True, binary_op="min", algorithm="raking"
        )
    """

def sum(
    value: _Tile,
    /,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    *,
    algorithm: str | None = None,
    methods: _Methods | None = None,
    broadcast: bool = False,
) -> _Tile:
    """Sum the values of a tile, or of each row or column.

    The same as :func:`~cuda.coop.tile.reduce` with addition: one sum for the
    whole tile by default, or a sum along the axes that ``axis`` names.

    Parameters
    ----------
    value : Tile
        The tile to sum, of any rank. A tile of ``bool`` is summed as
        ``int32``.
    axis : int or tuple of int, optional
        The axis or axes to sum along. Left out or ``None``, the whole tile
        is summed.
    keepdims : bool, optional
        ``True`` keeps each summed axis in the result, with extent one.
    algorithm : str, optional
        ``"warp_reductions"``, ``"raking"`` or ``"raking_commutative_only"``.
        The default follows :func:`reduce`.
    methods : tuple, optional
        ``algorithm`` as a tuple of a name and a value.
    broadcast : bool, optional
        ``True`` returns a tile with the shape of ``value`` that repeats each
        sum along the summed axes.

    Returns
    -------
    Tile
        A new tile with the element type of ``value``, or ``int32`` for a
        tile of ``bool``. Summing the whole tile gives one value, a tile of
        shape ``()``. Every position is defined, and ``value`` keeps its
        values.

    Notes
    -----
    :func:`~cuda.coop.tile.reduce` has the rules for each parameter and the
    shape of every result.

    See Also
    --------
    :cpp:class:`cub::WarpReduce`
        The CUB class behind the default algorithm.
    :cpp:class:`cub::WarpReduceBatched`
        The CUB class behind the default algorithm for the ``float64`` tiles
        that :func:`~cuda.coop.tile.reduce` names.
    :cpp:class:`cub::BlockReduce`
        The CUB class behind the two raking algorithms.

    Examples
    --------
    ``values`` is a tile loaded in a ``cuda.tile`` kernel, and ``matrix`` is
    a tile of shape ``(8, 128)``:

    .. code-block:: python

        total = coop.sum(values)
        repeated = coop.sum(values, broadcast=True)
        row_sums = coop.sum(matrix, axis=1, algorithm="raking")
    """

def merge_sort_keys(
    keys: _Tile,
    /,
    *,
    descending: bool | None = None,
    valid_items: _RuntimeInt | None = None,
    oob_default: _RuntimeNumber | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Sort the keys of a tile.

    The result holds the keys from the smallest to the largest, or from the
    largest to the smallest with ``descending=True``.
    :func:`~cuda.coop.tile.merge_sort_pairs` carries a value with each key.

    Parameters
    ----------
    keys : Tile
        A one-dimensional tile of ``N`` keys, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. A tile of 32 keys sorts in
        any kernel. When CUB provides ``WarpShuffleSort``, one warp can sort
        32, 64 or 128 keys regardless of the kernel's thread count. Other
        extents must be multiples of the kernel's thread count, as for
        :func:`~cuda.coop.tile.scan`. With older headers, 64 keys require
        ``num_worker_warps=2`` or ``num_worker_warps=1`` on CUDA 13.5. The
        longest tile a sort takes depends on the size of its keys in bytes.
        A tile whose keys take 65536 bytes compiles, which is 8192 ``int64``
        keys or 16384 ``int32`` keys. A tile of twice that size stops
        ``ct.launch`` with a ``CompilerExecutionError`` that says
        ``failed to compile Tile IR program``.
    descending : bool, optional
        ``True`` sorts from the largest key to the smallest. ``False`` and
        ``None``, the default, sort from the smallest to the largest. A
        Python boolean, fixed when the kernel is compiled.
    valid_items : int or Tile, optional
        How many keys the sort reads, from 0 to ``N``. It reads the keys at
        positions 0 to ``valid_items - 1`` and reads ``oob_default`` at
        every later position. By default it reads all ``N`` keys. A Python
        integer, a runtime integer scalar, or a runtime tile of one element
        with an integer element type. Pass it together with ``oob_default``.
    oob_default : int, float or Tile, optional
        The key the sort reads at each position from ``valid_items`` on. A
        Python number, a runtime scalar or a runtime tile of one element.
        :mod:`cuda.coop.tile` says how each form is checked and converted.
        For floating-point keys it can be ``float("inf")`` or
        ``-float("inf")``. Pass it together with ``valid_items``.
    methods : tuple, optional
        ``descending``, ``valid_items`` and ``oob_default`` as a tuple of
        names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``keys``. Every
        position is defined. With ``valid_items``, the result holds the
        first ``valid_items`` keys and ``N - valid_items`` copies of
        ``oob_default``, all ``N`` in order. ``keys`` keeps its values.

    Notes
    -----
    The copies of ``oob_default`` are sorted with the keys. Pass a value
    that sorts after every key the sort reads: larger than each of them, or
    smaller than each of them with ``descending=True``. The first
    ``valid_items`` positions of the result then hold those keys in order,
    and every later position holds ``oob_default``. A value that sorts
    before a key comes before that key in the result. With a ``valid_items``
    of 0, every position of the result holds ``oob_default``.

    A call that passes only one of ``valid_items`` and ``oob_default`` is
    rejected when the kernel is compiled, and so is a Python integer
    ``valid_items`` outside 0 to ``N``. A runtime ``valid_items`` outside
    that range stops the kernel with a trap. The program sees
    ``unspecified launch failure`` when it next waits for the kernel, as it
    does to read a result, and every later launch in the same process
    fails.

    Floating-point keys are compared in numeric order, with ``-0.0`` equal
    to ``+0.0``. Negative infinity is smaller than every other key, and
    positive infinity is larger. A tile that holds a NaN has no defined
    result: its other keys can come back out of order or changed.

    The messages for a length that the kernel cannot take are those of
    :func:`~cuda.coop.tile.scan`.

    See Also
    --------
    :cpp:class:`cub::BlockMergeSort`
        Sorts keys when the compiler selects a block implementation.
    :cpp:class:`cub::WarpMergeSort`
        Sorts 32 keys when the ``WarpShuffleSort`` header is unavailable.

    Examples
    --------
    ``keys`` is a tile of 256 scores loaded in a ``cuda.tile`` kernel, and
    ``count`` is an integer the kernel receives as an argument. The first
    call sorts the 256 scores from the largest to the smallest. The second
    sorts the first ``count`` scores from the smallest to the largest, and
    every later position of ``first`` holds 2147483647:

    .. code-block:: python

        largest_first = coop.merge_sort_keys(keys, descending=True)
        first = coop.merge_sort_keys(
            keys, valid_items=count, oob_default=2147483647
        )
    """

def merge_sort_pairs(
    keys: _Tile,
    values: _Tile,
    /,
    *,
    descending: bool | None = None,
    valid_items: _RuntimeInt | None = None,
    oob_default: _RuntimeNumber | None = None,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Sort the keys of a tile, each with its value.

    ``values`` holds one value for each key, such as the key's id. One
    result holds the keys in order, and the other holds the value of each
    key at the position of that key.

    Parameters
    ----------
    keys : Tile
        A tile of 32 keys accepts any worker count. Longer tiles must be
        multiples of the kernel's thread count.
    values : Tile
        A tile with the shape of ``keys``, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. Its element type can differ
        from that of ``keys``.
    descending : bool, optional
        ``True`` sorts from the largest key to the smallest. From the
        smallest to the largest by default.
    valid_items : int or Tile, optional
        How many keys and values the sort reads, counted from position 0.
        All of them by default. Pass it together with ``oob_default``.
    oob_default : int, float or Tile, optional
        The key the sort reads at each position from ``valid_items`` on. It
        is a key, so it is checked and converted for the element type of
        ``keys``. The value the sort reads at those positions is 0.
    methods : tuple, optional
        ``descending``, ``valid_items`` and ``oob_default`` as a tuple of
        names and values.

    Returns
    -------
    tuple[Tile, Tile]
        The keys in order, then their values: two new tiles with the shapes
        and element types of ``keys`` and ``values``. Every position of both
        is defined. Position ``i`` of the second holds the value that came
        with the key at position ``i`` of the first, and 0 where that key is
        a copy of ``oob_default``. ``keys`` and ``values`` keep their values.

    Notes
    -----
    :func:`~cuda.coop.tile.merge_sort_keys` has the rules for
    ``descending``, ``valid_items`` and ``oob_default``.

    Keys that are equal come with their values in an order that is not
    specified. An ``oob_default`` equal to a key the sort reads is one more
    copy of that key, so its value of 0 can come before or after the value
    that the key came with. Pass an ``oob_default`` that no such key equals
    to keep the zeros apart from the values that came with keys.

    The size limit of ``keys`` holds for ``values`` as well. A tile of 16384
    ``int32`` keys compiles with ``int32`` values and does not compile with
    ``int64`` values.

    See Also
    --------
    :cpp:class:`cub::BlockMergeSort`
        Sorts tiles of more than 32 key-value pairs.
    :cpp:class:`cub::WarpMergeSort`
        Sorts 32 pairs when the ``WarpBitonicSort`` header is unavailable.
        With that header, ``WarpBitonicSort`` sorts the pairs in one warp.

    Examples
    --------
    ``keys`` and ``values`` are tiles of 256 scores and their ids loaded in
    a ``cuda.tile`` kernel, and ``count`` is an integer the kernel receives
    as an argument. The first call sorts the scores from the smallest to the
    largest and keeps each id with its score. The second sorts the first
    ``count`` scores from the largest to the smallest. Every later position
    of ``ranked`` holds -1, and the same positions of ``ranked_ids`` hold 0:

    .. code-block:: python

        ordered_keys, ordered_values = coop.merge_sort_pairs(keys, values)
        ranked, ranked_ids = coop.merge_sort_pairs(
            keys, values, descending=True, valid_items=count, oob_default=-1
        )
    """

def radix_sort_keys(
    keys: _Tile,
    /,
    *,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    descending: bool | None = None,
    radix_bits: int | None = None,
    memoize_outer_scan: bool | None = None,
    inner_scan_algorithm: str | None = None,
    smem_config: str | int | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Sort the keys of a tile.

    The result holds the keys from the smallest to the largest, or from the
    largest down with ``descending=True``. ``begin_bit`` and ``end_bit``
    sort the keys by some of their bits.
    :func:`~cuda.coop.tile.radix_sort_pairs` moves a value with each key,
    and :func:`~cuda.coop.tile.radix_rank_keys` returns the position of each
    key in the order and moves nothing.

    Parameters
    ----------
    keys : Tile
        A one-dimensional tile of ``N`` keys, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a multiple of the
        kernel's thread count, as for :func:`~cuda.coop.tile.scan`. With
        CUDA 13.5 a tile of 256 keys needs no worker hint, a tile of 64
        needs ``num_worker_warps=2`` or ``num_worker_warps=1``, and a tile
        of 32 needs ``num_worker_warps=1``. How long a tile can be depends
        on the key type. With CUDA 13.5 and no worker hint, 8192 ``int64``
        keys, 16384 ``int32`` keys and 32768 ``int16`` keys compile, and
        16384 ``int64`` keys and 32768 ``int32`` keys do not.
    begin_bit : int or Tile, optional
        The lowest bit to sort by, counting from the lowest bit of the key.
        The default is 0.
    end_bit : int or Tile, optional
        The bit after the highest one to sort by. The default is the width
        of the key type, so a call with neither bound sorts by whole keys.
        ``begin_bit`` is at least 0 and at most ``end_bit``, and ``end_bit``
        is at most the width of the key type. Either can be passed without
        the other. Each is a Python integer, a runtime integer scalar, or a
        runtime tile with an integer element type that holds one value: a
        tile of rank zero or of shape ``(1,)``.
    descending : bool, optional
        ``True`` sorts from the largest key down. ``False`` and ``None``,
        the default, sort from the smallest up. A Python value, fixed when
        the kernel is compiled, as is every option below.
    radix_bits : int, optional
        How many bits the sort handles in each pass over the keys, from 1
        to 8. The default is 4. The sort makes as many passes as the range
        of bits needs. The scratch space a call needs about doubles with
        each added bit and grows with the kernel's thread count. With CUDA
        13.5 a sort of 128 keys with no worker hint compiles with 8. A sort
        of 256 keys under ``num_worker_warps=8`` compiles with 7 and fails
        with 8, and a sort of 1024 keys under ``num_worker_warps=32``
        compiles with 5 and fails with 6. The failure is a
        ``CompilerExecutionError`` from ``ct.launch`` that says
        ``failed to compile Tile IR program``.
    memoize_outer_scan : bool, optional
        ``True``, the default, or ``False``: the ``MemoizeOuterScan``
        parameter of ``cub::BlockRadixSort``.
    inner_scan_algorithm : str, optional
        ``"warp_scans"``, the default, ``"raking"`` or ``"raking_memoize"``:
        the ``cub::BlockScan`` algorithm that CUB uses inside the sort.
    smem_config : str or int, optional
        The width of the words that CUB packs its digit counters into, in
        scratch space: ``"four_byte"``, the default, or ``"eight_byte"``.
        ``"default"``, ``"4"`` and ``4`` also select four bytes, and
        ``"8"`` and ``8`` select eight.
    methods : tuple, optional
        The seven keywords above as a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``keys`` that holds
        the keys in order. ``keys`` keeps its values.

    Notes
    -----
    Keys that are equal in the compared bits keep the order they have in
    ``keys``, in an ascending sort and in a descending one. A sort by some
    of the bits returns whole keys. When ``begin_bit`` equals ``end_bit`` no
    bit is compared, and the result is a copy of ``keys``.

    Integer keys sort by value, so the negative keys of a signed type come
    first in an ascending sort. Floating-point keys sort by value, with
    ``-0.0`` equal to ``+0.0``. In an ascending sort a NaN whose sign bit is
    set comes before every other key, and a NaN whose sign bit is clear
    comes after every other key. Each key of the result has the bit pattern
    it had in ``keys``.

    ``begin_bit`` and ``end_bit`` count the bits of CUB's radix order. For an
    unsigned key those are the key's own bits. A signed integer has its sign
    bit flipped. A floating-point key has its sign bit flipped when that bit
    is clear and every bit flipped when it is set, with ``-0.0`` taken as
    ``+0.0``.

    A Python integer outside the range of a bound is rejected when the
    kernel is compiled. A runtime value outside its range stops the kernel
    with a trap. The program sees ``unspecified launch failure`` when it
    next waits for the kernel, as it does to read a result, and every later
    launch in the same process fails.

    ``radix_bits``, ``memoize_outer_scan``, ``inner_scan_algorithm`` and
    ``smem_config`` choose how CUB does the work. The result is the same
    for every value of them.

    The messages for a length that the kernel cannot take are those of
    :func:`~cuda.coop.tile.scan`. A tile of more than 65535 keys is rejected
    when the kernel is compiled, with a message that says ``tile size must
    not exceed 65535``.

    See Also
    --------
    :cpp:class:`cub::BlockRadixSort`
        The CUB class behind the call.

    Examples
    --------
    ``keys`` is a tile of 256 integers loaded in a ``cuda.tile`` kernel.
    ``packed`` is a tile of 256 grid cells, each ``row * 16 + column``, and
    ``row_bit`` is an integer the kernel receives as an argument, here 4.
    The second call sorts the cells by column, and the third by row:

    .. code-block:: python

        ordered = coop.radix_sort_keys(keys)
        by_column = coop.radix_sort_keys(packed, end_bit=4)
        by_row = coop.radix_sort_keys(packed, begin_bit=row_bit)
    """

def radix_sort_pairs(
    keys: _Tile,
    values: _Tile,
    /,
    *,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    descending: bool | None = None,
    radix_bits: int | None = None,
    memoize_outer_scan: bool | None = None,
    inner_scan_algorithm: str | None = None,
    smem_config: str | int | None = None,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Sort the keys of a tile, and move a value with each key.

    ``values`` holds one value for each key, such as the key's id. The keys
    are sorted as :func:`~cuda.coop.tile.radix_sort_keys` sorts them, and
    each value comes out at the position of its key.

    Parameters
    ----------
    keys : Tile
        The tile of keys.
    values : Tile
        A tile with the shape of ``keys``, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. Its element type can differ
        from that of ``keys``.
    begin_bit : int or Tile, optional
        The lowest bit to sort the keys by. Bit 0 by default.
    end_bit : int or Tile, optional
        The bit after the highest one to sort by. The width of the key type
        by default.
    descending : bool, optional
        ``True`` sorts from the largest key down.
    radix_bits : int, optional
        How many bits the sort handles in each pass, from 1 to 8.
    memoize_outer_scan : bool, optional
        The ``MemoizeOuterScan`` parameter of ``cub::BlockRadixSort``.
    inner_scan_algorithm : str, optional
        The ``cub::BlockScan`` algorithm that CUB uses inside the sort.
    smem_config : str or int, optional
        The width of the words that CUB packs its digit counters into.
    methods : tuple, optional
        The seven keywords above as a tuple of names and values.

    Returns
    -------
    tuple[Tile, Tile]
        The sorted keys, then their values: two new tiles with the shapes
        and element types of ``keys`` and ``values``. Position ``i`` of the
        second holds the value that came with the key at position ``i`` of
        the first. ``keys`` and ``values`` keep their values.

    Notes
    -----
    :func:`~cuda.coop.tile.radix_sort_keys` has the rules for each parameter
    and for the order of the keys.

    The values of keys that are equal in the compared bits come out in the
    order they have in ``values``. When ``begin_bit`` equals ``end_bit``
    the two results are copies of ``keys`` and ``values``.

    See Also
    --------
    :cpp:class:`cub::BlockRadixSort`
        The CUB class behind the call.

    Examples
    --------
    ``keys`` and ``values`` are tiles of 256 scores and their ids loaded in
    a ``cuda.tile`` kernel. ``best`` holds the scores from the largest down,
    and ``best_ids`` the id of each:

    .. code-block:: python

        best, best_ids = coop.radix_sort_pairs(keys, values, descending=True)
    """

def histogram_256(
    samples: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Count how many samples of a tile hold each of the 256 byte values.

    Position ``b`` of the result is the number of samples equal to ``b``.
    The call is the same as :func:`~cuda.coop.tile.histogram` with
    ``bins=256``.

    Parameters
    ----------
    samples : Tile
        A one-dimensional tile of ``uint8`` samples. Every position is a
        sample.
    methods : tuple, optional
        ``None`` or ``()``. A histogram has no option to pass here.

    Returns
    -------
    Tile
        A new tile of 256 counts of element type ``int32``. Every position
        is defined, and the counts add up to the length of ``samples``.
        ``samples`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.histogram` has the rules for each parameter,
    including the tile lengths a histogram takes.

    See Also
    --------
    :cpp:class:`cub::BlockHistogram`
        The CUB class behind the call.

    Examples
    --------
    ``first`` is a tile of 256 characters loaded in a ``cuda.tile`` kernel.
    The result has one count for each value a byte can hold:

    .. code-block:: python

        every_byte = coop.histogram_256(first)
    """

def histogram(
    samples: _Tile,
    /,
    *,
    bins: int = 256,
    methods: _Methods | None = None,
) -> _Tile:
    """Count how many samples of a tile hold each value.

    Position ``b`` of the result is the number of samples equal to ``b``.
    The result has one position for each bin, so its length is ``bins``
    whatever the length of ``samples``.
    :func:`~cuda.coop.tile.histogram_256` is the same call with 256 bins.

    Parameters
    ----------
    samples : Tile
        A one-dimensional tile of ``N`` samples of element type ``uint8``.
        Every position is a sample, and no argument leaves positions out.
    bins : int, optional
        The number of bins: 32, 64, 128 or 256, the default. A Python
        integer, fixed when the kernel is compiled.
    methods : tuple, optional
        ``None`` or ``()``. A histogram has no option to pass here.

    Returns
    -------
    Tile
        A new tile of ``bins`` counts of element type ``int32``. The counts
        add up to the number of samples below ``bins``. A bin with no
        matching sample holds 0. ``samples`` keeps its values.

    Notes
    -----
    Each call starts from zero and counts one tile. To count several tiles
    together, add their results.

    In a partly filled tile the padding is counted too. Load the tile with
    ``padding_mode=ct.PaddingMode.ZERO``, and each padded position adds one
    to bin 0. With the default padding of ``ct.load`` those positions hold
    undetermined values.

    Both ``N`` and ``bins`` are multiples of the kernel's thread count, as
    for :func:`~cuda.coop.tile.scan`.

    ====================  =======  ================  ==============
    ``num_worker_warps``  Threads  ``bins``          Smallest ``N``
    ====================  =======  ================  ==============
    Left out              128      128, 256          128
    1                     32       32, 64, 128, 256  32
    2                     64       64, 128, 256      64
    4                     128      128, 256          128
    8                     256      256               256
    ====================  =======  ================  ==============

    A kernel with ``num_worker_warps=16`` or ``num_worker_warps=32`` can
    hold no histogram. Every call in a kernel runs with the kernel's one
    thread count, so a histogram of 32 bins beside a
    :func:`~cuda.coop.tile.histogram_256` needs ``num_worker_warps=1``. A
    call whose ``N`` or ``bins`` is not a multiple of the kernel's thread
    count stops ``ct.launch`` with a ``CompilerExecutionError`` that says
    ``failed to compile Tile IR program``. That message does not name the
    call.

    The other mistakes are rejected when the kernel is compiled:

    * Another number of bins:
      ``coop.histogram bins must be 32, 64, 128, or 256``.
    * A number of bins computed while the kernel runs:
      ``bins must be a compile-time constant``.
    * Another element type: ``coop.histogram expects uint8 input``.
    * A tile of fewer than 32 samples: a message that begins
      ``coop.histogram requires a block-thread count``.

    See Also
    --------
    :cpp:class:`cub::BlockHistogram`
        The CUB class behind the call. A histogram uses its
        ``BLOCK_HISTO_ATOMIC`` algorithm, and no option selects another.

    Examples
    --------
    ``samples`` is a tile of 256 characters loaded in a ``cuda.tile``
    kernel. The result has 128 counts, one for each character code below
    128:

    .. code-block:: python

        counts = coop.histogram(samples, bins=128)

    ``first`` and ``second`` are two such tiles, and ``total`` counts both:

    .. code-block:: python

        total = (
            coop.histogram(first, bins=128) + coop.histogram(second, bins=128)
        )
    """

def run_length_decode(
    run_values: _Tile,
    run_lengths: _Tile,
    /,
    *,
    decoded_items: int,
    decoded_window_offset: int | _Tile = 0,
    methods: _Methods | None = None,
) -> _Tile:
    """Decode a window of the sequence that runs of values stand for.

    Run ``i`` is the value ``run_values[i]`` repeated ``run_lengths[i]``
    times, and the runs follow one another in the order of the tiles. The
    values ``[7, 4, 9]`` with the lengths ``[3, 1, 2]`` stand for
    ``7, 7, 7, 4, 9, 9``. The result has ``decoded_items`` positions and
    holds that sequence from item ``decoded_window_offset`` on.
    :func:`~cuda.coop.tile.run_length_decode_with_offsets` also returns the
    offset of each item in its run.

    Parameters
    ----------
    run_values : Tile
        A one-dimensional tile of ``N`` values, one for each run, in any of
        the twelve numeric element types of :mod:`cuda.coop.tile`.
    run_lengths : Tile
        How many times each value repeats: a tile with the shape of
        ``run_values`` and the element type ``uint32`` or ``uint64``. A run
        of length 0 adds nothing to the sequence, so a tile with fewer runs
        than positions ends with runs of length 0. Two rules are not
        checked: runs of length 0 come after every other run, and the
        lengths add up to a number that fits their element type.
    decoded_items : int
        The length of the result: a Python integer, fixed when the kernel
        is compiled, that is a power of two and at least 32. It can be
        smaller or larger than ``N``. ``N`` and ``decoded_items`` are both
        multiples of the kernel's thread count, as for
        :func:`~cuda.coop.tile.scan`. With CUDA 13.5, lengths of 128 or
        more need no worker hint. When either length is 64 the kernel needs
        ``num_worker_warps=2`` or ``num_worker_warps=1``, and when either
        is 32 it needs ``num_worker_warps=1``. The longest run tiles depend
        on the sizes of the two element types. With ``int32`` values and
        ``uint32`` lengths, tiles of 8192 runs compile and tiles of 16384
        runs do not. With ``float64`` values and ``uint64`` lengths, tiles
        of 4096 runs compile and tiles of 8192 runs do not. A result of
        16384 positions compiles.
    decoded_window_offset : int or Tile, optional
        The item of the sequence that position 0 of the result holds,
        counted from 0. The default, 0, is the first item. It takes three
        forms:

        * A Python integer from 0 to the largest value of the element type
          of ``run_lengths``, checked when the kernel is compiled. ``True``
          and ``False`` are rejected.
        * A runtime integer scalar, which the kernel computes or receives
          as an argument. It is converted to the element type of
          ``run_lengths``, and its value is not checked.
        * A runtime tile of one element with an integer element type,
          converted the same way. An offset too large for a signed 32-bit
          integer is passed in an array and loaded as such a tile, because
          ``ct.launch`` raises ``OverflowError`` for a Python integer of
          that size.

        With a runtime offset, one compiled kernel decodes a different
        window at each launch.
    methods : tuple, optional
        The family has no options to pass this way. Leave it out, or pass
        ``None`` or ``()``.

    Returns
    -------
    Tile
        A new tile of shape ``(decoded_items,)`` with the element type of
        ``run_values``. Position ``p`` holds item
        ``decoded_window_offset + p`` of the sequence. A position past the
        last item holds 0, so the whole result is zeros when the window
        starts after the last item or when every run has length 0. Every
        position is defined, and both inputs keep their values.

    Notes
    -----
    The kernel still runs when a run of length 0 comes before a longer run,
    or when the lengths add up to more than their element type holds. The
    values of its result are then not specified.

    No offset stops the kernel. A runtime offset of -1 becomes the largest
    value of the element type of ``run_lengths``, and the result is zeros.

    A decoded value is a copy of its run's value, so a NaN or a ``-0.0``
    comes out unchanged. A 0 in the result is either such a copy or a
    position past the last item, and the result does not say which.
    :func:`~cuda.coop.tile.run_length_decode_with_offsets` marks the
    positions past the last item.

    Calls with the offsets 0, ``decoded_items``, ``2 * decoded_items`` and
    so on return consecutive pieces of the sequence. Each block decodes the
    tiles it loaded, and nothing carries over from one block to the next.

    A run tile length or a ``decoded_items`` that is not a power of two of
    at least 32 is rejected when the kernel is compiled. The message says
    ``run and decoded extents``. A length that is not a multiple of the
    kernel's thread count stops ``ct.launch`` with a
    ``CompilerExecutionError`` that says ``failed to compile Tile IR
    program``, and so do run tiles that are too long. That message does not
    name the call.

    See Also
    --------
    :cpp:class:`cub::BlockRunLengthDecode`
        The CUB class behind the call.

    Examples
    --------
    ``run_values`` and ``run_lengths`` are tiles of 128 runs loaded in a
    ``cuda.tile`` kernel, and ``window`` is the index of the block,
    ``ct.bid(0)``. ``first`` holds items 0 to 255 of the sequence, and
    ``piece`` holds the 256 items of the block's own window:

    .. code-block:: python

        first = coop.run_length_decode(
            run_values, run_lengths, decoded_items=256
        )
        piece = coop.run_length_decode(
            run_values,
            run_lengths,
            decoded_items=256,
            decoded_window_offset=window * 256,
        )
    """

def run_length_decode_with_offsets(
    run_values: _Tile,
    run_lengths: _Tile,
    /,
    *,
    decoded_items: int,
    decoded_window_offset: int | _Tile = 0,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Decode a window of the sequence, with each item's offset in its run.

    The same as :func:`~cuda.coop.tile.run_length_decode`, with a second
    result: the offset of each item, which counts the items of its run that
    come before it. The values ``[7, 4, 9]`` with the lengths ``[3, 1, 2]``
    stand for ``7, 7, 7, 4, 9, 9``, whose offsets are ``0, 1, 2, 0, 0, 1``.

    Parameters
    ----------
    run_values : Tile
        The tile with the value of each run.
    run_lengths : Tile
        A tile with the shape of ``run_values`` that holds the length of
        each run, as ``uint32`` or ``uint64``.
    decoded_items : int
        The length of each result, a Python integer.
    decoded_window_offset : int or Tile, optional
        The item of the sequence that position 0 of each result holds. The
        first item by default.
    methods : tuple, optional
        Leave it out, or pass ``None`` or ``()``.

    Returns
    -------
    tuple[Tile, Tile]
        The decoded values, then their offsets: two new tiles of shape
        ``(decoded_items,)``. The values are those that
        :func:`~cuda.coop.tile.run_length_decode` returns. The offsets have
        the element type of ``run_lengths``. An offset counts from the first
        item of the run, also when the window starts inside that run. A
        position past the last item holds the value 0 and, as its offset,
        the largest value of that element type: 4294967295 for ``uint32``
        and 18446744073709551615 for ``uint64``. Both inputs keep their
        values.

    Notes
    -----
    :func:`~cuda.coop.tile.run_length_decode` has the rules for each
    parameter.

    No item has the largest value as its offset. The number of items in a
    result is therefore the position of the first such offset, and a result
    without one holds an item at every position.

    Two neighboring runs with the same value stay two runs, and the offsets
    start again at 0 at the second.

    See Also
    --------
    :cpp:class:`cub::BlockRunLengthDecode`
        The CUB class behind the call.

    Examples
    --------
    ``run_values`` and ``run_lengths`` are tiles of 128 runs loaded in a
    ``cuda.tile`` kernel. They begin with the values ``7, 4, 9`` and the
    ``uint32`` lengths ``3, 1, 2``, and every other run has length 0:

    .. code-block:: python

        values, offsets = coop.run_length_decode_with_offsets(
            run_values, run_lengths, decoded_items=256, decoded_window_offset=2
        )

    The window starts at the third 7. ``values`` begins ``7, 4, 9, 9`` and
    ``offsets`` begins ``2, 0, 0, 1``. The other 252 positions of ``values``
    hold 0, and those of ``offsets`` hold 4294967295, the largest
    ``uint32``.
    """

def discontinuity_flag_heads(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Flag where each run of equal values begins in a tile.

    A flag is 1 at position 0 and wherever a value differs from the value
    before it, and 0 elsewhere.
    :func:`~cuda.coop.tile.discontinuity_flag_tails` flags where each run
    ends, and :func:`~cuda.coop.tile.discontinuity_flag_heads_and_tails`
    returns both sets of flags.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a multiple of the
        kernel's thread count, as for :func:`~cuda.coop.tile.scan`. With
        CUDA 13.5 a tile of 256 values needs no worker hint, a tile of 64
        needs ``num_worker_warps=2`` or ``num_worker_warps=1``, and a tile
        of 32 needs ``num_worker_warps=1``.
    methods : tuple, optional
        Takes no option. Leave it out, or pass ``None`` or ``()``.

    Returns
    -------
    Tile
        A new tile of ``int32`` flags with the shape of ``value``, whatever
        the element type of ``value``. Every position holds 0 or 1, and
        ``value`` keeps its values.

    Notes
    -----
    The call sees one tile. Position 0 is flagged whatever the tile before
    it in the array holds, so no run continues from one tile into the next.

    Two values are in one run when they compare equal. ``-0.0`` equals
    ``0.0``. A NaN equals no value, another NaN included, so each NaN is a
    run of its own.

    The sum of the flags is the number of runs in the tile, and their
    running sum numbers the runs from 1.

    The comparison is fixed. The call takes no predicate and no value to
    compare position 0 with.

    ``ct.store`` writes the flags to an ``int32`` or ``int64`` array. It
    rejects a ``uint8`` or ``bool`` array.

    A tile of another rank, a tile of fewer than 32 values, a ``bool`` tile
    and a ``methods`` tuple that is not empty are each rejected when the
    kernel is compiled. Each message names the function. The message for a
    length that the kernel cannot take is that of
    :func:`~cuda.coop.tile.scan`.

    See Also
    --------
    :cpp:class:`cub::BlockDiscontinuity`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 256 labels loaded in a ``cuda.tile`` kernel.
    ``run_ids`` holds the number of the run each label is in:

    .. code-block:: python

        heads = coop.discontinuity_flag_heads(values)
        run_ids = coop.inclusive_sum(heads)
    """

def discontinuity_flag_tails(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Flag where each run of equal values ends in a tile.

    A flag is 1 at the last position and wherever a value differs from the
    value after it, and 0 elsewhere. The same as
    :func:`~cuda.coop.tile.discontinuity_flag_heads` with the value after
    each position in place of the value before it.

    Parameters
    ----------
    value : Tile
        The tile of values.
    methods : tuple, optional
        Takes no option.

    Returns
    -------
    Tile
        A new tile of ``int32`` flags with the shape of ``value``. Every
        position holds 0 or 1, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.discontinuity_flag_heads` has the rules for the
    tile, including the lengths a flag call takes, and for how values are
    compared.

    The last position is flagged whatever the next tile in the array holds.
    When a tile is loaded past the end of its array, the padding takes part
    like any value. The flag at the last position that holds data then
    compares the value there with the first padding value.

    See Also
    --------
    :cpp:class:`cub::BlockDiscontinuity`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 256 readings loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        tails = coop.discontinuity_flag_tails(values)
    """

def discontinuity_flag_heads_and_tails(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Flag where each run of equal values begins and where it ends.

    One call returns the flags of
    :func:`~cuda.coop.tile.discontinuity_flag_heads` and those of
    :func:`~cuda.coop.tile.discontinuity_flag_tails`.

    Parameters
    ----------
    value : Tile
        The tile of values.
    methods : tuple, optional
        Takes no option.

    Returns
    -------
    tuple[Tile, Tile]
        The head flags, then the tail flags: two new tiles of ``int32`` with
        the shape of ``value``. Each holds what its own function returns for
        the same tile. ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.discontinuity_flag_heads` has the rules for the
    tile, including the lengths a flag call takes, and for how values are
    compared.

    See Also
    --------
    :cpp:class:`cub::BlockDiscontinuity`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 256 readings loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        heads, tails = coop.discontinuity_flag_heads_and_tails(values)
    """

def adjacent_difference_subtract_left(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Subtract from each value of a tile the value before it.

    Position 0 has no value before it and holds ``value[0]``. Position ``i``
    holds ``value[i] - value[i - 1]``.
    :func:`~cuda.coop.tile.adjacent_difference_subtract_right` subtracts the
    value after each position.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a power of two from
        32 up. The kernel's worker hint does not limit it: a tile of 32
        values compiles with no hint and with ``num_worker_warps=8``.
    methods : tuple, optional
        Takes no option. Leave it out, or pass ``None`` or ``()``.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position holds a result, and ``value`` keeps its values.

    Notes
    -----
    The call sees one tile. Position 0 holds ``value[0]`` whatever the tile
    before it in the array holds.

    A difference is computed in the element type of ``value``, with no wider
    type along the way. An unsigned difference wraps around: ``3 - 5`` is
    254 in a tile of ``uint8``. A signed difference that does not fit the
    element type has no defined value, so choose an element type wide enough
    for the largest difference. A floating-point difference is rounded to
    the element type. It is NaN when either value is NaN, and for infinity
    minus infinity.

    The subtraction is fixed. The call takes no other operation and no value
    to subtract from position 0.

    A tile of another rank, a tile of fewer than 32 values, a ``bool`` tile
    and a ``methods`` tuple that is not empty are each rejected when the
    kernel is compiled. Each message names the function.

    See Also
    --------
    :cpp:class:`cub::BlockAdjacentDifference`
        The CUB class whose ``SubtractLeft`` gives the same result.

    Examples
    --------
    ``values`` is a tile of 256 readings loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        differences = coop.adjacent_difference_subtract_left(values)
    """

def adjacent_difference_subtract_right(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Subtract from each value of a tile the value after it.

    Position ``i`` holds ``value[i] - value[i + 1]``. The last position has
    no value after it and holds its own value. The same as
    :func:`~cuda.coop.tile.adjacent_difference_subtract_left` with the value
    after each position in place of the value before it.

    Parameters
    ----------
    value : Tile
        The tile of values.
    methods : tuple, optional
        Takes no option.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Every
        position holds a result, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.adjacent_difference_subtract_left` has the rules
    for the tile and for how a difference is computed.

    The last position holds its own value whatever the next tile in the
    array holds. When a tile is loaded past the end of its array, the
    padding takes part like any value. The result at the last position that
    holds data is then its value minus the first padding value.

    See Also
    --------
    :cpp:class:`cub::BlockAdjacentDifference`
        The CUB class whose ``SubtractRight`` gives the same result.

    Examples
    --------
    ``values`` is a tile of 256 readings loaded in a ``cuda.tile`` kernel:

    .. code-block:: python

        right = coop.adjacent_difference_subtract_right(values)
    """

def exchange_striped_to_blocked(
    value: _Tile,
    /,
    *,
    block_threads: int,
    methods: _Methods | None = None,
) -> _Tile:
    """Regroup a tile so values ``block_threads`` apart become neighbors.

    With ``B = block_threads`` the result holds ``B`` groups of ``N // B``
    values. Group ``t`` holds the values from positions ``t``, ``t + B``,
    ``t + 2 * B`` and so on. On a tile that holds 0 to 255,
    ``block_threads=128`` gives ``0, 128, 1, 129`` and so on.
    :func:`~cuda.coop.tile.exchange_blocked_to_striped` does the opposite.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a multiple of
        ``block_threads``. With ``block_threads=128`` a tile of 8192
        ``int64`` values compiles, and a tile of 16384 does not.
    block_threads : int
        The kernel's thread count, the number of threads that run each
        block. With CUDA 13.5 that count is 128 unless the kernel carries a
        worker hint: ``@ct.kernel(num_worker_warps=W)`` makes it ``32 * W``.
        A Python integer with no default, fixed when the kernel is compiled.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. With
        ``I = N // B``, position ``t * I + j`` holds ``value[j * B + t]``
        for ``t`` from 0 to ``B - 1`` and ``j`` from 0 to ``I - 1``. Every
        position is defined, each value appears once, and ``value`` keeps
        its values.

    Notes
    -----
    ``block_threads`` changes the result. On the same 256 values,
    ``block_threads=64`` in a kernel with ``num_worker_warps=2`` gives
    ``0, 64, 128, 192, 1, 65`` and so on. When ``block_threads`` is ``N``,
    the result holds the values in their own order.

    A ``block_threads`` that is not a Python integer multiple of 32 from 32
    to 1024, or that does not divide ``N``, is rejected when the kernel is
    compiled, with a message that names ``block_threads``. One that is not
    the kernel's thread count stops ``ct.launch`` with a
    ``CompilerExecutionError`` that says ``failed to compile Tile IR
    program``, and so does a tile that is too long. That message does not
    name the call.

    See Also
    --------
    :cpp:class:`cub::BlockExchange`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 256 values loaded in a ``cuda.tile`` kernel with
    no worker hint:

    .. code-block:: python

        blocked = coop.exchange_striped_to_blocked(values, block_threads=128)
    """

def exchange_blocked_to_striped(
    value: _Tile,
    /,
    *,
    block_threads: int,
    methods: _Methods | None = None,
) -> _Tile:
    """Regroup a tile so neighbors end up ``block_threads`` apart.

    The opposite of :func:`~cuda.coop.tile.exchange_striped_to_blocked`: with
    the same ``block_threads`` each of the two undoes the other. On a tile
    that holds 0 to 255, ``block_threads=128`` gives ``0, 2, 4, 6`` and so
    on, and position 128 holds 1.

    Parameters
    ----------
    value : Tile
        The tile to regroup. Its length is a multiple of ``block_threads``.
    block_threads : int
        The kernel's thread count, a Python integer with no default.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. With
        ``B = block_threads`` and ``I = N // B``, position ``j * B + t``
        holds ``value[t * I + j]`` for ``t`` from 0 to ``B - 1`` and ``j``
        from 0 to ``I - 1``. Every position is defined, each value appears
        once, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.exchange_striped_to_blocked` has the rules for
    each parameter, including the tile lengths an exchange takes.

    See Also
    --------
    :cpp:class:`cub::BlockExchange`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 256 values loaded in a ``cuda.tile`` kernel with
    no worker hint:

    .. code-block:: python

        striped = coop.exchange_blocked_to_striped(values, block_threads=128)

    The second call below puts the values back, so ``restored`` equals
    ``values``:

    .. code-block:: python

        blocked = coop.exchange_striped_to_blocked(values, block_threads=128)
        restored = coop.exchange_blocked_to_striped(blocked, block_threads=128)
    """

def shuffle_up(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Give each position of a tile the value before it.

    Position 0 has no value before it and keeps its own.
    :func:`~cuda.coop.tile.shuffle_down` takes the value after each position,
    and :func:`~cuda.coop.tile.shuffle_offset` and
    :func:`~cuda.coop.tile.shuffle_rotate` take a distance.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is a multiple of the
        kernel's thread count, as for :func:`~cuda.coop.tile.scan`. With
        CUDA 13.5 a tile of 256 values needs no worker hint, a tile of 64
        needs ``num_worker_warps=2`` or ``num_worker_warps=1``, and a tile
        of 32 needs ``num_worker_warps=1``.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Position 0
        holds ``value[0]``, and position ``i`` holds ``value[i - 1]``. Every
        position is defined, and ``value`` keeps its values.

    Notes
    -----
    The last value of the tile is not in the result, and the first is in it
    twice.

    A call shifts the values of one tile. In a kernel that runs on several
    tiles, position 0 of each tile keeps its own value.

    A tile whose length is not a multiple of 32 is rejected when the kernel
    is compiled, with a message that says ``does not support tile size``. A
    multiple of 32 that is not a multiple of the kernel's thread count stops
    ``ct.launch`` with a ``CompilerExecutionError`` that says ``failed to
    compile Tile IR program``, and that message does not name the call.

    See Also
    --------
    :cpp:class:`cub::BlockShuffle`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 128 values loaded in a ``cuda.tile`` kernel.
    When it holds 0 to 127, ``previous`` begins ``0, 0, 1, 2``:

    .. code-block:: python

        previous = coop.shuffle_up(values)
    """

def shuffle_down(
    value: _Tile,
    /,
    *,
    methods: _Methods | None = None,
) -> _Tile:
    """Give each position of a tile the value after it.

    The last position has no value after it and keeps its own. The same as
    :func:`~cuda.coop.tile.shuffle_up` in the other direction.

    Parameters
    ----------
    value : Tile
        The tile to shift. Its length is a multiple of the kernel's thread
        count.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Position
        ``i`` holds ``value[i + 1]``, and the last position holds the last
        value. Every position is defined, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.shuffle_up` has the rules for each parameter,
    including the tile lengths a shift by one position takes.

    The first value of the tile is not in the result, and the last is in it
    twice.

    See Also
    --------
    :cpp:class:`cub::BlockShuffle`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 128 values loaded in a ``cuda.tile`` kernel.
    When it holds 0 to 127, ``following`` ends ``126, 127, 127``:

    .. code-block:: python

        following = coop.shuffle_down(values)
    """

def shuffle_offset(
    value: _Tile,
    /,
    *,
    distance: _RuntimeInt = 1,
    methods: _Methods | None = None,
) -> _Tile:
    """Give each position of a tile the value ``distance`` positions after it.

    A position with no value that far away keeps its own, so nothing wraps
    around. A negative ``distance`` takes the value that many positions
    before. :func:`~cuda.coop.tile.shuffle_rotate` wraps around.

    Parameters
    ----------
    value : Tile
        A one-dimensional tile of ``N`` values, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. ``N`` is the kernel's thread
        count, the number of threads that run each block. With CUDA 13.5 a
        tile of 128 values needs no worker hint, and a tile of 32, 64, 256,
        512 or 1024 values needs ``num_worker_warps=N // 32``.
    distance : int or Tile, optional
        How far away each value comes from, 1 by default, with
        ``-N < distance < N``. A Python integer, a runtime integer scalar,
        or a runtime tile with an integer element type that holds one value:
        a tile of rank zero or of shape ``(1,)``. With a runtime
        ``distance``, one compiled kernel shifts by a different distance at
        each launch.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Position
        ``i`` holds ``value[i + distance]`` when ``0 <= i + distance < N``,
        and ``value[i]`` otherwise. Every position is defined, and ``value``
        keeps its values.

    Notes
    -----
    A positive ``distance`` moves the values toward position 0 and a negative
    one toward the end. A ``distance`` of 0 returns the values in their own
    order.

    ``distance=1`` gives the result of :func:`~cuda.coop.tile.shuffle_down`
    and ``distance=-1`` that of :func:`~cuda.coop.tile.shuffle_up`. Those two
    take more tile lengths.

    A Python integer outside the range is rejected when the kernel is
    compiled, and so is a ``distance`` that is not an integer, such as
    ``True`` or ``1.0``. A runtime value outside the range stops the kernel
    with a trap. The program sees ``unspecified launch failure`` when it
    next waits for the kernel, as it does to read a result, and every later
    launch in the same process fails.

    A length that is not a multiple of 32 from 32 to 1024 is rejected when
    the kernel is compiled. The message says
    ``tile size must be a multiple of 32 in [32, 1024]``. Any other length
    that is not the kernel's thread count stops ``ct.launch`` with a
    ``CompilerExecutionError`` that says ``failed to compile Tile IR
    program``, and that message does not name the call.

    See Also
    --------
    :cpp:class:`cub::BlockShuffle`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 128 values loaded in a ``cuda.tile`` kernel with
    no worker hint. When it holds 0 to 127, ``shifted`` ends
    ``127, 125, 126, 127``:

    .. code-block:: python

        shifted = coop.shuffle_offset(values, distance=3)
    """

def shuffle_rotate(
    value: _Tile,
    /,
    *,
    distance: _RuntimeInt = 1,
    methods: _Methods | None = None,
) -> _Tile:
    """Rotate the values of a tile by ``distance`` positions.

    Each position takes the value ``distance`` positions after it. After the
    last position the count goes on from position 0, so every value stays in
    the result.

    Parameters
    ----------
    value : Tile
        The tile to rotate. Its length is the kernel's thread count, as for
        :func:`~cuda.coop.tile.shuffle_offset`.
    distance : int or Tile, optional
        How far to rotate, 1 by default, with ``0 <= distance < N``. It
        takes the forms of the ``distance`` of
        :func:`~cuda.coop.tile.shuffle_offset`.
    methods : tuple, optional
        This call takes no option in ``methods``. Leave it out or pass
        ``()``. Any other tuple is rejected when the kernel is compiled.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``value``. Position
        ``i`` holds ``value[(i + distance) % N]``. Every position is
        defined, each value appears once, and ``value`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.shuffle_offset` has the rules for each parameter,
    for the tile lengths and for a distance outside its range.

    The values move toward position 0, and no negative ``distance`` is in
    range. To move them ``r`` positions toward the end, pass ``N - r``.

    See Also
    --------
    :cpp:class:`cub::BlockShuffle`
        The CUB class behind the call.

    Examples
    --------
    ``values`` is a tile of 128 values loaded in a ``cuda.tile`` kernel with
    no worker hint, and ``distance`` is an integer the kernel receives as an
    argument. When the tile holds 0 to 127 and ``distance`` is 2,
    ``rotated`` ends ``126, 127, 0, 1``:

    .. code-block:: python

        rotated = coop.shuffle_rotate(values, distance=distance)
    """

def radix_rank_keys(
    keys: _Tile,
    /,
    *,
    begin_bit: _RuntimeInt = 0,
    end_bit: _RuntimeInt | None = None,
    radix_bits: int | None = None,
    descending: bool = False,
    memoize_outer_scan: bool | None = None,
    inner_scan_algorithm: str | None = None,
    smem_config: str | int | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Return the position each key of a tile has in sorted order.

    No key moves. Position ``i`` of the result holds the position that
    :func:`~cuda.coop.tile.radix_sort_keys` gives ``keys[i]`` in a sort by
    the same bits and in the same direction. A rank compares at most
    ``radix_bits`` bits of each key.

    Parameters
    ----------
    keys : Tile
        A one-dimensional tile of ``N`` keys in one of the eight integer
        element types, ``int8`` to ``int64`` and ``uint8`` to ``uint64``.
        A tile of 32 or 64 keys runs with any worker hint and with none. A
        longer tile is a multiple of the kernel's thread count and holds at
        most 65535 keys, as for :func:`~cuda.coop.tile.radix_sort_keys`.
        With CUDA 13.5 and no worker hint, a rank of 32768 ``int64`` keys
        compiles.
    begin_bit : int or Tile, optional
        The lowest bit to compare, counting from the lowest bit of the key.
        The default is 0.
    end_bit : int or Tile, optional
        The bit after the highest one to compare. The default is
        ``begin_bit + radix_bits``, or the width of the key type when that
        is smaller. ``begin_bit`` is at least 0 and less than ``end_bit``,
        ``end_bit`` is at most the width of the key type, and the two are
        at most ``radix_bits`` apart. Each bound takes the forms that the
        bounds of :func:`~cuda.coop.tile.radix_sort_keys` take.
    radix_bits : int, optional
        The largest number of bits a call can compare, from 1 to 16. The
        default is 4. A Python integer, fixed when the kernel is compiled.
        The scratch space a rank of more than 64 keys needs about doubles
        with each added bit. With CUDA 13.5 and no worker hint, a rank of 128
        keys compiles with 8 and fails with 9, and a rank of 32 or 64 keys
        compiles with 16. The failure is a ``CompilerExecutionError`` from
        ``ct.launch`` that says ``failed to compile Tile IR program``.
    descending : bool, optional
        ``True`` ranks the keys from the largest down. The default is
        ``False``. A Python value, fixed when the kernel is compiled.
    memoize_outer_scan : bool, optional
        ``True``, the default, or ``False``: the ``MemoizeOuterScan``
        parameter of ``cub::BlockRadixRank``.
    inner_scan_algorithm : str, optional
        ``"warp_scans"``, the default, ``"raking"`` or ``"raking_memoize"``:
        the ``cub::BlockScan`` algorithm that CUB uses inside the rank.
    smem_config : str or int, optional
        The width of the words that CUB packs its digit counters into, with
        the values that :func:`~cuda.coop.tile.radix_sort_keys` takes.
    methods : tuple, optional
        A rank takes no names in ``methods``. Leave it out, or pass ``None``
        or ``()``.

    Returns
    -------
    Tile
        A new ``int32`` tile with the shape of ``keys``. It holds each of
        the positions 0 to ``N - 1`` once. When ``ranks`` is the result and
        ``ordered`` is the sort of the same keys by the same bits and in
        the same direction, ``ordered[ranks[i]]`` is ``keys[i]``. ``keys``
        keeps its values.

    Notes
    -----
    Keys that are equal in the compared bits get neighboring positions, in
    the order they have in ``keys``.

    To order keys by more than ``radix_bits`` bits, sort them with
    :func:`~cuda.coop.tile.radix_sort_keys`.

    The bounds count the bits of CUB's radix order, as they do for a sort:
    a signed key has its sign bit flipped. A Python integer outside the
    range of a bound is rejected when the kernel is compiled, and a runtime
    value outside its range stops the kernel as it does for a sort.

    ``begin_bit`` and ``descending`` do not take ``None``.
    ``memoize_outer_scan``, ``inner_scan_algorithm`` and ``smem_config``
    choose how CUB does the work, and the result is the same for every
    value of them.

    See Also
    --------
    :cpp:class:`cub::BlockRadixRank`
        The CUB class behind the call.

    Examples
    --------
    ``packed`` is a tile of 256 grid cells loaded in a ``cuda.tile``
    kernel, each ``row * 16 + column``, and ``row_bit`` is an integer the
    kernel receives as an argument, here 4. The first call ranks the cells
    by bits 0 to 3, their column. The second ranks them by bits 4 to 7,
    their row, from the last row down:

    .. code-block:: python

        column_ranks = coop.radix_rank_keys(packed)
        row_ranks = coop.radix_rank_keys(
            packed, begin_bit=row_bit, descending=True
        )
    """

def topk_max_keys(
    keys: _Tile,
    /,
    *,
    k: _RuntimeInt,
    valid_items: _RuntimeInt | None = None,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Select the ``k`` largest keys of a tile.

    The selected keys fill the first positions of the result, in no
    particular order. :func:`~cuda.coop.tile.topk_min_keys` selects the
    smallest keys, and :func:`~cuda.coop.tile.topk_max_pairs` and
    :func:`~cuda.coop.tile.topk_min_pairs` carry a value with each key.

    Parameters
    ----------
    keys : Tile
        A one-dimensional tile of ``N`` keys, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. With CUB's ``WarpBitonicTopK``
        header, a tile of 32 keys accepts any worker count. Longer tiles
        and 32 keys with older headers use CUB's ``block_topk``, which
        requires ``N`` to be a multiple of the kernel's thread count, as
        for :func:`~cuda.coop.tile.scan`. For 32 keys with older headers,
        use ``num_worker_warps=1``.
        With CUDA 13.5 a tile of 256 keys needs no worker hint and a tile
        of 64 needs ``num_worker_warps=2`` or ``num_worker_warps=1``.
        The longest tile a TopK takes depends on its key type. A tile whose
        keys take 65536 bytes compiles, which is 8192 ``int64`` keys or 16384
        ``int32`` keys. A tile of twice that size stops ``ct.launch`` with a
        ``CompilerExecutionError`` that says
        ``failed to compile Tile IR program``.
    k : int or Tile
        How many keys to select, from 0 to ``N``. A Python integer, a
        runtime integer scalar, or a runtime tile of rank zero with an
        integer element type. With a runtime ``k``, one compiled kernel
        selects a different number of keys at each launch. A tile of shape
        ``(1,)`` is rejected.
    valid_items : int or Tile, optional
        How many keys take part, from 0 to ``N``. Only the keys at positions
        0 to ``valid_items - 1`` can be selected. All ``N`` take part by
        default. It takes the forms of ``k``.
    begin_bit : int or Tile, optional
        The lowest bit the keys are compared by. Bit 0 is the lowest bit of
        a key and the default. ``begin_bit`` is at least 0 and less than
        ``end_bit``. It takes the forms of ``k``.
    end_bit : int or Tile, optional
        One more than the highest bit the keys are compared by. The default
        is the width of the key type, and ``end_bit`` is at most that width.
        It takes the forms of ``k``. Either bound can be passed without the
        other, and the defaults compare whole keys.
    methods : tuple, optional
        ``begin_bit`` and ``end_bit`` as a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``keys``. Its first
        ``min(k, valid_items)`` positions hold the selected keys, and the
        other positions are undefined. ``ct.extract`` takes the first
        positions of a tile. ``keys`` keeps its values.

    Notes
    -----
    The order of the selected keys is not specified, and it changes with the
    kernel's thread count. When equal keys compete for the last places, the
    result still holds exactly ``min(k, valid_items)`` keys, and which of
    the equal keys it holds is not specified.

    A ``k`` larger than ``valid_items`` selects every valid key. A ``k`` or a
    ``valid_items`` of zero selects nothing, and no position of the result
    is defined.

    A Python integer outside its range is rejected when the kernel is
    compiled. A runtime value outside its range stops the kernel with a
    trap. The program sees ``unspecified launch failure`` when it next
    waits for the kernel, as it does to read a result, and every later
    launch in the same process fails.

    Floating-point keys are compared in numeric order, with ``-0.0`` equal
    to ``+0.0``. A NaN whose sign bit is clear ranks above every other key,
    and a NaN whose sign bit is set ranks below every other key.

    ``begin_bit`` and ``end_bit`` count the bits of CUB's radix order. For an
    unsigned key those are the key's own bits. A signed integer has its sign
    bit flipped. A floating-point key has its sign bit flipped when that bit
    is clear and every bit flipped when it is set, with ``-0.0`` taken as
    ``+0.0``. Keys that agree on the compared bits count as equal.

    The messages for a length that the kernel cannot take are those of
    :func:`~cuda.coop.tile.scan`.

    Examples
    --------
    ``keys`` is a tile of 256 scores loaded in a ``cuda.tile`` kernel, and
    ``count`` is an integer the kernel receives as an argument. The call
    selects the ``count`` largest of the first 193 scores:

    .. code-block:: python

        largest_of_first = coop.topk_max_keys(keys, k=count, valid_items=193)
    """

def topk_min_keys(
    keys: _Tile,
    /,
    *,
    k: _RuntimeInt,
    valid_items: _RuntimeInt | None = None,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    methods: _Methods | None = None,
) -> _Tile:
    """Select the ``k`` smallest keys of a tile.

    The selected keys fill the first positions of the result, in no
    particular order. The same as :func:`~cuda.coop.tile.topk_max_keys` with
    the smallest keys in place of the largest.

    Parameters
    ----------
    keys : Tile
        The tile of keys.
    k : int or Tile
        How many keys to select, from 0 to the length of ``keys``.
    valid_items : int or Tile, optional
        How many keys take part, counted from position 0. All of them by
        default.
    begin_bit : int or Tile, optional
        The lowest bit to compare the keys by. 0 by default.
    end_bit : int or Tile, optional
        One more than the highest bit to compare the keys by. The width of
        the key type by default.
    methods : tuple, optional
        ``begin_bit`` and ``end_bit`` as a tuple of names and values.

    Returns
    -------
    Tile
        A new tile with the shape and element type of ``keys``. Its first
        ``min(k, valid_items)`` positions hold the selected keys, and the
        other positions are undefined. ``keys`` keeps its values.

    Notes
    -----
    :func:`~cuda.coop.tile.topk_max_keys` has the rules for each parameter,
    including the tile lengths a TopK takes.

    Examples
    --------
    ``keys`` is a tile of 256 scores loaded in a ``cuda.tile`` kernel. The
    first 16 positions of the result hold the 16 smallest scores:

    .. code-block:: python

        smallest = coop.topk_min_keys(keys, k=16)
    """

def topk_max_pairs(
    keys: _Tile,
    values: _Tile,
    /,
    *,
    k: _RuntimeInt,
    valid_items: _RuntimeInt | None = None,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Select the ``k`` largest keys of a tile, each with its value.

    ``values`` holds one value for each key, such as the key's id. The
    selected keys fill the first positions of one result, and their values
    fill the same positions of the other.

    Parameters
    ----------
    keys : Tile
        The tile of keys.
    values : Tile
        A tile with the shape of ``keys``, in any of the twelve numeric
        element types of :mod:`cuda.coop.tile`. Its element type can differ
        from that of ``keys``. The size limit of ``keys`` holds for
        ``values`` as well. A tile of 16384 ``int32`` keys compiles with
        ``int32`` values and does not compile with ``int64`` values.
    k : int or Tile
        How many keys to select, from 0 to the length of ``keys``.
    valid_items : int or Tile, optional
        How many keys take part, counted from position 0. All of them by
        default.
    begin_bit : int or Tile, optional
        The lowest bit to compare the keys by. 0 by default.
    end_bit : int or Tile, optional
        One more than the highest bit to compare the keys by. The width of
        the key type by default.
    methods : tuple, optional
        ``begin_bit`` and ``end_bit`` as a tuple of names and values.

    Returns
    -------
    tuple[Tile, Tile]
        The selected keys, then their values: two new tiles with the shapes
        and element types of ``keys`` and ``values``. The first
        ``min(k, valid_items)`` positions of each are defined. Position
        ``i`` of the second holds the value that came with the key at
        position ``i`` of the first. ``keys`` and ``values`` keep their
        values.

    Notes
    -----
    :func:`~cuda.coop.tile.topk_max_keys` has the rules for each parameter
    and for the order of the result.

    Each selected key comes with its own value, and no input position is
    selected twice.

    Examples
    --------
    ``keys`` and ``values`` are tiles of 256 scores and their ids loaded in
    a ``cuda.tile`` kernel. The first 16 positions of the results hold the
    16 largest scores and their ids:

    .. code-block:: python

        top_keys, top_values = coop.topk_max_pairs(keys, values, k=16)
        first_keys = ct.extract(top_keys, index=(0,), shape=(16,))
        first_values = ct.extract(top_values, index=(0,), shape=(16,))
    """

def topk_min_pairs(
    keys: _Tile,
    values: _Tile,
    /,
    *,
    k: _RuntimeInt,
    valid_items: _RuntimeInt | None = None,
    begin_bit: _RuntimeInt | None = None,
    end_bit: _RuntimeInt | None = None,
    methods: _Methods | None = None,
) -> tuple[_Tile, _Tile]:
    """Select the ``k`` smallest keys of a tile, each with its value.

    The same as :func:`~cuda.coop.tile.topk_max_pairs` with the smallest
    keys in place of the largest.

    Parameters
    ----------
    keys : Tile
        The tile of keys.
    values : Tile
        A tile with the shape of ``keys`` that holds one value for each key.
    k : int or Tile
        How many keys to select, from 0 to the length of ``keys``.
    valid_items : int or Tile, optional
        How many keys take part, counted from position 0. All of them by
        default.
    begin_bit : int or Tile, optional
        The lowest bit to compare the keys by. 0 by default.
    end_bit : int or Tile, optional
        One more than the highest bit to compare the keys by. The width of
        the key type by default.
    methods : tuple, optional
        ``begin_bit`` and ``end_bit`` as a tuple of names and values.

    Returns
    -------
    tuple[Tile, Tile]
        The selected keys, then their values. The first
        ``min(k, valid_items)`` positions of each are defined, and each
        value is at the position of its key.

    Notes
    -----
    :func:`~cuda.coop.tile.topk_max_keys` has the rules for each parameter,
    and :func:`~cuda.coop.tile.topk_max_pairs` those for the values.

    Examples
    --------
    ``distances`` and ``ids`` are tiles of 256 distances and the ids of the
    points they belong to, loaded in a ``cuda.tile`` kernel. The first four
    positions of the results hold the four nearest points:

    .. code-block:: python

        nearest, nearest_ids = coop.topk_min_pairs(distances, ids, k=4)
    """

__all__ = [
    "CppTileConfig",
    "adjacent_difference_subtract_left",
    "adjacent_difference_subtract_right",
    "discontinuity_flag_heads",
    "discontinuity_flag_heads_and_tails",
    "discontinuity_flag_tails",
    "exchange_blocked_to_striped",
    "exchange_striped_to_blocked",
    "exclusive_scan",
    "exclusive_sum",
    "get_cmake_dir",
    "get_cpp_config",
    "get_cpp_include_path",
    "get_cpp_interface_path",
    "get_cpp_tile_library_path",
    "histogram",
    "histogram_256",
    "inclusive_scan",
    "inclusive_sum",
    "merge_sort_keys",
    "merge_sort_pairs",
    "radix_rank_keys",
    "radix_sort_keys",
    "radix_sort_pairs",
    "reduce",
    "register",
    "run_length_decode",
    "run_length_decode_with_offsets",
    "scan",
    "shuffle_down",
    "shuffle_offset",
    "shuffle_rotate",
    "shuffle_up",
    "sum",
    "topk_max_keys",
    "topk_max_pairs",
    "topk_min_keys",
    "topk_min_pairs",
]
