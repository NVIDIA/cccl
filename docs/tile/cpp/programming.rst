.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Programming guide
=================

The :doc:`first program <index>` scans counts into offsets. The other
primitives are called the same way, on a tile the kernel has loaded.

Using other primitives
----------------------

For a one-dimensional Tile, :ref:`sum(input) <tile-cpp-reduce>` returns
the total at every input position. The axis overload ``sum<Axis>(input)``
returns a Tile of the same rank with extent one on that axis. A
:doc:`histogram <primitives/histogram>` returns one counter per bin. A
:doc:`top-k selection </tile/primitives/topk>` returns a tile with the original
capacity and an unordered selected prefix. Use the reference for the
shape and defined positions of each result.

The :doc:`API reference <api>` has the C++ declarations and examples for
each family. :doc:`advanced` covers algorithm policies, Exchange width,
and kernel worker hints. For the same first program in Python, see
:doc:`/tile/python/index`.
