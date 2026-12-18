.. _cudax-algorithm:

Algorithms
==========

.. toctree::
   :glob:
   :maxdepth: 1

   algorithm/*

Include ``<cuda/experimental/algorithm.cuh>`` to use these algorithms in the ``cuda::experimental::ranges`` namespace.
Like the ``cuda::std::ranges`` algorithms, each is a function object with an iterator-and-sentinel overload and a range
overload, and takes an optional projection. They work on host and device.
