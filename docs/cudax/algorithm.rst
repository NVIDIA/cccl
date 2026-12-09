.. _cudax-algorithm:

Algorithms
==========

Include ``<cuda/experimental/algorithm.cuh>`` to use these algorithms in the ``cuda::experimental::ranges`` namespace.
Like the ``cuda::std::ranges`` algorithms, each is a function object with a range overload and an iterator-and-sentinel
overload, and takes an optional projection. They work on host and device.

.. _cudax-algorithm-all-equal-to:

``all_equal_to``
----------------

.. code:: cuda

    namespace cuda::experimental::ranges {

    inline constexpr /* unspecified */ all_equal_to{};

    // all_equal_to(range, value, pred = cuda::std::ranges::equal_to{}, proj = cuda::std::identity{})
    // all_equal_to(first, last, value, pred = cuda::std::ranges::equal_to{}, proj = cuda::std::identity{})

    } // namespace cuda::experimental::ranges

Returns ``true`` if ``pred(proj(x), value)`` holds for every element ``x``, and ``true`` for an empty range. It reads the
range once, so it accepts input ranges.

``all_equal_to`` is to ``cuda::std::ranges::contains`` as ``all_of`` is to ``any_of``: ``contains(r, value)`` asks
whether some element equals ``value``, and ``all_equal_to(r, value)`` whether every element does.

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    __host__ __device__ bool all_zero(cuda::std::span<const int> values) {
        return cuda::experimental::ranges::all_equal_to(values, 0);
    }
