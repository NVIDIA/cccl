.. _cudax-algorithm:

Algorithms
==========

Include ``<cuda/experimental/algorithm.cuh>`` to use these algorithms in the ``cuda::experimental::ranges`` namespace.
Like the ``cuda::std::ranges`` algorithms, each is a function object with a range overload and an iterator-and-sentinel
overload, and takes an optional projection. They work on host and device.

.. _cudax-algorithm-any-and-all-of:

``any_and_all_of``
------------------

.. code:: cuda

    namespace cuda::experimental::ranges {

    inline constexpr /* unspecified */ any_and_all_of{};

    // any_and_all_of(range, pred, proj = cuda::std::identity{})
    // any_and_all_of(first, last, pred, proj = cuda::std::identity{})

    } // namespace cuda::experimental::ranges

Returns ``true`` if the range is non-empty and ``pred(proj(x))`` holds for every element ``x``. It is
``!empty(r) && all_of(r, pred, proj)``, except that it reads the range once, so it accepts input ranges.

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    struct is_positive {
        __host__ __device__ bool operator()(int x) const { return x > 0; }
    };

    __host__ __device__ bool all_positive(cuda::std::span<const int> values) {
        return cuda::experimental::ranges::any_and_all_of(values, is_positive{}); // false when values is empty
    }
