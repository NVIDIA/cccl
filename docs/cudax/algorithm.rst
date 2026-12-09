.. _cudax-algorithm:

Algorithms
==========

Include ``<cuda/experimental/algorithm.cuh>`` to use these algorithms in the ``cuda::experimental::ranges`` namespace.
Like the ``cuda::std::ranges`` algorithms, each is a function object with a range overload and an iterator-and-sentinel
overload, and takes an optional projection. They work on host and device.

.. _cudax-algorithm-all-equal:

``all_equal``
-------------

.. code:: cuda

    namespace cuda::experimental::ranges {

    inline constexpr /* unspecified */ all_equal{};

    // all_equal(range, pred = cuda::std::ranges::equal_to{}, proj = cuda::std::identity{})
    // all_equal(first, last, pred = cuda::std::ranges::equal_to{}, proj = cuda::std::identity{})

    } // namespace cuda::experimental::ranges

Returns ``true`` if the range is empty, or if ``pred(p0, p0)`` holds and ``pred(x, p0)`` holds for every later projected
element ``x``, where ``p0`` is the projected first element. As in ``all_equal_to``, the element comes first and ``p0``
second. It needs a forward range.

- Later elements are never compared with each other. With a ``pred`` that isn't transitive, such as a tolerance, the
  result depends on which element comes first: with ``|a - b| <= 1``, ``{1, 2, 0}`` gives ``true`` but ``{0, 1, 2}``
  gives ``false``.
- The first element is compared with itself, so a range holding a single NaN gives ``false``.
- Each element, the first included, is projected once.
- To check that a range is ordered, use ``cuda::std::is_sorted`` or ``cuda::std::adjacent_find`` instead.

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    __host__ __device__ bool uniform(cuda::std::span<const float> values) {
        return cuda::experimental::ranges::all_equal(values); // false if any value is NaN
    }
