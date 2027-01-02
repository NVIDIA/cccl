.. _cudax-algorithm-all-equal-to:

``cuda::experimental::ranges::all_equal_to``
============================================

Defined in the ``<cuda/experimental/algorithm.cuh>`` header.

.. code:: cuda

   namespace cuda::experimental::ranges {

   struct /* unspecified */
   {
     template <class Iter, class Sent, class T, class Pred = cuda::std::ranges::equal_to,
               class Proj = cuda::std::identity>
       requires cuda::std::input_iterator<Iter> && cuda::std::sentinel_for<Sent, Iter>
             && cuda::std::indirect_binary_predicate<Pred, cuda::std::projected<Iter, Proj>, const T*>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Iter first, Sent last, const T& value, Pred pred = {}, Proj proj = {}) const; // (1)

     template <class Range, class T, class Pred = cuda::std::ranges::equal_to, class Proj = cuda::std::identity>
       requires cuda::std::ranges::input_range<Range>
             && cuda::std::indirect_binary_predicate<Pred,
                                                     cuda::std::projected<cuda::std::ranges::iterator_t<Range>, Proj>,
                                                     const T*>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Range&& range, const T& value, Pred pred = {}, Proj proj = {}) const; // (2)
   };

   inline constexpr /* unspecified */ all_equal_to{};

   } // namespace cuda::experimental::ranges

Checks whether every element of a range, after projection, compares equal to a value. It is to
``cuda::std::ranges::contains`` as ``all_of`` is to ``any_of``: ``contains(r, value)`` asks whether some element equals
``value``, and ``all_equal_to(r, value)`` whether every element does.

**Parameters**

- ``first``, ``last``: The range of elements to examine (1).
- ``range``: The range of elements to examine (2).
- ``value``: The value to compare the elements with.
- ``pred``: The comparison, called as ``pred(x, value)`` with a projected element ``x``.
- ``proj``: The projection applied to each element.

**Return value**

``true`` if ``pred(proj(x), value)`` holds for every element ``x``, or if the range is empty; ``false`` otherwise.

**Notes**

- It reads the range once, so it accepts input ranges.
- As with ``cuda::std::ranges::contains``, the default ``cuda::std::ranges::equal_to`` requires
  ``cuda::std::equality_comparable_with``. For types that only provide ``==``, pass a ``pred`` that calls it.

Example
-------

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    __host__ __device__ bool all_zero(cuda::std::span<const int> values) {
        return cuda::experimental::ranges::all_equal_to(values, 0);
    }
