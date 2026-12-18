.. _cudax-algorithm-all-equal:

``cuda::experimental::ranges::all_equal``
=========================================

Defined in the ``<cuda/experimental/algorithm.cuh>`` header.

.. code:: cuda

   namespace cuda::experimental::ranges {

   struct /* unspecified */
   {
     template <class Iter, class Sent, class Pred = cuda::std::ranges::equal_to, class Proj = cuda::std::identity>
       requires cuda::std::forward_iterator<Iter> && cuda::std::sentinel_for<Sent, Iter>
             && cuda::std::indirect_binary_predicate<Pred, cuda::std::projected<Iter, Proj>,
                                                     cuda::std::projected<Iter, Proj>>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Iter first, Sent last, Pred pred = {}, Proj proj = {}) const; // (1)

     template <class Range, class Pred = cuda::std::ranges::equal_to, class Proj = cuda::std::identity>
       requires cuda::std::ranges::forward_range<Range>
             && cuda::std::indirect_binary_predicate<Pred,
                                                     cuda::std::projected<cuda::std::ranges::iterator_t<Range>, Proj>,
                                                     cuda::std::projected<cuda::std::ranges::iterator_t<Range>, Proj>>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Range&& range, Pred pred = {}, Proj proj = {}) const; // (2)
   };

   inline constexpr /* unspecified */ all_equal{};

   } // namespace cuda::experimental::ranges

Checks whether every element of a range, after projection, compares equal to the first.

**Parameters**

- ``first``, ``last``: The range of elements to examine (1).
- ``range``: The range of elements to examine (2).
- ``pred``: The comparison, called as ``pred(x, p0)`` with a projected element ``x`` and the projected first element
  ``p0``.
- ``proj``: The projection applied to each element.

**Return value**

``true`` if the range is empty, or if ``pred(p0, p0)`` holds and ``pred(x, p0)`` holds for every later projected
element ``x``; ``false`` otherwise.

**Notes**

- Later elements are never compared with each other. With a ``pred`` that isn't transitive, such as a tolerance, the
  result depends on which element comes first: with ``|a - b| <= 1``, ``{1, 2, 0}`` gives ``true`` but ``{0, 1, 2}``
  gives ``false``.
- The first element is compared with itself, so a range holding a single NaN gives ``false``.
- Each element, the first included, is projected once.
- To check that a range is ordered, use ``cuda::std::is_sorted`` or ``cuda::std::adjacent_find`` instead.

Example
-------

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    __host__ __device__ bool uniform(cuda::std::span<const float> values) {
        return cuda::experimental::ranges::all_equal(values); // false if any value is NaN
    }
