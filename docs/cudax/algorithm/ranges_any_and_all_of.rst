.. _cudax-algorithm-any-and-all-of:

``cuda::experimental::ranges::any_and_all_of``
==============================================

Defined in the ``<cuda/experimental/algorithm.cuh>`` header.

.. code:: cuda

   namespace cuda::experimental::ranges {

   struct /* unspecified */
   {
     template <class Iter, class Sent, class Pred, class Proj = cuda::std::identity>
       requires cuda::std::input_iterator<Iter> && cuda::std::sentinel_for<Sent, Iter>
             && cuda::std::indirect_unary_predicate<Pred, cuda::std::projected<Iter, Proj>>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Iter first, Sent last, Pred pred, Proj proj = {}) const; // (1)

     template <class Range, class Pred, class Proj = cuda::std::identity>
       requires cuda::std::ranges::input_range<Range>
             && cuda::std::indirect_unary_predicate<Pred,
                                                    cuda::std::projected<cuda::std::ranges::iterator_t<Range>, Proj>>
     [[nodiscard]] __host__ __device__ constexpr bool
     operator()(Range&& range, Pred pred, Proj proj = {}) const; // (2)
   };

   inline constexpr /* unspecified */ any_and_all_of{};

   } // namespace cuda::experimental::ranges

Checks whether a range is non-empty and every element, after projection, satisfies a predicate.

**Parameters**

- ``first``, ``last``: The range of elements to examine (1).
- ``range``: The range of elements to examine (2).
- ``pred``: The predicate, called as ``pred(x)`` with a projected element ``x``.
- ``proj``: The projection applied to each element.

**Return value**

``true`` if the range is non-empty and ``pred(proj(x))`` holds for every element ``x``; ``false`` otherwise.

**Notes**

- It is ``!empty(r) && all_of(r, pred, proj)``, except that it reads the range once, so it accepts input ranges.
- Unlike ``cuda::std::ranges::all_of``, an empty range gives ``false``.

Example
-------

.. code:: cuda

    #include <cuda/experimental/algorithm.cuh>
    #include <cuda/std/span>

    struct is_positive {
        __host__ __device__ bool operator()(int x) const { return x > 0; }
    };

    __host__ __device__ bool all_positive(cuda::std::span<const int> values) {
        return cuda::experimental::ranges::any_and_all_of(values, is_positive{}); // false when values is empty
    }
