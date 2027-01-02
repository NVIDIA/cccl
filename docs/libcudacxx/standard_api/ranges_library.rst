.. _libcudacxx-standard-api-ranges:

Ranges Library
=======================

See the documentation of the standard headers `\<iterator\> <https://en.cppreference.com/w/cpp/header/iterator>`_ and
`\<ranges\> <https://en.cppreference.com/w/cpp/header/ranges>`_

.. list-table::
   :widths: 25 45 30
   :header-rows: 1

   * - Header
     - Content
     - Availability
   * - `\<cuda/std/iterator\> <https://en.cppreference.com/w/cpp/header/iterator>`_
     - Iterator related concepts and machinery such as ``cuda::std::forward_iterator``
     - CCCL 2.3.0 / CUDA 12.4
   * - `\<cuda/std/ranges\> <https://en.cppreference.com/w/cpp/header/ranges>`_
     - Range related concepts and machinery such as ``cuda::std::ranges::forward_range`` and ``cuda::std::ranges::subrange``
     - CCCL 2.4.0 / CUDA 12.5

Caching computed values
-----------------------

Place ``cuda::std::views::cache_latest`` between ``transform`` and ``filter`` to reuse the
result of a transformation when a filter accepts it. The view is single-pass. Advancing
the iterator clears the cache and destroys any value stored there.

.. code:: cpp

   #include <cuda/std/ranges>

   int values[] = {1, 2, 3};
   auto squares = values
                | cuda::std::views::transform([](int x) { return x * x; })
                | cuda::std::views::cache_latest
                | cuda::std::views::filter([](int x) { return x > 1; });
   // Iterating over squares yields 4 and 9, computing each square only once.

Extensions
----------

-  All library features are available from C++17 onwards. The concepts can be used like type traits prior to C++20.

  .. code:: cpp

    template<cuda::std::contiguous_range Range>
    void do_something_with_ranges_in_cpp20(Range&& range) {...}

    template<class Range, cuda::std::enable_if_t<cuda::std::contiguous_range<Range>, int> = 0>
    void do_something_with_ranges_in_cpp17(Range&& range) {...}

Restrictions
------------

-  Subsumption does not work prior to C++20
-  Subsumption is only partially implemented in the compiler until nvcc 12.4

Omissions
---------

-  Support for range-based algorithms and views is partial.
