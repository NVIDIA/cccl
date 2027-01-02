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

Extensions
----------

-  All library features are available from C++17 onwards. The concepts can be used like type traits prior to C++20.

  .. code:: cpp

    template<cuda::std::contiguous_range Range>
    void do_something_with_ranges_in_cpp20(Range&& range) {...}

    template<class Range, cuda::std::enable_if_t<cuda::std::contiguous_range<Range>, int> = 0>
    void do_something_with_ranges_in_cpp17(Range&& range) {...}

Grouping adjacent elements
--------------------------

``cuda::std::views::chunk_by`` splits a forward range into subranges wherever the predicate
returns false for a pair of adjacent elements. For example, use ``less_equal`` to group
values into nondecreasing runs.

.. code:: cpp

   #include <cuda/std/functional>
   #include <cuda/std/ranges>

   int values[] = {1, 2, 2, 0, 3};
   auto runs = values | cuda::std::views::chunk_by(cuda::std::ranges::less_equal{});
   // The two subranges contain {1, 2, 2} and {0, 3}.

Restrictions
------------

-  Subsumption does not work prior to C++20
-  Subsumption is only partially implemented in the compiler until nvcc 12.4

Omissions
---------

-  Support for range-based algorithms and views is partial.
