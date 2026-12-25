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

Restrictions
------------

-  Subsumption does not work prior to C++20
-  Subsumption is only partially implemented in the compiler until nvcc 12.4

Slicing a range
---------------

``cuda::std::views::slice(first, last)`` selects the elements at indices
``[first, last)``. Use nonnegative indices with ``first <= last``. The slice
stops at the end of the range and is empty if ``first`` is at or beyond the end.

.. code:: cpp

   #include <cuda/std/ranges>

   int values[] = {10, 20, 30, 40};
   auto middle = values | cuda::std::views::slice(1, 3); // 20, 30
   auto tail = cuda::std::views::slice(values, 2, 8);    // 30, 40

Omissions
---------

-  Support for range-based algorithms and views is partial.
