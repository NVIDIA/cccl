.. _libcudacxx-standard-api-utility-variant:

<cuda/std/variant>
======================

See the documentation of the standard header `\<variant\> <https://en.cppreference.com/w/cpp/header/variant>`_

Constant evaluation
-------------------

In C++20 and later, ``cuda::std::variant`` supports constant evaluation of
assignment, emplacement, swapping and destruction when the corresponding
operations on the alternatives support it.

Restrictions
------------

-  On device no exceptions are thrown in case of a bad access.

Cuda specific changes
---------------------

-  ``cuda::std::visit`` utilizes recursion instead of the usual function
   pointer array. This greatly improves runtime behavior, but comes at
   the cost of increased compile times.
