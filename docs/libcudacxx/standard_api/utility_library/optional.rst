.. _libcudacxx-standard-api-utility-optional:

<cuda/std/optional>
=======================

See the documentation of the standard header `\<optional\> <https://en.cppreference.com/w/cpp/header/optional>`_

Extensions
----------

- C++26 range support is available from C++17 onwards. Iterating over a
  ``cuda::std::optional<T>`` visits the contained value once when engaged
  and skips the loop body when empty. Only ``cuda::std::optional<T&>`` is a
  borrowed range because its iterators refer to the external object.
- All features are available at compile time if the value type supports it.

Restrictions
------------

-  On device no exceptions are thrown in case of a bad access.
