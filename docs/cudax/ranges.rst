.. _cudax-ranges-refs:

``refs``
========

Include ``<cuda/experimental/ranges.cuh>`` to use ``cuda::experimental::refs``.

.. code:: cuda

    namespace cuda::experimental {

    inline constexpr refs_t refs{};

    } // namespace cuda::experimental

``refs(objs...)`` returns a view of references to each of ``objs``, in order. Use it to visit a few named objects without
copying them or writing a list of pointers.

The element type is the common type of the objects' pointer types, formed from left to right. A mix of ``T`` and
``const T`` views as ``const T&``. A mix of a base class and classes derived from it views as the base, as long as the
base comes before any two derived classes that are unrelated to each other: ``refs(shape, circle, square)`` views each as
``Shape&``, but ``refs(circle, square, shape)`` is ill-formed. The call is also ill-formed if any argument is an rvalue,
or if there are no arguments.

A range argument is one element: ``refs(r)`` views ``r`` itself, not the elements of ``r``. Use
``cuda::std::views::all(r)`` for those.

The view is a sized, random-access, copyable ``cuda::std::ranges::view`` that works on host and device. It holds a
pointer to each object, so the objects must outlive it, and it is not a borrowed range.

Example
-------

.. code:: cuda

    #include <cuda/experimental/ranges.cuh>

    struct Shape { float scale = 1.0f; };
    struct Circle : Shape {};
    struct Square : Shape {};

    __host__ __device__ void reset(Shape& shape, Circle& circle, Square& square) {
        for (Shape& s : cuda::experimental::refs(shape, circle, square)) {
            s.scale = 1.0f;
        }
    }
