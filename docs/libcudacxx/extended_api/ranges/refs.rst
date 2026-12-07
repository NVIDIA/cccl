.. _libcudacxx-extended-api-ranges-refs:

``refs``
========

Defined in the ``<cuda/ranges>`` header.

.. code:: cuda

    namespace cuda::ranges::views {

    inline constexpr /* unspecified */ refs;

    } // namespace cuda::ranges::views

    namespace cuda {

    namespace views = ranges::views;

    } // namespace cuda

``cuda::views::refs(objs...)`` returns a view of references to each of ``objs``, in order. Use it to visit a few named
objects without copying them or writing a list of pointers.

The element type is the objects' common type, worked out from their pointer types, so a mix of ``Base`` and ``Derived``
views as ``Base&``, and a mix of ``T`` and ``const T`` views as ``const T&``. The call is ill-formed if the pointers have
no common type, if any argument is an rvalue, or if there are no arguments.

The view is a sized, random-access, copyable ``cuda::std::ranges::view``. It holds a pointer to each object, so the
objects must outlive it.

Example
-------

.. code:: cuda

    #include <cuda/ranges>

    struct Shape { float scale = 1.0f; };
    struct Circle : Shape {};
    struct Square : Shape {};

    __host__ __device__ void reset(Circle& circle, Square& square, Shape& shape) {
        for (Shape& s : cuda::views::refs(circle, square, shape)) {
            s.scale = 1.0f;
        }
    }
