.. _cudax-ranges-refs:

``refs``
========

Include ``<cuda/experimental/ranges.cuh>`` to use ``cuda::experimental::refs``.

.. code:: cuda

    namespace cuda::experimental {

    inline constexpr refs_t refs{};

    } // namespace cuda::experimental

``refs(args...)`` is conceptually ``cuda::std::array<T&, sizeof...(args)>{args...}``, which C++ doesn't allow: like
``cuda::std::tie(args...)``, but with one element type, so it is a sized, random-access range that works on host and
device. Copies of the view refer to the same objects.

``T&`` is a reference that every argument binds to without conversion, such as ``Shape&`` for a ``Shape`` and classes
derived from it, or ``const int&`` for an ``int`` and a ``const int``. The base must come before any two unrelated
derived classes: ``refs(shape, circle, square)`` works, but ``refs(circle, square, shape)`` does not.

Only lvalues are accepted, and they must outlive the view. A range argument is one element: ``refs(r)`` views ``r``
itself, not its elements.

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
