.. _cudax-ranges-refs:

``refs``
========

Include ``<cuda/experimental/ranges.cuh>`` to use ``cuda::experimental::views::refs``.

.. code:: cuda

    namespace cuda::experimental::ranges::views {

    inline constexpr /* unspecified */ refs{};

    } // namespace cuda::experimental::ranges::views

    namespace cuda::experimental {

    namespace views = ranges::views;

    } // namespace cuda::experimental

``refs(args...)`` is conceptually ``cuda::std::array<T&, sizeof...(args)>{args...}``, which C++ doesn't allow: like
``cuda::std::tie(args...)``, but with one element type, so it is a sized, random-access range that works on host and
device. Copies of the view refer to the same objects.

``T&`` is a reference that every argument binds to without conversion, such as ``Shape&`` for a ``Shape`` and classes
derived from it, or ``const int&`` for an ``int`` and a ``const int``. ``T`` is the type of one of the arguments, in any
position, with the ``const`` and ``volatile`` of any other: ``refs(circle, square, shape)`` views three ``Shape&``. To
view derived classes as their base without passing a base, cast one argument: ``refs(static_cast<Shape&>(circle),
square)``.

The same object may appear more than once, and each appearance refers to it::

    int x{};
    cuda::std::ranges::for_each(cuda::experimental::views::refs(x, x), [](int& y) { ++y; });
    assert(x == 2);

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
        for (Shape& s : cuda::experimental::views::refs(shape, circle, square)) {
            s.scale = 1.0f;
        }
    }
