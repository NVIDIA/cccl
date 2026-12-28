.. _libcudacxx-extended-api-simd-saturating-sub:

``cuda::simd::saturating_sub``
==============================

Defined in the ``<cuda/simd>`` header.

.. code:: cuda

   namespace cuda::simd {

   template <class T, class Abi>
   [[nodiscard]] __host__ __device__ constexpr
   cuda::std::simd::basic_vec<T, Abi> saturating_sub(
     const cuda::std::simd::basic_vec<T, Abi>& lhs,
     const cuda::std::simd::basic_vec<T, Abi>& rhs) noexcept;

   } // namespace cuda::simd

The function ``cuda::simd::saturating_sub`` performs element-wise saturating subtraction of two ``cuda::std::simd::basic_vec`` objects.

Each result element ``i`` is equivalent to the following scalar expression.

.. code:: cuda

   cuda::std::saturating_sub(lhs[i], rhs[i])

**Parameters**

- ``lhs`` is the left-hand side input vector.
- ``rhs`` is the right-hand side input vector.

**Return value**

Returns a ``cuda::std::simd::basic_vec<T, Abi>``. Each element contains the difference ``lhs[i] - rhs[i]`` clamped to the range of ``T``. For unsigned elements, a negative difference gives zero.

**Constraints**

- ``T`` must be an `integer type <https://eel.is/c++draft/basic.fundamental#1>`__.

**Performance considerations**

- On ``SM107f`` (CUDA 13.4 or later) and ``SM120f`` (CUDA 13.2 or later), packed byte subtraction uses ``VIADD.S8x4.ISAT`` or ``VIADD.U8x4.ISAT`` with a negated second operand. Packed signed halfword subtraction uses ``VIADD.S16x2.ISAT`` and two bitwise complements.

- On other targets with compute capability 9.0 or higher:

  - 8-bit elements use the intrinsics ``__vsubss4`` (signed) and ``__vsubus4`` (unsigned).

  - 16-bit elements use a packed minimum and a packed subtraction to compute ``lhs - min(lhs, rhs)`` in each lane. On ``SM90`` and ``SM100``, signed integer vectors use ``__vsubss2``.

Example
-------

.. code:: cuda

    #include <cuda/simd>
    #include <cuda/std/array>
    #include <cuda/std/cassert>
    #include <cuda/std/cstdint>

    #include <cuda_runtime_api.h>

    namespace simd = cuda::std::simd;

    __global__ void kernel()
    {
        using value_type = cuda::std::int8_t;
        using vec_t = simd::basic_vec<value_type, simd::fixed_size<4>>;

        cuda::std::array<value_type, 4> lhs_values{120, -120, 20, -10};
        cuda::std::array<value_type, 4> rhs_values{-20, 20, 7, -10};
        vec_t lhs(lhs_values);
        vec_t rhs(rhs_values);

        vec_t result = cuda::simd::saturating_sub(lhs, rhs);

        assert(result[0] == 127);
        assert(result[1] == -128);
        assert(result[2] == 13);
        assert(result[3] == 0);
    }

    int main()
    {
        kernel<<<1, 1>>>();
        return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
    }
