.. _libcudacxx-extended-api-simd-sum-abs-diff:

``cuda::simd::sum_abs_diff``
============================

Defined in the ``<cuda/simd>`` header.

.. code:: cuda

   namespace cuda::simd {

   template <class T, class Abi, class AccT = cuda::std::common_type_t<cuda::std::make_unsigned_t<T>, unsigned int>>
   [[nodiscard]] __host__ __device__ constexpr AccT sum_abs_diff(
     const cuda::std::simd::basic_vec<T, Abi>& lhs,
     const cuda::std::simd::basic_vec<T, Abi>& rhs,
     AccT init = {}) noexcept;

   } // namespace cuda::simd

The function ``sum_abs_diff(lhs, rhs, init)`` computes the sum of the absolute differences between corresponding vector elements.
The result is equivalent to:

.. code:: cuda

   using U = cuda::std::make_unsigned_t<AccT>;
   U sum = static_cast<U>(init);
   for (int i = 0; i < lhs.size(); ++i) {
       sum += static_cast<U>(cuda::abs_diff(lhs[i], rhs[i]));
   }
   return static_cast<AccT>(sum);

**Parameters**

- ``lhs`` is the first input vector.
- ``rhs`` is the second input vector.
- ``init`` is the initial sum. Its type selects the accumulator and return type. The default value is zero.

**Return value**

Sum of the absolute differences between corresponding vector elements. The value has type ``AccT``.

**Constraints**

- ``T`` must be an integer type.
- ``AccT`` must be an integer type.

**Performance considerations**

On the device, the following cases translate to optimized paths:

- 8-bit integer vectors:

    - ``VABSDIFF4.ACC`` on ``SM80``, ``SM90``, and ``SM100``.
    - ``VIMNMX`` x2, ``VIADD``, and ``IDP.4A`` on ``SM107f`` and ``SM120f``.

- 16-bit integer vectors:

    - ``VIMNMX`` x2, ``VIADD``,  ``IDP.2A`` on ``SM90`` and newer architectures

Example
-------

.. code:: cuda

    #include <cuda/simd>
    #include <cuda/std/array>
    #include <cuda/std/cassert>
    #include <cuda/std/cstdint>

    namespace simd = cuda::std::simd;

    __global__ void kernel()
    {
        using vec_t = simd::basic_vec<cuda::std::int8_t, simd::fixed_size<4>>;

        cuda::std::array<cuda::std::int8_t, 4> lhs_values{-128, 10, 20, 30};
        cuda::std::array<cuda::std::int8_t, 4> rhs_values{127, 20, -30, 40};

        vec_t lhs(lhs_values);
        vec_t rhs(rhs_values);

        assert(cuda::simd::sum_abs_diff(lhs, rhs) == 325);
        assert(cuda::simd::sum_abs_diff(lhs, rhs, -400) == -75);
        assert(cuda::simd::sum_abs_diff(lhs, rhs, cuda::std::uint64_t{10}) == 335);
    }

    int main()
    {
        kernel<<<1, 1>>>();
        cudaDeviceSynchronize();
    }
