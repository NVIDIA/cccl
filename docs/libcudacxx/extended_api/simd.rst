.. _libcudacxx-extended-api-simd:

SIMD
====

Include ``<cuda/simd>`` for the ``cuda::simd`` operations listed below. This header also includes :ref:`<cuda/std/simd> <libcudacxx-standard-api-numerics-simd>`.

.. toctree::
   :hidden:
   :maxdepth: 1

   simd/dot
   simd/saturating_add
   simd/saturating_sub
   simd/abs_diff
   simd/sum_abs_diff
   simd/min_max_relu
   simd/add_min_max

.. list-table::
   :widths: 25 45 30 30
   :header-rows: 1

   * - **Function**
     - **Content**
     - **CCCL Availability**
     - **CUDA Toolkit Availability**

   * - :ref:`cuda::simd::saturating_add <libcudacxx-extended-api-simd-saturating-add>`
     - Performs element-wise saturating addition of two ``basic_vec`` objects
     - CCCL 3.5.0
     - CUDA 13.5

   * - :ref:`cuda::simd::saturating_sub <libcudacxx-extended-api-simd-saturating-sub>`
     - Performs element-wise saturating subtraction of two integer vectors
     - CCCL 3.7.0
     - CUDA 13.7

   * - :ref:`cuda::simd::dot <libcudacxx-extended-api-simd-dot>`
     - Computes the dot product of two ``basic_vec`` objects and an accumulator
     - CCCL 3.6.0
     - CUDA 13.6

   * - :ref:`cuda::simd::abs_diff <libcudacxx-extended-api-simd-abs-diff>`
     - Performs element-wise absolute difference of two integer ``basic_vec`` objects
     - CCCL 3.6.0
     - CUDA 13.6

   * - :ref:`cuda::simd::sum_abs_diff <libcudacxx-extended-api-simd-sum-abs-diff>`
     - Sums the absolute differences between corresponding elements of two integer ``basic_vec`` objects
     - CCCL 3.7.0
     - CUDA 13.7

   * - :ref:`cuda::simd::min_relu and cuda::simd::max_relu <libcudacxx-extended-api-simd-min-max-relu>`
     - Perform rectified element-wise minimum or maximum of two or three signed integer ``basic_vec`` objects
     - CCCL 3.6.0
     - CUDA 13.6

   * - :ref:`cuda::simd::add_min, cuda::simd::add_max, cuda::simd::add_min_relu, and cuda::simd::add_max_relu <libcudacxx-extended-api-simd-add-min-max>`
     - Perform element-wise addition followed by a minimum or maximum, optionally followed by ReLU
     - CCCL 3.6.0
     - CUDA 13.6
