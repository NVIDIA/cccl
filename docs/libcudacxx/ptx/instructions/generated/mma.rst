..
   This file was automatically generated. Do not edit.

mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 70, SM_80
   template <typename = void>
   __device__ void mma_m8n8k4(
     double (&d_reg)[2],
     const double (&a_reg)[1],
     const double (&b_reg)[1],
     const double (&c_reg)[2]);

mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
   template <typename = void>
   __device__ void mma_m16n8k4(
     double (&d_reg)[4],
     const double (&a_reg)[2],
     const double (&b_reg)[1],
     const double (&c_reg)[4]);

mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
   template <typename = void>
   __device__ void mma_m16n8k8(
     double (&d_reg)[4],
     const double (&a_reg)[4],
     const double (&b_reg)[2],
     const double (&c_reg)[4]);

mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
   template <typename = void>
   __device__ void mma_m16n8k16(
     double (&d_reg)[4],
     const double (&a_reg)[8],
     const double (&b_reg)[4],
     const double (&c_reg)[4]);
