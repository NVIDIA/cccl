.. _thrust-module-api-system-diagnostics:

System Diagnostics
----------------------------

  - :cpp:class:`thrust::system::system_error <thrust::system::system_error>`

Thrust reports errors as ``thrust::system_error``, which derives from ``std::system_error``.
Its ``code()`` is a ``std::error_code`` whose category for CUDA Runtime errors is ``thrust::cuda_category()``
and whose value is the ``cudaError_t``.

.. toctree::
   :glob:
   :maxdepth: 1

   ../api/group__system__diagnostics*
