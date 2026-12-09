.. _libcudacxx-extended-api-synchronization-atomic-counter:

``cuda::atomic_counter``
========================

Defined in header ``<cuda/atomic_counter>``:

.. code:: cuda

   template <typename T, cuda::thread_scope Scope = cuda::thread_scope_device>
   class cuda::atomic_counter_ref;

   template <typename T, cuda::thread_scope Scope = cuda::thread_scope_device>
   class cuda::atomic_counter;

``cuda::atomic_counter_ref`` refers to a number that the threads of a
:ref:`cuda::thread_scope <libcudacxx-extended-api-memory-model-thread-scopes>` update atomically,
``cuda::atomic_counter`` owns one. They are a minimal alternative to
:ref:`cuda::atomic_ref <libcudacxx-extended-api-synchronization-atomic-ref>` and
:ref:`cuda::atomic <libcudacxx-extended-api-synchronization-atomic>` for counters and histograms in device code: the
header is cheap to include and the operations compile to the atomic intrinsics.

.. list-table::
   :widths: 40 60
   :header-rows: 0

   * - ``load``, ``store``
     - Read and replace the value.
   * - ``fetch_add``, ``fetch_sub``, ``+=``, ``-=``
     - Add to and subtract from the value.
   * - ``fetch_or``, ``fetch_min``, ``fetch_max``, ``++``, ``--``
     - Integers only.

The operations are relaxed. The named ones take another ``cuda::memory_order`` as trailing argument, like those of
:ref:`cuda::atomic_ref <libcudacxx-extended-api-synchronization-atomic-ref>`:

.. code:: cuda

   const int value = ref.load(cuda::memory_order_acquire);
   ref.store(value + 1, cuda::memory_order_release);

Limitations
-----------

- Both types are only available in device code.
- ``T`` must be a 32-bit or 64-bit arithmetic type.
- There is no ``wait``, ``notify``, ``exchange`` or ``compare_exchange``.
- The object must not have automatic storage duration, unless ``Scope`` is ``cuda::thread_scope_thread``, which makes
  all accesses non-atomic.

Example
-------

.. code:: cuda

   #include <cuda/atomic_counter>

   __global__ void histogram_kernel(const int* bins, int* histogram, int* num_valid) {
     const int bin = bins[blockIdx.x * blockDim.x + threadIdx.x];
     if (bin >= 0) {
       cuda::atomic_counter_ref{histogram[bin]}.fetch_add(1);
       cuda::atomic_counter_ref{*num_valid}.fetch_add(1);
     }
   }
