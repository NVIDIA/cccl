.. _cccl-runtime-buffer:

Buffer
======

The buffer API provides a typed container allocated from memory resources. It handles stream-ordered allocation, initialization, and deallocation of memory.

:cpp:class:`cuda::buffer`
---------------------------
.. _cccl-runtime-buffer-buffer:

:cpp:class:`cuda::buffer` is a container that manages typed storage allocated from a given
:ref:`memory resource <libcudacxx-extended-api-memory-resources-resource>` in stream order using a provided
:ref:`stream_ref <cccl-runtime-stream-stream-ref>`. The elements are initialized during construction, which may require
a kernel launch. The stream provided during construction is stored and later used for deallocation of the buffer,
either explicitly or when the buffer destructor is called.

Buffer owns a copy of the memory resource, which means it must be copy-constructible. If a resource is not copy-constructible, like memory pool objects, :ref:`shared_resource <libcudacxx-extended-api-memory-resources-shared-resource>` can be used to attach shared ownership to a resource type.

In addition to being typed, :cpp:class:`cuda::buffer` also takes a set of
:ref:`properties <libcudacxx-extended-api-memory-resources-properties>` to ensure that memory accessibility and other
constraints are checked at compile time.

While the buffer operates in stream order, it can also be constructed with a :ref:`synchronous_resource <libcudacxx-extended-api-memory-resources-synchronous-resource>`, in which case it will automatically use the :ref:`synchronous_resource_adapter <libcudacxx-extended-api-memory-resources-synchronous-adapter>` to wrap the provided resource.

Availability: CCCL 3.2.0 / CUDA 13.2

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_pool>
   #include <cuda/stream>

   void use_buffer(cuda::stream_ref stream) {
     // Create a device buffer
     auto mr = cuda::device_default_memory_pool(cuda::devices[0]);
     auto buf = cuda::make_buffer<float>(
       stream,
       mr,
       1024,  // size
       0.0f   // value
     );

     // Use buffer...

     // Buffer is automatically deallocated when destroyed
   }

Type Aliases
------------
.. _cccl-runtime-buffer-type-aliases:

Convenience type aliases are provided for common buffer types:

- :cpp:any:`cuda::device_buffer` - Buffer with ``device_accessible`` property
- :cpp:any:`cuda::host_buffer` - Buffer with ``host_accessible`` property

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>
   #include <cuda/stream>

   void use_buffers(cuda::stream_ref stream) {
     auto device_mr = cuda::device_default_memory_pool(cuda::devices[0]);
     auto host_mr = cuda::pinned_default_memory_pool();

     cuda::device_buffer<int> dev_buf{stream, device_mr, 1000};
     cuda::host_buffer<int> host_buf{stream, host_mr, 1000};
   }

Construction
------------
.. _cccl-runtime-buffer-construction:

Buffers can be constructed in several ways, depending on how you want to initialize the memory:

- Empty buffer: ``buffer(stream, resource)``
- With size (uninitialized): ``buffer(stream, resource, size, no_init)``
- From iterator range: ``buffer(stream, resource, first, last)``
- From initializer list: ``buffer(stream, resource, {val1, val2, ...})``
- From range: ``buffer(stream, resource, range)``

Memory allocation and destination writes occur in stream order on the provided stream.
For rvalue initializer lists, including braced lists, all source accesses complete before the constructor or
factory returns. CUDA 13 uses batched memcpy with source access during the API call on supported streams;
CUDA 12 and legacy default streams synchronize after copying a non-empty list. Named lvalue initializer lists
are copied in stream order and must remain valid until the copy completes. These rules also apply to ``make_buffer``, ``make_device_buffer``,
``make_pinned_buffer``, and ``make_managed_buffer``. Explicitly typed initializer lists must have the same
element type as the buffer.

.. warning::

   Construction from host iterators or host ranges is stream-ordered: the copy from the source is enqueued on the
   provided stream. The source memory must remain valid until that copy completes on the stream, not just until the
   constructor returns. This follows the same ordering rules as other asynchronous work submitted to a
   `CUDA stream <https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-streams>`__.

   Avoid returning a buffer constructed from a temporary host source:

   .. code:: cpp

      cuda::device_buffer<int> make_buffer_from_values(
        std::vector<int> values,
        cuda::stream_ref stream,
        cuda::mr::resource_ref<cuda::mr::device_accessible> mr)
      {
        return cuda::device_buffer<int>{stream, mr, values.begin(), values.end()};
        // BUG: values is destroyed when the function returns, but the H2D copy may still be in flight.
      }

   If the host source must be destroyed before the caller can synchronize later, synchronize the stream first:

   .. code:: cpp

      cuda::device_buffer<int> make_buffer_from_values(
        std::vector<int> values,
        cuda::stream_ref stream,
        cuda::mr::resource_ref<cuda::mr::device_accessible> mr)
      {
        auto ret = cuda::device_buffer<int>{stream, mr, values.begin(), values.end()};
        stream.sync(); // Ensure the H2D copy completes before values is destroyed.
        return ret;
      }

   Some ``cudaMemcpyAsync`` paths historically synchronized implicitly when copying from pageable host memory, which
   could mask this bug. Do not rely on that behavior; newer platforms and asynchronous copy implementations may
   perform a truly asynchronous copy. Rvalue initializer lists passed directly to the initializer-list overloads
   are safe; passing their iterators or a view of their backing storage still requires managing the source lifetime.

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>
   #include <vector>

   void construct_buffers(cuda::stream_ref stream) {
     auto mr = cuda::device_default_memory_pool(cuda::devices[0]);

     // Empty buffer
     cuda::device_buffer<int> buf1{stream, mr};

     // Uninitialized buffer
     cuda::device_buffer<int> buf2{stream, mr, 1000, cuda::no_init};

     // Initialized with value
     cuda::device_buffer<int> buf3{stream, mr, 1000, 42};

     // From iterator range
     std::vector<int> vec{1, 2, 3, 4, 5};
     cuda::device_buffer<int> buf4{stream, mr, vec.begin(), vec.end()};

     // From range
     cuda::device_buffer<int> buf5{stream, mr, vec};

     // Keep local host sources alive until stream-ordered copies complete.
     stream.sync();
   }

Stored Stream Management and Deallocation
-----------------------------------------
.. _cccl-runtime-buffer-stream-management:

Buffers store a reference to the stream they were constructed with, and can have that stream queried or changed:

- ``stream()`` - Get the associated stream
- ``set_stream(new_stream)`` - Change the associated stream (synchronizes with old stream)

When the buffer is destroyed, the memory is deallocated using the stored stream. The behavior is undefined if the stream
referenced by the buffer is destroyed before the buffer. Buffers can also be explicitly destroyed with ``destroy()`` or
``destroy(stream_ref)``, which will deallocate the memory using the provided stream.

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>
   #include <cuda/stream>

   void manage_stream_and_deallocate() {
     cuda::stream stream1{cuda::devices[0]};
     cuda::stream stream2{cuda::devices[0]};
     auto mr = cuda::device_default_memory_pool(cuda::devices[0]);

    // Allocate on stream1
    cuda::device_buffer<int> buf{stream1, mr, 1024, cuda::no_init};

    // Switch to stream2 (synchronizes with stream1)
    buf.set_stream(stream2);

    // Explicit deallocation on the stored stream (stream2)
    buf.destroy();
    // Alternative would be to call buf.destroy(stream2)
   }

:ref:`cuda::make_buffer <libcudacxx-api-function-cuda-ns-make_buffer>`
------------------------------------------------------------------------------------------------
.. _cccl-runtime-buffer-make-buffer:

:ref:`cuda::make_buffer <libcudacxx-api-function-cuda-ns-make_buffer>` is a factory function that
creates buffers with automatic property deduction from the memory resource. It supports the same construction patterns
as the buffer constructors, in addition to an overload that sets all elements of the buffer to the same value.

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>

   void make_buffers(cuda::stream_ref stream) {
     auto mr = cuda::device_default_memory_pool(cuda::devices[0]);

     // Properties are automatically deduced from the memory resource
     // and all elements are set to 42.0f
     auto buf = cuda::make_buffer<float>(stream, mr, 1024, 42.0f);
   }

Iterators and Access
--------------------
.. _cccl-runtime-buffer-iterators:

Buffers provide standard container-like iterators and access methods:

- ``begin()`` / ``end()`` - Iterator access
- ``cbegin()`` / ``cend()`` - Const iterator access
- ``rbegin()`` / ``rend()`` - Reverse iterator access
- ``data()`` - Pointer to underlying data
- ``size()`` - Number of elements
- ``empty()`` - Check if buffer is empty
- ``get_unsynchronized(n)`` - Access element without synchronization, instead of using ``operator[]``

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>
   #include <cuda/std/cstddef>
   #include <algorithm>
   #include <vector>

   void iterate_buffer(cuda::stream_ref stream) {
     auto mr = cuda::pinned_default_memory_pool();
     std::vector<int> vec{1, 2, 3, 4, 5};
     cuda::host_buffer<int> buf{stream, mr, vec};
     stream.sync();

     // Unsynchronized element access by index
     for (cuda::std::size_t i = 0; i < buf.size(); ++i) {
       buf.get_unsynchronized(i) += 1;
     }

     // Use with algorithms
     auto it = std::find(buf.begin(), buf.end(), 3);
   }


Memory Resource Access
----------------------
.. _cccl-runtime-buffer-memory-resource:

Buffers provide access to their underlying memory resource:

- ``memory_resource()`` - Get a const reference to the memory resource

Reinterpreting Allocations
--------------------------
.. _cccl-runtime-buffer-ownership:

Buffers can transfer ownership of their allocation without copying. All of these functions can only be called on an
rvalue buffer, and leave it in a state where it can only be assigned to or destroyed:

- ``std::move(buf).as_bytes<Byte>()`` - Convert any buffer into a buffer of ``size() * sizeof(T)`` bytes, where
  ``Byte`` is one of ``std::byte``, ``cuda::std::byte``, ``char``, or ``unsigned char``
- ``std::move(buf).as_type<U>()`` - Convert a buffer of bytes into a buffer of ``size() / sizeof(U)`` elements of type
  ``U``. Throws ``std::invalid_argument`` and leaves the buffer unchanged if ``size()`` is not a multiple of
  ``sizeof(U)`` or ``alignment()`` is less than ``alignof(U)``

The converted buffer keeps the data pointer, memory resource, stream, and alignment of the original buffer, and
deallocates the same number of bytes. Interpreting the bytes as ``U`` is subject to the usual C++ object lifetime rules.

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_resource>
   #include <cuda/std/utility>
   #include <cuda/stream>

   #include <cstddef>

   void type_erase() {
     cuda::stream stream{cuda::devices[0]};
     auto mr = cuda::device_default_memory_pool(cuda::devices[0]);

     cuda::device_buffer<int> ints{stream, mr, 1024, cuda::no_init};

     // Zero-copy conversion to untyped storage and back
     cuda::device_buffer<std::byte> bytes = cuda::std::move(ints).as_bytes<std::byte>();
     cuda::device_buffer<int> typed       = cuda::std::move(bytes).as_type<int>();
   }

Buffers without an execution-space property
-------------------------------------------

The property list of ``cuda::buffer`` may be empty. The accessibility of the memory is then only known at runtime, and
it is available through ``cuda::mr::dynamic_accessibility_property`` on the buffer's memory resource. Such a buffer
supports allocation, copying, moving and pointer arithmetic on its iterators, but it provides no element access, its
iterators cannot be dereferenced, and it cannot be passed as a launch argument.

- A buffer with properties can be move-converted into a buffer without them. The conversion is zero-copy.
- ``cuda::dynamic_buffer_cast<Properties...>(std::move(buf))`` promotes a buffer back to one with properties. It
  checks the type-erased interface of the stored resource, like ``cuda::mr::dynamic_resource_cast``, so a property is
  only found if it was declared when the resource was first wrapped. If the check fails it throws ``std::bad_any_cast``
  and leaves ``buf`` unchanged.

Example:

.. code:: cpp

   #include <cuda/buffer>
   #include <cuda/devices>
   #include <cuda/memory_pool>
   #include <cuda/std/utility>
   #include <cuda/stream>

   #include <cassert>
   #include <cstddef>

   void runtime_accessibility() {
     cuda::stream stream{cuda::devices[0]};

     // Pinned memory is both host and device accessible
     auto pinned = cuda::make_pinned_buffer<std::byte>(stream, 1024, cuda::no_init);
     const std::byte* ptr = pinned.data();

     // Forget the accessibility, e.g. to store buffers of different kinds in one container
     cuda::buffer<std::byte> erased{cuda::std::move(pinned)};

     // Recover either view of the same allocation, e.g. device-accessible buffer
     auto on_device = cuda::dynamic_buffer_cast<cuda::mr::device_accessible>(cuda::std::move(erased));
     assert(on_device.data() == ptr);
   }
