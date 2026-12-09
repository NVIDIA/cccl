**Endpoint operations**

* ``id()`` returns the strongly typed endpoint ID. ``native_handle()`` returns the CUDA driver ID.
* ``is_ready()`` queries readiness. ``wait_ready_for(timeout)`` waits up to the specified
  ``cuda::std::chrono::nanoseconds`` and returns whether the endpoint became ready.
  ``require_ready()`` throws ``cuda::cuda_error`` if the endpoint is not ready.
* ``bind(device, endpoint_offset, ptr, bytes)`` binds a device pointer range.
  ``bind(device, endpoint_offset, handle, handle_offset, bytes, bind_flags = 0)`` binds
  a range of a CUDA generic allocation handle. Offsets and sizes are in bytes.
* ``unbind(device, endpoint_offset, bytes)`` removes the binding for that device and range.
