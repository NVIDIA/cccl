**Ownership operations**

* ``size()`` and ``bind_alignment()`` return the endpoint size and required binding alignment in bytes.
* ``export_endpoint(cuda::fabric_handle)`` exports a fabric IPC handle for an endpoint created with fabric IPC support.
* ``release()`` transfers responsibility for destroying the endpoint to the caller and returns
  its ID together with any retained ID range reservation.
