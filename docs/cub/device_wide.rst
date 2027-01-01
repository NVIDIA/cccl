.. _device-module:

Device-Wide Primitives
======================

.. toctree::
   :glob:
   :hidden:
   :maxdepth: 2

   api/device

Almost all of CUB's device-wide APIs come in two flavors:

* the traditional two-phase style that requires calling the API twice and managing temporary storage explicitly,
* and the newer single-phase style where temporary storage is obtained from a memory resource in the execution environment.

Both flavors take an optional :ref:`execution environment <cub-environment>` as their last argument.

Some APIs that do not require any temporary storage may also have a traditional single-phase form in addition to the newer environment-based one.

.. _device-temp-storage:

Two-Phase API (explicit temporary storage management)
+++++++++++++++++++++++++++++++++++++++++++++++++++++

Traditional two-phase APIs can be recognized by taking ``void* d_temp_storage, size_t& temp_storage_bytes`` as their first two parameters.
They follow a two-phase usage pattern that requires three steps:

1. **Query Phase**: The algorithm is called the first time with ``d_temp_storage = nullptr`` to determine the required temporary storage size.
   The required size is written to ``temp_storage_bytes`` without dereferencing iterators or launching kernels.
2. **Temporary storage allocation**: The user is responsible for allocating device-accessible memory of at least ``temp_storage_bytes`` bytes.
   No special alignment is required.
3. **Execution Phase**: The algorithm is called the second time with ``d_temp_storage`` pointing to the allocated device memory, performing the actual operation.

Like the single-phase API, two-phase APIs take an optional execution environment as their last argument.
It can provide a stream, a tuning policy selector, or execution requirements.
Since the caller provides the temporary storage, a memory resource in the environment is ignored.
A ``cudaStream_t`` can still be passed directly, as before environments were introduced,
since it is treated as an environment providing a stream.

In principle, the query phase and execution phase must call the same CUB API.
This means in detail:

* **Template arguments**: The query call must use the same template arguments as the execution call, so they share the same template instantiation.
* **Argument values**: Regarding function parameters, only the values of the ``d_temp_storage``, ``temp_storage_bytes``,
  and problem-size related arguments (like number of elements, number of segments, segment sizes, etc.) may be read during the query phase.
  No other parameters (like input/output iterators, initial values, etc.) are accessed during the query phase, so their values may be indeterminate.
  During the query phase, the API will return before launching any kernels or touching user storage.
* **Current device**: The computed temporary storage size is valid only when the execution phase runs on the same current CUDA device as the query.
  Re-run the query if the current device changes between phases.

Example pattern:

.. literalinclude:: ../../cub/examples/device/example_device_reduce.cu
   :language: c++
   :dedent:
   :start-after: example-begin temp-storage-query
   :end-before: example-end temp-storage-query


Single-Phase API (automatic temporary storage management)
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++

The single-phase API is available for all CUB device-wide algorithms.
It removes the split of query/execute phase and manually obtaining the temporary storage.
Instead, the temporary storage is automatically requested from a memory resource queried from the execution environment argument.
The environment supports further properties like passing a stream or an execution requirement in addition to a memory resource.

Key properties of the environment argument:

- It is a defaulted parameter and appears as the last argument.
- Stream-providing objects like ``cudaStream_t`` can be passed directly. ``cuda::stream_ref`` additionally advertises
  itself as an environment containing the stream property.
- You can select the memory resource (CCCL-provided or custom) used for internal allocations.
- Supported algorithms accept determinism requirements (for example, ``cuda::execution::determinism::gpu_to_gpu``).
- Multiple properties compose into a single centralized argument by wrapping them into a
  ``cuda::std::execution::env`` object.

Example pattern:

.. literalinclude:: ../../cub/examples/device/example_device_reduce_env.cu
   :language: c++
   :dedent:
   :start-after: example-begin env-overload-setup
   :end-before: example-end env-overload-setup

.. literalinclude:: ../../cub/examples/device/example_device_reduce_env.cu
   :language: c++
   :dedent:
   :start-after: example-begin env-overload-run
   :end-before: example-end env-overload-run

Further information on CUB execution environments can be found in
:ref:`Execution Environments <cub-environment>`.


NVTX
++++

The `NVIDIA Tools Extension SDK (NVTX) <https://nvidia.github.io/NVTX/>`_ is a cross-platform API
for annotating source code to provide contextual information to developer tools.
All device-scope algorithms in CUB are annotated with NVTX ranges,
allowing their start and stop to be visualized in profilers
like `NVIDIA Nsight Systems <https://developer.nvidia.com/nsight-systems>`_.
Only the public APIs available in the ``<cub/device/device_xxx.cuh>`` headers are annotated,
excluding direct calls to the dispatch layer.
For two-phase APIs, the NVTX range is not emitted when querying the temporary storage size, only during algorithm execution.
For single-phase APIs, the NVTX range is emitted for the entire duration of the algorithm call.
CCCL's NVTX annotations can be disabled by defining ``CCCL_DISABLE_NVTX`` during compilation.
To disable NVTX annotations in general, define ``NVTX_DISABLE`` during compilation.
When CUB device algorithms are called on a stream during
`graph capture <https://developer.nvidia.com/blog/cuda-graphs/>`_,
the NVTX range is reported for the duration of capture (where no execution happens),
and not when a captured graph is executed later (the actual execution).


API overview
++++++++++++

In the following, the various groups of CUB device-wide algorithms are listed,
linking to their respective documentation.

CUB device-level single-problem parallel algorithms:

* :cpp:struct:`cub::DeviceAdjacentDifference` computes the difference between adjacent elements residing within device-accessible memory
* :cpp:struct:`cub::DeviceFor` provides device-wide, parallel operations for iterating over data residing within device-accessible memory
* :cpp:struct:`cub::DeviceHistogram` constructs histograms from data samples residing within device-accessible memory
* :cpp:struct:`cub::DevicePartition` partitions data residing within device-accessible memory
* :cpp:struct:`cub::DeviceMerge` merges two sorted sequences in device-accessible memory into a single one
* :cpp:struct:`cub::DeviceMergeSort` sorts items residing within device-accessible memory
* :cpp:struct:`cub::DeviceRadixSort` sorts items residing within device-accessible memory using radix sorting method
* :cpp:struct:`cub::DeviceReduce` computes reduction of items residing within device-accessible memory
* :cpp:struct:`cub::DeviceRotate` rotates a sequence of items residing within device-accessible memory in place
* :cpp:struct:`cub::DeviceRunLengthEncode` demarcating "runs" of same-valued items within a sequence residing within device-accessible memory
* :cpp:struct:`cub::DeviceScan` computes a prefix scan across a sequence of data items residing within device-accessible memory
* :cpp:struct:`cub::DeviceSelect` compacts data residing within device-accessible memory
* :cpp:struct:`cub::DeviceTransform` transforms elements from multiple input sequences into an output sequence
* :cpp:struct:`cub::DeviceTopK` finds the largest (or smallest) K items from an unordered list residing within device-accessible memory


CUB device-level segmented-problem (batched) parallel algorithms:

* :cpp:struct:`cub::DeviceSegmentedSort` computes batched sort across non-overlapping sequences of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceSegmentedRadixSort` computes batched radix sort across non-overlapping sequences of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceSegmentedReduce` computes reductions across multiple sequences of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceSegmentedScan` computes prefix scans across multiple sequences of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceBatchedTopK` finds the largest (or smallest) K items from each of multiple unordered lists (segments) residing within device-accessible memory
* :cpp:struct:`cub::DeviceCopy` provides device-wide, parallel operations for batched copying of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceMemcpy` provides device-wide, parallel operations for batched copying of data residing within device-accessible memory
* :cpp:struct:`cub::DeviceFind` provides vectorized binary search algorithms
