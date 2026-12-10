.. _cub-developer-guide-warp-level:

Warp-level
************************************

A CUB warp-level collective lets a group of lanes in one hardware warp operate on their inputs together.
For example, :cpp:struct:`cub::WarpScan` computes a prefix scan.
Its ``InclusiveSum`` method gives each lane the sum of its input and the inputs of all preceding lanes in its group.

Overview
====================================

A hardware warp has 32 lanes. The ``LogicalWarpThreads`` template parameter sets the number of lanes
in a logical warp at compile time. The default for ``WarpScan`` is 32.

- With ``cub::WarpScan<int, 8>``, a hardware warp contains four independent groups.
  Lanes 0 through 7 scan together, lanes 8 through 15 scan together, and so on.
- With ``cub::WarpScan<int, 7>``, only lanes 0 through 6 of each hardware warp call the scan.
  Each hardware warp contains one participating group.

Temporary storage usage
====================================

The caller allocates one ``WarpScan::TempStorage`` object per participating group and passes it to the constructor.
When a scan uses shared memory, synchronize the participating lanes before they reuse that storage.

The example uses one block of 32 threads for each group of seven integers.
Lanes 0 through 6 scan the input, synchronize with mask ``0x7f``, and scan the prefix sums with the same storage.

.. code-block:: c++

    #include <cub/warp/warp_scan.cuh>

    __global__ void scan_twice(const int* input, int* output)
    {
      using WarpScan = cub::WarpScan<int, 7>;
      __shared__ WarpScan::TempStorage storage;

      const int lane = threadIdx.x;
      if (lane < 7)
      {
        const int i = 7 * blockIdx.x + lane;
        WarpScan scan(storage);
        int prefix;
        scan.InclusiveSum(input[i], prefix);
        __syncwarp(0x7f);
        scan.InclusiveSum(prefix, output[i]);
      }
    }

With seven input values of 1, the first scan gives ``1, 2, 3, 4, 5, 6, 7``.
The second scan writes ``1, 3, 6, 10, 15, 21, 28``.

Specialization
====================================

``WarpScan`` selects its implementation from the logical warp size.
For a power of two, ``detail::WarpScanShfl`` uses shuffle instructions to exchange values between lanes.
For other sizes, ``detail::WarpScanSmem`` uses a shared array.
The selected implementation supplies the storage type.

.. literalinclude:: ../../../cub/cub/warp/warp_scan.cuh
   :language: c++
   :start-at: using InternalWarpScan =
   :end-at: typename InternalWarpScan::TempStorage;
   :dedent: 2

The public ``TempStorage`` alias wraps ``_TempStorage`` in ``Uninitialized``.
The constructor gets a reference to the underlying storage with ``temp_storage.Alias()``.
Both implementations expose the same ``InclusiveSum`` interface through ``WarpScan``.

Warp specializations are in ``cub/warp/specializations/``.
For code that requires a specific GPU architecture, use the target macros described in
:doc:`/cccl/development/macro`, such as ``NV_IF_TARGET``.
