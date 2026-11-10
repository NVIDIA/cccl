CCCL Python Libraries
======================

Overview
--------

The CUDA Core Compute Libraries (CCCL) for Python are a collection of modules
with the shared goal of providing **high-quality, high-performance, and easy-to-use**
abstractions for CUDA Python developers.

* :doc:`cuda.compute <compute/index>` — Composable device-level primitives for building
  custom parallel algorithms, without writing CUDA kernels directly.

* :doc:`cuda.stf._experimental <stf>` — Sequential Task Flow for CUDA: define
  logical data and tasks with read/write annotations; STF orchestrates execution
  and data movement.

* :doc:`cuda.coop.cutlass <coop_cutlass/index>` — Cooperative CUB primitives
  inside CuTe kernels.

These libraries expose the generic, highly-optimized algorithms from the
:doc:`CCCL C++ libraries </cccl/index>`,
which have been tuned to provide optimal performance across GPU architectures.

For cooperative operations inside cuTile kernels, see
:doc:`Tile for Python </tile/python/index>`.

Who is this for?
----------------

- **Library authors** building parallel algorithms that need portable performance
  across GPU architectures—without dropping to CUDA C++.

- **Application developers** using PyTorch, CuPy, or other GPU-accelerated frameworks
  who need custom algorithms beyond what those libraries provide.

.. toctree::
   :maxdepth: 2
   :caption: CCCL Python Libraries

   setup
   compute/index
   cuda.coop.cutlass: Cooperative primitives <coop_cutlass/index>
   stf
   resources
   api_reference
