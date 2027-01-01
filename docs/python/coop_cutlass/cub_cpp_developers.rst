.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _coop-cub-cpp-developers:
.. _cuda.coop.cutlass.cub_cpp_developers:

Guide for CUB C++ developers
============================

.. raw:: html

   <style>
   body { overflow-x: clip; }
   .bd-page-width { max-width: 120rem; }
   .bd-header .logo__title {
     max-width: calc(100vw - 9rem);
     overflow: hidden;
     text-overflow: ellipsis;
     white-space: nowrap;
   }
   .bd-sidebar-primary,
   .bd-sidebar-secondary { flex-basis: var(--pst-sidebar-secondary); }
   .bd-main .bd-content .bd-article-container {
     max-width: none;
     min-width: 0;
   }
   .coop-compare-pair {
     padding-inline: 0;
   }
   .coop-compare-pair > .sd-row {
     display: grid;
     grid-template-columns: repeat(auto-fit, minmax(min(100%, 31rem), 1fr));
     gap: 1.25rem;
     margin: 0;
   }
   .coop-compare-pair > .sd-row > .sd-col {
     width: auto;
     max-width: none;
     flex: none;
     padding: 0;
     min-width: 0;
     display: flex;
   }
   .coop-compare-pair div.literal-block-wrapper {
     flex: 1;
     min-width: 0;
     margin: 0;
     border-radius: 0.5rem;
     overflow: hidden;
   }
   .coop-compare-pair div.literal-block-wrapper div.code-block-caption {
     padding: 0.5rem 0.9rem;
     font-size: 0.9rem;
   }
   .coop-compare-pair div.literal-block-wrapper div[class*="highlight-"],
   .coop-compare-pair div.literal-block-wrapper div.highlight,
   .coop-compare-pair div.literal-block-wrapper pre {
     flex: 1;
     min-width: 0;
     margin: 0;
   }
   </style>

``cuda.coop.cutlass`` wraps the same C++ CUB block and warp algorithms you
already use in ``__global__`` kernels, exposing them as single-phase function
calls inside CUTLASS CuTe DSL kernels (``@cute.kernel`` and ``@cute.jit``) and
inlining them at link time into the final cubin. Every Python kernel on this
page runs in `test_cub_cpp_guide_documentation.py on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py>`__.

.. grid:: 1 1 2 2
   :gutter: 3
   :class-container: coop-compare-pair

   .. grid-item::

      .. code-block:: cpp
         :caption: C++ CUB

         __global__ void prefix_sum(
           const int* src, int* dst)
         {
           using Load  = cub::BlockLoad<int, 128, 4>;
           using Scan  = cub::BlockScan<int, 128>;
           using Store = cub::BlockStore<int, 128, 4>;
           __shared__ typename Scan::TempStorage smem;

           int vals[4];
           Load().Load(src, vals);
           Scan(smem).InclusiveSum(vals, vals);
           Store().Store(dst, vals);
         }

         // Host launch repeats 128 a fourth time:
         prefix_sum<<<1, 128>>>(src, dst);

   .. grid-item::

      .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
         :language: python
         :caption: ``cuda.coop.cutlass``
         :start-after: # cutlass-cub-guide-opening-prefix-sum-begin
         :end-before: # cutlass-cub-guide-opening-prefix-sum-end

.. _coop-cub-cpp-history:

Why C++ CUB looks the way it does
---------------------------------

Duane Merrill uploaded CUB (*CUDA Unbound*) in February 2013 out of NVIDIA
Research, evolving his earlier Back40Computing radix-sort and scan work. CUDA 5
and C++03 set the rules of the language at the time: ``nvcc`` had no C++14
generic lambdas, no C++17 class template argument deduction (CTAD) or ``if
constexpr``, and CUDA Cooperative Groups did not arrive until CUDA 9 in 2017.
CUB later shipped inside the CUDA Toolkit starting in CUDA 11.0 (2020) and
joined Thrust and libcu++ to form CCCL in 2023.

In 2013 C++, partial specialization existed only on class templates, and a
collective algorithm had to expose a concrete shared-memory scratch type whose
byte size and alignment depended on the element type, thread block dimensions,
items per thread, and algorithm enum. Specializing a class template first
(``using BlockScan = cub::BlockScan<int, 128>``) solved both problems at once:
it bound every tile constant for register allocation and exposed
``typename BlockScan::TempStorage`` so callers could allocate static
``__shared__`` storage or pack multiple scratch types into a ``union``.

That two-phase pattern has delivered speed-of-light collective code across more
than a decade of GPU architectures, and CUB remains the C++ engine underneath
``cuda.coop.cutlass``. In large production C++ kernels, however, the surrounding
plumbing accumulates substantial ceremony.

.. _coop-cub-cpp-friction:

Where C++ CUB boilerplate accumulates in production
---------------------------------------------------

Small textbook examples keep ``cub::BlockLoad`` and ``cub::BlockScan`` inside a
15-line kernel. Production sequence, normalization, and routing kernels rarely
stay that small. Three recurring C++ constraints force CUB kernels to grow
traits structs, dispatch macros, and multi-file instantiation matrices:

Up-front template instantiation in ahead-of-time extensions
   ``BlockDimX``, ``ItemsPerThread`` (on ``BlockLoad``, ``BlockStore``, and
   ``BlockRadixSort``), ``input_t``, ``weight_t``, and boolean fast paths (such
   as even tile lengths) are C++ template parameters. Supporting ``half``,
   ``__nv_bfloat16``, and ``float`` in an ahead-of-time extension across five
   ``(BlockDimX, ItemsPerThread)`` tile sizes and three boolean flags produces
   dozens or hundreds of instantiations. Projects routinely split those
   instantiations across separate ``.cu`` files (``kernel_fp16.cu``,
   ``kernel_bf16.cu``, ``kernel_fp32.cu``) just to keep ``nvcc`` compile memory
   and build times bounded.

Duplicated block dimensions
   The host launch specifies ``kThreads`` in ``kernel<<<grid, kThreads, ...>>>``,
   and the kernel repeats ``kThreads`` in ``__launch_bounds__``,
   ``cub::BlockLoad``, ``cub::BlockScan``, and ``cub::BlockStore``. For 2D and
   3D blocks, ``BlockDimY`` and ``BlockDimZ`` sit *after* the algorithm enum
   parameter in ``cub::BlockReduce`` and ``cub::BlockScan``, forcing you to name
   the default algorithm just to pass Y and Z dimensions. If launch ``blockDim``
   ever disagrees with the template arguments, the code compiles without warning
   and silently corrupts results at runtime.

Host-visible ``TempStorage`` sizing for large or multiplexed dynamic shared memory
   Static ``__shared__`` CUB scratch works cleanly inside small kernels (even
   alongside a separate ``extern __shared__`` array when the combined footprint
   fits inside the default 48 KB static limit). Once total shared memory can
   exceed 48 KB—or when you multiplex CUB scratch with dynamically sized kernel
   buffers—you end up hoisting CUB specializations into a ``KernelTraits``
   struct so host launch code can compute ``sizeof(TempStorage)`` totals, call
   ``cudaFuncSetAttribute`` with ``cudaFuncAttributeMaxDynamicSharedMemorySize``,
   pass the byte count to ``<<<grid, block, smem_bytes, stream>>>``, and
   ``reinterpret_cast`` byte offsets out of ``extern __shared__ char smem[]``
   inside the kernel while policing alignment and ``__syncthreads()`` reuse
   barriers by hand.

Compare that full C++ pattern in a standalone chunked sequence-scan kernel with
the equivalent ``cuda.coop.cutlass`` kernel and launcher (`full example and test
on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py>`__),
which the GPU test suite launches across ``float32``, ``float64``, and ``int32``
inputs, multiple ``(block_threads, items_per_thread)`` tile shapes, and both
even and odd sequence lengths:

.. grid:: 1 1 2 2
   :gutter: 3
   :class-container: coop-compare-pair

   .. grid-item::

      .. code-block:: cpp
         :caption: C++ CUB

         #include <algorithm>
         #include <cub/block/block_load.cuh>
         #include <cub/block/block_scan.cuh>
         #include <cub/block/block_store.cuh>

         template <typename T>
         struct RunningScanPrefixOp {
           T running;
           __device__ explicit RunningScanPrefixOp(T init)
             : running(init) {}
           __device__ T operator()(T block_agg) {
             T old = running;
             running += block_agg;
             return old;
           }
         };

         // 1. Hoist CUB types into a traits struct so host
         //    launch code can query TempStorage byte sizes.
         template <int kThreads_,
                   int kItems_,
                   bool kEven_,
                   typename scalar_t_>
         struct ChunkedScanTraits {
           using scalar_t = scalar_t_;
           static constexpr int kThreads = kThreads_;
           static constexpr int kItems   = kItems_;
           static constexpr bool kEven   = kEven_;

           using LoadT = cub::BlockLoad<
             scalar_t, kThreads, kItems,
             cub::BLOCK_LOAD_WARP_TRANSPOSE>;
           using StoreT = cub::BlockStore<
             scalar_t, kThreads, kItems,
             cub::BLOCK_STORE_WARP_TRANSPOSE>;
           using ScanT = cub::BlockScan<
             scalar_t, kThreads,
             cub::BLOCK_SCAN_WARP_SCANS>;

           static constexpr size_t kSmemIO = std::max(
             sizeof(typename LoadT::TempStorage),
             sizeof(typename StoreT::TempStorage));
           static constexpr size_t kSmemBytes = std::max(
             kSmemIO, sizeof(typename ScanT::TempStorage));
         };

         template <typename Traits>
         __global__ __launch_bounds__(Traits::kThreads)
         void chunked_scan_kernel(
           const typename Traits::scalar_t* src,
           const typename Traits::scalar_t* row_scales,
           typename Traits::scalar_t* dst,
           int seq_len,
           int num_chunks)
         {
           using scalar_t  = typename Traits::scalar_t;
           using LoadSmem  = typename Traits::LoadT::TempStorage;
           using ScanSmem  = typename Traits::ScanT::TempStorage;
           using StoreSmem = typename Traits::StoreT::TempStorage;
           constexpr int kTile = Traits::kThreads * Traits::kItems;

           // 2. Carve typed TempStorage out of dynamic smem.
           extern __shared__ __align__(16) char smem_[];
           auto& load_s  = reinterpret_cast<LoadSmem&>(smem_);
           auto& scan_s  = reinterpret_cast<ScanSmem&>(smem_);
           auto& store_s = reinterpret_cast<StoreSmem&>(smem_);
           __shared__ scalar_t running_prefix;

           const int row = blockIdx.x;
           const size_t row_base = size_t(row) * seq_len;
           const scalar_t scale  = row_scales[row];
           if (threadIdx.x == 0) { running_prefix = scalar_t(0); }
           __syncthreads();

           for (int chunk = 0; chunk < num_chunks; ++chunk) {
             const int offset = chunk * kTile;
             const int valid  = seq_len - offset;
             const auto* in   = src + row_base + offset;
             auto* out        = dst + row_base + offset;
             scalar_t vals[Traits::kItems];

             if constexpr (Traits::kEven) {
               typename Traits::LoadT(load_s).Load(in, vals);
             } else {
               typename Traits::LoadT(load_s).Load(
                 in, vals, valid, scalar_t(0));
             }
             __syncthreads();

             #pragma unroll
             for (int i = 0; i < Traits::kItems; ++i) {
               vals[i] *= scale;
             }

             // CUB calls prefix_op in warp 0 (lane 0 value).
             scalar_t seed = (chunk > 0 && threadIdx.x == 0)
                               ? running_prefix : scalar_t(0);
             RunningScanPrefixOp<scalar_t> prefix_op(seed);
             typename Traits::ScanT(scan_s).InclusiveScan(
               vals, vals, cuda::std::plus<>{}, prefix_op);
             __syncthreads();

             if (threadIdx.x == 0) {
               running_prefix = prefix_op.running;
             }

             if constexpr (Traits::kEven) {
               typename Traits::StoreT(store_s).Store(out, vals);
             } else {
               typename Traits::StoreT(store_s).Store(
                 out, vals, valid);
             }
             __syncthreads();
           }
         }

         // 3. Dispatch runtime shapes into AOT instantiations
         //    and configure >48 KB dynamic smem before launch.
         template <int kThreads, int kItems, typename scalar_t>
         void launch_with_traits(
           const scalar_t* src, const scalar_t* scales,
           scalar_t* dst, int rows, int seq_len,
           cudaStream_t stream)
         {
           const int tile = kThreads * kItems;
           const int chunks =
             seq_len > 0 ? 1 + (seq_len - 1) / tile : 0;
           auto go = [&](auto even_tag) {
             using Traits = ChunkedScanTraits<
               kThreads, kItems,
               decltype(even_tag)::value, scalar_t>;
             auto kernel = &chunked_scan_kernel<Traits>;
             if (Traits::kSmemBytes >= 48 * 1024) {
               cudaFuncSetAttribute(
                 kernel,
                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                 Traits::kSmemBytes);
             }
             kernel<<<rows, kThreads, Traits::kSmemBytes, stream>>>(
               src, scales, dst, seq_len, chunks);
           };
           if (seq_len % tile == 0) { go(std::true_type{}); }
           else                     { go(std::false_type{}); }
         }

         template <typename scalar_t>
         void chunked_scan_cuda(
           const scalar_t* src, const scalar_t* scales,
           scalar_t* dst, int rows, int seq_len,
           cudaStream_t stream)
         {
           if (seq_len <= 256) {
             launch_with_traits<64, 4>(
               src, scales, dst, rows, seq_len, stream);
           } else if (seq_len <= 512) {
             launch_with_traits<64, 8>(
               src, scales, dst, rows, seq_len, stream);
           } else {
             launch_with_traits<128, 8>(
               src, scales, dst, rows, seq_len, stream);
           }
         }

   .. grid-item::

      .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
         :language: python
         :caption: ``cuda.coop.cutlass``
         :start-after: # cutlass-cub-guide-chunked-scan-begin
         :end-before: # cutlass-cub-guide-chunked-scan-end

Every piece of CUB specialization metadata still reaches NVRTC at compile time,
and ``nvJitLink`` inlines the compiled CUB templates directly into the caller
kernel. The difference is where that metadata comes from.

.. _coop-cub-cpp-ergonomics:

What changes in ``cuda.coop.cutlass``
-------------------------------------

Launch-fact inference replaces duplicated block dimensions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the CuTe DSL, ``kernel(...).launch(grid=..., block=...)`` attaches exact
compile-time block dimensions to the kernel operation before CuTe symbolically
traces the kernel body. When a primitive sees ``coop.this_block()``, it reads
``(BlockDimX, BlockDimY, BlockDimZ)`` straight from those launch facts and
specializes the underlying CUB class for that exact block shape.

That also removes CUB's positional template friction on multidimensional
blocks:

.. grid:: 1 1 2 2
   :gutter: 3
   :class-container: coop-compare-pair

   .. grid-item::

      .. code-block:: cpp
         :caption: C++ CUB (3D block)

         __global__ void reduce_3d_block(
           const float* src, float* dst)
         {
           // Must spell Algorithm to reach Y and Z:
           using BlockReduce = cub::BlockReduce<
             float,
             32,
             cub::BLOCK_REDUCE_WARP_REDUCTIONS,
             4,
             2>;
           __shared__ typename BlockReduce::TempStorage smem;
           int tid = cub::RowMajorTid(32, 4, 2);
           float total = BlockReduce(smem).Sum(src[tid]);
           if (tid == 0) { dst[0] = total; }
         }

         reduce_3d_block<<<1, dim3(32, 4, 2)>>>(src, dst);

   .. grid-item::

      .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
         :language: python
         :caption: ``cuda.coop.cutlass`` (3D block)
         :start-after: # cutlass-cub-guide-3d-block-begin
         :end-before: # cutlass-cub-guide-3d-block-end

If a ``@cute.jit`` launcher receives the block dimensions as an argument, mark
that parameter ``cutlass.Constexpr`` so CuTe knows the block shape at trace
time; a dynamic runtime ``block`` size is rejected when the kernel is compiled.

``ThreadData`` infers and propagates ``dtype`` and ``items_per_thread``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In C++ CUB, ``T items[ItemsPerThread]`` is a raw C array: ``BlockLoad``,
``BlockStore``, and ``BlockRadixSort`` repeat ``<T, BlockDimX,
ItemsPerThread>`` in their class template lists, while ``BlockScan`` and
``BlockReduce`` deduce the array extent on each member call. In
``cuda.coop.cutlass``, :class:`~cuda.coop.cutlass.ThreadData` is a
compile-time-sized per-thread register container that carries both its element
type and its ``items_per_thread`` extent:

* :func:`~cuda.coop.cutlass.load` reads the element type from the typed CuTe
  pointer (such as ``make_ptr(cutlass.Float32, ...)``) or compact ``cute.Tensor``
  and returns a ``ThreadData`` of ``items_per_thread`` items.
* Downstream primitives (:func:`~cuda.coop.cutlass.inclusive_sum`,
  :func:`~cuda.coop.cutlass.radix_sort_keys`, :func:`~cuda.coop.cutlass.store`,
  and others) inspect the ``ThreadData`` argument and specialize CUB for its
  ``dtype`` and ``items_per_thread`` automatically.
* Derived register tiles built with ``coop.ThreadData.from_fn(n, fn)`` infer
  their element type from the expressions assigned to their items.

``TempStorage`` replaces manual ``sizeof`` probes, ``union`` casts, and smem math
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In C++ CUB, sizing, aligning, and synchronizing shared-memory scratch are
separate manual tasks. ``cuda.coop.cutlass`` queries exact
``sizeof(TempStorage)`` and ``alignof(TempStorage)`` values from NVRTC during
trace finalization (via mangled name-expression layout probes in the same
``-dlto`` compilation that builds the CUB wrappers), inserts aligned shared
allocations into CuTe's ``SmemAllocator`` plan, and folds the total byte count
into the kernel's launch configuration—including raising dynamic shared memory
when needed, with zero host-side ``KernelTraits`` structs.

You choose how much control you want over scratch layout and barriers:

Omitted ``temp_storage``
   The compiler allocates dedicated scratch for each call that needs it.
   A block primitive that uses scratch ends with a block barrier. Warp scans
   exchange values through register shuffles and add no memory barrier.
   Use a block barrier before another warp reads data those lanes wrote to
   shared memory.
   Scratch-free ``load`` and ``store`` algorithms (``"direct"``, ``"striped"``,
   and ``"vectorize"``) emit no barrier.

``coop.TempStorage()`` (``sharing="shared"``, the default)
   The direct counterpart to a C++ ``union`` of ``TempStorage`` structs. Every
   primitive and reservation bound to this object starts at byte offset 0 of a
   single region sized to the maximum byte size and strictest alignment among
   its users. Like CUB, ``auto_sync`` defaults to ``False`` so you place
   ``scratch.sync()`` barriers only where reuse occurs; ``auto_sync=True``
   appends a block barrier after each call that uses the region.

``coop.TempStorage(sharing="exclusive")``
   Equivalent to a C++ ``struct`` that packs non-overlapping ``TempStorage``
   members end to end, so distinct call sites need no ``__syncthreads()``
   between them. A single call site executed repeatedly inside a runtime loop
   still reuses its own slice on the next trip and requires a barrier between
   iterations.

``scratch.reserve(num_elems, dtype)`` and ``scratch.release(dtype)``
   Multiplex typed 1D CuTe shared-memory tensors over the same bytes used by CUB
   collectives, without ``extern __shared__ char[]`` pointer arithmetic or
   ``reinterpret_cast`` aliasing hazards. ``reserve()`` requires
   ``auto_sync=False``; ``release()`` ends the ``TempStorage`` object's
   lifetime and returns the region as a shared tensor without adding a barrier.

Compare the C++ ``union`` overlay idiom with ``coop.TempStorage()`` and
``reserve()``:

.. grid:: 1 1 2 2
   :gutter: 3
   :class-container: coop-compare-pair

   .. grid-item::

      .. code-block:: cpp
         :caption: C++ CUB ``union`` overlay

         __global__ void scan_and_reverse(const int* src, int* dst)
         {
           using LoadT = cub::BlockLoad<
             int, 128, 4, cub::BLOCK_LOAD_TRANSPOSE>;
           using ScanT = cub::BlockScan<int, 128>;
           using StoreT = cub::BlockStore<
             int, 128, 4, cub::BLOCK_STORE_TRANSPOSE>;

           union SharedStorage {
             typename LoadT::TempStorage  load;
             typename ScanT::TempStorage  scan;
             typename StoreT::TempStorage store;
             int workspace[128];
           };
           __shared__ SharedStorage smem;

           int tid = threadIdx.x;
           int vals[4], sums[4];
           LoadT(smem.load).Load(src, vals);
           __syncthreads();
           ScanT(smem.scan).InclusiveSum(vals, sums);
           __syncthreads();

           smem.workspace[tid] = sums[3];
           __syncthreads();
           int tail = smem.workspace[127 - tid];
           __syncthreads();

           for (int i = 0; i < 4; ++i) { sums[i] += tail; }
           StoreT(smem.store).Store(dst, sums);
         }

   .. grid-item::

      .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
         :language: python
         :caption: ``cuda.coop.cutlass`` ``TempStorage``
         :start-after: # cutlass-cub-guide-smem-union-begin
         :end-before: # cutlass-cub-guide-smem-union-end

Any persistent shared-memory tensors allocated separately through CuTe's
``SmemAllocator`` live in distinct, non-overlapping regions of the same kernel
shared-memory plan. See :ref:`TempStorage <coop-concepts-storage>` in
Programming concepts for byte-scale layout diagrams of all three modes.

On-demand JIT specialization and disk caching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In an ahead-of-time C++ extension, every combination of ``(dtype, BlockDimX,
ItemsPerThread, Algorithm)`` you might dispatch at runtime must be compiled up
front into your shared library. In ``cuda.coop.cutlass``, you write one Python
kernel:

* When your program encounters a new ``(dtype, block, items_per_thread)``
  combination at runtime, CuTe traces the kernel for those exact constants and
  ``cuda.coop.cutlass`` NVRTC-compiles only the CUB specializations that trace
  requested.
* Compiled CUB LTO-IR bundles and their ``TempStorage`` layouts are cached on
  disk (see ``CUDA_COOP_CUTLASS_PROVIDER_CACHE_DIR`` in :doc:`configuration`),
  keyed by generated C++ source, CCCL header fingerprint, architecture, and
  compiler flags. Subsequent compilations hit disk without rerunning NVRTC.
* Ahead of latency-sensitive loops or benchmarks, call ``compiled =
  cute.compile(launcher, *sample_args)`` once and invoke ``compiled(*runtime_args)``
  on the hot path so host Python tracing stays out of execution altogether.

.. _coop-cub-cpp-cudax:

How ``cudax::coop`` relates on the C++ side
-------------------------------------------

If the thread-group style of ``cuda.coop.cutlass`` looks familiar from recent
CCCL C++ work, that is intentional. CCCL's experimental C++ library
``cuda::experimental::coop`` (`cudax::coop on GitHub
<https://github.com/NVIDIA/cccl/tree/main/cudax/include/cuda/experimental/coop>`__)
modernizes cooperative C++ programming along the same lines: a unified
thread-group object (``cudax::coop::this_block``, ``cudax::coop::this_warp``,
and partitioned groups via ``cudax::coop::group_by``) is passed as the first
argument to function-style algorithms such as ``cudax::coop::reduce``.

To enable :ref:`CCCL Cooperative <cudax-coop>`, define ``_CCCL_ENABLE_GROUPS``
before including any CCCL header. For example, pass ``-D_CCCL_ENABLE_GROUPS``
to ``nvcc``.

Even with ``cudax::coop``, however, C++ separate compilation still imposes an
ergonomic tax that ``cuda.coop.cutlass`` avoids. Because a C++ compiler
translates a ``__global__`` body without seeing its ``<<<grid, block>>>`` launch
sites, ``cudax::coop`` cannot infer compile-time block dimensions on its own. In
C++, you must either launch a kernel functor through ``cuda::launch`` with an
explicit ``cuda::make_config(..., cuda::block_dims<128>())`` argument threaded
into ``operator()(Config config)``, or construct a static hierarchy explicitly
inside the kernel:

.. grid:: 1 1 2 2
   :gutter: 3
   :class-container: coop-compare-pair

   .. grid-item::

      .. code-block:: cpp
         :caption: C++ ``cudax::coop``

         // Option A: thread Config from cuda::launch
         struct SumKernel {
           template <class Config>
           __device__ void operator()(
             Config cfg, const int* in, int* out) const
           {
             cudax::coop::this_block block{cfg};
             int v[1] = {in[cuda::gpu_thread.rank(block)]};
             auto s = cudax::coop::reduce(
               block, v, cuda::std::plus<>{});
             if (s) { *out = *s; }
           }
         };

         // Option B in a __global__ kernel:
         // supply static dims explicitly:
         auto hier = cuda::make_hierarchy(
           cuda::grid_dims(gridDim),
           cuda::block_dims<128>());
         cudax::coop::this_block block{hier};

   .. grid-item::

      .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
         :language: python
         :caption: ``cuda.coop.cutlass``
         :start-after: # cutlass-cub-guide-cudax-compare-begin
         :end-before: # cutlass-cub-guide-cudax-compare-end

Because CuTe traces ``sum_block_kernel`` at the point of ``.launch(grid=1,
block=128)``, ``coop.this_block()`` already knows the static launch hierarchy
behind the scenes.

.. _coop-cub-cpp-sass:

Link-time inlining and register codegen with LTO-IR and ``nvJitLink``
---------------------------------------------------------------------

Calling CUB from Python avoids device wrapper-call overhead and slower PTX
fallbacks through whole-program link-time optimization:

#. Each ``coop.*`` call emits a convergent LLVM call to an ``extern "C"
   __device__`` C++ wrapper specialized on the exact ``cub::Block*`` or
   ``cub::Warp*`` template arguments and your CCCL headers.
#. During trace finalization, NVRTC compiles all wrappers needed by the kernel
   with ``-dlto`` into NVIDIA Link-Time Optimization Intermediate Representation
   (LTO-IR) for the exact target architecture (for example ``sm_90a`` or
   ``sm_100a``).
#. CuTe hands both the kernel's own IR and the CUB LTO-IR bundle (plus any
   LTO-IR from :func:`~cuda.coop.cutlass.compile_operator`) to ``nvJitLink``,
   which inlines the CUB templates straight into the caller kernel at link time.

After link-time inlining, the generated wrapper symbols and wrapper ``CALL``
instructions are eliminated, ``ThreadData`` items stay in hardware registers
(``STACK: 0``, ``LOCAL: 0`` unless overall kernel register pressure spills)
just like ``T (&items)[N]`` in C++, shared-memory scratch compiles to direct
``LDS`` and ``STS`` instructions, and architecture-specialized CUB paths such as
``REDUX.SUM`` warp reductions inline directly into the kernel body. Compared to
minimal handwritten C++ CUB, a ``cuobjdump --dump-sass`` listing differs only
where the wrapper adds requested safety or synchronization: a trailing
``BAR.SYNC`` for a block primitive that uses scratch with default or
``auto_sync=True`` barriers, and
lightweight predicate + ``BPT.TRAP`` checks on scratch capacity/alignment and
dynamic runtime bounds (such as ``valid_items`` or ``k``).

You can inspect both stages yourself on any kernel, such as `prefix_sum.py on
GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/examples/prefix_sum.py>`__:

.. code-block:: bash

   mkdir -p /tmp/coop_inspect
   CUDA_COOP_CUTLASS_SOURCE_DUMP_DIR=/tmp/coop_inspect \
   CUTE_DSL_KEEP=cubin \
   CUTE_DSL_DUMP_DIR=/tmp/coop_inspect \
     python python/cuda_coop_cutlass/examples/prefix_sum.py

   # Read the generated C++ CUB specializations:
   cat /tmp/coop_inspect/cuda_coop_cutlass_*.cu

   # Verify post-link register counts, shared memory, and inlined SASS:
   cuobjdump --dump-resource-usage --dump-sass /tmp/coop_inspect/*.cubin

The :doc:`Developer Guide <developer_guide>` and the standalone
:doc:`Minimal CuTe DSL Integration Example <cutlass_integration_example>` walk
through every MLIR and LTO-IR handoff in detail.

.. _coop-cub-cpp-field-guide:

Practical details when porting C++ CUB kernels
----------------------------------------------

Functional return values replace in-place array mutation and out-parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

C++ CUB methods mutate C arrays in place (``Scan(smem).InclusiveSum(vals,
vals)``) and write side results such as ``block_aggregate`` through reference
out-parameters or stateful ``BlockPrefixCallbackOp`` functors.

In ``cuda.coop.cutlass``, primitives return new values and leave input payloads
unchanged (the one exception is ``store`` with a transpose algorithm, which
consumes its input payload):

* ``scan`` variants and ``radix_sort_*`` return a ``ThreadData`` when given a
  payload or a scalar when given a scalar (``radix_sort_pairs`` returns two
  scalars when given two scalars); ``merge_sort_*`` and ``topk_*`` operate on
  payloads and return ``ThreadData`` (or ``(keys, values)`` tuples of two
  ``ThreadData`` payloads for ``*_pairs``).
* Two optional output payloads are written in place: ``aggregate_output`` on
  scans takes a single-item ``coop.ThreadData(1)``, while
  ``exclusive_digit_prefix`` on ``radix_rank_keys`` takes
  ``coop.ThreadData(max(1, ceil(2**radix_bits / block_threads)))`` of ``Int32``
  items.
* Stateful ``BlockPrefixCallbackOp`` functors are replaced by passing
  ``initial_value=running_prefix`` to an exclusive scan and capturing
  ``aggregate_output=chunk_total`` inside a loop, as shown in
  ``chunked_scan_kernel`` above. When carrying an aggregate across loop
  iterations or inside a runtime ``if``, construct the output ``ThreadData``
  inside the loop body and accumulate ``chunk_total[0]`` into your scalar state
  variable.

Custom operators compile to LTO-IR via ``compile_operator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In C++ CUB, custom reductions and scans take a stateless device functor or
``__device__`` lambda. In ``cuda.coop.cutlass``, the seven standard associative
operators (``"sum"``, ``"multiplies"``, ``"min"``, ``"max"``, ``"bit_and"``,
``"bit_or"``, and ``"bit_xor"``) are selected by name or ``operator``/``numpy``
ufunc, with floating-point ``"min"`` and ``"max"`` following ``fmin``/``fmax``
NaN propagation rules.

For custom associative binary operators on ``reduce`` and ``scan`` variants,
compile a two-argument ``@cute.jit`` scalar function ahead of kernel compilation
with :func:`~cuda.coop.cutlass.compile_operator`. It compiles the scalar body to
LTO-IR so ``nvJitLink`` inlines your operator directly inside ``cub::BlockScan``
or ``cub::BlockReduce``:

.. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
   :language: python
   :start-after: # cutlass-cub-guide-custom-op-begin
   :end-before: # cutlass-cub-guide-custom-op-end
   :dedent: 4

Note two differences from C++ functors: ``compile_operator`` functions take two
values of the same ``dtype`` and hold no mutable per-thread member state, and
``merge_sort_keys`` / ``merge_sort_pairs`` order numeric keys via
``descending=False`` or ``descending=True`` rather than a custom comparator
functor.

Warp and sub-warp collectives manage per-warp scratch and sub-tiles for you
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In C++ CUB, using a warp-scope primitive that touches shared memory—such as
``cub::WarpLoad``, ``cub::WarpStore``, ``cub::WarpExchange``,
``cub::WarpMergeSort``, or ``cub::WarpScan`` at non-power-of-two widths—requires
allocating an array of ``TempStorage`` instances sized to the number of logical
warps in the block and indexing it by ``warp_id``:

.. code-block:: cpp

   // Classic C++ CUB footgun: forgetting [kWarps] causes warps 1..N to race!
   using WarpLoadT = cub::WarpLoad<int, 1, cub::WARP_LOAD_TRANSPOSE, 8>;
   __shared__ typename WarpLoadT::TempStorage warp_smem[kBlockThreads / 8];
   int logical_warp_id = threadIdx.x / 8;
   WarpLoadT(warp_smem[logical_warp_id]).Load(
     src + logical_warp_id * 8, item);

``cuda.coop.cutlass`` handles both hazards automatically when you pass
``coop.this_warp()`` or ``coop.this_warp().group_by(width)`` (both require an
enclosing block whose thread count is a multiple of 32 so every hardware warp
is complete):

Per-warp scratch
   Omit ``temp_storage`` for warp primitives. When an algorithm needs shared
   scratch, the compiler gives each group its own slot. Warp scans and
   power-of-two warp reductions need no shared scratch.

Sub-block versus grid tile offsets
   Calling ``coop.load`` or ``coop.store`` on ``this_warp()`` or
   ``this_warp().group_by(8)`` automatically advances each warp or lane group to
   its consecutive sub-tile within the block. Across a multi-block grid,
   ``load`` and ``store`` never multiply by ``blockIdx``; pass
   ``offset=cute.arch.block_idx()[0] * block_threads * items_per_thread`` so
   each block starts past all sub-tiles of earlier blocks.

Non-power-of-two sub-warps
   Power-of-two widths (``1, 2, 4, 8, 16, 32``) work across all warp-capable
   primitives. For ``reduce`` and ``sum``, widths ``17`` through ``31`` are also
   supported via ``this_warp().group_by(width, exhaustive=False)`` guarded by
   ``if group.is_member():``, matching ``cub::WarpReduce<T, LogicalWarpThreads>``.

Scalar warp scans
   ``coop.scan`` and its helpers take either a ``ThreadData`` payload or a
   scalar on ``this_block()``, and a single scalar per lane (such as
   ``item[0]``) on ``this_warp()`` and ``group_by(n)``.

.. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
   :language: python
   :start-after: # cutlass-cub-guide-warp-ops-begin
   :end-before: # cutlass-cub-guide-warp-ops-end

Unsigned integer pointers and ``Float16`` / ``BFloat16`` register promotion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two type-system details come up frequently when porting C++ kernels:

Unsigned ``cute.Pointer`` arguments
   In C++, ``const uint32_t*`` and ``const int32_t*`` are distinct types. In
   CuTe DSL, raw ``cute.Pointer`` kernel parameters report integer memory as
   signed (``Int32`` / ``Int64``) even when created on the host with
   ``cutlass.Uint32``. Whenever unsigned key order or unsigned arithmetic
   matters, pass ``dtype=cutlass.Uint32`` or ``Uint64`` to
   :func:`~cuda.coop.cutlass.load` and :func:`~cuda.coop.cutlass.store`.
   Use ``Uint8`` or ``Uint16`` for primitives that accept narrow integers.
   For integer keys, radix sort and rank accept widths of 32 or 64 bits.

   .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
      :language: python
      :start-after: # cutlass-cub-guide-unsigned-begin
      :end-before: # cutlass-cub-guide-unsigned-end

Half-precision I/O with FP32 cooperative math
   :ref:`ThreadData <coop-thread-data>`, ``load`` and ``store`` support
   ``Float16`` and ``BFloat16`` directly. To square and sum in FP32, promote
   the items before multiplying. Pass ``dtype=cutlass.Float32`` to
   :meth:`~cuda.coop.cutlass.ThreadData.from_register_tensor` for a CuTe
   register tensor or to :meth:`~cuda.coop.cutlass.ThreadData.from_vector`
   for a vector, as in this kernel.

   .. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_cub_cpp_guide_documentation.py
      :language: python
      :start-after: # cutlass-cub-guide-fp16-promote-begin
      :end-before: # cutlass-cub-guide-fp16-promote-end

Compile-time versus runtime arguments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In C++ CUB, angle brackets ``<...>`` versus parentheses ``(...)`` tell you what
must be a ``constexpr`` template argument versus a runtime variable. In
``cuda.coop.cutlass``, positional and keyword arguments follow the same
hardware boundary:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Binding time
     - Parameters in ``cuda.coop.cutlass``
   * - **Compile-time Python values** (use ``cutlass.Constexpr`` when passed
       into ``@cute.kernel`` or ``@cute.jit``)
     - Launch ``block`` dimensions; ``group_by(width)``; ``items_per_thread``;
       ``dtype`` and ``counter_dtype``; ``algorithm``, ``mode``, ``direction``,
       ``output_layout``; ``binary_op`` and ``scan_op``; ``descending`` and
       ``blocked_to_striped``; ``bins`` and ``bins_per_thread``; ``begin_bit``,
       ``end_bit``, and ``radix_bits`` on ``radix_rank_keys``;
       ``decoded_items_per_thread``; ``TempStorage`` ``size_in_bytes``,
       ``alignment``, ``sharing``, and ``auto_sync``.
   * - **Compile-time Python values or dynamic runtime CuTe scalars**
     - ``offset``, ``destination_offset``, ``decoded_window_offset``;
       ``valid_items``; ``oob_default`` and ``initial_value``; ``k`` on
       ``topk_*``; ``begin_bit`` and ``end_bit`` on ``radix_sort_keys`` and
       ``radix_sort_pairs``; ``distance`` on scalar ``shuffle``;
       ``tile_predecessor_item`` and ``tile_successor_item`` on neighbor
       primitives.

Out-of-range compile-time counts are rejected when the kernel is compiled.
Runtime range checks (such as ``valid_items`` exceeding the tile size, invalid
``radix_sort_*`` ``begin_bit``/``end_bit`` bounds, or ``run_length_decode_into``
exceeding a destination tensor's capacity) trap on the device; raw
``cute.Pointer`` arguments carry no allocation extent to check.

.. _coop-cub-cpp-mapping:

C++ CUB to ``cuda.coop.cutlass`` API mapping
--------------------------------------------

Groups, queries, synchronization, and shared scratch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - CUDA C++ / CUB idiom
     - ``cuda.coop.cutlass`` counterpart
   * - Implicit CTA in ``cub::BlockReduce<T, BlockDimX, Algo, BlockDimY, BlockDimZ>``
     - :func:`coop.this_block() <cuda.coop.cutlass.this_block>` (dimensions
       inferred from ``.launch(...)``)
   * - Full 32-lane warp in ``cub::WarpScan<T, 32>`` / ``cub::WarpLoad<T, K, Algo, 32>``
     - :func:`coop.this_warp() <cuda.coop.cutlass.this_warp>`
   * - Sub-warp ``cub::WarpScan<T, LogicalWarpThreads>`` / ``cub::WarpLoad<T, K, Algo, LogicalWarpThreads>``
     - ``coop.this_warp().group_by(width)`` (``1, 2, 4, 8, 16, 32``; or
       ``17..31`` with ``exhaustive=False`` on ``reduce`` / ``sum``)
   * - ``cub::RowMajorTid(BlockDimX, BlockDimY, BlockDimZ)`` and total CTA size
     - ``block.rank()`` (linear row-major thread rank) and ``block.count()``
       (``BlockDimX * BlockDimY * BlockDimZ``; also ``rank("warp")``,
       ``count("warp")``, ``rank("grid")``)
   * - ``__syncthreads()`` / ``__syncwarp()``
     - ``block.sync_aligned()`` or ``block.sync()`` / ``warp.sync()``,
       ``lanes.sync()`` (synchronizes the contiguous ``group_by`` partition)
   * - ``T items[ItemsPerThread]``
     - :class:`coop.ThreadData(items_per_thread) <cuda.coop.cutlass.ThreadData>`
   * - ``__shared__ union { A::TempStorage a; B::TempStorage b; }``
     - ``coop.TempStorage(sharing="shared")`` (add ``auto_sync=True`` or call
       ``scratch.sync()`` between uses)
   * - ``__shared__ struct { A::TempStorage a; B::TempStorage b; }``
     - ``coop.TempStorage(sharing="exclusive")``
   * - Unioning ``TempStorage`` with a custom ``__shared__ T buf[N]``
     - ``scratch.reserve(N, dtype)`` (during collective phases) or
       ``scratch.release(dtype)`` (after final collective use)

Thread, block and warp primitives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every entry below links to the full signature and participation contract in the
:doc:`API reference <api>`.

.. list-table::
   :header-rows: 1
   :widths: 34 32 34

   * - C++ CUB class & methods
     - ``cuda.coop.cutlass`` function
     - Group & key controls
   * - :cpp:struct:`cub::BlockLoad`, :cpp:struct:`cub::WarpLoad`
       (``Load``)
     - :func:`~cuda.coop.cutlass.load`
     - Block or warp for ``"direct"`` | ``"striped"`` | ``"vectorize"`` |
       ``"transpose"``; block (multiple of 32 threads) for ``"warp_transpose"``
       | ``"warp_transpose_timesliced"``; ``items_per_thread``, ``offset``,
       ``valid_items``, ``oob_default``, ``dtype``
   * - :cpp:struct:`cub::BlockStore`, :cpp:struct:`cub::WarpStore`
       (``Store``)
     - :func:`~cuda.coop.cutlass.store`
     - Same group and ``algorithm`` rules as ``load``; ``offset``,
       ``valid_items``, ``dtype``
   * - :cpp:func:`cub::ThreadReduce` (sum)
     - :func:`~cuda.coop.cutlass.sum` on :func:`~cuda.coop.cutlass.this_thread`
     - Each caller sums its own ``Int32`` or ``Float32`` items with an optional
       ``initial_value``.
   * - :cpp:struct:`cub::BlockReduce`, :cpp:struct:`cub::WarpReduce`
       (``Sum``, ``Reduce``)
     - :func:`~cuda.coop.cutlass.sum`,
       :func:`~cuda.coop.cutlass.reduce`
     - Block or warp; ``binary_op`` (7 built-ins or ``DeviceOperator``),
       scalar-only ``valid_items``, block ``algorithm="warp_reductions"`` |
       ``"raking"`` | ``"raking_commutative_only"`` (built-in ops only); result
       defined at ``group.rank() == 0``
   * - :cpp:struct:`cub::WarpReduceBatched`
     - :func:`~cuda.coop.cutlass.reduce_batched`
     - Warp or lane group; ``binary_op`` (7 built-ins),
       ``output_layout="striped"`` | ``"blocked"``
   * - :cpp:struct:`cub::BlockScan`, :cpp:struct:`cub::WarpScan`
       (``ExclusiveSum``, ``InclusiveSum``, ``ExclusiveScan``,
       ``InclusiveScan``)
     - :func:`~cuda.coop.cutlass.scan`,
       :func:`~cuda.coop.cutlass.exclusive_sum`,
       :func:`~cuda.coop.cutlass.inclusive_sum`,
       :func:`~cuda.coop.cutlass.exclusive_scan`,
       :func:`~cuda.coop.cutlass.inclusive_scan`
     - Block (payload or scalar) or warp (scalar); ``scan_op``, exclusive
       ``initial_value``, ``aggregate_output``, warp ``valid_items``, block
       ``algorithm="raking"`` | ``"raking_memoize"`` | ``"warp_scans"``
   * - :cpp:struct:`cub::BlockExchange`, :cpp:struct:`cub::WarpExchange`
       (``StripedToBlocked``, ``BlockedToStriped``, ``WarpStripedToBlocked``,
       ``BlockedToWarpStriped``, ``ScatterToBlocked``, ``ScatterToStriped*``)
     - :func:`~cuda.coop.cutlass.exchange`
     - Block or warp for ``"striped_to_blocked"`` and
       ``"blocked_to_striped"``; block for ``"warp_striped_to_blocked"``,
       ``"blocked_to_warp_striped"``, and ``"scatter_to_*"`` (with ``ranks`` /
       ``valid_flags``)
   * - :cpp:struct:`cub::BlockShuffle`
       (``Up``, ``Down``, ``Offset``, ``Rotate``)
     - :func:`~cuda.coop.cutlass.shuffle`
     - Block; ``mode="down"`` | ``"up"`` on payloads, ``mode="offset"`` |
       ``"rotate"`` with ``distance`` on scalars
   * - :cpp:struct:`cub::BlockMergeSort`, :cpp:struct:`cub::WarpMergeSort`
       (``Sort``, ``StableSort``)
     - :func:`~cuda.coop.cutlass.merge_sort_keys`,
       :func:`~cuda.coop.cutlass.merge_sort_pairs`
     - Block or warp (power-of-two thread count; payloads); ``descending``,
       ``valid_items`` with ``oob_default``
   * - :cpp:struct:`cub::BlockRadixSort`
       (``Sort``, ``SortDescending``, ``SortBlockedToStriped``,
       ``SortDescendingBlockedToStriped``)
     - :func:`~cuda.coop.cutlass.radix_sort_keys`,
       :func:`~cuda.coop.cutlass.radix_sort_pairs`
     - Block (payloads or scalars); runtime-capable ``begin_bit`` and
       ``end_bit``, ``descending``, ``blocked_to_striped``
   * - :cpp:struct:`cub::BlockRadixRank` (``RankKeys``)
     - :func:`~cuda.coop.cutlass.radix_rank_keys`
     - Block; compile-time ``radix_bits`` (1..8), ``begin_bit``, and
       ``end_bit``, ``descending``, ``exclusive_digit_prefix``
   * - ``cub::detail::block_topk`` (`block_topk.cuh on GitHub
       <https://github.com/NVIDIA/cccl/blob/main/cub/cub/block/block_topk.cuh>`__)
     - :func:`~cuda.coop.cutlass.topk_min_keys`,
       :func:`~cuda.coop.cutlass.topk_max_keys`,
       :func:`~cuda.coop.cutlass.topk_min_pairs`,
       :func:`~cuda.coop.cutlass.topk_max_pairs`
     - 1D block; ``k``, ``valid_items``; fills the first ``min(k,
       valid_items)`` (or ``k``) slots unsorted (to sort them, pass that count
       as ``valid_items`` with a trailing ``oob_default`` to ``merge_sort_*``
       on a power-of-two block)
   * - :cpp:struct:`cub::BlockAdjacentDifference`
       (``SubtractLeft``, ``SubtractLeftPartialTile``, ``SubtractRight``,
       ``SubtractRightPartialTile``)
     - :func:`~cuda.coop.cutlass.adjacent_difference`
     - Block; ``direction="left"`` | ``"right"``, ``valid_items``,
       ``tile_predecessor_item``, ``tile_successor_item``
   * - :cpp:struct:`cub::BlockDiscontinuity`
       (``FlagHeads``, ``FlagTails``, ``FlagHeadsAndTails``)
     - :func:`~cuda.coop.cutlass.discontinuity`
     - Block; ``mode="heads"`` | ``"tails"`` | ``"heads_and_tails"``,
       ``tile_predecessor_item``, ``tile_successor_item``
   * - :cpp:struct:`cub::BlockHistogram` (``Histogram``)
     - :func:`~cuda.coop.cutlass.histogram`
     - 1D block; ``bins``, ``bins_per_thread``, ``counter_dtype``,
       ``algorithm="atomic"`` (default here) | ``"sort"`` (CUB's default)
   * - :cpp:struct:`cub::BlockHistogram` (``InitHistogram``, ``Composite``)
     - :func:`~cuda.coop.cutlass.histogram_init`,
       :func:`~cuda.coop.cutlass.histogram_composite`
     - On a 1D block, zero shared counters once, then add each tile to
       them in place. See the :ref:`multi-tile example
       <coop-faq-histogram-accumulation>`.
   * - :cpp:struct:`cub::BlockRunLengthDecode` (``RunLengthDecode``)
     - :func:`~cuda.coop.cutlass.run_length_decode`,
       :func:`~cuda.coop.cutlass.run_length_decode_into`
     - 1D block; windowed register decode (``decoded_items_per_thread``,
       ``decoded_window_offset``) or bulk global decode
       (``destination_offset``)
   * - Custom functor ``struct Op { __device__ T operator()(T, T) const; }``
     - :func:`~cuda.coop.cutlass.compile_operator`
     - Compiles a ``@cute.jit`` scalar binary function to LTO-IR for
       ``reduce`` and ``scan`` variants

CUB C++ overloads handled differently in Python
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small set of stateful C++ CUB member overloads map to explicit Python idioms
instead of dedicated wrapper parameters:

``BlockPrefixCallbackOp`` on ``BlockScan``
   Carry ``running_prefix`` across loop iterations using ``initial_value`` and
   ``aggregate_output``, as shown in ``chunked_scan_kernel`` and :ref:`this FAQ
   <coop-faq-scan-loop-aggregate>`.

Whole-block ``block_suffix`` / ``block_prefix`` broadcasts on ``BlockShuffle`` and ``WarpScan::Broadcast``
   CUB's ``BlockShuffle::Up`` and ``Down`` overloads with a ``block_suffix`` or
   ``block_prefix`` out-parameter broadcast the block's last or first item to
   every thread in the block; those overloads have no wrapper counterpart, so
   share that scalar through a 1-element ``SmemAllocator`` tensor + ``block.sync()``
   when all warps need it (and assign any undefined edge slot of the shifted
   ``ThreadData`` payload before reading it). Likewise, ``WarpScan::Broadcast``
   is handled directly with CuTe warp shuffle intrinsics.
