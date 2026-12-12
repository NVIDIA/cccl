.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-development:

Developer guide
===============

``cuda.coop.tile`` connects logical Tile operations to CUB implementations
through a native linkage provider. This guide follows a sum from the Python
and C++ calls to CUB and describes the checks to make when changing a step
on the way. The :doc:`Python </tile/python/index>` and :doc:`C++
</tile/cpp/index>` guides cover application kernels.

Following a sum
---------------

Take a matrix of eight rows and 128 columns. Each row sum reduces 128
elements. The two frontends use the same provider operation to compute the
eight sums, then give them the result shape of their language.

.. figure:: visualizations/sum-lowering.svg
   :width: 640px
   :alt: Two frontend calls meet at the batched sum declaration. The provider offers candidates, the compiler chooses one, and the provider compiles its CUB wrapper.

   On CUDA 13.5 the provider scores implementations during discovery.

In Python, ``coop.sum(x, axis=1)`` returns shape ``(8,)``. ``sum_impl``
normalizes the options and ``_reduce_impl`` arranges the input into batches.
Here the reduction axis is already last, so the lowering flattens the matrix
and passes 1,024 items and eight batches to ``cuda_coop_tile_sum_batched``.
The preview call also carries an effect token that the compiler uses. The
public result holds the data.

In C++, ``coop::sum<1>(x)`` returns shape ``<8, 1>``. The public header
derives the same batch dimensions at compile time and calls the generated
foreign declaration. It then reshapes the eight sums so that axis one stays,
with extent one.

The shared declaration states the input and output sizes:

.. literalinclude:: ../../tile/cpp/tilelib/interface/cuda_coop_tile.mlir
   :language: text
   :start-at: cuda_tile.preview$func extern @cuda_coop_tile_sum_batched<
   :end-before: cuda_tile.preview$func extern @cuda_coop_tile_reduce_batched<
   :dedent: 2

``N`` counts all input elements and ``Batches`` counts output elements. The
provider and the compiler choose the implementation for this logical call.

Every call takes the same route:

1. The frontend emits a foreign call. A Python lowering emits it through
   ``cuda.tile_preview.PreviewForeignCall`` and names the TileLib and its
   version in that call. The C++ header emits the matching foreign call, and
   ``nvcc`` hands the TileLib to the Tile compiler, ``tileiras``, with
   ``-Xtileiras=-l=<tilelib>``.
2. The provider offers CUB implementations for the call. Each one states its
   element types, its layout, its thread count and items per thread, and the
   scratch it needs.
3. The compiler picks one and joins its results to the rest of the kernel.

Python and C++ kernels are compiled with one TileLib,
``cuda_coop_tile.tilelib``. The build makes it from the foreign declarations
and the provider, so the two interfaces share both. Their public value
representations and their lowering code differ.

.. _tile-development-vocabulary:

Vocabulary
----------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Term
     - Meaning
   * - Linkage provider
     - The native compiler extension that runs in the compiler process
       while a kernel is compiled. It finds the CUB implementations for a
       call, reports their resources, filters and scores them, and compiles
       the ones the compiler selects.
   * - Provider
     - The linkage provider of ``cuda.coop.tile``.
   * - Lowering
     - The step that turns a public call into a foreign call. In Python it
       runs in ``_lowerings.py`` while cuTile compiles the kernel, and in
       C++ it is in the header.
   * - Foreign declaration
     - The ABI of one operation as the compiler sees it: its constant
       parameters, its Tile types, the access mode of each operand and its
       results.
   * - Foreign call
     - A Tile operation that names a foreign declaration and passes its
       arguments. The compiler connects the implementation it selects to
       the call.
   * - Discovery
     - The provider's ``provideImpls`` callback, which offers the
       implementations for one call.
   * - Candidate
     - One implementation that discovery offers.
   * - Catalog
     - The implementations that discovery returns for one call. Each row
       has a thread count and fragment layout, a scratch size and alignment,
       a score and a target architecture.
   * - Scratch
     - The temporary memory an implementation needs. Discovery advertises
       its size and alignment, and the compiler allocates it.
   * - Logical request
     - ``LogicalRequest``, the provider's validated description of a call
       before an implementation is selected.
   * - Implementation specification
     - ``ImplementationSpec``, one validated candidate: a logical request
       with a concrete topology.
   * - Implementation topology
     - The thread count and the items per thread of one implementation.
   * - Instantiation
     - The provider's ``instantiate`` callback, which checks the calls the
       compiler resolved and compiles the implementations it selected.
   * - TileLib artifact identity
     - The distribution, version and file hash of a packaged TileLib, or the
       ``CUDA_COOP_TILE_LIBRARY_VERSION`` of one that has no manifest.
   * - LTO-IR
     - Link-time-optimization intermediate representation. The provider
       compiles the selected CUB wrappers to LTO-IR with NVRTC, and the
       compiler links it into the kernel.
   * - Bundle
     - The implementations of one instantiation, compiled into one LTO-IR
       module.
   * - Cache epoch
     - The number in ``CUDA_COOP_TILE_PROVIDER_CACHE_EPOCH``, a part of
       every provider cache key.

Source map
----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Source
     - Responsibility
   * - ``python/cuda_coop_tile/cuda/coop/tile/``
     - Lazy Python exports, compiler markers, and registration.
   * - ``python/cuda_coop_tile/cuda/coop/tile/_lowerings.py``, ``_block/``, ``_dispatch.py``
     - Python call validation and conversion to preview foreign calls.
   * - ``tile/cpp/include/cuda/coop/tile.cuh``
     - Public C++ overloads, typed policies, and calls to generated foreign
       declarations.
   * - ``tile/cpp/tilelib/interface/cuda_coop_tile.mlir``
     - Canonical declarations, constant parameters, Tile types, and operand
       access annotations.
   * - ``tile/cpp/tilelib/coop_linkage_provider.cpp``
     - Implementation discovery with early filtering and scoring, followed
       by selected-call instantiation.
   * - ``tile/cpp/tilelib/provider/``
     - Request binding, validated implementation specifications, family
       semantics, source emission, compilation, and caches.
   * - ``python/cuda_coop_tile/`` and ``tile/cpp/cmake/``
     - Installed artifact resolution, Python packaging, and CMake
       consumption.

Binding requests before selecting implementations
-------------------------------------------------

``provideImpls``, the provider's ``provide_impls`` callback, finds the
operation family and binds a ``LogicalRequest`` before it enumerates
candidates. The request holds the logical shape, the operation's options,
the dtype tokens, the target and Exchange's semantic width. Only Exchange's
declaration has a ``BlockThreads`` constant, and no declaration has
``ItemsPerThread``. Run Length Decode declares its run extent and its
decoded extent, and no items-per-thread quantities. A malformed declaration
gets a diagnostic even when no thread count divides the requested extent.

CUDA 13.5 does not call ``filter_and_rank``. The provider therefore filters
candidates and scores them in ``provideImpls``. Each row it admits to the
catalog declares one candidate thread count and one fragment layout. The
row's score adds the topology preference of the operation family to the base
score.

Discovery does not know the final worker count of the kernel. It admits
candidates by the logical request, the target and the operation's
constraints, and the compiler selects among the implementations it
advertises. Exchange's width stays fixed because it defines the permutation.
Run Length Decode keeps its run extent and its decoded extent apart. For a
candidate thread count that divides both, the provider derives the runs per
thread and the decoded items per thread from them. Make these distinctions
in request binding, before a resource query or emitted source can collapse
them.

Candidate selection constructs an ``ImplementationSpec`` with a validated,
concrete topology. Only that type goes on to code generation, resource
probes and artifact caches, and its consumers can only read its fields.
Family code owns the supported dtypes, algorithms and topology restrictions.
The generated declaration schema owns the ABI structure.

For a 32-element TopK, the provider can use CUB's ``WarpBitonicTopK``.
Its comparator extracts the requested radix bits after CUB's key
transformation. For a one-warp comparison sort, ``WarpShuffleSort`` takes
one, two or four blocked keys per worker. ``WarpBitonicSort`` takes one
key-value pair per worker, where the blocked and striped layouts coincide.
The provider checks each optional header in the selected CCCL headers.
When a header is absent, the corresponding operation uses its previous
block or warp implementation. The selected algorithm enters the artifact
identity, and the resource query measures its temporary storage.

Instantiation binds the compiler's resolved call again and checks the
implementation identity, the target, the execution scope and the final
worker constraints. If another compiler calls ``filter_and_rank``, that
callback still validates the resolved call and does not add the preference
score a second time. Discovery and instantiation do not depend on that
optional callback. A binding that fails leaves no partly filled request for
a later compilation. Keep these checks when adding an operation or changing
the compiler adapter.

Scratch, source generation, and compilation
-------------------------------------------

Each family emits a CUB wrapper for the validated specialization. A resource
query measures the scratch that this generated wrapper needs. During
discovery the provider compiles size and alignment probes with NVRTC for the
candidates whose requirements are missing from its cache. The compiler
allocates the temporary memory that a candidate advertises and passes it to
the implementation it selects. The catalog symbol records the advertised
size and alignment. Instantiation checks that the resolved wrapper fits that
allocation, including when the compiler selects a more specific architecture
after discovery.

Legacy catalog symbols carry no scratch size or alignment. When consuming
such a catalog, keep the same CCCL headers through instantiation, and
regenerate the catalog before switching header roots or updating the
headers.

Instantiation validates the whole batch before it probes resources or calls
NVRTC. It checks the selected implementations against the resolved target
and the resource budget, combines the wrappers they need and compiles their
device code into one LTO-IR module. The module supplies the symbols that the
compiler selected.

The runtime owns each NVRTC program until its output or its diagnostic has
been copied, and a guard destroys the program on success and on early
failure. The returned module owns its LTO-IR bytes and symbol strings
through the linkage SDK. A cache hit copies the bytes into the module's own
buffer, so a module that the compiler already holds stays valid when the
cache entry is evicted. The views of a compiler callsite borrow the input
records for the length of the callback. A request that is kept owns its
validated values.

Keep the compilation-error tests and the cleanup tests together when
changing this lifecycle. After a provider compile succeeds, runtime tests
must still link the generated implementation into a real Tile kernel and
check its output.

Cache boundaries
----------------

Each native provider instance caches resource estimates and compiled
bundles. A key identifies the validated implementation, the target, the
cache epoch and the include paths in their order. The signedness of the
dtype and the topology are part of the implementation identity. A separate
set of seen artifacts records trace history. ``cache_hit`` in a trace means
that this provider instance has seen the key before, and
``bundle_cache_hit`` means that compiled bytes were reused.

The provider copies cache values under a mutex and releases it before NVRTC
compiles. Concurrent misses can therefore compile the same input more than
once. Resource queries group their misses by include-path order and reuse
one result for duplicate specializations.

Each cache has an entry limit, listed under :ref:`tile-development-variables`.
Once a cache is full, the next insertion clears all of it. No entry is
evicted by age or use. A limit of zero leaves the cache unbounded.

The keys do not hash compiler binaries or header contents. If a development
build changes those inputs at the same paths, start a new provider instance
or change ``CUDA_COOP_TILE_PROVIDER_CACHE_EPOCH``. Neither step invalidates
a frontend cache that returns a compiled kernel before it calls the
provider. cuTile has such a cache, and a run that it serves writes no
provider trace. To make cuTile compile again, start Python with
``CUDA_TILE_CACHE_DIR=off``, or give a TileLib that has no manifest a new
``CUDA_COOP_TILE_LIBRARY_VERSION``.

cuTile's cache needs the TileLib artifact identity described in
:ref:`Configuration <tile-configuration-tilelib>`. Its version and hash are
separate from the provider's keys. Python's part of cuTile's key is the
TileLib path and its version, which ends in a hash of the values of the
toolkit, CCCL and include-path variables and of ``CUDACXX``. Editing a
header at the same path leaves that hash unchanged. When measuring
compilation, record which cache was on and whether the provider ran, and
keep the cache setting with a reproducer.

.. _tile-development-traces:

Provider traces
---------------

:ref:`Configuration <tile-configuration-tracing>` gives the two trace
variables. A trace records discovery, the candidates the provider offered,
resource estimates, and the compile and cache events. This is the trace of
``coop::exclusive_sum`` on 1,024 values in a kernel with a hint of 32 worker
warps, compiled by ``nvcc`` for ``sm_120``. The prefix of each line is left
out, and ``...`` stands for the long fields:

.. code-block:: text

   toolkit=/usr/local/cuda-13.5 nvrtc=...
   resource_query_nvrtc_compile sm=sm_120 primitives=6
   nvrtc_resource_compile unit=coop_resource_query.cu option=--gpu-architecture=compute_120
   discovery candidate=0 ... threads=32 ipt=32 provider_score=951364 compilation_warps=-1
   discovery candidate=1 ... threads=64 ipt=16 provider_score=984100 compilation_warps=-1
   discovery candidate=2 ... threads=128 ipt=8 provider_score=1049572 compilation_warps=-1
   discovery candidate=3 ... threads=256 ipt=4 provider_score=918372 compilation_warps=-1
   discovery candidate=4 ... threads=512 ipt=2 provider_score=655972 compilation_warps=-1
   discovery candidate=5 ... threads=1024 ipt=1 provider_score=131172 compilation_warps=-1
   toolkit=/usr/local/cuda-13.5 nvrtc=...
   cache_miss key=... threads=1024 ipt=1 sm=sm_120a epoch=0
   resource_query_nvrtc_compile sm=sm_120a primitives=1
   nvrtc_resource_compile unit=coop_resource_query.cu option=--gpu-architecture=compute_120a
   resource_estimate ... threads=1024 ipt=1 sm=sm_120a temp_storage=4256 ... static_smem=4256 scratch_alignment=16 limit=0 ...
   bundle_cache_miss key=... primitives=1
   nvrtc_compile key=... primitives=1
   nvrtc_lto_compile unit=coop_bundle.cu option=--gpu-architecture=compute_120a

* Discovery offers six candidates and knows the thread count of each.
  ``compilation_warps=-1`` shows that it has no worker count for the kernel
  yet, although the kernel carries a hint.
* Instantiation receives one candidate, the one with 1,024 threads for 32
  worker warps.
* The target is ``sm_120`` at discovery and ``sm_120a`` at instantiation, so
  a resource query is compiled for each.
* After a ``bundle_cache_hit`` no ``nvrtc_compile`` follows. The
  ``resource_estimate`` line is missing as well, unless a limit on static
  shared memory is set.

The ``filter_and_rank`` callback writes the ``filter candidate=`` lines. It
also prints the constant arguments of a call
(``call=<n> impl=<symbol> const_params=<count>`` and a line for each), to
standard error only and only with ``CUDA_COOP_TILE_PROVIDER_TRACE`` on. A
CUDA 13.5 compile never runs that callback, so its trace holds none of these
lines.

A call that the provider does not accept as given writes a line
``<phase> index=<n> symbol=<name> status=<status>``, with a ``reason=`` when
there is one. The phases are ``discovery``, ``filter``, ``instantiate`` and
``instantiate-target``. A report should name the stage that failed: Python
lowering or C++ overload resolution, discovery, instantiation, the NVRTC
compile, or the run on the GPU.

.. _tile-development-variables:

Development variables
---------------------

:doc:`Configuration <configuration>` lists the variables a user sets. The
package reads these as well, for work on the package itself. The provider
reads the ``CUDA_COOP_TILE_PROVIDER_*`` ones in the compiler process, which
inherits the environment of Python or of the build.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Variable
     - Effect
   * - ``CUDA_COOP_TILE_PROVIDER_CACHE_EPOCH``
     - The cache epoch. Default ``0``. Read for every call the provider
       binds.
   * - ``CUDA_COOP_TILE_PROVIDER_SEEN_CACHE_ENTRIES``,
       ``CUDA_COOP_TILE_PROVIDER_BUNDLE_CACHE_ENTRIES``,
       ``CUDA_COOP_TILE_PROVIDER_RESOURCE_CACHE_ENTRIES``
     - The entry limits of the set of seen artifacts, the bundle cache and
       the resource cache. Defaults 4096, 128 and 512.
   * - ``CUDA_COOP_TILE_PROVIDER_NVRTC_COMPILE_COUNTER_FILE``
     - A file that gets one line ``1`` for each bundle that NVRTC compiles.
       Compiles for a resource query are not counted. Use it beside a trace
       in a focused reproduction.
   * - ``CUDA_COOP_TILE_PROVIDER_MAX_STATIC_SMEM_BYTES``
     - An upper bound on the modeled static shared memory of a candidate.
       Default ``0``, no limit. Discovery drops the candidates above it, and
       instantiation fails with ``[LP-UNSUPPORTED-001]``.
   * - ``CUDA_COOP_TILE_PROVIDER_SM_ARCH``, then ``CUDA_ARCH``
     - The target architecture, read only when the compiler passes an empty
       one: ``sm_NN``, ``compute_NN`` or ``NN``, with an optional ``a`` or
       ``f``.
   * - ``CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS``
     - The header directories for the provider. Python resolves them and
       writes them here for the compiler process, joined by ``\x1f``. A
       value that the caller sets is kept, and Python then resolves no
       headers during lowering. A value without ``\x1f`` is split at the
       platform's path-list separator.
   * - ``CUDA_COOP_TILE_INCLUDE_PATHS``
     - More header directories, read by the provider after the variable
       above and handled the same way. Python only adds its value to the
       hash in cuTile's key.
   * - ``CUDA_COOP_TILE_INTERFACE_PATH``
     - A TileIR interface bytecode file to inspect, returned by
       :func:`~cuda.coop.tile.get_cpp_interface_path`. ``nvcc_options()``
       does not pass it, and no install rule ships such a file.
   * - ``CUDA_COOP_TILE_DISPATCH_TRACE``
     - Prints one line for each Python dispatch decision on the standard
       error of the Python process. Off when unset and for an empty value,
       ``0``, ``false``, ``no`` and ``off`` in any letter case.
   * - ``CUDA_COOP_TILE_DISPATCH_FORCE_BACKEND``
     - Forces the Python heuristic to ``warp_like`` or ``cta_block``.
       ``auto`` or an empty value forces nothing, and any other value is a
       ``TileTypeError``. An algorithm that the call names stays.

An integer variable that is unset or empty takes its default. Any other
value must parse whole as an integer, or the provider fails with
``[LP-CONFIG-001] invalid integer for <name>: <value>``.

Changing a declaration or adding a primitive
--------------------------------------------

1. Edit ``tile/cpp/tilelib/interface/cuda_coop_tile.mlir`` when the ABI
   changes. The private C++ declarations, the Python declaration schemas and
   the provider's schema tables are generated from it.
2. Regenerate them from the repository root:

   .. code-block:: bash

      python tile/tools/generate_tile_declarations.py
      python tile/tools/generate_tile_declarations.py --check

   The generated files are checked in, so an ordinary consumer needs no
   Python to generate the C++ declarations. The generator rejects types and
   attributes that it does not support, and extending it takes an explicit
   representation of the new one. TileIR integer types are signless, so keep
   the dtype-token constants that tell signed provider implementations from
   unsigned ones.
3. Add the family's binding and capability checks, its source emission and
   the public interface in each language.
4. Test invalid inputs as well as accepted calls. Compare the generated
   declarations, the Python lowerings and the C++ and native metadata with an
   ABI expectation that is written independently. A test that reads back the
   generated table cannot find an error in that table.
5. Check results on a GPU and with installed consumers, and update the
   references and guides. Document only what is implemented in both Python
   and C++.

.. _tile-development-build:

Building and installing
-----------------------

The native CMake entry point is ``tile/``. It builds the provider and
packages its declarations and implementation into
``cuda_coop_tile.tilelib``. :ref:`Configuration <tile-configuration-cmake>`
describes the variables of the build. The declaration build emits TileIR
bytecode version 13.5.

CCCL builds the provider with the CUDA 13.5 sources in
``tile/cpp/tilelib/_vendor``. This is an unsupported prerelease. The
linkage provider API, its binary interface (ABI), and the bytecode format
can change until they stabilize. CCCL maintains its copy as the compiler
changes. The compiler ABI header and bytecode builder
retain their NVIDIA proprietary notices. The two C++ adapter headers use
Apache-2.0. Both notices are in the bundled directory's ``LICENSES/``.

The :doc:`C++ installation guide </tile/cpp/installation>` gives the
standalone build and install commands. The :doc:`Python installation guide
</tile/python/installation>` passes the same native inputs through the wheel
build. Both consume the same provider source and declaration interface.

When packaging from a Git checkout, release wheels and CMake installs
require the Tile provider sources, declarations and build inputs to be
committed. Untracked files under ``tile/cpp/tilelib`` and ``tile/cpp/cmake``
also block packaging, including files that ``.gitignore`` matches. Use the
``cuda_coop_tile_library`` build target or an editable Python install while
developing the provider.

Testing a change
----------------

Run the tests from ``python/cuda_coop_tile``, in an environment with the
packages of ``ci/cuda_coop_tile_requirements.txt``. The Python runtime tests
also need PyTorch and a TileLib that the package finds:

.. code-block:: bash

   python -m pytest tests/backends/tile_python/lowering
   python -m pytest tests/backends/tile_cpp/compile
   python -m pytest tests/backends/tile_python/runtime/test_scan.py \
       tests/backends/tile_python/runtime/test_reduce.py
   python -m pytest tests/backends/tile_cpp/runtime/test_frontend_abi.py
   python -m pytest tests/integration/examples/test_tile_examples.py \
       tests/backends/tile_python/runtime/test_topk.py::test_cuda_coop_tile_executes_mma_row_topk_pipeline
   python -m pytest tests/integration/packaging
   python -m pytest tests/integration/docs

Select the runtime tests of each primitive you changed. Compiler tests need
the provider and the frontend toolchain, and runtime tests need a supported
GPU as well. Read the skips and the failures: a test that was collected and
skipped did not run.

Validate installed artifacts outside the source checkout. Include a wheel
installed in another location and a standalone CMake consumer, so that a
path relative to the sources cannot hide a missing file. A change to shared
native code needs a Python consumer and a C++ consumer. Check numerical
results, that inputs are preserved, and compositions that exercise
compatible worker counts.

From the repository root, build the documentation with its requirements
installed:

.. code-block:: bash

   ./docs/gen_docs.bash

The kernels on the pages are excerpts of the example programs under
``python/cuda_coop_tile/examples`` and ``tile/cpp/examples``. Edit those
sources when a call changes, along with any docstring example that repeats
the call. The tests in
``python/cuda_coop_tile/tests/integration/docs/`` check Python signatures
against the frontend and its type stub, resolve source excerpts, and compile
and run the C++ examples. The test in
``python/cuda_coop_tile/tests/integration/examples/`` runs the Python
examples. ``tile/AGENTS.md`` lists the documentation rules that these tests
enforce.

When changing a result shape, update its language reference, its figure in
``docs/tile/primitives/`` or ``docs/tile/visualizations/``, and the model in
``python/cuda_coop_tile/tests/support/tile_reference.py``. Then regenerate
the explorer tables with the command in ``tile/AGENTS.md``. When changing
how a sum reaches CUB, check the compiler diagram above against both
frontends and the shared declaration. Read the built page to confirm that
its excerpts, downloads and diagrams still show the relevant code.

Checking the selected implementation
------------------------------------

To qualify a selection, check the advertised scores and the implementation
that the compiler chose for compilation along with the result the kernel
produced. A correct result says nothing about a provider callback that the
compile never called. The host callback tests cover the validation in
``filter_and_rank`` for compilers that call it.

A worker hint that the compiler accepts does not guarantee a compatible
provider implementation for every logical shape. Each call in a kernel must
accept the kernel's thread count. Test small extents and explicit worker hints
when changing topology selection. Measure the complete kernel before making
performance claims.
