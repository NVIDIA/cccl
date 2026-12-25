.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _coop-configuration:

Configuration
=============

Use these settings to choose headers, control compiler caches, or inspect
generated code. Build-time settings apply when packaging ``cuda-coop-cutlass``.

Runtime environment variables
-----------------------------

``CUDA_COOP_CUTLASS_CCCL_ROOT``
   Selects a CCCL source checkout or a ``cuda-coop-cutlass`` header bundle. An
   invalid configured root raises an error without falling back to another CCCL
   source.

``CUDA_COOP_CUTLASS_PROVIDER_CACHE_DIR``
   Selects the cache directory for compiled CUB device code. The default is a
   user-specific directory under the system temporary directory. The package
   writes compiled CUB LTO-IR files there for the linker. The cache must be a
   real directory owned by the current user where ownership checks are
   available. The package sets its permissions to ``0700``, including for a
   configured directory.
   Set the directory before compiling. When a direct ``@cute.jit`` call needs
   CUB code, a matching :ref:`AOT pack <coop-cutlass-aot-packs>` supplies it.
   On the JIT path, the package looks in the selected directory. On a miss,
   it compiles the code and stores it there. CuTe then checks its own kernel
   cache. Calling the function returned by ``cute.compile`` reuses the compiled
   kernel even if the directory has changed.
   JIT cache entries are reused only for the same generated code, header
   contents, compiler options, target, and toolkit, so the directory needs
   no clearing after an upgrade. Processes can share it. Each file is
   written under a lock, and its size and hash are checked before reuse.
   A worker waits for the compiler holding that entry to release the lock,
   with no time limit. The operating system releases the lock if that process
   exits. Workers compiling other entries use independent locks.
   On Windows, package versions that use different locking protocols keep
   separate entries in the same directory.
   See the :doc:`Developer Guide <developer_guide>` for cache validation and
   file lifetime.

``CUDA_COOP_CUTLASS_SOURCE_DUMP_DIR``
   Writes generated CUDA source to this directory for compiler diagnostics.
   Files use ``cuda_coop_cutlass_<hash>.cu`` names. Set it before compiling.
   It also writes the source when the compiled CUB cache is hit. Unset or empty
   disables dumping.

``CUDA_COOP_CUTLASS_AOT_PACK_PATH``, ``CUDA_COOP_CUTLASS_AOT_MODE``
   Select an :ref:`ahead-of-time pack <coop-cutlass-aot-packs>` by absolute
   path. The mode can be ``auto`` (default), ``required``, or ``off``.
   ``cuda-coop-aot run`` sets both for the workload and its child processes.
   Each process reads the pack at first use. Give replacement packs a new
   path. An explicit ``aot.use`` overrides these settings for its context.

.. _coop-cutlass-aot-packs:

Ahead-of-time packs
-------------------

To compile the CUB code before deployment, run a representative workload
once and capture the compiled code. Start with a new pack directory name.
Capture checks that the destination filesystem can atomically rename a
complete directory to an unused name before running the workload. If the
filesystem lacks this operation, capture on a supported filesystem and
copy the finished pack to its deployment location.
The capture must reach CuTe tracing for each specialization you want to ship.
Run these commands from a checkout with the package installed.

.. code-block:: bash

   example=python/cuda_coop_cutlass/examples/block_storage.py
   CUTE_DSL_NO_CACHE=1 cuda-coop-aot capture --output providers -- python "$example"
   cuda-coop-aot inspect providers
   CUTE_DSL_NO_CACHE=1 cuda-coop-aot run --pack providers --mode required -- python "$example"

The capture and replay commands disable CuTe's kernel cache so that each run
recompiles the enclosing kernel. During replay, ``required`` mode checks the
pack for the CUB code requested during tracing. CuTe skips this lookup
when reusing a kernel without tracing. In deployment, CuTe can keep its
kernel cache enabled.

You can copy the entire directory to another location before running the last
command. It contains a manifest, CUB LTO-IR, and the scratch sizes and
alignments from the same compilation. Select a pack from a trusted producer.
An exact hit uses the compiled CUB implementation from that pack. The GPU
target, host operating system, generated source, layout queries, binary
interface and code-generation options must match. The device linker must
have the same major version as the producing NVRTC and at least its minor
version.

On Linux, CuTe links the CUB LTO-IR with its bundled CUDA toolchain
(``cutlass.CUDA_VERSION``). On Windows, a complete CUDA Toolkit supplies
the same nvJitLink DLL for pack hits and later JIT compilation. The package
loads only the linker in the calling process on a pack hit. If CUDA
Pathfinder already selected a different DLL, the package rejects the hit.
Start a new process with the intended toolkit selected. If the toolkit
probe times out or cannot start, the next lookup retries the probe.

If you deploy without CUDA headers or NVRTC, CUDA Pathfinder locates the
standalone nvJitLink DLL. In that case the pack must cover every
specialization.

In Python, wrap the call that traces the kernel.

.. code-block:: python

   from cuda.coop.cutlass import aot

   with aot.capture("providers"):
       compile_my_kernel()

   with aot.use("providers", mode="required"):
       compile_my_kernel()

Python capture and selection apply to the current context. To include a
worker thread in a capture, submit its compilation with
``contextvars.copy_context().run`` and join the worker before leaving
``aot.capture``. Capture each process's workload separately, using a distinct
pack destination.
For deployment, ``cuda-coop-aot run`` also passes the selected pack to worker
threads and child processes through the environment. Set CuTe configuration
variables before starting the CLI.

An exact hit writes verified bytes to the local disk cache for the final
link. CuTe still compiles and links the enclosing kernel. In ``required``
mode CuTe reports missing or incompatible CUB code as a
``DSLRuntimeError`` whose ``__cause__`` is ``aot.PackMissError``. In ``auto``
mode a miss uses the ordinary cache and JIT compiler. Auto mode also tries
that path if the cache filesystem is full, over quota or read-only. Auto
mode logs the storage error as a warning. On a read-only filesystem, the
process can reuse an artifact it has already validated. Other lookups
need a writable lock file. Required mode reports the storage error and
stops. Use ``off`` to suspend pack selection inside an enclosing
``aot.use`` context.
Opening a corrupt pack with ``aot.use`` or ``aot.inspect`` raises
``aot.PackIntegrityError`` directly. When CuTe first opens an
environment-selected pack during tracing, it reports that error as the
cause of ``DSLRuntimeError``.

Walkthrough and test settings
-----------------------------

``CUDA_COOP_CUTLASS_EXAMPLE_PRINT_IR``
   Prints finalized MLIR in the :doc:`cutlass_integration_example` when set
   to a nonempty value.

``CUDA_COOP_CUTLASS_EXAMPLE_ARTIFACT_DIR``
   Selects an existing parent directory for that example's temporary LTO-IR
   directory. It defaults to the system temporary directory. The example
   reads this setting at startup, removes its temporary directory on exit, and
   skips the package's persistent cache.

``CUDA_COOP_CUTLASS_RUN_RACECHECK``
   Set to ``1`` to run the optional Run Length Decode sanitizer test.

CUDA Toolkit settings
---------------------

These variables belong to the CUDA toolchain and retain its standard names.

``CUDA_PATH``
   Supplies ``<value>/include`` as a CUDA header candidate if
   ``cuda-pathfinder`` does not resolve one.

``CUDA_HOME``
   Supplies ``<value>/include`` after ``CUDA_PATH`` under the same fallback
   rule.

``CUDA_ROOT``
   Supplies ``<value>/include`` after ``CUDA_HOME`` under the same fallback
   rule.

On Linux and other POSIX systems, ``/usr/local/cuda/include`` is tried last.
Windows uses ``cuda-pathfinder`` or the configured toolkit roots above; it
does not try the Unix fallback. If no valid CUDA include directory is found,
compilation reports a header-resolution error.

Build-time CMake variables
----------------------------

``CUDA_COOP_CUTLASS_INSTALL_HEADER_BUNDLE``
   Defaults to ``ON``. Installs the private CCCL header and CMake-package
   bundle into the wheel. Source distributions always include the bundle
   inputs and their source revision.

``CUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE``
   Defaults to ``OFF``. Allows a Git-worktree bundle when selected inputs are
   modified or Git cannot verify them, and records its source revision as
   ``unknown``. Git cannot verify the contents behind tracked symbolic links
   or inputs marked ``assume-unchanged`` or ``skip-worktree``.

``CUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION``
   Defaults to empty. In a Git checkout, an explicit value must match the
   full ``HEAD`` commit. For source archives, it supplies the revision token
   to record. Allowing a dirty or unverifiable checkout records ``unknown``.

Compilation and headers
-----------------------

``cuda-coop-cutlass`` compiles CUB device code against its configured CCCL
root, the active source checkout during in-tree development, or its installed
header bundle, in that order. The CUDA Toolkit's copy of CUB is ignored. CUDA
headers and compiler/linker libraries must resolve to a compatible toolkit.
NVRTC and nvJitLink are loaded from the CUDA installation that holds the
selected CUDA headers. NVRTC must report the same version as those headers,
and nvJitLink the same major version and a minor version at least as new.
A mismatch raises an error before any CUB code is compiled.
On Windows, the device linker also requires nvJitLink 13.5 or later in the
CUDA 13 series to link the kernel LTO-IR emitted by CuTe DSL.

Windows JIT compilation uses the installed CUDA toolkit and Python environment.
Pathfinder locates a DLL by loading it in a helper process running under the
current account. The compiler process checks the reported path against the
toolkit selected by the headers before loading that DLL itself. See
:ref:`coop-cutlass-aot-packs` for deployment without the toolkit.

Keep headers and the toolkit installation unchanged while compilation is in
progress. Recompile kernels after changing those inputs. Follow the
compilation path in the :doc:`Developer Guide <developer_guide>`.
