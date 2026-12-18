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
   CUB code, it looks in the selected directory. On a miss, it compiles the
   code and stores it there. CuTe then checks its own kernel cache. Calling
   the function returned by ``cute.compile`` reuses the compiled kernel even
   if the directory has changed.
   The compiled CUB code is reused only for the same generated code, header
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

``CUDA_COOP_CUTLASS_PROVIDER_PCH``
   Selects the headers and precompiled header (PCH) behavior for provider
   compilation. The default, ``auto``, uses the headers needed by each
   provider bundle. Set this to ``common`` to use a shared header prefix
   across operations. The first provider cache miss compiles the broader
   header set. Set this to ``off`` to use per-bundle headers and disable PCH.
   Values are case-insensitive. An empty or whitespace-only value selects
   ``auto``. An unrecognized value raises ``ValueError`` during compilation.

   With either ``auto`` or ``common``, NVRTC 12.8 or later can create a PCH
   on a provider cache miss. Later misses in the same process can reuse it
   when the header prefix, target and compiler options match. Earlier
   NVRTC versions compile the selected headers directly on each miss.
   PCH files are stored in a temporary directory that is removed on normal
   process exit. The process disables PCH for that header set if NVRTC
   compiles the provider but fails to create the PCH, or if compilation
   with PCH fails and a retry without it succeeds.

``CUDA_COOP_CUTLASS_SOURCE_DUMP_DIR``
   Writes generated CUDA source to this directory for compiler diagnostics.
   Files use ``cuda_coop_cutlass_<hash>.cu`` names. Set it before compiling.
   It also writes the source when the compiled CUB cache is hit. Unset or empty
   disables dumping.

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

Windows DLL discovery uses the installed CUDA toolkit and Python environment.
Pathfinder locates a DLL by loading it in a helper process running under the
current account. The compiler process checks the reported path against the
toolkit selected by the headers before loading that DLL itself.

Keep headers and the toolkit installation unchanged while compilation is in
progress. Recompile kernels after changing those inputs. Follow the
compilation path in the :doc:`Developer Guide <developer_guide>`.
