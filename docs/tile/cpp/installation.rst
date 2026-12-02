.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Installation
============

The C++ frontend consists of ``<cuda/coop/tile.cuh>`` and the shared
``cuda_coop_tile.tilelib`` provider. Build and install them with CMake;
a Python package installation is not required.

Build inputs
------------

Use CMake 3.25.2 or newer for C++ consumer and test builds. Building the
provider or Python package requires CMake 3.21 or newer.

Use CUDA 13.5 with Tile/SIMT interoperation support and the separately supplied
Tile/SIMT interoperation SDK headers and sources. Build ``cuda-tile-translate``
from the public `CUDA Tile v13.5.0 release
<https://github.com/NVIDIA/cuda-tile/releases/tag/v13.5.0>`_ matching CUDA 13.5;
the declaration build requires TileIR bytecode version 13.5.
Keep these inputs outside this checkout.
See :doc:`/tile/development` for the native source and declaration build.

Relative SDK and translator paths are resolved against the CMake build
directory first, then against the directory where CMake was invoked.
CMake caches the absolute path for an explicit ``-D`` setting until you change
it or remove it with ``-U``. For each input without a cache setting, CMake
reads the corresponding environment variable on each configure. Use absolute
paths in the environment so automatic reconfiguration from the build directory
finds the same inputs.

From the repository root:

.. code-block:: bash

   cmake -S tile -B build/tile -G Ninja \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=/path/to/tile-install \
       -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 \
       -DCUDA_COOP_TILE_SDK_ROOT=/path/to/tile-sdk \
       -DCUDA_COOP_TILE_INTERFACE_TRANSLATOR=/path/to/cuda-tile-translate
   cmake --build build/tile --target cuda_coop_tile_library
   cmake --install build/tile

The SDK inputs are required for building the provider, not for compiling an
application against the installed headers and TileLib. Keep the installed
provider and consumer compiler compatible.

Consume the installation
------------------------

The :doc:`C++ guide <index>` includes a complete CMake consumer. Pass the installation
prefix through ``CMAKE_PREFIX_PATH`` and select CUDA 13.5's ``nvcc`` explicitly.
The package exports ``cuda-coop-tile::tile`` and
``cuda_coop_tile_link(target)``. The helper supplies include paths and Tile
compiler flags and tracks the TileLib as a compilation dependency.

On Linux, select the CUDA 13.5 toolkit in the shell where you build the
application. If ``CUDA_COOP_TILE_CUDA_ROOT``, ``CUDA_HOME``, ``CUDA_PATH``,
or ``CUDA_TOOLKIT_PATH`` names a different toolkit, unset it in that shell.
The compiler uses ``tileiras`` from the toolkit and loads its ``libnvrtc``
library when compiling the Tile kernel.

.. code-block:: bash

   export CUDA_ROOT=/usr/local/cuda-13.5
   export PATH="$CUDA_ROOT/bin:$PATH"
   export LD_LIBRARY_PATH="$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

.. _tile-windows-toolkit-setup:

On Windows, add the toolkit's native DLL directory to ``PATH`` before starting
the build. TileIRAS needs this directory to load the provider's NVRTC dependency
and its builtins. For a CUDA 13.5 x64 toolkit, use the same PowerShell session
for setup and compilation:

.. code-block:: powershell

   $env:CUDA_ROOT = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
   $env:CUDA_HOME = $env:CUDA_ROOT
   $env:CUDA_PATH = $env:CUDA_ROOT
   $env:CUDA_TOOLKIT_PATH = $env:CUDA_ROOT
   $cudaDllDir = Join-Path $env:CUDA_ROOT 'bin\x64'
   $env:PATH = "$cudaDllDir;$env:CUDA_ROOT\bin;$env:PATH"
   & "$env:CUDA_ROOT\bin\nvcc.exe" --version

For native Windows ARM64, use ``bin\arm64`` instead of ``bin\x64``. Keep any
``CUDA_COOP_TILE_CUDA_ROOT`` override aligned with this selection. Pass the
same ``nvcc.exe`` path as ``CMAKE_CUDA_COMPILER`` when configuring the consumer
build; selecting a compiler in CMake does not configure its DLL search path.
This setup also applies before building the provider from source.

In the compiler process, the native provider accepts a compiler-created
toolkit mirror when it refers to the same CUDA include directories and loaded
NVRTC file. Roots selecting different headers or runtime libraries are rejected.

The Python distribution also bundles the C++ headers, TileLib, and CMake
package. Applications using that distribution can locate its CMake package
through the optional
:doc:`Python host helpers </tile/python/host_api>`.

``CUDA_COOP_TILE_LIBRARY_PATH`` can select an exact replacement TileLib.
The selected file must match the frontend declarations and compiler ABI.
See :doc:`/tile/interop` for artifact identity and rebuild behavior.

The provider uses its installed CCCL header bundle by default. To override the
headers used for its generated CUB implementations, prefer
``CUDA_COOP_CCCL_ROOT``. Its header resolver uses the first nonempty environment
variable among ``CUDA_COOP_CCCL_ROOT``, ``CCCL_ROOT``, and ``CCCL_DIR``. Each
must name a complete CCCL source checkout or a complete header bundle with
``cub``, ``thrust``, and ``cuda`` directories, directly or under ``include``.
The provider checks the root markers and reports any missing CCCL header that
the selected implementation includes directly. If the toolkit include directory
also contains CCCL, NVRTC can read a missing transitive dependency from that
directory when an explicit checkout or bundle is incomplete.

For a conventional CMake installation, ``CCCL_DIR`` can also name
``<prefix>/lib/cmake/cccl`` (or its ``lib64`` or ``share`` equivalent).
The provider finds the matching headers under that prefix. The CMake target
supplies the C++ frontend's include paths separately.

For a top-level CCCL installation, choose a prefix whose include directory
is separate from the CUDA Toolkit headers. The provider looks for
``cuda_runtime.h`` and NVRTC in the selected toolkit. If a system prefix
already mixes toolkit and CCCL headers, set ``CUDA_COOP_CCCL_ROOT`` to a
separate CCCL checkout or header bundle.
