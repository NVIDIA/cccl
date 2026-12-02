.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-cpp-installation:

Installation
============

The C++ interface is one header, ``<cuda/coop/tile.cuh>``, and the TileLib,
the file ``cuda_coop_tile.tilelib`` that holds the primitives. CMake builds
and installs both from the CCCL source tree. No Python package is needed.

.. _tile-cpp-requirements:

Requirements
------------

* A CUDA 13.5 toolkit.
* CMake 3.21 or later to build and install, and CMake 3.25.2 or later for a
  project that builds against the installation.
* A C and a C++ compiler, and Ninja for the commands on this page.
* The Tile/SIMT interoperation SDK, which is supplied separately.
* ``cuda-tile-translate``, built from the public `CUDA Tile v13.5.0 release
  <https://github.com/NVIDIA/cuda-tile/releases/tag/v13.5.0>`_.

Keep the SDK and ``cuda-tile-translate`` outside the CCCL checkout. A project
that builds against the installation needs neither.

Build and install
-----------------

On Windows, do the :ref:`Windows toolkit setup <tile-windows-toolkit-setup>`
first. Then, from the root of the CCCL repository:

.. code-block:: bash

   cmake -S tile -B build/tile -G Ninja \
       -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=/path/to/tile-install \
       -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 \
       -DCUDA_COOP_TILE_SDK_ROOT=/path/to/tile-sdk \
       -DCUDA_COOP_TILE_INTERFACE_TRANSLATOR=/path/to/cuda-tile-translate
   cmake --build build/tile --target cuda_coop_tile_library
   cmake --install build/tile

The SDK and the translator can also be named in the environment.
:ref:`Configuration <tile-configuration-cmake>` lists every variable of the
build and how a relative path is resolved.

Select the toolkit
------------------

On Linux, select the CUDA 13.5 toolkit in the shell where you build your
application:

.. code-block:: bash

   export CUDA_ROOT=/usr/local/cuda-13.5
   export PATH="$CUDA_ROOT/bin:$PATH"
   export LD_LIBRARY_PATH="$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

``CUDA_ROOT`` names the toolkit. ``PATH`` puts its ``nvcc`` and its Tile
compiler, ``tileiras``, first, and ``LD_LIBRARY_PATH`` lets ``tileiras`` load
the toolkit's NVRTC library. If ``CUDA_COOP_TILE_CUDA_ROOT``, ``CUDA_HOME``,
``CUDA_PATH`` or ``CUDA_TOOLKIT_PATH`` names another toolkit, unset it in
that shell. :ref:`Configuration <tile-configuration-toolkit>` explains the
five variables and what happens when they name different toolkits.

.. _tile-windows-toolkit-setup:

On Windows, add the directory of the toolkit's DLLs to ``PATH`` before each
build, of the TileLib and of your application. The compiler loads NVRTC and
its builtins from there. For an x64 toolkit, in the PowerShell session that
runs the build:

.. code-block:: powershell

   $env:CUDA_ROOT = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
   $env:CUDA_HOME = $env:CUDA_ROOT
   $env:CUDA_PATH = $env:CUDA_ROOT
   $env:CUDA_TOOLKIT_PATH = $env:CUDA_ROOT
   $cudaDllDir = Join-Path $env:CUDA_ROOT 'bin\x64'
   $env:PATH = "$cudaDllDir;$env:CUDA_ROOT\bin;$env:PATH"
   & "$env:CUDA_ROOT\bin\nvcc.exe" --version

* On Windows ARM64, use ``bin\arm64`` in place of ``bin\x64``.
* If ``CUDA_COOP_TILE_CUDA_ROOT`` is set, it must name the same toolkit.
* Pass the same ``nvcc.exe`` as ``CMAKE_CUDA_COMPILER`` when you configure
  your project. That choice does not add the DLL directory to ``PATH``, so
  the block above is still needed.

Build against the installation
------------------------------

The :ref:`C++ guide <tile-cpp-guide>` builds and runs a first program
against the installation, which is also the check that the installation
works.

The package defines the target ``cuda-coop-tile::tile`` and the function
``cuda_coop_tile_link(target)``, which the guide's CMake project calls. Call
it on every target that compiles a Tile kernel, after the target has its
CUDA sources. A target that only links ``cuda-coop-tile::tile`` is not
recompiled when the TileLib changes.

The Python wheel holds the same header, TileLib and CMake package.
:func:`cuda.coop.tile.get_cmake_dir` returns the directory to pass as
``cuda-coop-tile_DIR``.

To build against another TileLib or to compile the primitives with other
CCCL headers, set the variables under :ref:`The TileLib
<tile-configuration-tilelib>` and :ref:`The CCCL headers
<tile-configuration-cccl>` on the Configuration page.
