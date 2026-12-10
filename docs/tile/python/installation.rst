.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-python-installation:

Installation
============

``cuda-coop-tile`` is a wheel that you build from the CCCL source tree. It
holds the Python package, the C++ header and CMake package, and the TileLib,
the file ``cuda_coop_tile.tilelib`` that holds the primitives.

Requirements
------------

* Python 3.11 through 3.15.
* A CUDA 13.5 toolkit.
* cuTile, as the packages ``cuda-tile`` 1.8.0 and ``cuda-tile-preview``
  1.8.0. ``pip`` installs both with the wheel. If you build them from
  source, use the 1.8.0 revision of both.
* To build the wheel: CMake 3.21 or later, a C and a C++ compiler, and
  ``cuda-tile-translate``. The source distribution includes the Tile/SIMT
  interoperation sources. The :ref:`C++ installation page <tile-cpp-requirements>`
  links to the release that supplies the translator.
* To run the examples: PyTorch, built for the same CUDA environment. The
  examples use it for arrays on the GPU and for the stream of a launch.
  ``cuda.coop.tile`` itself does not need it.

Build and install the wheel
---------------------------

From the root of the CCCL repository on Linux:

.. code-block:: bash

   python -m pip wheel --no-deps ./python/cuda_coop_tile -w dist \
       -Ccmake.define.CUDA_COOP_TILE_INTERFACE_TRANSLATOR=/path/to/cuda-tile-translate \
       -Ccmake.define.CUDAToolkit_ROOT=/usr/local/cuda-13.5
   python -m pip install dist/cuda_coop_tile-*.whl
   python -m pip check

On Windows, run the :ref:`Windows toolkit setup <tile-windows-toolkit-setup>`
and build from the repository root in PowerShell:

.. code-block:: powershell

   python -m pip wheel --no-deps .\python\cuda_coop_tile -w dist `
       "-Ccmake.define.CUDA_COOP_TILE_INTERFACE_TRANSLATOR=C:\path\to\cuda-tile-translate.exe" `
       "-Ccmake.define.CUDAToolkit_ROOT=$env:CUDA_ROOT"
   $wheel = Get-Item .\dist\cuda_coop_tile-*.whl
   python -m pip install $wheel.FullName
   python -m pip check

:ref:`Configuration <tile-configuration-cmake>` describes these settings
and the optional SDK override.

Select the toolkit
------------------

Select the CUDA 13.5 toolkit before starting Python. On Linux:

.. code-block:: bash

   export CUDA_ROOT=/usr/local/cuda-13.5
   export CUDA_HOME="$CUDA_ROOT" CUDA_PATH="$CUDA_ROOT" CUDA_TOOLKIT_PATH="$CUDA_ROOT"
   export PATH="$CUDA_ROOT/bin:$PATH"
   export LD_LIBRARY_PATH="$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

The block names the toolkit whose headers a kernel is compiled with, puts
its Tile compiler, ``tileiras``, on ``PATH`` and lets the loader find its
NVRTC library. Keep the ``CUDA_ROOT`` line, because cuTile can remove
``CUDA_HOME`` and ``CUDA_PATH`` from the environment of the compiler it
starts. On Windows, the PowerShell session that starts Python needs the
:ref:`Windows toolkit setup <tile-windows-toolkit-setup>` as well. The
compiler is a separate process and inherits that session's ``PATH``.

:ref:`Configuration <tile-configuration-toolkit>` explains each variable,
how cuTile picks ``tileiras``, what happens when the variables name
different toolkits, and a Windows limit of the CUDA 13.5.37 compiler
packages from ``pip``.

.. _tile-python-installation-check:

Check the installation
----------------------

Run this outside the CCCL checkout:

.. code-block:: python

   from importlib.metadata import version

   import cuda.coop.tile as coop

   for distribution in ("cuda-coop-tile", "cuda-tile", "cuda-tile-preview"):
       print(distribution, version(distribution))
   print("Tile module:", coop.__file__)
   print("C++ include directory:", coop.get_cpp_include_path())
   print("TileLib:", coop.get_cpp_tile_library_path())
   print("CMake package:", coop.get_cmake_dir())

It prints the three versions and where the installed files are. With an
installed wheel the four paths are in one package directory,
``cuda/coop/tile`` under ``site-packages``. An editable install or
``PYTHONPATH`` can make Python import the package from a source tree, and
the ``Tile module`` line then names that tree.

The script compiles nothing. To test the compiler as well, run the
:doc:`first program <index>`.

To use a TileLib or CCCL headers other than the installed ones, set the
variables under :ref:`The TileLib <tile-configuration-tilelib>` and
:ref:`The CCCL headers <tile-configuration-cccl>` on the Configuration page.
