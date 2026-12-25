.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-configuration:

Configuration
=============

``cuda.coop.tile`` takes its settings from environment variables and, in a
build, from CMake variables. The one that everyone sets is the toolkit:

.. code-block:: bash

   export CUDA_ROOT=/usr/local/cuda-13.5
   export PATH="$CUDA_ROOT/bin:$PATH"
   export LD_LIBRARY_PATH="$CUDA_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

The environment variables are read each time a kernel that calls a primitive
is compiled. Python compiles a kernel when the kernel is launched. Set the
variables before starting Python or the build. Importing the package reads
none of them. The toolkit variables, the CCCL header variables and
``CUDA_COOP_TILE_LIBRARY_PATH`` are also read by each call of
:func:`~cuda.coop.tile.get_cpp_config`.

.. _tile-configuration-toolkit:

The CUDA toolkit
----------------

.. envvar:: CUDA_COOP_TILE_CUDA_ROOT
            CUDA_HOME
            CUDA_ROOT
            CUDA_PATH
            CUDA_TOOLKIT_PATH

   The directory of the CUDA 13.5 toolkit. ``cuda_runtime.h`` is read from
   its ``include`` directory, and the NVRTC library that the Tile compiler,
   ``tileiras``, loads must be the one in this toolkit. The system's loader
   finds NVRTC through ``LD_LIBRARY_PATH`` on Linux and ``PATH`` on Windows.

   Every one of the five that is set must name that directory. Python stops
   with an error when two of them differ. So does a C++ build, unless both
   directories lead to the same ``include`` directories and the same NVRTC
   file, as a toolkit and a directory of links to it do.

   Default: with none set, NVRTC is checked only for its release, 13.5, and
   ``cuda_runtime.h`` is searched for in this order:

   1. In Python, the toolkit that ``cuda.pathfinder`` finds or, when it
      finds none, ``/usr/local/cuda`` on Linux.
   2. The toolkit that holds the loaded NVRTC library.
   3. The toolkit that holds the ``nvcc`` named by ``CUDACXX``.
   4. ``/usr/local/cuda`` on Linux.

In Python, cuTile 1.8.0 looks for ``tileiras`` in this order:

1. the NVIDIA compiler packages installed with ``pip``,
2. ``PATH``,
3. ``CUDA_HOME`` (on Windows, ``CUDA_PATH`` before it),
4. the default toolkit locations.

When it takes ``tileiras`` from the first or the last of these, it removes
``CUDA_HOME`` and ``CUDA_PATH`` from the compiler's environment and leaves
``CUDA_ROOT``, so name the toolkit in ``CUDA_ROOT``. Nothing checks which
``tileiras`` was found. Run the :doc:`first program <python/index>` to check
that a kernel compiles and runs.

On Windows, the CUDA 13.5.37 compiler packages from ``pip`` keep nvJitLink
in a directory that ``tileiras`` does not search, and ``PATH`` does not
change that. Use a complete toolkit installation with that release.

.. _tile-configuration-cccl:

The CCCL headers
----------------

.. envvar:: CUDA_COOP_CCCL_ROOT
            CCCL_ROOT
            CCCL_DIR

   The CCCL headers that the primitives are compiled with. The first of the
   three that has a value is used. It names a CCCL checkout, or a directory
   that holds ``cub``, ``thrust`` and ``cuda``, directly or under
   ``include``. ``CCCL_DIR`` can also name the CMake package directory of an
   installed CCCL, ``<prefix>/lib/cmake/cccl`` (or ``lib64`` or ``share`` in
   place of ``lib``). Any other value is an error, and the next variable is
   not tried.

   Default: the headers installed with ``cuda.coop.tile`` or, in a build
   tree, those of the checkout.

Name a complete tree that is separate from the toolkit's headers. A
directory that also holds ``cuda_runtime.h`` is refused. When the tree lacks
a header that a primitive includes, the error lists the directories that
were searched. Only those headers are checked. If one of them includes a
header that the tree lacks, NVRTC takes it from the toolkit's ``include``
directory when the toolkit has CCCL headers there. These variables do not
change the headers of your own C++ sources, which come from the CMake
target.

.. _tile-configuration-tilelib:

The TileLib
-----------

The TileLib is the file ``cuda_coop_tile.tilelib`` that holds the primitives.
Python and C++ kernels are compiled with the same file.

.. envvar:: CUDA_COOP_TILE_LIBRARY_PATH

   The TileLib to use in place of the installed one, for example a rebuilt
   TileLib with an installed package. A path that is missing or names a
   directory is an error, and the installed file is not tried. The installed
   CMake package reads the variable when ``find_package(cuda-coop-tile)``
   runs, so run CMake again after a change. ``nvcc`` never reads it. A
   hand-written ``nvcc`` command line names its TileLib with
   ``-Xtileiras=-l=<file>``.

   Default: ``cuda/coop/tile/_native/cuda_coop_tile.tilelib`` in the Python
   package, and the file in ``CUDA_COOP_TILE_INSTALL_LIBRARY_DIR`` of a
   CMake installation.

   Build the file from the same sources as the package or header that calls
   it. An installation writes ``provider-manifest.json`` beside its TileLib.
   When that file is beside the TileLib you name, its ``cuda_coop_tile_abi``
   must be 2 and its SHA-256 must be that of the TileLib. Python also checks
   the distribution name and the file name it records. Without a manifest
   the TileLib is used unchecked.

.. envvar:: CUDA_COOP_TILE_LIBRARY_VERSION

   A version name for a TileLib with no ``provider-manifest.json`` beside
   it. Python needs one to compile a kernel with such a file and stops with
   an error when the variable is unset or empty. cuTile caches compiled
   kernels by the path of the TileLib and this version, so give it a new
   value each time you rebuild the file or change the CCCL headers it is
   used with. With the old value, a kernel compiled before the change is
   used again. C++ builds do not read the variable.

   Default: none. With a manifest the variable is not read. The version is
   then the manifest's, joined with the SHA-256 of the file, so a rebuilt
   TileLib compiles its kernels again.

.. _tile-configuration-cmake:

CMake variables
---------------

A build of the TileLib reads these:

``CUDA_COOP_TILE_SDK_ROOT``
   An optional directory containing a compatible Tile/SIMT interoperation SDK.
   By default CMake uses ``tile/cpp/tilelib/_vendor`` from the CCCL sources.
   See :ref:`the developer guide <tile-development-build>` for prerelease status and licensing.

``CUDA_COOP_TILE_INTERFACE_TRANSLATOR``
   The ``cuda-tile-translate`` executable. Default: ``cuda-tile-translate``
   from an explicit or active virtual environment's Python scripts directory,
   or ``PATH``.

``CUDAToolkit_ROOT``
   CMake's own variable for the toolkit to build with, which must be CUDA
   13.5. The build runs the ``tileiras`` in that toolkit's ``bin`` directory.
   ``CUDA_COOP_TILE_CUDA_ROOT`` names the toolkit when set, and must agree
   with ``CUDAToolkit_ROOT`` and, when CUDA compilation is enabled, with
   ``CMAKE_CUDA_COMPILER`` and ``CUDACXX``. When CUDA compilation is enabled
   and ``CUDAToolkit_ROOT`` and ``CUDA_COOP_TILE_CUDA_ROOT`` are unset, a
   CUDA 13.5 toolkit holding ``CMAKE_CUDA_COMPILER`` or ``CUDACXX`` is used
   first, and the enabled CUDA compiler must belong to the selected toolkit.
   Otherwise CMake uses the first of ``CUDA_ROOT``, ``CUDA_HOME``,
   ``CUDA_PATH``, ``CUDA_TOOLKIT_PATH``, ``CMAKE_CUDA_COMPILER``, ``CUDACXX``,
   ``nvcc`` on ``PATH``, ``CUDA_PATH_V13_5``, and the standard CUDA 13.5
   install locations that holds CUDA 13.5.

``CUDA_COOP_TILE_INSTALL_INCLUDE_DIR``
   Where the headers are installed, under the install prefix. Default:
   ``${CMAKE_INSTALL_INCLUDEDIR}``.

``CUDA_COOP_TILE_INSTALL_LIBRARY_DIR``
   The same for the TileLib. Default:
   ``${CMAKE_INSTALL_LIBDIR}/cuda-coop-tile``.

``CUDA_COOP_TILE_INSTALL_CMAKE_DIR``
   The same for the CMake package. Default:
   ``${CMAKE_INSTALL_LIBDIR}/cmake/cuda-coop-tile``.

``CUDA_COOP_TILE_BUILD_TESTS``
   ``ON`` also builds the C++ runtime tests, which need CMake 3.25.2.
   Default: ``OFF``.

``CCCL_ENABLE_TILE_COOP``
   ``ON`` adds the TileLib to a build of the whole CCCL repository. Default:
   ``OFF``. Install to a prefix whose ``include`` directory is separate from
   the toolkit's.

Keep the SDK override and the translator outside the CCCL and Tile source trees.
Set either path with ``-D`` or an environment variable of the same name.
CMake keeps a ``-D`` value in its cache as an absolute path until you change it or
remove it with ``-U``, and reads the environment again at every configure. A
relative path is looked up in the build directory first, then in the
directory where ``cmake`` was run, so use absolute paths in the environment.

A project that builds against the installation passes the install prefix as
``CMAKE_PREFIX_PATH`` and the toolkit's ``nvcc`` as ``CMAKE_CUDA_COMPILER``,
as the :ref:`C++ guide <tile-cpp-guide>` does.

.. _tile-configuration-tracing:

Tracing a compilation
---------------------

A trace lists what the compiler did for each primitive call of a kernel:

.. code-block:: bash

   export CUDA_COOP_TILE_PROVIDER_TRACE_FILE=/path/to/trace.log
   export CUDA_TILE_CACHE_DIR=off
   python reproducer.py

.. envvar:: CUDA_COOP_TILE_PROVIDER_TRACE_FILE

   A file that the trace lines are appended to. Default: no file. A file
   that cannot be opened is skipped without an error.

.. envvar:: CUDA_COOP_TILE_PROVIDER_TRACE

   Prints the trace lines on the compiler's standard error, which a build
   with ``nvcc`` shows. cuTile shows the compiler's output only when a
   compile fails, so in Python use the file. Any value except ``0``,
   ``false`` and ``False`` turns the trace on, the empty value and the word
   ``off`` included. Default: unset, and nothing is printed.

``CUDA_TILE_CACHE_DIR=off`` turns off cuTile's cache of compiled kernels. A
kernel that comes from that cache is not compiled again and leaves no trace.
Set the variable before starting Python.

Each line starts with ``[coop_linkage_provider][trace]`` and holds
``name=value`` fields. With a toolkit variable set, the first line names the
toolkit (``toolkit=``) and the NVRTC library in use (``nvrtc=``).

A ``discovery candidate=`` line follows for each way a call can be compiled.
Its ``threads=`` and ``ipt=`` fields give the :ref:`thread count
<tile-concepts-workers>` that the candidate is built for and the number of
values each thread holds. A scan of 1024 values has six, from 32 threads to
1024. The first and the last, with ``...`` in place of the other fields:

.. code-block:: text

   [coop_linkage_provider][trace] discovery candidate=0 ... threads=32 ipt=32 ...
   [coop_linkage_provider][trace] discovery candidate=5 ... threads=1024 ipt=1 ...

A line with ``status=unsupported`` gives the reason a call cannot be compiled
as written. ``resource_estimate`` gives the bytes of scratch space that the
chosen candidate needs (``static_smem=``), and ``nvrtc_compile`` marks its
compilation by NVRTC.

.. _tile-configuration-bug-report:

What a bug report needs
-----------------------

* The kernel, the code that launches it and its input data, cut down to a
  program that shows the problem.
* The shape and element type of every tile, and the kernel's worker hint if
  it has one.
* The versions of ``cuda-coop-tile``, ``cuda-tile`` and
  ``cuda-tile-preview``, which the :ref:`installation check
  <tile-python-installation-check>` prints. For C++, the output of
  ``nvcc --version``.
* The ``provider-manifest.json`` beside the TileLib, which records the
  version and the SHA-256 of the file.
* The whole error message.
* The trace file of a run with the cache off, as above.
* Whether the kernel failed to compile, failed when it ran, or ran and gave
  a wrong result.

The :doc:`developer guide <development>` lists the variables that exist
for work on the package itself.
