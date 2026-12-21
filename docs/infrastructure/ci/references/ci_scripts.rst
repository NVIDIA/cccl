.. _infra-ci-scripts:

CI scripts
==========

The ``ci/`` directory holds the build, test, benchmark, and utility scripts that CI jobs
invoke. The same scripts reproduce a CI environment locally — a failing job's log prints the
exact script and arguments it ran. Scripts are organized by role:

- ``ci/`` root — per-project build and test entry points.
- ``ci/util/`` — shared utilities, plus the artifact and workflow plumbing jobs use to pass data.
- ``ci/bench/`` — benchmark drivers.
- ``ci/windows/`` — PowerShell equivalents of the per-project scripts for Windows runners.

Per-project build and test scripts
----------------------------------

Each project has a pair of scripts following a fixed naming convention:
``ci/build_<project>.sh`` configures and builds it, ``ci/test_<project>.sh`` builds and runs
its tests. Both source ``ci/build_common.sh`` for argument parsing and CMake setup, so every
project shares one flag interface. Building tests needs no GPU; running them (usually) does.

Specialized build scripts cover configurations that fall outside the per-project pattern —
stdpar, clang-tidy, Python wheels, NVRTC, and codegen verification among them. They live
beside the per-project scripts in ``ci/`` and source the same common setup.

The flags come from ``ci/build_common.sh``: the host and CUDA compilers (``-cxx``, ``-cuda``),
the C++ standard (``-std``), target architectures (``-arch``), forwarded CMake options
(``-cmake-options``), and ``-configure`` to stop after configuration.
``PARALLEL_LEVEL`` controls build parallelism. Run a script with ``-h`` for the authoritative
flag list and current defaults.

When run locally, the test scripts will invoke the build script to ensure that the targets are
available. In CI, they may download GHA artifacts instead.

::

    ./ci/test_cub.sh  -cxx g++ -std 17 -arch "70;80;90"

For fast local iteration on a single target rather than a whole project, see
:doc:`/cccl/development/build_and_bisect_tools`.

Running clang-tidy by subproject
--------------------------------

``ci/build_tidy.sh`` accepts ``-group`` to select one part of the existing
``all-tidy`` configuration:

.. list-table::
   :header-rows: 1

   * - Group
     - Coverage
   * - ``cub``
     - CUB
   * - ``thrust``
     - Thrust
   * - ``rest``
     - All projects except CUB and Thrust; combines the four groups below
   * - ``libcudacxx``
     - libcu++
   * - ``cudax``
     - CUDA Experimental
   * - ``c``
     - C libraries, including C STF
   * - ``other``
     - Remaining projects, including shared examples and CUDA smoke tests

CI runs three independent jobs: ``cub``, ``thrust``, and ``rest``. The smaller
groups remain available for local measurements and focused analysis.

Omitting ``-group`` (or using ``-group all``) retains the whole-repository run.
Each group configures the same projects and compilation database as the full run,
builds and tests the clang-tidy plugins, then analyzes only its assigned sources.
Groups follow the CMake project that first registers each source, including
generated sources. New CMake projects default to ``other`` and are included in
``rest``. Together the three CI groups retain the sources analyzed by ``cccl.tidy``; they do not add lint coverage for
sources that were not registered with clang-tidy previously.

Inside a devcontainer with the tidy extension, use the same standard, architecture,
and build parallelism when measuring the full run and individual groups::

    CCCL_BUILD_INFIX=tidy-all PARALLEL_LEVEL=16 ./ci/build_tidy.sh -std 17 -arch 75-real
    CCCL_BUILD_INFIX=tidy-cub PARALLEL_LEVEL=16 ./ci/build_tidy.sh -group cub -std 17 -arch 75-real
    CCCL_BUILD_INFIX=tidy-thrust PARALLEL_LEVEL=16 ./ci/build_tidy.sh -group thrust -std 17 -arch 75-real
    CCCL_BUILD_INFIX=tidy-rest PARALLEL_LEVEL=16 ./ci/build_tidy.sh -group rest -std 17 -arch 75-real

Separate build directories include each job's setup and plugin-build overhead in
the measurement. Reusing a directory measures a warm run instead. Whenever the
existing ``tidy`` project is selected, CI runs all three jobs; it does not prune
groups based on the changed subproject. With enough runners, the
slowest group determines elapsed time. Total runner time can increase because
configuration and plugin work are repeated.

Testing Python in a minimal container
-------------------------------------

``cuda.compute`` is meant to work with nothing installed beyond its declared pip
dependencies.

The Python test lanes therefore fetch the wheel in the devcontainer (which needs ``gh``)
and then run the test payload in a sibling container holding nothing but Python, launched
through the host's docker daemon -- by ci/util/python/run_in_minimal_container.sh on
Linux and ci/windows/run_in_minimal_container.ps1 on Windows. This is the same
docker-outside-of-docker arrangement the wheel builds already use. An undeclared
dependency fails there instead of passing silently. The same applies to both the v1
(NVRTC) and v2 (HostJIT) backends.

The two platforms differ only where they must. Linux hands the sibling the specific GPUs
the driver reports, since ``--gpus all`` would reach GPUs belonging to other jobs on a
shared runner. Windows exposes GPUs as a whole device class and only under process
isolation, and its image must match the host kernel -- the devcontainer images are
LTSC 2022, so the sibling defaults to ``mcr.microsoft.com/windows/servercore:ltsc2022``.

Windows needs one more thing. ``python:3.14-slim`` still ships glibc and libstdc++,
because every C/C++ Python extension links against them; Server Core ships neither of
the Windows equivalents, since ``msvcp140.dll`` and ``vcruntime140*.dll`` come from the
MSVC redistributable rather than from Windows itself. The cuda-cccl wheel itself does not
depend on the redistributable: ``delvewheel repair`` (the Windows counterpart of the
``auditwheel`` step on Linux) bundles ``msvcp140.dll`` into the wheel, and the
``vcruntime140*.dll`` it also links against are provided by the Python interpreter.
However, the CuPy wheel on PyPI does (`cupy/cupy#10316
<https://github.com/cupy/cupy/issues/10316>`_), so the examples payload installs a
redistributable before running anything. Once CuPy bundles its own runtime, that install
can go too.

``test_headers`` is the one lane here that needs no GPU -- it asserts that headers
shipped in the wheel are on disk and never launches a kernel -- so its entry point sets
``CCCL_MINIMAL_CONTAINER_NO_GPU=1``, which tells the helper not to hand the sibling any
devices.

Each lane is therefore two scripts: an entry point that provisions the wheel and
dispatches (``ci/test_<lane>.sh``, or ``ci/windows/test_<lane>.ps1``), and a payload that
must survive in the minimal image (``ci/util/python/run_<lane>_tests.sh``, or
``ci/windows/run_<lane>.ps1``). Set ``CCCL_MINIMAL_CONTAINER=0`` to run the payload in the
devcontainer instead, which is useful locally and for comparing the two environments.

These lanes deliberately stay in the devcontainer, because they need what it provides:

* ``py_ctk_mode: sysctk`` -- exists specifically to test against a *system-provided* CUDA
  toolkit.
* ``python_tsan`` -- ``LD_PRELOAD``\ s the runner's ``libtsan``, located via ``gcc``.
* ``test_py_stf`` -- ``cuda-stf`` is a separate wheel with its own producer and test
  script, which does not use this path.

Utility scripts: ci/util/
-------------------------

``ci/util/`` collects tooling shared across jobs: a targeted build-and-test runner
(``build_and_test_targets.sh``), automated ``git bisect`` over a build/test command, command
retry, peak-memory monitoring, and a mock job environment (``create_mock_job_env.sh``) that
lets the artifact and workflow scripts run outside GitHub Actions. Run any script with ``-h``
for its options.

Two subdirectories carry the producer/consumer plumbing for two-stage jobs:
``ci/util/artifacts/`` uploads and downloads the files passed between jobs, and
``ci/util/workflow/`` resolves producer/consumer relationships for the current run. Both are
covered at :ref:`infra-ci-artifacts`.

``ci/inspect_changes.py`` reports which projects are dirty between two refs and drives full
versus lite matrix selection; see :ref:`infra-ci-change-detection`.

Benchmark scripts: ci/bench/
----------------------------

``ci/bench/`` holds the benchmark drivers: ``bench.sh`` builds and runs the suite for a
configuration, and the ``compare_*`` scripts build two refs or two paths and diff the results.
The comparison workflow is ``.github/workflows/bench.yml``. PR request syntax lives in
``ci/bench.yaml``; ``ci/bench/README.md`` documents local usage and artifact layout.
