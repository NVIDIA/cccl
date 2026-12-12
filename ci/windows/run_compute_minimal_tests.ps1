<#
.SYNOPSIS
    Test payload: the numba-free (minimal extra) cuda.compute suite.
.DESCRIPTION
    Invoked by ci/windows/test_cuda_compute_minimal_python.ps1, which has already put the
    cuda_cccl wheel in wheelhouse/. This normally runs in the minimal container;
    see "Testing Python in a minimal container" in
    docs/infrastructure/ci/references/ci_scripts.rst.

    build_common.psm1 must NOT be imported here: it resolves cl.exe at import
    time, which by design does not exist in the minimal image.
#>
Param(
    [Parameter(Mandatory = $true)]
    [Alias("py-version")]
    [ValidatePattern("^\d+\.\d+t?$")]
    [string]$PyVersion,

    [Alias("ctk-mode")]
    [string]$CtkMode = ""
)

$ErrorActionPreference = "Stop"

Import-Module "$PSScriptRoot/build_common_python.psm1"

Assert-MinimalEnvironment

$python = Get-Python -Version $PyVersion
$cudaMajor = Get-CudaMajor
$ctkFlavor = Get-CtkExtraFlavor $CtkMode
Set-CtkPin $CtkMode

$repoRoot = Get-RepoRoot
$wheelPath = Get-OnePathMatch -Path (Join-Path $repoRoot 'wheelhouse') -Pattern '^cuda_cccl-.*\.whl' -File
if ($env:RUNNER_ARCH -eq 'ARM64') {
    Invoke-Checked { & $python "$PSScriptRoot/verify_cuda_cccl_wheel_win_arm64.py" $wheelPath } "Wheel does not match the Windows ARM64 test interpreter"
}

# Install cuda_cccl with the minimal CUDA extra. This intentionally avoids the
# full cu* extras because those pull in numba/numba-cuda.
Invoke-Checked { & $python -m pip install -U pip pytest pytest-xdist } "Failed to install pytest / pytest-xdist"
Invoke-Checked { & $python -m pip install "$wheelPath[minimal-$ctkFlavor$cudaMajor]" } "Failed to install cuda_cccl minimal extra"
Invoke-Checked { & $python -m pip check } "Installed Python dependencies are inconsistent"

Push-Location (Join-Path $repoRoot "python/cuda_cccl/tests")
try {
    Invoke-Checked { & $python -m pytest -n 6 -v compute/test_no_numba.py compute/test_raw_op.py } "minimal-extra tests failed"

    if (Test-FreeThreadedPython $python) {
        # Fail fast if the interpreter is not actually GIL-free (wrong build /
        # PYTHON_GIL=1). The stress tests below check this themselves, but the
        # pytest-run-parallel sweep does NOT catch a GIL that is enabled from the
        # start -- it would run threads GIL-serialized and pass vacuously. (A GIL
        # *re-enabled mid-run* by a non-free-threaded import IS caught by the
        # plugin, which is why we do not pass --ignore-gil-enabled.) One check up
        # front covers both and gives one clear failure instead of one per test.
        Invoke-Checked { & $python -c "import sys; assert not sys._is_gil_enabled(), 'GIL is enabled; free-threading tests have no signal'" } "interpreter is not GIL-free; free-threading tests have no signal"

        # Select only tests that support the minimal extra, so pytest does not
        # collect tests needing a JIT backend the minimal extras do not install.
        # These tests provide their own worker threads, so keep pytest in a single
        # process. The serialization node-ids are module-skipped on the v2
        # backend today and will start running there automatically once v2 gains
        # serialization support.
        Invoke-Checked {
            & $python -m pytest -n 0 -v `
                compute/test_free_threading_stress.py `
                compute/test_multi_cc_serialization.py::test_aot_build_result_load_failure_is_shared_and_retryable `
                compute/test_multi_cc_serialization.py::test_aot_serialization_waits_for_canonical_first_load
        } "free-threading stress / serialization tests failed"

        # Broad thread-safety sweep (pytest-run-parallel): re-run the numba-free
        # functional suite with each test executed concurrently across threads
        # (barrier-synchronized start), stressing the process-wide build cache,
        # single-flight coordination, and the Cython bindings from many threads at
        # once. Complements test_free_threading_stress.py above, which targets
        # specific shared-object scenarios by hand. -n 0 so the threads share one
        # interpreter.
        #
        # --parallel-threads=2 matches CuPy's free-threading CI (the closest GPU
        # precedent); a small fixed count bounds GPU-memory pressure from
        # concurrent kernels and stays reproducible across runners, unlike =auto
        # (the runner's logical-core count).
        #
        # pytest-run-parallel is only used by this sweep, so install it on the
        # free-threaded path rather than for every minimal (e.g. GIL-enabled
        # 3.14) run.
        Invoke-Checked { & $python -m pip install pytest-run-parallel } "Failed to install pytest-run-parallel"

        # The swept files are the ones marked no_numba module-wide, i.e. everything
        # the minimal extras can run.
        Invoke-Checked { & $python -m pytest -n 0 -v --parallel-threads=2 compute/test_no_numba.py compute/test_raw_op.py } "parallel-threads sweep failed"
    }
}
finally { Pop-Location }
