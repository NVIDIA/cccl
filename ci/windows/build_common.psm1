Param(
    [Parameter(Mandatory = $false)]
    [Alias("std")]
    [ValidateNotNullOrEmpty()]
    [ValidateSet(17, 20, 23)]
    [int]$CXX_STANDARD = 17,
    [Parameter(Mandatory = $false)]
    [Alias("arch")]
    [string]$CUDA_ARCH = "",
    [Parameter(Mandatory = $false)]
    [Alias("cmake-options")]
    [string]$CMAKE_OPTIONS = "",
    [Parameter(Mandatory = $false)]
    [Alias("enable-tile")]
    [switch]$ENABLE_TILE = $false
)

$ErrorActionPreference = "Stop"

# Invoke-Checked lives in build_common_python.psm1, which the minimal test
# container can also import; re-exported below.
Import-Module "$PSScriptRoot/build_common_python.psm1"

# We need the full path to cl because otherwise cmake will replace CMAKE_CXX_COMPILER with the full path
# and keep CMAKE_CUDA_HOST_COMPILER at "cl" which breaks our cmake script
$script:HOST_COMPILER  = (Get-Command "cl").source -replace '\\','/'
$script:PARALLEL_LEVEL = $env:NUMBER_OF_PROCESSORS

Write-Host "=== Docker Container Resource Info ==="
Write-Host "Number of Processors: $script:PARALLEL_LEVEL"
Get-WmiObject Win32_OperatingSystem | ForEach-Object {
    Write-Host ("Memory: total={0:N1} GB, free={1:N1} GB" -f ($_.TotalVisibleMemorySize / 1MB), ($_.FreePhysicalMemory / 1MB))
}
Write-Host "======================================"

# Extract the CL version for export to build scripts:
$script:CL_VERSION_STRING = & cl.exe /?
if ($script:CL_VERSION_STRING -match "Version (\d+\.\d+)\.\d+") {
    $CL_VERSION = [version]$matches[1]
    Write-Host "Detected cl.exe version: $CL_VERSION"
}

$script:GLOBAL_CMAKE_OPTIONS = $CMAKE_OPTIONS

# TEMPORARY (nvcc parallelism experiment). `-DCCCL_EXP=J<ninja jobs>T<nvcc threads>[S<split-compile>][C][R<n>]` in the
# cmake options selects the build settings; CMake itself ignores it. Without C the compilers run without sccache.
if ($CMAKE_OPTIONS -match '-DCCCL_EXP=(\S+)') {
    $exp = $matches[1]
    if (-not ($exp -match '^J(\d+)T(\d+)(?:S(\d+))?(C)?(?:R\d+)?$')) {
        throw "Bad CCCL_EXP config: $exp"
    }
    $script:PAR_SAMPLE = $true
    $script:PARALLEL_LEVEL = $matches[1]
    $exp_nvcc_flags = @()
    if ($matches[2] -ne "1") {
        $exp_nvcc_flags += "--threads=$($matches[2])"
    }
    if ($matches[3]) {
        $exp_nvcc_flags += "--split-compile=$($matches[3])"
    }
    # An empty string removes the variable.
    $env:NVCC_APPEND_FLAGS = $exp_nvcc_flags -join ' '
    if (-not $matches[4]) {
        Remove-Item Env:CMAKE_C_COMPILER_LAUNCHER -ErrorAction SilentlyContinue
        Remove-Item Env:CMAKE_CXX_COMPILER_LAUNCHER -ErrorAction SilentlyContinue
        Remove-Item Env:CMAKE_CUDA_COMPILER_LAUNCHER -ErrorAction SilentlyContinue
        $script:GLOBAL_CMAKE_OPTIONS += ' "-DCMAKE_C_COMPILER_LAUNCHER=" "-DCMAKE_CXX_COMPILER_LAUNCHER=" "-DCMAKE_CUDA_COMPILER_LAUNCHER="'
    }
    Write-Host "PARCONFIG exp=$exp PARALLEL_LEVEL=$script:PARALLEL_LEVEL NVCC_APPEND_FLAGS='$env:NVCC_APPEND_FLAGS' CUDA_LAUNCHER='$env:CMAKE_CUDA_COMPILER_LAUNCHER'"
}
if ($ENABLE_TILE) {
    $script:GLOBAL_CMAKE_OPTIONS += ' "-DCCCL_ENABLE_TILE=ON"'
}
if ($CUDA_ARCH) {
    $script:GLOBAL_CMAKE_OPTIONS += ' "-DCMAKE_CUDA_ARCHITECTURES={0}"' -f $CUDA_ARCH
}

# Default to pedantic mode in CI (GitHub Actions)
if ($env:GITHUB_ACTIONS) {
    $script:GLOBAL_CMAKE_OPTIONS += ' "-DCCCL_ENABLE_WERROR=ON" "-DCCCL_ENABLE_PRAGMA_SYSTEM_HEADER=OFF"'
} else {
    $script:GLOBAL_CMAKE_OPTIONS += ' "-DCCCL_ENABLE_WERROR=OFF" "-DCCCL_ENABLE_PRAGMA_SYSTEM_HEADER=ON"'
}

if (-not $env:CCCL_BUILD_INFIX) {
    $env:CCCL_BUILD_INFIX = ""
}

# Presets will be configured in this directory:
$BUILD_DIR = "../build/$env:CCCL_BUILD_INFIX"

If(!(test-path -PathType container "../build")) {
    New-Item -ItemType Directory -Path "../build"
}

# The most recent build will always be symlinked to cccl/build/latest
New-Item -ItemType Directory -Path "$BUILD_DIR" -Force

# Convert to an absolute path:
$BUILD_DIR = (Get-Item -Path "$BUILD_DIR").FullName

# Prepare environment for CMake:
$env:CMAKE_BUILD_PARALLEL_LEVEL = $PARALLEL_LEVEL
$env:CTEST_PARALLEL_LEVEL = 1
$env:CUDAHOSTCXX = $script:HOST_COMPILER
$env:CXX = $script:HOST_COMPILER

# Compile each TU for all CUDA architectures in parallel. 10 is just an upper bound: sccache caps it at the arch count.
# Only safe under sccache, whose jobserver limits the whole build to one device compiler (cicc, ptxas) per CPU.
if ($env:CMAKE_CUDA_COMPILER_LAUNCHER -match 'sccache') {
    $env:NVCC_APPEND_FLAGS = "$env:NVCC_APPEND_FLAGS --threads=10".Trim()
}

Write-Host "========================================"
Write-Host "Begin build"
Write-Host "pwd=$pwd"
Write-Host "BUILD_DIR=$BUILD_DIR"
Write-Host "CXX_STANDARD=$CXX_STANDARD"
Write-Host "CXX=$env:CXX"
Write-Host "CUDACXX=$env:CUDACXX"
Write-Host "CUDAHOSTCXX=$env:CUDAHOSTCXX"
Write-Host "TBB_ROOT=$env:TBB_ROOT"
Write-Host "NVCC_VERSION=$NVCC_VERSION"
Write-Host "CMAKE_BUILD_PARALLEL_LEVEL=$env:CMAKE_BUILD_PARALLEL_LEVEL"
Write-Host "CTEST_PARALLEL_LEVEL=$env:CTEST_PARALLEL_LEVEL"
Write-Host "CCCL_BUILD_INFIX=$env:CCCL_BUILD_INFIX"
Write-Host "GLOBAL_CMAKE_OPTIONS=$script:GLOBAL_CMAKE_OPTIONS"
Write-Host "Current commit is:"
Write-Host "$(git log -1 --format=short)"
Write-Host "========================================"

cmake --version
ctest --version

function configure_preset {
    Param(
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$BUILD_NAME,
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$PRESET,
        [Parameter(Mandatory = $false)]
        [string]$LOCAL_CMAKE_OPTIONS = ""
    )

    $step = "$BUILD_NAME (configure)"

    # CMake must be invoked in the same directory as the presets file:
    pushd ".."

    # Echo and execute command to stdout:
    $configure_command = "cmake --preset $PRESET --log-level VERBOSE"
    if ($LOCAL_CMAKE_OPTIONS) {
        $configure_command += " $LOCAL_CMAKE_OPTIONS"
    }
    if ($script:GLOBAL_CMAKE_OPTIONS) {
        $configure_command += " $script:GLOBAL_CMAKE_OPTIONS"
    }

    Write-Host $configure_command
    Invoke-Expression $configure_command
    $test_result = $LastExitCode

    If ($test_result -ne 0) {
        throw "$step Failed"
    }

    popd
    Write-Host "$step complete."
}

function build_preset {
    Param(
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$BUILD_NAME,
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$PRESET
    )

    $step = "$BUILD_NAME (build)"

    # CMake must be invoked in the same directory as the presets file:
    pushd ".."

    sccache -z >$null

    # TEMPORARY (nvcc parallelism experiment): memory and CPU samples during the build. A sampler error must not fail the build.
    if ($script:PAR_SAMPLE) {
        try {
            & "$PSScriptRoot\par_sampler.ps1" -Mode start
        } catch {
            Write-Host "PARSAMPLER start failed: $_"
        }
    }

    cmake --build --preset $PRESET -v
    $test_result = $LastExitCode

    if ($script:PAR_SAMPLE) {
        try {
            & "$PSScriptRoot\par_sampler.ps1" -Mode stop
        } catch {
            Write-Host "PARSAMPLER stop failed: $_"
        }
    }

    $preset_dir = "${BUILD_DIR}/${PRESET}"

    # TEMPORARY (nvcc parallelism experiment): start and end time of every build step.
    if (Test-Path "${preset_dir}/.ninja_log") {
        Write-Host "::group::NINJALOG (start ms, end ms, mtime, output, command hash)"
        Get-Content "${preset_dir}/.ninja_log" | ForEach-Object { Write-Host $_ }
        Write-Host "::endgroup::"
    }
    $sccache_json = "${preset_dir}/sccache_stats.json"

    sccache --show-adv-stats
    sccache --show-adv-stats --stats-format=json > "${sccache_json}"

    echo "$step complete"

    If ($test_result -ne 0) {
         throw "$step Failed"
    }

    popd
}

function test_preset {
    Param(
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$BUILD_NAME,
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$PRESET
    )

    $step = "$BUILD_NAME (test)"

    # CTest must be invoked in the same directory as the presets file:
    pushd ".."

    sccache -z >$null

    ctest --preset $PRESET
    $test_result = $LastExitCode

    sccache --show-adv-stats

    echo "$step complete"

    If ($test_result -ne 0) {
         throw "$step Failed"
    }

    popd
}

function configure_and_build_preset {
    Param(
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$BUILD_NAME,
        [Parameter(Mandatory = $true)]
        [ValidateNotNullOrEmpty()]
        [string]$PRESET,
        [Parameter(Mandatory = $false)]
        [string]$LOCAL_CMAKE_OPTIONS = ""
    )

    configure_preset $BUILD_NAME $PRESET $LOCAL_CMAKE_OPTIONS
    build_preset $BUILD_NAME $PRESET
}

Export-ModuleMember -Function configure_preset, build_preset, test_preset, configure_and_build_preset, Invoke-Checked
Export-ModuleMember -Variable BUILD_DIR, CL_VERSION
