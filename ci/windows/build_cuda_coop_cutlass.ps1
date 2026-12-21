# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Build the standalone sdist and build its universal wheel from that archive.
[CmdletBinding()]
Param(
    [Parameter(Mandatory = $true)]
    [Alias("py-version")]
    [ValidatePattern("^\d+\.\d+$")]
    [string]$PyVersion
)
$ErrorActionPreference = "Stop"
Import-Module "$PSScriptRoot/build_common_python.psm1" -Force
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$PythonExe = Get-Python -Version $PyVersion
$PackageRoot = Join-Path $RepoRoot "python/cuda_coop_cutlass"
$Wheelhouse = Join-Path $RepoRoot "wheelhouse"
& $PythonExe -m pip install build
if ($LASTEXITCODE -ne 0) { throw "Failed to install the build frontend." }
& $PythonExe -m build --outdir $Wheelhouse $PackageRoot
if ($LASTEXITCODE -ne 0) { throw "cuda-coop-cutlass source/wheel build failed." }
$Wheels = @(Get-ChildItem -LiteralPath $Wheelhouse -Filter "cuda_coop_cutlass-*.whl" -File)
$Sources = @(Get-ChildItem -LiteralPath $Wheelhouse -Filter "cuda_coop_cutlass-*.tar.gz" -File)
if ($Wheels.Count -ne 1 -or $Sources.Count -ne 1) {
    throw "Expected exactly one cuda-coop-cutlass wheel and sdist."
}
& $PythonExe (Join-Path $RepoRoot "ci/validate_cuda_coop_cutlass_artifacts.py") $Wheels[0].FullName $Sources[0].FullName
if ($LASTEXITCODE -ne 0) { throw "cuda-coop-cutlass artifact validation failed." }

Invoke-Checked { & $PythonExe -m pip install "$($Wheels[0].FullName)[cu13,test]" } "Failed to install the built wheel"
Invoke-Checked { & $PythonExe -m pip check } "Inconsistent cuda-coop-cutlass dependencies"
Push-Location (Join-Path $PackageRoot "tests")
$PreviousCompilerRoute = $env:CUTE_DSL_USE_EXTENSION_COMPILER
try {
    Invoke-Checked {
        & $PythonExe -I -m pytest -q test_toolkit.py unit/test_windows_lto.py unit/test_compiler.py
    } "Windows toolkit, linker, or provider cache tests failed"

    foreach ($Route in '0', '1') {
        Write-Host "Offline Windows device-link tests with CUTE_DSL_USE_EXTENSION_COMPILER=$Route"
        $env:CUTE_DSL_USE_EXTENSION_COMPILER = $Route
        Invoke-Checked {
            & $PythonExe -I -m pytest -q --fixed-installed-headers compile/test_device_operator_compile.py::test_windows_device_link_targets
        } "Offline Windows device-link tests failed for CuTe compiler route $Route"
    }
} finally {
    $env:CUTE_DSL_USE_EXTENSION_COMPILER = $PreviousCompilerRoute
    Pop-Location
}
