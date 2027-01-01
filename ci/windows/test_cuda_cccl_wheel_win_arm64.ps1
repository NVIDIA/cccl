# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

[CmdletBinding(DefaultParameterSetName = 'Smoke')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Gpu')]
    [switch]$Gpu,

    [Parameter(Mandatory, ParameterSetName = 'Gpu')]
    [ValidatePattern('^\d+\.\d+t?$')]
    [string]$PyVersion
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

Import-Module "$PSScriptRoot/build_common_python.psm1"

if ($Gpu) {
    nvidia-smi
    & "$PSScriptRoot/run_compute_minimal_tests.ps1" -PyVersion $PyVersion -CtkMode sysctk
    return
}

$wheelhouse = Join-Path (Get-RepoRoot) 'wheelhouse'
$wheel = Get-OnePathMatch -Path $wheelhouse -Pattern '^cuda_cccl-.*-win_arm64\.whl$' -File

$venv = Join-Path $env:RUNNER_TEMP 'cuda-cccl-wheel-test'
python -m venv --clear $venv
$testPython = Join-Path $venv 'Scripts/python.exe'

& $testPython "$PSScriptRoot/verify_cuda_cccl_wheel_win_arm64.py" $wheel
& $testPython -m pip install "${wheel}[minimal-sysctk13]"
& $testPython -m pip check
# The hosted runner has no GPU. Check the installed package import.
& $testPython -I -c "import cuda.compute; print(cuda.compute.__file__); print('CUDA bindings available:', cuda.compute._BINDINGS_AVAILABLE)"
