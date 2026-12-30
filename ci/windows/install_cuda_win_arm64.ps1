# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^13\.\d+\.\d+$')]
    [string]$CudaVersion
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

if ($env:RUNNER_ARCH -ne 'ARM64') {
    throw "Expected a native Windows ARM64 runner, found $env:RUNNER_ARCH"
}

# CUDA uses major.minor for the install directory and component names.
$cudaSeries = $CudaVersion.Substring(0, $CudaVersion.LastIndexOf('.'))
$cudaPath = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit/CUDA/v$cudaSeries"
$cudaBin = Join-Path $cudaPath 'bin'
$nvcc = Join-Path $cudaBin 'nvcc.exe'

# The installed directory is shared by patch releases in the same series.
# Check the files used by the build and tests before reusing that directory.
$requiredFiles = @(
    'bin/nvcc.exe', 'bin/cudafe++.exe', 'bin/fatbinary.exe', 'bin/nvlink.exe', 'bin/ptxas.exe',
    'include/crt/host_config.h', 'include/cuda_runtime.h',
    'bin/arm64/cudart64_13.dll', 'lib/arm64/cuda.lib', 'lib/arm64/cudart.lib',
    'lib/arm64/cudart_static.lib', 'lib/arm64/cudadevrt.lib',
    'nvvm/bin/cicc.exe', 'nvvm/bin/nvvm64_*.dll', 'nvvm/libdevice/libdevice.10.bc',
    'bin/arm64/nvrtc64_*.dll', 'bin/arm64/nvrtc-builtins64_*.dll', 'include/nvrtc.h', 'lib/arm64/nvrtc.lib',
    'bin/arm64/nvJitLink_*.dll', 'include/nvJitLink.h', 'lib/arm64/nvJitLink.lib',
    'include/cccl/cub/version.cuh', 'include/cccl/cuda/std/version', 'include/cccl/thrust/version.h'
)

function Get-CudaToolkitProblems {
    $missingFiles = @($requiredFiles | Where-Object {
        -not (Test-Path -Path (Join-Path $cudaPath $_) -PathType Leaf)
    })
    if ($missingFiles.Count -gt 0) {
        return "Missing toolkit files: $($missingFiles -join ', ')"
    }

    try {
        $versionOutput = & $nvcc --version | Out-String
        if ($versionOutput -notmatch "release $([regex]::Escape($cudaSeries)),") {
            return "Expected nvcc for CUDA $cudaSeries. Found: $($versionOutput.Trim())"
        }
        Write-Host $versionOutput.Trim()
    } catch {
        return "Failed to run nvcc --version: $_"
    }
}

$toolkitProblem = Get-CudaToolkitProblems
if ($toolkitProblem) {
    Write-Host "Installing CUDA Toolkit $CudaVersion. $toolkitProblem"
    $installerName = "cuda_${CudaVersion}_windows_arm64.exe"
    $installer = Join-Path $env:RUNNER_TEMP $installerName
    $url = "https://developer.download.nvidia.com/compute/cuda/$CudaVersion/local_installers/$installerName"
    try {
        curl.exe --fail --location --retry 5 --silent --show-error --output $installer $url
        $signature = Get-AuthenticodeSignature -FilePath $installer
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'NVIDIA') {
            throw "CUDA installer signature verification failed: $($signature.StatusMessage)"
        }

        $components = @(
            'nvcc', 'crt', 'cudart', 'nvvm', 'nvrtc', 'nvrtc_dev', 'nvjitlink', 'cccl'
        ) | ForEach-Object { "${_}_$cudaSeries" }
        $process = Start-Process -FilePath $installer -ArgumentList (@('-s', '-n') + $components) -Wait -PassThru
        if ($process.ExitCode -notin @(0, 3010)) { # codespell:ignore notin
            throw "CUDA installer exited with code $($process.ExitCode)"
        }
    } finally {
        Remove-Item -LiteralPath $installer -ErrorAction SilentlyContinue
    }

    $toolkitProblem = Get-CudaToolkitProblems
    if ($toolkitProblem) {
        throw "CUDA Toolkit $CudaVersion setup failed validation. $toolkitProblem"
    }
}

"CUDA_PATH=$cudaPath" >> $env:GITHUB_ENV
$cudaBin >> $env:GITHUB_PATH
