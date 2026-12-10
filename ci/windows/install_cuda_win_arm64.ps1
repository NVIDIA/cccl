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
if (-not (Test-Path -LiteralPath $nvcc -PathType Leaf)) {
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
}

& $nvcc --version
"CUDA_PATH=$cudaPath" >> $env:GITHUB_ENV
$cudaBin >> $env:GITHUB_PATH
