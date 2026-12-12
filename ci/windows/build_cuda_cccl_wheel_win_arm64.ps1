# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

Import-Module "$PSScriptRoot/build_common_python.psm1"

python -c "import sysconfig; assert sysconfig.get_platform() == 'win-arm64', sysconfig.get_platform()"

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
if (-not $vsPath) {
    throw 'Visual Studio with the ARM64 C++ toolchain was not found'
}
Import-Module (Join-Path $vsPath 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=arm64 -host_arch=arm64'
if ($env:VSCMD_ARG_TGT_ARCH -ne 'arm64' -or $env:VSCMD_ARG_HOST_ARCH -ne 'arm64') {
    throw 'Expected the native ARM64 MSVC toolchain'
}

$env:CMAKE_GENERATOR = 'Ninja'
$cudaRoot = Convert-ToUnixPath $env:CUDA_PATH
$repoRoot = Get-RepoRoot
$unrepaired = Join-Path $env:RUNNER_TEMP 'cuda-cccl-unrepaired'
$wheelhouse = Join-Path $repoRoot 'wheelhouse'
$project = Join-Path $repoRoot 'python/cuda_cccl'

python -m pip wheel --no-deps --wheel-dir $unrepaired --verbose `
    --config-settings 'cmake.define.CMAKE_C_COMPILER=cl.exe' `
    --config-settings 'cmake.define.CMAKE_CXX_COMPILER=cl.exe' `
    --config-settings "cmake.define.CMAKE_CUDA_COMPILER=$cudaRoot/bin/nvcc.exe" `
    --config-settings "cmake.define.CUDAToolkit_ROOT=$cudaRoot" $project

$wheel = Get-OnePathMatch -Path $unrepaired -Pattern '^cuda_cccl-.*-win_arm64\.whl$' -File
# CUDA provides these DLLs, or CCCL has already bundled them in the wheel.
$exclude = 'cccl.c.parallel*.dll;libnvcc.dll;nvrtc64_*.dll;nvrtc-builtins64_*.dll;nvJitLink_*.dll;nvfatbin*.dll;cudart64_*.dll;nvcuda.dll;dbghelp.dll'
python -m pip install 'delvewheel>=1.13.1'
python -m delvewheel repair $wheel -w $wheelhouse --analyze-existing `
    --namespace-pkg cuda --exclude $exclude --add-path (Join-Path $env:SystemRoot 'System32')
