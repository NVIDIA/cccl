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
    [Alias("cpu-only")]
    [switch]$CPU_ONLY = $false,
    [Parameter(Mandatory = $false)]
    [Alias("gpu-only")]
    [switch]$GPU_ONLY = $false,
    [Parameter(Mandatory = $false)]
    [Alias("cmake-options")]
    [string]$CMAKE_OPTIONS = "",
    [Parameter(Mandatory = $false)]
    [Alias("enable-tile")]
    [switch]$ENABLE_TILE = $false,
    [Parameter(Mandatory = $false)]
    [Alias("num-shards")]
    [int]$NUM_SHARDS = 1,
    [Parameter(Mandatory = $false)]
    [int]$SHARD = -1
)

$ErrorActionPreference = "Stop"

$CURRENT_PATH = Split-Path $pwd -leaf
If($CURRENT_PATH -ne "ci") {
    Write-Host "Moving to ci folder"
    pushd "$PSScriptRoot/.."
}

if ($CPU_ONLY) {
    $artifactTag = "test_cpu"
    $presets = @("thrust-cpu")
} elseif ($GPU_ONLY) {
    $artifactTag = "test_gpu"
    $presets = @("thrust-gpu")
} else {
    if ($env:GITHUB_ACTIONS) {
        throw "Error: test_thrust.ps1 requires -cpu-only or -gpu-only in CI"
    }
    $artifactTag = ""
    $presets = @("thrust-cpu", "thrust-gpu")
}

if ($env:GITHUB_ACTIONS -and $artifactTag) {
    $producerId = (& bash "./util/workflow/get_producer_id.sh").Trim()
    $artifactName = "z_thrust-test-artifacts-$env:DEVCONTAINER_NAME-$producerId-$artifactTag"
    Write-Host "Unpacking artifact '$artifactName'"
    & bash "./util/artifacts/download_packed.sh" "$artifactName" "../"
} else {
    $buildArgs = [hashtable]$PSBoundParameters
    $buildArgs.Remove("CPU_ONLY")
    $buildArgs.Remove("GPU_ONLY")
    & "$PSScriptRoot/build_thrust.ps1" @buildArgs
}

Import-Module -Name "$PSScriptRoot/build_common.psm1" -ArgumentList @($CXX_STANDARD, $CUDA_ARCH, $CMAKE_OPTIONS, $ENABLE_TILE, $false, $NUM_SHARDS, $SHARD)

foreach ($preset in $presets) {
    test_preset "Thrust ($preset)" $preset
}

If($CURRENT_PATH -ne "ci") {
    popd
}
