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
    [switch]$ENABLE_TILE = $false,
    [Parameter(Mandatory = $false)]
    [Alias("trace")]
    [switch]$TRACE_COMPILES = $false,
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

Import-Module $PSScriptRoot/build_common.psm1 -ArgumentList @($CXX_STANDARD, $CUDA_ARCH, $CMAKE_OPTIONS, $ENABLE_TILE, $TRACE_COMPILES, $NUM_SHARDS, $SHARD)

$PRESET = "thrust"
$LOCAL_CMAKE_OPTIONS = "-DCMAKE_CXX_STANDARD=$CXX_STANDARD -DCMAKE_CUDA_STANDARD=$CXX_STANDARD"

configure_and_build_preset "Thrust" $PRESET $LOCAL_CMAKE_OPTIONS

if ($env:GITHUB_ACTIONS) {
    Write-Host "Packaging test artifacts..."
    & bash "./upload_thrust_test_artifacts.sh"
}

If($CURRENT_PATH -ne "ci") {
    popd
}
