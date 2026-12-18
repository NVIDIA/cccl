# cuda-coop-tile

Cooperative algorithms for cuTile Python and C++ kernels, backed by CUB.
Python programs use `import cuda.coop.tile as coop`; C++ consumers include
`<cuda/coop/tile.cuh>` and link the shared TileLib.

The Python distribution includes the frontend, the TileLib, C++ headers and
CMake package, and its own CCCL headers. The `cuda.coop` namespace uses PEP 420
so packages can contribute modules independently.

The source distribution includes the Tile/SIMT interoperation sources for CUDA
13.5. The build discovers `cuda-tile-translate` from the active Python
environment or `PATH`, and CUDA 13.5 from the toolkit environment variables,
`PATH`, or the standard install locations. Set
`CUDA_COOP_TILE_INTERFACE_TRANSLATOR` or `CUDAToolkit_ROOT` to override those
paths, and set `CUDA_COOP_TILE_SDK_ROOT` only to build with a different
compatible SDK. See the
[Tile documentation](https://nvidia.github.io/cccl/unstable/tile/index.html)
for installation, programming guides, and supported operations.
