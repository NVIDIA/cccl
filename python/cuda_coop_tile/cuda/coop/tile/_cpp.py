# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Resolve the installed headers and TileLib used by both Tile frontends.

The functions here work without importing ``cuda.tile``. An environment
variable can name another TileLib, interface file or CCCL root. Without one,
the paths are those of the installed package, or of the CCCL checkout the
package is imported from. Compiling a Python kernel finds the TileLib the
same way, then checks the manifest beside it and needs
``CUDA_COOP_TILE_LIBRARY_VERSION`` when there is none.
``CppTileConfig.nvcc_options`` does not pass the bytecode that
``get_cpp_interface_path`` returns.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from cuda.coop.tile._headers import resolve_include_paths

_TILE_LIBRARY_FILENAME = "cuda_coop_tile.tilelib"
_TILE_LIBRARY_LINKER_INPUT_NAME = "cuda-coop-tile"
_TILE_LIBRARY_MANIFEST_FILENAME = "provider-manifest.json"
_TILE_LIBRARY_VERSION_ENV = "CUDA_COOP_TILE_LIBRARY_VERSION"
_TILE_INTERFACE_ABI_VERSION = 2
_INTERFACE_FILENAME = "cuda_coop_tile.tilebc"


def _packaged_artifact_path(directory: str, filename: str) -> Path:
    resource = files("cuda.coop.tile").joinpath(directory).joinpath(filename)
    # Editable loaders can place native artifacts beside the installed package
    # while redirecting Python modules to the source checkout. Keep the native
    # file beside its manifest, provider and CMake configuration companions.
    if isinstance(resource, Path) and resource.is_file():
        return resource.absolute()
    return Path(__file__).resolve().parent / directory / filename


def _quote_nvcc_forwarded_path(path: Path) -> str:
    """Quote a path that NVCC reparses while forwarding an option."""

    value = str(path)
    if '"' in value:
        raise RuntimeError(
            f"NVCC forwarded paths must not contain a double quote: {value}"
        )
    return (
        f'"{value}"'
        if any(character.isspace() for character in value)
        else value
    )


@dataclass(frozen=True)
class CppTileConfig:
    """The paths ``nvcc`` needs to build a C++ Tile kernel.

    :func:`~cuda.coop.tile.get_cpp_config` returns one for the installed
    package, and :meth:`nvcc_options` turns it into compiler arguments.

    Parameters
    ----------
    include_path : pathlib.Path
        The directory that holds ``cuda/coop/tile.cuh``.
    tile_library_path : pathlib.Path
        The TileLib, the file ``cuda_coop_tile.tilelib`` that holds the
        primitives.
    support_include_paths : tuple of pathlib.Path, optional
        The CCCL include directories, which hold the ``cuda/`` headers that
        ``tile.cuh`` includes. Empty by default.
    interface_path : pathlib.Path, optional
        The file :func:`~cuda.coop.tile.get_cpp_interface_path` returns,
        ``None`` by default. ``nvcc_options`` leaves it out.

    Notes
    -----
    Each parameter is stored in a field of the same name, and a field cannot
    be assigned again. A configuration built by hand checks no path.
    ``get_cpp_config`` checks that every path it returns exists.
    """

    include_path: Path
    tile_library_path: Path
    support_include_paths: tuple[Path, ...] = ()
    interface_path: Path | None = None

    @property
    def include_paths(self) -> tuple[Path, ...]:
        """Every include directory, in the order ``nvcc_options`` passes them.

        ``include_path`` comes first, then ``support_include_paths``. A
        directory that appears twice is listed once, at its first position.
        """

        return tuple(
            dict.fromkeys((self.include_path, *self.support_include_paths))
        )

    def nvcc_options(self) -> tuple[str, ...]:
        """Return the ``nvcc`` arguments that build a kernel with these paths.

        Returns
        -------
        tuple of str
            ``--enable-tile``, ``--tile-preview=simt`` and ``-std=c++20``,
            then one ``-I<directory>`` for each directory of
            ``include_paths``, then ``-Xtileiras`` and ``-l=<TileLib>``. On
            Windows ``-Xcompiler=/Zc:preprocessor``, which the CCCL headers
            require of MSVC, follows ``-std=c++20``.

        Raises
        ------
        RuntimeError
            If the path of the TileLib contains a double quote.

        Notes
        -----
        Each string is one argument of a command list, as
        ``subprocess.run`` takes it. Add the source file, the output and the
        target architecture.

        ``nvcc`` hands the argument after ``-Xtileiras`` to ``tileiras`` and
        parses it again on the way. A TileLib path that contains whitespace
        is therefore returned inside double quotes.
        """

        windows_host_options = (
            ("-Xcompiler=/Zc:preprocessor",) if os.name == "nt" else ()
        )
        return (
            "--enable-tile",
            "--tile-preview=simt",
            "-std=c++20",
            *windows_host_options,
            *(f"-I{path}" for path in self.include_paths),
            "-Xtileiras",
            f"-l={_quote_nvcc_forwarded_path(self.tile_library_path)}",
        )


def get_cpp_include_path() -> Path:
    """Return the include directory that holds ``cuda/coop/tile.cuh``.

    Returns
    -------
    pathlib.Path
        The ``include`` directory of the installed package. When the package
        is imported from a CCCL checkout, the checkout's
        ``tile/cpp/include``.

    Raises
    ------
    RuntimeError
        If that directory has no ``cuda/coop/tile.cuh``.

    Notes
    -----
    ``tile.cuh`` includes CCCL headers, which are in other directories.
    :func:`~cuda.coop.tile.get_cpp_config` returns this directory and those
    together, in ``include_paths``.
    """

    include_path = _packaged_artifact_path(
        "include", "cuda/coop/tile.cuh"
    ).parents[2]
    for parent in Path(__file__).resolve().parents:
        source_header = parent / "tile/cpp/include/cuda/coop/tile.cuh"
        if (parent / "python/cuda_coop_tile/cuda/coop/tile/_cpp.py") == Path(
            __file__
        ).resolve() and source_header.is_file():
            include_path = parent / "tile/cpp/include"
            break
    header = include_path / "cuda" / "coop" / "tile.cuh"
    if not header.is_file():
        raise RuntimeError(
            "cuda-coop-tile is missing its C++ Tile header: "
            f"{header}. Install cuda-coop-tile "
            "with C++ Tile support."
        )
    return include_path


def get_cmake_dir() -> Path:
    """Return the directory of the installed ``cuda-coop-tile`` CMake package.

    Returns
    -------
    pathlib.Path
        The ``cmake`` directory of the installed package, which holds
        ``cuda-coop-tile-config.cmake``.

    Raises
    ------
    RuntimeError
        If that file is missing, as it is when the package is imported from
        a CCCL checkout that was never installed.

    Examples
    --------
    Pass the directory to CMake as ``cuda-coop-tile_DIR``. A project's
    ``find_package(cuda-coop-tile CONFIG REQUIRED)`` then finds the package:

    .. code-block:: python

        import cuda.coop.tile as coop

        cmake_option = f"-Dcuda-coop-tile_DIR={coop.get_cmake_dir()}"
    """

    config = _packaged_artifact_path("cmake", "cuda-coop-tile-config.cmake")
    if not config.is_file():
        raise RuntimeError(
            "cuda-coop-tile is missing its CMake package. "
            "Install cuda-coop-tile wheels."
        )
    return config.parent


def _packaged_tile_library_candidates() -> tuple[Path, ...]:
    return (_packaged_artifact_path("_native", _TILE_LIBRARY_FILENAME),)


def _tile_library_path_diagnostics() -> str:
    return (
        "Install cuda-coop-tile with its native TileLib, or set "
        "CUDA_COOP_TILE_LIBRARY_PATH to an explicitly built "
        "cuda_coop_tile.tilelib. Native builds use CMake's tile/ project "
        "with CUDA 13.5 and the matching cuda-tile-translate executable."
    )


def _read_tile_library_manifest(tile_library_path: Path) -> dict | None:
    manifest_path = tile_library_path.parent / _TILE_LIBRARY_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"cuda.coop TileLib manifest is unreadable: {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        # All malformed artifact manifests use the same public error type.
        raise RuntimeError(  # noqa: TRY004
            "cuda.coop TileLib manifest must contain a JSON object: "
            f"{manifest_path}"
        )

    interface_abi = manifest.get("cuda_coop_tile_abi")
    if (
        type(interface_abi) is not int
        or interface_abi != _TILE_INTERFACE_ABI_VERSION
    ):
        raise RuntimeError(
            "cuda.coop TileLib interface ABI mismatch: "
            f"expected {_TILE_INTERFACE_ABI_VERSION}, got {interface_abi!r}. "
            "Rebuild the TileLib and install matching "
            "cuda-coop-tile wheels."
        )
    return manifest


def get_cpp_tile_library_path() -> Path:
    """Return the path of the TileLib, the file that holds the primitives.

    A C++ build passes this file to ``nvcc``, and Python kernels are
    compiled with the same file.

    Returns
    -------
    pathlib.Path
        The file ``CUDA_COOP_TILE_LIBRARY_PATH`` names, when that variable
        has a value, with a leading ``~`` expanded, symbolic links followed
        and the path made absolute. Otherwise ``cuda_coop_tile.tilelib`` in
        the installed package.

    Raises
    ------
    RuntimeError
        If ``CUDA_COOP_TILE_LIBRARY_PATH`` names a path that is missing or is
        not a file. The installed TileLib is not used in its place.
    RuntimeError
        If the variable has no value and the package has no TileLib, as when
        it is imported from a CCCL checkout that was never installed.
    RuntimeError
        If a file ``provider-manifest.json`` beside the TileLib cannot be
        read as a JSON object, or its ``cuda_coop_tile_abi`` is not the
        interface version of this package.

    Notes
    -----
    A TileLib with no ``provider-manifest.json`` beside it is returned
    without that check.

    Compiling a Python kernel checks more. A manifest must also name the
    distribution ``cuda-coop-tile``, a version, and the file name and
    SHA-256 of this TileLib. A TileLib with no manifest needs
    ``CUDA_COOP_TILE_LIBRARY_VERSION`` to have a value.
    """

    explicit = os.environ.get("CUDA_COOP_TILE_LIBRARY_PATH")
    if explicit:
        tile_library = Path(explicit).expanduser().resolve()
        if not tile_library.exists():
            raise RuntimeError(
                "CUDA_COOP_TILE_LIBRARY_PATH does not exist: "
                f"{tile_library}\n{_tile_library_path_diagnostics()}"
            )
        if not tile_library.is_file():
            raise RuntimeError(
                "CUDA_COOP_TILE_LIBRARY_PATH must point to a file: "
                f"{tile_library}\n{_tile_library_path_diagnostics()}"
            )
        _read_tile_library_manifest(tile_library)
        return tile_library

    # Resolve the owning package's resources for both ordinary wheels and
    # editable installations, whose Python sources may live elsewhere.
    for tile_library in _packaged_tile_library_candidates():
        if tile_library.is_file():
            _read_tile_library_manifest(tile_library)
            return tile_library

    raise RuntimeError(
        "cuda.coop.tile requires its TileIR library, but no packaged TileLib "
        f"was found.\n{_tile_library_path_diagnostics()}"
    )


@lru_cache(maxsize=16)
def _file_sha256(path: Path, mtime_ns: int, size: int) -> str:
    del mtime_ns, size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _tile_library_sha256(tile_library_path: Path) -> str:
    stat = tile_library_path.stat()
    return _file_sha256(tile_library_path, stat.st_mtime_ns, stat.st_size)


def _get_tile_library_linker_input() -> tuple[str, str, Path]:
    """Return the stable identity and path used by preview foreign calls."""

    tile_library_path = get_cpp_tile_library_path()
    manifest_path = tile_library_path.parent / _TILE_LIBRARY_MANIFEST_FILENAME
    manifest = _read_tile_library_manifest(tile_library_path)
    if manifest is None:
        configured_version = os.environ.get(
            _TILE_LIBRARY_VERSION_ENV, ""
        ).strip()
        if not configured_version:
            raise RuntimeError(
                "Python preview calls using a TileLib without an adjacent "
                f"{_TILE_LIBRARY_MANIFEST_FILENAME} require "
                f"{_TILE_LIBRARY_VERSION_ENV}. Set it to a nonempty version "
                "and increment it whenever the library or one of its "
                "dependencies changes."
            )
        return (
            _TILE_LIBRARY_LINKER_INPUT_NAME,
            configured_version,
            tile_library_path,
        )

    try:
        tile_library_sha256 = _tile_library_sha256(tile_library_path)
    except OSError as exc:
        raise RuntimeError(
            "cuda.coop could not fingerprint its TileLib: "
            f"{tile_library_path}: {exc}"
        ) from exc

    distribution = manifest.get("distribution")
    version = manifest.get("version")
    tile_library = manifest.get("tile_library")
    expected_tile_library = {
        "filename": tile_library_path.name,
        "sha256": tile_library_sha256,
    }
    if distribution != _TILE_LIBRARY_LINKER_INPUT_NAME:
        raise RuntimeError(
            "cuda.coop TileLib manifest has the wrong distribution: "
            f"expected {_TILE_LIBRARY_LINKER_INPUT_NAME!r}, "
            f"got {distribution!r}"
        )
    if not isinstance(version, str) or not version:
        raise RuntimeError(
            f"cuda.coop TileLib manifest has no usable version: {manifest_path}"
        )
    if tile_library != expected_tile_library:
        raise RuntimeError(
            "cuda.coop TileLib manifest does not match the selected library: "
            f"expected {expected_tile_library!r}, got {tile_library!r}"
        )
    # cuTile keys its cubin cache by library path and version, not file bytes.
    # Rebuilding one distribution version must invalidate the previous cubin.
    cache_version = f"{version}+sha256.{tile_library_sha256}"
    return distribution, cache_version, tile_library_path


def _get_optional_cpp_artifact(
    *,
    env_name: str,
    packaged_filename: str,
    artifact_name: str,
) -> Path | None:
    explicit = os.environ.get(env_name)
    if explicit:
        artifact = Path(explicit).expanduser().resolve()
        if not artifact.is_file():
            raise RuntimeError(
                f"{env_name} must name a {artifact_name} file: {artifact}"
            )
        return artifact

    packaged = _packaged_artifact_path("_interface", packaged_filename)
    return packaged if packaged.is_file() else None


def get_cpp_interface_path() -> Path | None:
    """Return the path of the bytecode that declares the primitives, if any.

    The file is TileIR bytecode. The TileLib is built from it and holds the
    same declarations, so building a kernel needs the TileLib only. The
    bytecode is for work on the package itself.

    Returns
    -------
    pathlib.Path or None
        The file ``CUDA_COOP_TILE_INTERFACE_PATH`` names, when that variable
        has a value, with a leading ``~`` expanded, symbolic links followed
        and the path made absolute. Otherwise
        ``_interface/cuda_coop_tile.tilebc`` in the installed package, or
        ``None`` when the package has no such file. The wheel does not
        include one.

    Raises
    ------
    RuntimeError
        If ``CUDA_COOP_TILE_INTERFACE_PATH`` names a path that is missing or
        is not a file.
    """

    return _get_optional_cpp_artifact(
        env_name="CUDA_COOP_TILE_INTERFACE_PATH",
        packaged_filename=_INTERFACE_FILENAME,
        artifact_name="TileIR interface bytecode",
    )


def get_cpp_config() -> CppTileConfig:
    """Locate the headers and the TileLib that a C++ Tile build needs.

    Returns
    -------
    CppTileConfig
        ``include_path`` from :func:`~cuda.coop.tile.get_cpp_include_path`,
        ``tile_library_path`` from
        :func:`~cuda.coop.tile.get_cpp_tile_library_path` and
        ``interface_path`` from
        :func:`~cuda.coop.tile.get_cpp_interface_path`.
        ``support_include_paths`` holds the CCCL include directories. They
        come from the first of ``CUDA_COOP_CCCL_ROOT``, ``CCCL_ROOT`` and
        ``CCCL_DIR`` that has a value. That variable names a CCCL checkout
        or a directory of CCCL headers, and ``CCCL_DIR`` can also name the
        ``cmake/cccl`` directory of a CCCL installation. When none of the
        three has a value, the directories are those of the CCCL checkout
        the package is imported from, or else the CCCL headers installed
        with the package.

    Raises
    ------
    RuntimeError
        If one of those three functions raises.
    RuntimeError
        If the variable that selects the CCCL headers names anything else.
    RuntimeError
        If the CCCL directories lack ``cuda/functional``,
        ``cuda/std/functional`` or ``cuda/std/type_traits``.
    RuntimeError
        If one of ``CUDA_COOP_TILE_CUDA_ROOT``, ``CUDA_HOME``, ``CUDA_ROOT``,
        ``CUDA_PATH`` and ``CUDA_TOOLKIT_PATH`` is set to a directory with no
        ``include/cuda_runtime.h``, or two of them name different
        directories.

    Examples
    --------
    Build ``kernel.cu`` for a GPU of compute capability 12.0:

    .. code-block:: python

        import subprocess

        import cuda.coop.tile as coop

        options = coop.get_cpp_config().nvcc_options()
        subprocess.run(
            ["nvcc", *options, "-arch=sm_120", "kernel.cu", "-o", "kernel"],
            check=True,
        )
    """

    support_include_paths = resolve_include_paths(
        start=Path(__file__),
        required_headers=(
            "cuda/functional",
            "cuda/std/functional",
            "cuda/std/type_traits",
        ),
    ).cccl
    return CppTileConfig(
        include_path=get_cpp_include_path(),
        tile_library_path=get_cpp_tile_library_path(),
        support_include_paths=support_include_paths,
        interface_path=get_cpp_interface_path(),
    )


__all__ = [
    "CppTileConfig",
    "get_cmake_dir",
    "get_cpp_config",
    "get_cpp_include_path",
    "get_cpp_interface_path",
    "get_cpp_tile_library_path",
]
