# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Select the CCCL and CUDA headers used to compile cooperative primitives.

CCCL headers come from an explicit root, this package's source checkout, or
the installed wheel. CUDA runtime headers are selected separately. Keeping
these choices separate prevents a compiler from using the toolkit's bundled
CUB in place of the CCCL headers that belong to ``cuda.coop``.
"""

from __future__ import annotations

import atexit
import os
import sys
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path
from threading import Lock

_CUB_PROBE = Path("cub/version.cuh")
_THRUST_PROBE = Path("thrust/version.h")
_LIBCUDACXX_PROBE = Path("cuda/__cccl_config")
_CUDA_PROBE = Path("cuda_runtime.h")
_INSTALLED_HEADER_CONTEXTS = ExitStack()
_INSTALLED_HEADER_LOCK = Lock()
atexit.register(_INSTALLED_HEADER_CONTEXTS.close)


class HeaderResolutionError(RuntimeError):
    """Raised when cuda.coop cannot resolve a coherent CCCL header set."""


@dataclass(frozen=True)
class CoopIncludePaths:
    """Keep the selected header paths and a description of their source.

    ``cccl`` lists the include roots in search order. ``cuda`` contains at
    most one CUDA runtime include directory. If it is empty, :meth:`as_tuple`
    raises an error because compilation needs CUDA headers. ``origin`` names
    the selected CCCL source for diagnostics.
    """

    cccl: tuple[Path, ...]
    cuda: tuple[Path, ...]
    origin: str

    def as_tuple(self) -> tuple[Path, ...]:
        """Require CUDA headers and put the selected CCCL roots first.

        This order gives the selected CCCL headers priority over the copies
        shipped with the CUDA toolkit.
        """

        if not self.cuda:
            raise HeaderResolutionError(
                "Unable to locate one CUDA include directory containing "
                "cuda_runtime.h. Configure CUDA_PATH, CUDA_HOME, or CUDA_ROOT "
                "before compiling cuda.coop providers."
            )
        return (*self.cccl, *self.cuda)


def _unique_existing_dirs(
    paths: Iterable[Path | str | None],
) -> tuple[Path, ...]:
    """Resolve existing directories and remove duplicates in input order."""

    result: list[Path] = []
    seen: set[Path] = set()
    for raw_path in paths:
        if raw_path is None:
            continue
        path = Path(raw_path).expanduser().resolve()
        if not path.is_dir() or path in seen:
            continue
        seen.add(path)
        result.append(path)
    return tuple(result)


def _source_checkout_paths(root: Path) -> tuple[Path, ...]:
    """Find the separate library roots in a CCCL source checkout.

    Return an empty tuple if the CUB marker is absent. Once that marker is
    present, require all library roots so an incomplete checkout is an error.
    """

    if not (root / "cub" / _CUB_PROBE).is_file():
        return ()
    candidates = (
        root / "thrust",
        root / "cub",
        root / "libcudacxx" / "include",
    )
    missing = tuple(
        (path / marker).relative_to(root)
        for path, marker in zip(
            candidates,
            (_THRUST_PROBE, _CUB_PROBE, _LIBCUDACXX_PROBE),
            strict=True,
        )
        if not (path / marker).is_file()
    )
    if missing:
        rendered = ", ".join(path.as_posix() for path in missing)
        raise HeaderResolutionError(
            f"{root} looks like a CCCL source checkout but is missing source "
            f"include roots: {rendered}."
        )
    return _unique_existing_dirs(candidates)


def _packaged_header_paths(root: Path) -> tuple[Path, ...]:
    """Find a bundled include tree at ``root`` or directly below it.

    A CUDA runtime header in the same tree identifies a toolkit include
    directory, which cannot serve as the package's CCCL header bundle.
    """

    candidates = (
        root,
        root / "include",
    )
    for candidate in candidates:
        if not all(
            (candidate / marker).is_file()
            for marker in (_CUB_PROBE, _THRUST_PROBE, _LIBCUDACXX_PROBE)
        ):
            continue
        if (candidate / "cuda_runtime.h").is_file():
            raise HeaderResolutionError(
                f"{candidate} is a CUDA toolkit include directory, not a "
                "cuda-coop-tile header bundle."
            )
        return _unique_existing_dirs((candidate,))
    return ()


def _configured_cccl_paths(root: Path) -> tuple[Path, ...]:
    """Require an explicit root to contain a checkout or header bundle.

    Invalid configuration raises an error instead of selecting another source.
    """

    resolved_root = root.expanduser().resolve()
    paths = _source_checkout_paths(resolved_root)
    if paths:
        return paths
    paths = _packaged_header_paths(resolved_root)
    if paths:
        return paths
    raise HeaderResolutionError(
        f"{resolved_root} is neither a CCCL source checkout nor a "
        "cuda-coop-tile header bundle."
    )


def _find_source_checkout(start: Path) -> tuple[Path, tuple[Path, ...]] | None:
    """Find the checkout that contains this Python source package.

    Search above ``start``, normally a module's file path. A wheel installed
    inside an unrelated checkout must still use its own bundled headers.
    """

    current = start.expanduser().resolve()
    if current.is_file():
        current = current.parent
    module_path = Path(__file__).resolve()
    for candidate in (current, *current.parents):
        source_module = (
            candidate
            / "python/cuda_coop_tile/cuda/coop/tile/_headers/__init__.py"
        )
        if source_module != module_path:
            continue
        paths = _source_checkout_paths(candidate)
        if paths:
            return candidate, paths
    return None


@cache
def _installed_header_root() -> Path:
    """Keep the wheel's header resource available for the process lifetime.

    Resource access can extract files to a temporary directory. The shared
    context stack keeps that directory alive for later compiler invocations.
    """

    resource = files("cuda.coop.tile").joinpath("include").joinpath("cccl")
    return Path(_INSTALLED_HEADER_CONTEXTS.enter_context(as_file(resource)))


def _installed_include_paths() -> CoopIncludePaths:
    """Require the wheel's CUB bundle and discover CUDA headers separately."""

    with _INSTALLED_HEADER_LOCK:
        root = _installed_header_root()
    cccl = _packaged_header_paths(root)

    if not any((path / _CUB_PROBE).is_file() for path in cccl):
        raise HeaderResolutionError(
            "The installed cuda-coop-tile wheel does not contain "
            "its bundled CUB headers."
        )
    return CoopIncludePaths(
        cccl=cccl,
        cuda=_cuda_include_paths(),
        origin="cuda-coop-tile wheel header bundle",
    )


def _select_cuda_include_path(
    paths: Iterable[Path | str | None],
) -> tuple[Path, ...]:
    """Select only the first directory that contains CUDA runtime headers."""

    candidates = _unique_existing_dirs(paths)
    for candidate in candidates:
        if (candidate / _CUDA_PROBE).is_file():
            return (candidate,)
    return ()


def _cuda_include_paths() -> tuple[Path, ...]:
    """Find one CUDA include directory without mixing toolkit installations.

    Honor an explicit toolkit before package discovery. Otherwise, Pathfinder
    can select runtime headers supplied by another installed CUDA component.
    """

    configured_root: Path | None = None
    configured_name: str | None = None
    configured_headers: tuple[Path, ...] = ()
    for name in (
        "CUDA_COOP_TILE_CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_ROOT",
        "CUDA_PATH",
        "CUDA_TOOLKIT_PATH",
    ):
        if root := os.environ.get(name):
            candidate = Path(root).expanduser().resolve()
            selected = _select_cuda_include_path((candidate / "include",))
            if not selected:
                raise HeaderResolutionError(
                    f"{name}={root!r} does not contain include/cuda_runtime.h."
                )
            if configured_root is not None and candidate != configured_root:
                raise HeaderResolutionError(
                    "Conflicting CUDA toolkit roots: "
                    f"{configured_name}={configured_root}, {name}={candidate}."
                )
            configured_root = candidate
            configured_name = name
            configured_headers = selected
    if configured_headers:
        return configured_headers

    from cuda.pathfinder import find_nvidia_header_directory

    discovered = _select_cuda_include_path(
        (find_nvidia_header_directory("cudart"),)
    )
    if discovered:
        return discovered
    fallback = (
        (Path("/usr/local/cuda/include"),) if sys.platform != "win32" else ()
    )
    return _select_cuda_include_path(fallback)


def _validate_required_headers(
    required_headers: Iterable[str],
    *,
    cccl_paths: tuple[Path, ...],
    origin: str,
) -> None:
    """Check required relative paths only within the selected CCCL roots.

    Reject parent traversal and absolute paths. A missing header is an error.
    Searching CUDA roots could substitute headers from another CCCL version.
    """

    missing: list[str] = []
    for header in dict.fromkeys(required_headers):
        relative = Path(header)
        if relative.is_absolute() or ".." in relative.parts:
            raise HeaderResolutionError(
                f"Invalid CCCL header path: {header!r}."
            )
        if not any(
            (include_path / relative).is_file() for include_path in cccl_paths
        ):
            missing.append(header)
    if missing:
        raise HeaderResolutionError(
            f"The selected {origin} is missing required CCCL headers "
            f"({', '.join(missing)}). cuda.coop does not fall back to CUDA "
            "Toolkit CCCL headers."
        )


def _configured_header_root() -> Path | None:
    for name in ("CUDA_COOP_CCCL_ROOT", "CCCL_ROOT", "CCCL_DIR"):
        value = os.environ.get(name)
        if not value:
            continue
        root = Path(value).expanduser().resolve()
        if (
            name == "CCCL_DIR"
            and root.parts[-2:] == ("cmake", "cccl")
            and root.parent.parent.name in ("lib", "lib64", "share")
            and (root / "cccl-config.cmake").is_file()
        ):
            prefix = root.parents[2]
            if bundle := _packaged_header_paths(prefix / "include/cccl"):
                return bundle[0]
            return prefix
        return root
    return None


def resolve_include_paths(
    *,
    start: Path,
    required_headers: Iterable[str] = (),
) -> CoopIncludePaths:
    """Select one CCCL header source and discover CUDA runtime headers.

    The first configured CCCL environment root takes precedence. Without
    one, use the checkout containing ``start`` if it is inside this package's
    source directory. Otherwise, use the installed wheel's header bundle.
    An invalid explicit root raises :class:`HeaderResolutionError`.

    ``required_headers`` contains paths relative to the CCCL include roots.
    Require each file in the selected source; do not fill gaps with toolkit
    headers. The returned object can have no CUDA include directory. Its
    :meth:`CoopIncludePaths.as_tuple` method requires one before compilation.
    """

    configured = _configured_header_root()
    if configured is not None:
        cccl = _configured_cccl_paths(configured)
        origin = f"configured CCCL root {configured.expanduser().resolve()}"
        paths = CoopIncludePaths(
            cccl=cccl,
            cuda=_cuda_include_paths(),
            origin=origin,
        )
    elif source := _find_source_checkout(start):
        root, cccl = source
        paths = CoopIncludePaths(
            cccl=cccl,
            cuda=_cuda_include_paths(),
            origin=f"CCCL source checkout {root}",
        )
    else:
        paths = _installed_include_paths()

    _validate_required_headers(
        required_headers,
        cccl_paths=paths.cccl,
        origin=paths.origin,
    )
    return paths


__all__ = [
    "CoopIncludePaths",
    "HeaderResolutionError",
    "resolve_include_paths",
]
