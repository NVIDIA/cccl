# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Load CUDA compiler libraries from the toolkit selected by the headers.

NVRTC compiles the generated CUDA source, and nvJitLink links the result.
Their libraries must come from the toolkit selected by the CUDA headers. NVRTC
must match the headers' major and minor versions. nvJitLink may use a newer
minor version of the same major release.

Loaded libraries remain in the process. A lock serializes selection and
loading, and the first successful load fixes the toolkit root for later
requests. This also prevents a retry after a partial failure from mixing
toolkit installations.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import sysconfig
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CUDART_VERSION = re.compile(
    r"^\s*#\s*define\s+CUDART_VERSION\s+(\d+)", re.MULTILINE
)
_PRELOAD_LOCK = threading.RLock()
_EXACT_LIBRARY_HANDLES: dict[str, object] = {}
_PROCESS_TOOLKIT_SELECTION: tuple[str, tuple[int, int]] | None = None


@dataclass(frozen=True)
class ToolkitCompilerLibraries:
    """Report loaded library paths and their checked versions.

    ``toolkit_version`` comes from the CUDA runtime header. The NVRTC and
    nvJitLink versions come from the loaded library handles. Keep both so
    callers can check later compiler use against the same selection.
    """

    toolkit_root: str
    nvrtc_path: str
    nvrtc_builtins_path: str
    nvjitlink_path: str
    toolkit_version: tuple[int, int]
    nvrtc_version: tuple[int, int]
    nvjitlink_version: tuple[int, int]


@dataclass(frozen=True)
class _ToolkitRootCandidates:
    """List complete library candidates within one toolkit installation.

    Each NVRTC candidate is paired with its adjacent builtins library. These
    paths have been found on disk but have not yet been loaded or validated.
    """

    toolkit_root: Path
    nvrtc_pairs: tuple[tuple[Path, Path], ...]
    nvjitlink: tuple[Path, ...]


# A successful Windows builtins load pins its NVRTC pair. The linker list
# stays empty until the native linker loads. Later identity or version
# failures must retry validation against those same resident handles.
_PRELOADED_WINDOWS_CANDIDATES: _ToolkitRootCandidates | None = None
# A pack can load just the linker, before a JIT pins an NVRTC pair. Retain
# the exact path even when the following Pathfinder or version check fails.
_WINDOWS_PACK_LINKER_PATH: str | None = None


@dataclass(frozen=True)
class _ToolkitLibraryLayout:
    """Map a header directory to the matching compiler-library directories.

    A toolkit can be one directory tree or several sibling Python packages.
    ``toolkit_root`` identifies the selected installation in either layout.
    """

    toolkit_root: Path
    nvrtc_dirs: tuple[Path, ...]
    nvjitlink_dirs: tuple[Path, ...]


def _cuda_include_dirs(
    include_dirs: Iterable[str | os.PathLike[str]],
) -> tuple[Path, ...]:
    """Keep distinct CUDA include directories in compiler search order."""

    result: list[Path] = []
    for raw_path in include_dirs:
        path = Path(raw_path).expanduser().resolve()
        if (path / "cuda_runtime_api.h").is_file() and path not in result:
            result.append(path)
    return tuple(result)


def _toolkit_version(
    cuda_include_dirs: tuple[Path, ...],
) -> tuple[int, int] | None:
    """Read the header versions and require all selected roots to agree.

    Return ``None`` when there are no CUDA include roots. Raise an error for
    a malformed version macro or conflicting versions.
    """

    versions: set[tuple[int, int]] = set()
    for include_dir in cuda_include_dirs:
        header = include_dir / "cuda_runtime_api.h"
        try:
            contents = header.read_text(encoding="utf-8")
        except UnicodeError as exc:
            raise RuntimeError(
                f"failed decoding CUDA Toolkit version header: {header}"
            ) from exc
        match = _CUDART_VERSION.search(contents)
        if match is None:
            raise RuntimeError(
                "failed parsing CUDART_VERSION from CUDA Toolkit "
                f"version header: {header}"
            )
        encoded = int(match.group(1))
        versions.add((encoded // 1000, (encoded % 1000) // 10))
    if len(versions) > 1:
        rendered = ", ".join(
            f"{major}.{minor}" for major, minor in sorted(versions)
        )
        raise RuntimeError(
            "resolved CUDA include directories disagree on Toolkit version: "
            f"{rendered}"
        )
    return next(iter(versions), None)


def _library_dirs(root: Path) -> tuple[Path, ...]:
    """List existing library directories for supported toolkit layouts."""

    dirs = ("lib", "lib64", "bin")
    if os.name == "nt":
        # The system toolkit and CUDA 13 wheels use different x64 spellings.
        arch_dirs = {
            "win-amd64": ("bin/x64", "bin/x86_64"),
            "win-arm64": ("bin/arm64",),
        }.get(sysconfig.get_platform().lower().replace("_", "-"), ())
        dirs = (*arch_dirs, "bin", "lib", "lib64")
    return tuple(path for name in dirs if (path := root / name).is_dir())


def _toolkit_root(include_dir: Path) -> Path:
    """Identify the header installation, including CUDA 12 sibling wheels."""

    root = include_dir.parent.resolve()
    if (
        include_dir.name == "include"
        and root.name == "cuda_runtime"
        and root.parent.name == "nvidia"
    ):
        return root.parent
    return root


def _component_roots(root: Path, include_dir: Path) -> tuple[Path, Path]:
    """Return NVRTC and nvJitLink roots for this header installation."""

    if root != include_dir.parent:
        return root / "cuda_nvrtc", root / "nvjitlink"
    return root, root


def _toolkit_library_layout(include_dir: Path) -> _ToolkitLibraryLayout:
    """Locate compiler libraries beside the selected CUDA headers."""

    root = _toolkit_root(include_dir)
    nvrtc_root, linker_root = _component_roots(root, include_dir)
    nvrtc_dirs = _library_dirs(nvrtc_root)
    linker_dirs = (
        nvrtc_dirs if linker_root == nvrtc_root else _library_dirs(linker_root)
    )
    return _ToolkitLibraryLayout(root, nvrtc_dirs, linker_dirs)


def _library_names(kind: str, major: int) -> tuple[str, ...]:
    """Name platform libraries for the requested major release."""

    if os.name == "nt":
        return (
            (f"nvrtc64_{major}0_0.dll",)
            if kind == "nvrtc"
            else (f"nvJitLink_{major}0_0.dll",)
        )
    if kind == "nvrtc":
        return (f"libnvrtc.so.{major}",)
    return (f"libnvJitLink.so.{major}",)


def _nvrtc_builtins_names(major: int, minor: int) -> tuple[str, ...]:
    """Name the NVRTC builtins library for the exact header version."""

    if os.name == "nt":
        return (f"nvrtc-builtins64_{major}{minor}.dll",)
    return (f"libnvrtc-builtins.so.{major}.{minor}",)


# Pathfinder locates a Windows DLL by loading it. Probe in a disposable process
# so a missing component or a DLL from another toolkit cannot claim this one.
_WINDOWS_PROBE_TIMEOUT_SECONDS = 30
_WINDOWS_PROBE_RESULT = "CCCL Windows toolkit probe: "


def _windows_dll_path(raw_path: str | None, kind: str, root: Path) -> Path:
    if raw_path is None or not Path(raw_path).is_absolute():
        raise RuntimeError(
            f"Windows CUDA Pathfinder returned no absolute path for "
            f"{kind} in {root}: {raw_path!r}"
        )
    path = Path(_exact_candidate_path(Path(raw_path), root))
    if not path.is_file():
        raise RuntimeError(f"missing {kind} DLL: {path}")
    return path


def _validated_windows_dll(
    group: tuple[str, ...], name: str, root: Path, headers: tuple[int, int]
) -> tuple[str, ...]:
    path = str(_windows_dll_path(group[0], name, root))
    handle = ctypes.CDLL(path)
    if name == "nvrtc":
        _check_nvrtc_header_version(path, headers, _nvrtc_version(path, handle))
        builtins = str(_windows_dll_path(group[1], "NVRTC builtins", root))
        ctypes.CDLL(builtins)
        return path, builtins
    version = _nvjitlink_version(path, handle)
    _check_windows_nvjitlink_version(path, version)
    _check_nvjitlink_header_version(path, headers, version)
    return (path,)


def _find_windows_compiler_dll(
    name: str,
    root: Path,
    headers: tuple[int, int],
    candidates: list[tuple[str, ...]],
    *,
    exact: bool = False,
) -> tuple[str, ...]:
    groups = [tuple(group) for group in candidates]
    if exact:
        (group,) = groups
        return _validated_windows_dll(group, name, root, headers)

    from cuda.pathfinder import load_nvidia_dynamic_lib

    try:
        raw_path = load_nvidia_dynamic_lib(name).abs_path
        preferred = _windows_dll_path(raw_path, name, root)
        # Pathfinder may report a symlink target. Its builtins belong to the
        # installation directory where we found the pair.
        group = next(
            (entry for entry in groups if Path(entry[0]) == preferred), None
        )
        if group is None:
            group = (str(preferred),)
            if name == "nvrtc":
                builtins = Path(raw_path).with_name(
                    f"nvrtc-builtins64_{headers[0]}{headers[1]}.dll"
                )
                group += (str(builtins),)
        groups.insert(0, group)
    except (OSError, RuntimeError):
        if not groups:
            raise
    for group in dict.fromkeys(groups):
        try:
            return _validated_windows_dll(group, name, root, headers)
        except (OSError, RuntimeError) as exc:
            failure = exc
    raise failure


def _probe_windows_compiler_paths() -> None:
    import site

    finder_site, candidates, wheel_site, headers, exact = json.load(sys.stdin)
    sys.path.insert(0, finder_site)
    site.PREFIXES[:] = [wheel_site] if wheel_site else []
    root = Path(os.environ["CUDA_PATH"])
    try:
        result: list[tuple[str, ...]] | str = [
            _find_windows_compiler_dll(
                name, root, tuple(headers), files, exact=exact
            )
            for name, files in candidates.items()
        ]
    except (OSError, RuntimeError) as exc:
        # Distinguish a rejected toolkit from a helper that never finished.
        result = str(exc)
    # Frame the response between startup and shutdown output.
    print("\n" + _WINDOWS_PROBE_RESULT + json.dumps(result))


class _WindowsProbeUnavailable(RuntimeError):
    """The helper could not determine whether the toolkit is usable."""


def _windows_compiler_paths(
    toolkit_root: Path,
    candidates: dict[str, list[tuple[str, ...]]],
    headers: tuple[int, int],
    wheel_site: Path | None = None,
    *,
    exact: bool = False,
) -> list[list[str]]:
    """Scope Pathfinder discovery to the selected installation."""

    import cuda.pathfinder

    finder_site = Path(cuda.pathfinder.__file__).resolve().parents[2]
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)
    env.pop("CUDA_HOME", None)
    env.update(CUDA_PATH=str(toolkit_root), PATH="")
    try:
        probe = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", __file__],
            input=json.dumps(
                (
                    str(finder_site),
                    candidates,
                    str(wheel_site) if wheel_site else None,
                    headers,
                    exact,
                )
            ),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=Path(sys.executable).parent,
            timeout=_WINDOWS_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise _WindowsProbeUnavailable(
            f"Windows CUDA Pathfinder probe timed out after {exc.timeout}s "
            f"for {toolkit_root}"
        ) from exc
    except OSError as exc:
        raise _WindowsProbeUnavailable(
            f"Cannot start Windows CUDA Pathfinder probe for {toolkit_root}: "
            f"{exc}"
        ) from exc
    if probe.returncode:
        raise _WindowsProbeUnavailable(
            f"Windows CUDA Pathfinder probe failed for {toolkit_root}: "
            f"{probe.stderr.strip() or f'exit code {probe.returncode}'}"
        )
    try:
        _, _, response = probe.stdout.partition("\n" + _WINDOWS_PROBE_RESULT)
        result = json.loads(response.partition("\n")[0])
    except ValueError as exc:
        raise _WindowsProbeUnavailable(
            f"Invalid Windows CUDA Pathfinder probe output for {toolkit_root}"
        ) from exc
    if isinstance(result, str):
        raise RuntimeError(
            f"Windows CUDA Pathfinder probe failed for {toolkit_root}: {result}"
        )
    return result


def _rooted_windows_candidates(
    root: Path, groups: Iterable[tuple[Path, ...]]
) -> list[tuple[str, ...]]:
    """Keep candidate libraries and builtins belonging to this root."""

    paths = []
    failure = None
    for group in groups:
        try:
            rooted = tuple(_exact_candidate_path(path, root) for path in group)
        except RuntimeError as exc:
            failure = exc
        else:
            paths.append(rooted)
    if not paths and failure is not None:
        raise failure
    return paths


def _windows_toolkit_candidates(
    include_dir: Path,
    candidates: _ToolkitRootCandidates,
    headers: tuple[int, int],
) -> _ToolkitRootCandidates:
    """Check candidate versions in isolation after the file preflight."""

    root = candidates.toolkit_root
    nvrtc_root, linker_root = _component_roots(root, include_dir)
    nvrtc = _rooted_windows_candidates(nvrtc_root, candidates.nvrtc_pairs)
    linkers = _rooted_windows_candidates(
        linker_root, ((path,) for path in candidates.nvjitlink)
    )
    pinned = _PRELOADED_WINDOWS_CANDIDATES is not None
    wheel_site = (
        root.parent.parent
        if root.parent.name == "nvidia" and root.name == f"cu{headers[0]}"
        else None
    )
    if nvrtc_root != linker_root or pinned:
        # A split toolkit needs separate CUDA_PATH values. A retry must use
        # the exact pinned NVRTC while still discovering the linker.
        (selected_nvrtc,) = _windows_compiler_paths(
            nvrtc_root, {"nvrtc": nvrtc}, headers, exact=pinned
        )
        (selected_linker,) = _windows_compiler_paths(
            linker_root, {"nvJitLink": linkers}, headers, wheel_site
        )
    else:
        selected_nvrtc, selected_linker = _windows_compiler_paths(
            root, {"nvrtc": nvrtc, "nvJitLink": linkers}, headers, wheel_site
        )
    library, builtins = selected_nvrtc
    pair = (
        _windows_dll_path(library, "NVRTC", nvrtc_root),
        _windows_dll_path(builtins, "NVRTC builtins", nvrtc_root),
    )
    (raw_linker,) = selected_linker
    linker = _windows_dll_path(raw_linker, "nvJitLink", linker_root)
    pairs = [pair, *((Path(lib), Path(builtins)) for lib, builtins in nvrtc)]
    ordered_linkers = [linker, *(Path(path) for (path,) in linkers)]
    return _ToolkitRootCandidates(
        root, tuple(dict.fromkeys(pairs)), tuple(dict.fromkeys(ordered_linkers))
    )


def _toolkit_root_candidates(
    include_dir: Path,
    *,
    major: int,
    minor: int,
) -> tuple[_ToolkitRootCandidates | None, str]:
    """Find a complete compiler-library set below one CUDA toolkit root.

    Pair NVRTC with builtins in the same directory, then look for nvJitLink in
    that installation. Return either the candidates or a missing-file
    diagnostic. On Windows a helper process checks DLL versions before the
    caller loads any DLL.
    """

    # The caller holds the preload lock and has verified the process selection.
    claimed = _PRELOADED_WINDOWS_CANDIDATES if os.name == "nt" else None
    if claimed is not None and claimed.nvjitlink:
        return claimed, ""

    layout = _toolkit_library_layout(include_dir)
    nvrtc_pairs: list[tuple[Path, Path]] = []
    unpaired_nvrtc: list[Path] = []
    for library_dir in layout.nvrtc_dirs:
        builtins = next(
            (
                library_dir / name
                for name in _nvrtc_builtins_names(major, minor)
                if (library_dir / name).is_file()
            ),
            None,
        )
        for name in _library_names("nvrtc", major):
            nvrtc = library_dir / name
            if not nvrtc.is_file():
                continue
            if builtins is None:
                unpaired_nvrtc.append(nvrtc)
            else:
                nvrtc_pairs.append((nvrtc, builtins))

    if claimed is not None:
        ((library, builtins),) = claimed.nvrtc_pairs
        if any(
            not path.is_file() or path.resolve() != path
            for path in (library, builtins)
        ):
            return None, (
                "previously claimed Windows NVRTC pair is unavailable: "
                f"{library}, {builtins}"
            )
        nvrtc_pairs = [(library, builtins)]

    nvjitlink = tuple(
        candidate
        for library_dir in layout.nvjitlink_dirs
        for name in _library_names("nvJitLink", major)
        if (candidate := library_dir / name).is_file()
    )

    missing: list[str] = []
    if not nvrtc_pairs:
        expected_builtins = ", ".join(_nvrtc_builtins_names(major, minor))
        if unpaired_nvrtc:
            rendered = ", ".join(str(path) for path in unpaired_nvrtc)
            missing.append(
                "NVRTC candidates without adjacent builtins "
                f"({expected_builtins}): {rendered}"
            )
        else:
            expected_nvrtc = ", ".join(_library_names("nvrtc", major))
            missing.append(
                "NVRTC and adjacent builtins "
                f"({expected_nvrtc}; {expected_builtins})"
            )
    if not nvjitlink:
        expected_nvjitlink = ", ".join(_library_names("nvJitLink", major))
        missing.append(f"nvJitLink ({expected_nvjitlink})")
    # A nonstandard monolithic installation has no known layout to preflight.
    # Trust Pathfinder's public load-only API in the helper for these roots.
    # A directory containing only headers can be rejected without probing.
    if (
        missing
        and os.name == "nt"
        and layout.toolkit_root == include_dir.parent
        and not layout.nvrtc_dirs
        and any(
            path.is_dir() and path != include_dir
            for path in layout.toolkit_root.iterdir()
        )
    ):
        missing.clear()
    if missing:
        return None, f"{layout.toolkit_root}: missing {'; '.join(missing)}"
    candidates = _ToolkitRootCandidates(
        layout.toolkit_root, tuple(nvrtc_pairs), nvjitlink
    )
    if os.name == "nt":
        try:
            candidates = _windows_toolkit_candidates(
                include_dir, candidates, (major, minor)
            )
        except _WindowsProbeUnavailable:
            # An interrupted probe must not pin a standalone DLL for the
            # entire process. Let the next pack lookup retry discovery.
            raise
        except RuntimeError as exc:
            return None, str(exc)
        except (OSError, ValueError) as exc:
            return (
                None,
                f"Windows CUDA Pathfinder probe failed for "
                f"{layout.toolkit_root}: {exc}",
            )
    return candidates, ""


def _claim_process_toolkit(root: Path, version: tuple[int, int]) -> None:
    """Fix the toolkit selection after the first successful library load.

    Call while holding ``_PRELOAD_LOCK``. Later claims must match this root
    and version because loaded libraries remain in the process.
    """

    global _PROCESS_TOOLKIT_SELECTION

    selection = (str(root.resolve()), version)
    if _PROCESS_TOOLKIT_SELECTION is None:
        _PROCESS_TOOLKIT_SELECTION = selection
        return
    if _PROCESS_TOOLKIT_SELECTION == selection:
        return
    selected_root, selected_version = _PROCESS_TOOLKIT_SELECTION
    raise RuntimeError(
        "CUDA compiler libraries are already process-global from Toolkit "
        f"{selected_root} ({selected_version[0]}.{selected_version[1]}); "
        f"refusing to mix Toolkit {selection[0]} ({version[0]}.{version[1]})"
    )


def _exact_candidate_path(candidate: Path, toolkit_root: Path) -> str:
    """Require the resolved library path to stay inside the toolkit root."""

    exact_path = Path(os.path.realpath(candidate))
    try:
        exact_path.relative_to(toolkit_root)
    except ValueError as exc:
        raise RuntimeError(
            f"resolved CUDA Toolkit library escapes {toolkit_root}: "
            f"{candidate} -> {exact_path}"
        ) from exc
    return str(exact_path)


def _load_exact_candidate(candidate: Path, *, toolkit_root: Path) -> str:
    """Load a library from the selected root and retain its exact handle.

    Call while holding ``_PRELOAD_LOCK``. Retained handles let version checks
    query these exact libraries, not another copy found by name.
    """

    exact_path = _exact_candidate_path(candidate, toolkit_root)
    if exact_path not in _EXACT_LIBRARY_HANDLES:
        handle = ctypes.CDLL(
            str(candidate),
            mode=getattr(ctypes, "RTLD_GLOBAL", 0),
        )
        _EXACT_LIBRARY_HANDLES[exact_path] = handle
    return exact_path


def _can_try_fallback(
    group: tuple[Path, ...],
    component_root: Path,
    name: str,
    version: tuple[int, int],
    failures: list[tuple[Path, OSError | RuntimeError]],
) -> bool:
    """Probe an alternate Windows DLL only after its predecessor failed."""

    if os.name == "nt" and failures:
        try:
            _windows_compiler_paths(
                component_root,
                {name: [tuple(map(str, group))]},
                version,
                exact=True,
            )
        except RuntimeError as exc:
            failures.append((group[0], exc))
            return False
    return True


def _preload_toolkit_root(
    candidates: _ToolkitRootCandidates,
    *,
    include_dir: Path,
    version: tuple[int, int],
    builtins_failures: list[tuple[Path, OSError | RuntimeError]],
) -> tuple[str, str, str] | None:
    """Load builtins, NVRTC, and nvJitLink from the selected installation.

    Call while holding ``_PRELOAD_LOCK``. A builtins load failure permits the
    next candidate. Once builtins load, claim the toolkit before loading NVRTC
    so a later failure cannot lead to a retry with another installation.
    Return the loaded paths, or ``None`` if every builtins candidate failed.
    """

    global _PRELOADED_WINDOWS_CANDIDATES

    if candidates is _PRELOADED_WINDOWS_CANDIDATES:
        # File preflight returns the cached object only for a complete set of
        # resident handles. A retry still checks Pathfinder and their versions.
        ((nvrtc, builtins),) = candidates.nvrtc_pairs
        (linker,) = candidates.nvjitlink
        return str(nvrtc), str(builtins), str(linker)

    nvrtc_root = linker_root = candidates.toolkit_root
    if os.name == "nt":
        nvrtc_root, linker_root = _component_roots(
            candidates.toolkit_root, include_dir
        )
    selected_nvrtc: tuple[str, str] | None = None
    for nvrtc, builtins in candidates.nvrtc_pairs:
        if not _can_try_fallback(
            (nvrtc, builtins), nvrtc_root, "nvrtc", version, builtins_failures
        ):
            continue
        try:
            builtins_path = _load_exact_candidate(
                builtins,
                toolkit_root=nvrtc_root,
            )
        except OSError as exc:
            builtins_failures.append((builtins, exc))
            continue

        # Windows may satisfy a same-name DLL dependency with the already
        # loaded builtins, even when the next NVRTC comes from another folder.
        # Keep this pair together after builtins have become process-global.
        _claim_process_toolkit(candidates.toolkit_root, version)
        if os.name == "nt" and _PRELOADED_WINDOWS_CANDIDATES is None:
            _PRELOADED_WINDOWS_CANDIDATES = _ToolkitRootCandidates(
                candidates.toolkit_root, ((nvrtc, Path(builtins_path)),), ()
            )
        try:
            nvrtc_path = _load_exact_candidate(
                nvrtc,
                toolkit_root=nvrtc_root,
            )
        except OSError as exc:
            raise RuntimeError(
                "failed loading same-root NVRTC after its builtins library was "
                f"made process-global: {nvrtc}: {exc}"
            ) from exc
        selected_nvrtc = nvrtc_path, builtins_path
        break

    if selected_nvrtc is None:
        return None

    if os.name == "nt" and _WINDOWS_PACK_LINKER_PATH is not None:
        nvjitlink_path = _WINDOWS_PACK_LINKER_PATH
    else:
        nvjitlink_path = _preload_linker(candidates, linker_root, version)
    if os.name == "nt":
        nvrtc_path, builtins_path = selected_nvrtc
        _PRELOADED_WINDOWS_CANDIDATES = _ToolkitRootCandidates(
            candidates.toolkit_root,
            ((Path(nvrtc_path), Path(builtins_path)),),
            (Path(nvjitlink_path),),
        )
    return (*selected_nvrtc, nvjitlink_path)


def _preload_linker(
    candidates: _ToolkitRootCandidates,
    linker_root: Path,
    version: tuple[int, int],
) -> str:
    nvjitlink_failures: list[tuple[Path, OSError | RuntimeError]] = []
    for nvjitlink in candidates.nvjitlink:
        if not _can_try_fallback(
            (nvjitlink,), linker_root, "nvJitLink", version, nvjitlink_failures
        ):
            continue
        try:
            nvjitlink_path = _load_exact_candidate(
                nvjitlink,
                toolkit_root=linker_root,
            )
        except OSError as exc:
            nvjitlink_failures.append((nvjitlink, exc))
            continue
        return nvjitlink_path

    rendered = "; ".join(
        f"{candidate}: {error}" for candidate, error in nvjitlink_failures
    )
    raise RuntimeError(
        "failed loading all resolved CUDA Toolkit nvJitLink candidates below "
        f"{candidates.toolkit_root}: {rendered}"
    ) from nvjitlink_failures[-1][1]


def _check_pathfinder_libraries(expected: dict[str, str]) -> None:
    """Require Pathfinder to use the exact libraries loaded by the toolkit."""
    from cuda.pathfinder import load_nvidia_dynamic_lib

    loaded = {kind: load_nvidia_dynamic_lib(kind) for kind in expected}
    for kind, result in loaded.items():
        actual = os.path.realpath(result.abs_path) if result.abs_path else None
        if actual != expected[kind]:
            raise RuntimeError(
                f"resolved CUDA headers expect {expected[kind]}, "
                f"but the process uses {actual} for {kind}"
            )


def preload_windows_pack_linker() -> None:
    """Keep a pack hit and a later JIT miss on the same Windows DLL.

    Pathfinder remembers the first linker it loads. When a complete toolkit
    is available, use the JIT preflight but load only the linker here. A
    pack-only installation can rely on Pathfinder without headers or NVRTC.
    """
    from . import _cuda_include_paths

    global _WINDOWS_PACK_LINKER_PATH

    with _PRELOAD_LOCK:
        if _WINDOWS_PACK_LINKER_PATH is not None:
            path = _WINDOWS_PACK_LINKER_PATH
        elif _PRELOADED_WINDOWS_CANDIDATES is not None:
            if not _PRELOADED_WINDOWS_CANDIDATES.nvjitlink:
                raise RuntimeError("Incomplete Windows compiler library load")
            path = str(_PRELOADED_WINDOWS_CANDIDATES.nvjitlink[0])
        else:
            includes = _cuda_include_dirs(_cuda_include_paths())
            version = _toolkit_version(includes)
            if version is None:
                return
            primary = includes[0]
            candidates, _ = _toolkit_root_candidates(
                primary, major=version[0], minor=version[1]
            )
            if candidates is None:
                return
            root = candidates.toolkit_root
            _, linker_root = _component_roots(root, primary)
            path = _preload_linker(candidates, linker_root, version)
            _claim_process_toolkit(root, version)
            _WINDOWS_PACK_LINKER_PATH = path

        _check_pathfinder_libraries({"nvJitLink": path})


def _exact_library_handle(path: str, *, kind: str) -> object:
    """Get the retained library handle without another loader search."""

    try:
        return _EXACT_LIBRARY_HANDLES[path]
    except KeyError as exc:
        raise RuntimeError(
            f"the exact {kind} handle was not retained for validation: {path}"
        ) from exc


def _nvrtc_version(path: str, handle: object) -> tuple[int, int]:
    """Query the version of the given NVRTC handle."""
    try:
        version = handle.nvrtcVersion
    except AttributeError as exc:
        raise RuntimeError(
            f"loaded NVRTC does not export nvrtcVersion: {path}"
        ) from exc
    version.argtypes = (
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    )
    version.restype = ctypes.c_int
    major = ctypes.c_int()
    minor = ctypes.c_int()
    result = version(ctypes.byref(major), ctypes.byref(minor))
    if result != 0:
        raise RuntimeError(f"nvrtcVersion failed with result {result}: {path}")
    return major.value, minor.value


def _nvjitlink_version(path: str, handle: object) -> tuple[int, int]:
    """Query the version of the given nvJitLink handle."""

    try:
        version = handle.nvJitLinkVersion
    except AttributeError as exc:
        raise RuntimeError(
            f"loaded nvJitLink does not export nvJitLinkVersion: {path}"
        ) from exc
    version.argtypes = (
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
    )
    version.restype = ctypes.c_int
    major = ctypes.c_uint()
    minor = ctypes.c_uint()
    result = version(ctypes.byref(major), ctypes.byref(minor))
    if result != 0:
        raise RuntimeError(
            f"nvJitLinkVersion failed with result {result}: {path}"
        )
    return major.value, minor.value


def preload_toolkit_compiler_libraries(
    include_dirs: Iterable[str | os.PathLike[str]],
) -> ToolkitCompilerLibraries:
    """Load compiler libraries from the toolkit selected by the CUDA headers.

    ``include_dirs`` is the compiler's ordered include path. Its first CUDA
    runtime header directory selects the installation. Require NVRTC, its
    builtins library, and nvJitLink there; a later include root cannot replace
    an incomplete first installation.

    Loading is serialized and can fix the process's toolkit selection even if
    a later library fails. Successful calls return exact library paths and
    versions after checking the headers and the libraries selected by
    Pathfinder. On Windows the linker must report CUDA 13.5 or later in the
    CUDA 13 series and be at least as recent as the headers. This applies
    when preparing or caching a provider, before linking the CuTe trace.
    Incompatible paths, versions, or later toolkit selections raise an error.
    """

    cuda_include_dirs = _cuda_include_dirs(include_dirs)
    if not cuda_include_dirs:
        raise RuntimeError(
            "no resolved include directory contains cuda_runtime_api.h; "
            "cannot select same-root CUDA compiler libraries"
        )
    toolkit_version = _toolkit_version(cuda_include_dirs)
    assert toolkit_version is not None
    major, minor = toolkit_version

    # The first CUDA header root is authoritative because it is the one the
    # compiler's ordered include search will use. A complete library set under
    # a later include root must not silently replace it, even at the same
    # reported Toolkit version.
    primary_include = cuda_include_dirs[0]
    primary_root = _toolkit_root(primary_include)
    with _PRELOAD_LOCK:
        if _PROCESS_TOOLKIT_SELECTION is not None:
            selected_root, selected_version = _PROCESS_TOOLKIT_SELECTION
            if selected_version != toolkit_version:
                raise RuntimeError(
                    "CUDA compiler libraries are already process-global from "
                    f"Toolkit {selected_root} ({selected_version[0]}."
                    f"{selected_version[1]}); resolved headers report "
                    f"{major}.{minor}"
                )
            if str(primary_root) != selected_root:
                raise RuntimeError(
                    "CUDA compiler libraries are already process-global from "
                    f"Toolkit {selected_root}; "
                    "resolved headers select different Toolkit roots"
                )

        candidate, diagnostic = _toolkit_root_candidates(
            primary_include,
            major=major,
            minor=minor,
        )
        if candidate is None:
            other_roots = tuple(
                root
                for include_dir in cuda_include_dirs[1:]
                if (root := _toolkit_root(include_dir)) != primary_root
            )
            ignored = (
                "; later ordered CUDA header roots are not eligible: "
                + ", ".join(str(root) for root in other_roots)
                if other_roots
                else ""
            )
            raise RuntimeError(
                "resolved CUDA headers require NVRTC, nvrtc-builtins, and "
                f"nvJitLink from one CUDA Toolkit root: {diagnostic}{ignored}"
            )

        builtins_failures: list[tuple[Path, OSError | RuntimeError]] = []
        paths = _preload_toolkit_root(
            candidate,
            include_dir=primary_include,
            version=toolkit_version,
            builtins_failures=builtins_failures,
        )
        if paths is None:
            rendered = "; ".join(
                f"{path}: {error}" for path, error in builtins_failures
            )
            raise RuntimeError(
                "failed loading all same-root CUDA Toolkit NVRTC builtins "
                f"candidates: {rendered}"
            ) from builtins_failures[-1][1]

        nvrtc_path, builtins_path, nvjitlink_path = paths
        _check_pathfinder_libraries(
            {"nvrtc": nvrtc_path, "nvJitLink": nvjitlink_path}
        )

        nvrtc_version = _nvrtc_version(
            nvrtc_path, _exact_library_handle(nvrtc_path, kind="NVRTC")
        )
        nvjitlink_version = _nvjitlink_version(
            nvjitlink_path,
            _exact_library_handle(nvjitlink_path, kind="nvJitLink"),
        )
        libraries = ToolkitCompilerLibraries(
            toolkit_root=str(candidate.toolkit_root),
            nvrtc_path=nvrtc_path,
            nvrtc_builtins_path=builtins_path,
            nvjitlink_path=nvjitlink_path,
            toolkit_version=toolkit_version,
            nvrtc_version=nvrtc_version,
            nvjitlink_version=nvjitlink_version,
        )
        validate_nvrtc_version(libraries, nvrtc_version)
        validate_nvjitlink_version(libraries, nvjitlink_version)
        return libraries


def validate_nvrtc_version(
    libraries: ToolkitCompilerLibraries,
    actual_version: tuple[int, int],
) -> None:
    """Require NVRTC to match the selected CUDA headers exactly."""

    _check_nvrtc_header_version(
        libraries.nvrtc_path, libraries.toolkit_version, actual_version
    )


def _check_nvrtc_header_version(
    path: str, expected: tuple[int, int], actual_version: tuple[int, int]
) -> None:
    if actual_version == expected:
        return
    raise RuntimeError(
        "resolved CUDA headers report Toolkit "
        f"{expected[0]}.{expected[1]}, but loaded NVRTC "
        f"{path} reports "
        f"{actual_version[0]}.{actual_version[1]}"
    )


def validate_nvjitlink_version(
    libraries: ToolkitCompilerLibraries,
    actual_version: tuple[int, int],
) -> None:
    """Check nvJitLink against the headers and the Windows provider minimum."""

    _check_nvjitlink_header_version(
        libraries.nvjitlink_path, libraries.toolkit_version, actual_version
    )
    if os.name == "nt":
        _check_windows_nvjitlink_version(
            libraries.nvjitlink_path, actual_version
        )


def _check_windows_nvjitlink_version(
    path: str, version: tuple[int, int]
) -> None:
    major, minor = version
    if major != 13 or minor < 5:
        raise RuntimeError(
            f"CuTe caller LTO-IR requires nvJitLink 13.5 or later "
            f"in the CUDA 13 series, but {path} reports {major}.{minor}"
        )


def _check_nvjitlink_header_version(
    path: str, expected: tuple[int, int], actual_version: tuple[int, int]
) -> None:
    if actual_version[0] == expected[0] and actual_version[1] >= expected[1]:
        return
    raise RuntimeError(
        "resolved CUDA headers report Toolkit "
        f"{expected[0]}.{expected[1]}, but loaded nvJitLink "
        f"{path} reports "
        f"{actual_version[0]}.{actual_version[1]}; "
        "nvJitLink must use the same major release "
        "and be no older than the headers"
    )


__all__ = [
    "ToolkitCompilerLibraries",
    "preload_toolkit_compiler_libraries",
    "preload_windows_pack_linker",
    "validate_nvjitlink_version",
    "validate_nvrtc_version",
]


if __name__ == "__main__":
    _probe_windows_compiler_paths()
