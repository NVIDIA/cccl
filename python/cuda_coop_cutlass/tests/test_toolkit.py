# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check CUDA Toolkit library selection with temporary files and fake loaders.

The selected libraries must come from the header installation and have
compatible versions. The fakes record load order and emulate version queries
so the tests can cover Linux and Windows without loading CUDA.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cuda.pathfinder
import pytest

from cuda.coop.cutlass._headers import _toolkit


class _VersionFunction:
    """Emulate a C version query that writes through two integer pointers.

    Assert the ctypes signature because NVRTC and nvJitLink use different
    integer types for their version outputs.
    """

    def __init__(self, version, integer_type):
        self.version = version
        self.pointer_type = _toolkit.ctypes.POINTER(integer_type)
        self.argtypes = None
        self.restype = None

    def __call__(self, major, minor):
        assert self.argtypes == (self.pointer_type, self.pointer_type)
        assert self.restype is _toolkit.ctypes.c_int
        _toolkit.ctypes.cast(major, self.pointer_type)[0] = self.version[0]
        _toolkit.ctypes.cast(minor, self.pointer_type)[0] = self.version[1]
        return 0


@pytest.fixture(autouse=True)
def _isolated_process_toolkit_state():
    """Reset fake library handles and toolkit selection around each test."""
    with _toolkit._PRELOAD_LOCK:
        _toolkit._PRELOADED_WINDOWS_CANDIDATES = None
        _toolkit._WINDOWS_PACK_LINKER_PATH = None
        _toolkit._EXACT_LIBRARY_HANDLES.clear()
        _toolkit._PROCESS_TOOLKIT_SELECTION = None
    yield
    with _toolkit._PRELOAD_LOCK:
        _toolkit._PRELOADED_WINDOWS_CANDIDATES = None
        _toolkit._WINDOWS_PACK_LINKER_PATH = None
        _toolkit._EXACT_LIBRARY_HANDLES.clear()
        _toolkit._PROCESS_TOOLKIT_SELECTION = None


def _write_cuda_header(include_dir: Path, encoded_version: int) -> None:
    include_dir.mkdir(parents=True)
    (include_dir / "cuda_runtime_api.h").write_text(
        f"#define CUDART_VERSION {encoded_version}\n",
        encoding="utf-8",
    )


def _library_path(directory: Path, kind: str, major: int) -> Path:
    if _toolkit.os.name == "nt":
        name = (
            f"nvrtc64_{major}0_0.dll"
            if kind == "nvrtc"
            else f"nvJitLink_{major}0_0.dll"
        )
    else:
        name = f"lib{kind}.so.{major}"
    return directory / name


def _builtins_path(directory: Path, major: int, minor: int) -> Path:
    name = (
        f"nvrtc-builtins64_{major}{minor}.dll"
        if _toolkit.os.name == "nt"
        else f"libnvrtc-builtins.so.{major}.{minor}"
    )
    return directory / name


def _write_complete_toolkit(
    root: Path,
    encoded_version: int,
    *,
    library_dir_name: str = "lib",
) -> dict[str, Path]:
    """Create a version header and empty libraries under one toolkit root."""
    major = encoded_version // 1000
    minor = (encoded_version % 1000) // 10
    include_dir = root / "include"
    lib_dir = root / library_dir_name
    _write_cuda_header(include_dir, encoded_version)
    lib_dir.mkdir(parents=True)
    paths = {
        "root": root,
        "include": include_dir,
        "nvrtc": _library_path(lib_dir, "nvrtc", major),
        "builtins": _builtins_path(lib_dir, major, minor),
        "nvjitlink": _library_path(lib_dir, "nvJitLink", major),
    }
    for name in ("nvrtc", "builtins", "nvjitlink"):
        paths[name].touch()
    return paths


def _write_split_wheel_toolkit(
    nvidia_root: Path,
    encoded_version: int,
    *,
    library_dir_name: str = "lib",
) -> dict[str, Path]:
    """Create sibling runtime, NVRTC, and nvJitLink wheel directories."""
    major = encoded_version // 1000
    minor = (encoded_version % 1000) // 10
    include_dir = nvidia_root / "cuda_runtime" / "include"
    nvrtc_dir = nvidia_root / "cuda_nvrtc" / library_dir_name
    nvjitlink_dir = nvidia_root / "nvjitlink" / library_dir_name
    _write_cuda_header(include_dir, encoded_version)
    nvrtc_dir.mkdir(parents=True)
    nvjitlink_dir.mkdir(parents=True)
    paths = {
        "root": nvidia_root,
        "include": include_dir,
        "nvrtc": _library_path(nvrtc_dir, "nvrtc", major),
        "builtins": _builtins_path(nvrtc_dir, major, minor),
        "nvjitlink": _library_path(nvjitlink_dir, "nvJitLink", major),
    }
    for name in ("nvrtc", "builtins", "nvjitlink"):
        paths[name].touch()
    return paths


def _patch_compiler_loaders(
    monkeypatch: pytest.MonkeyPatch,
    paths: dict[str, Path],
    *,
    nvrtc_version: tuple[int, int],
    nvjitlink_version: tuple[int, int],
    actual_nvrtc: Path | None = None,
    actual_nvjitlink: Path | None = None,
    failures: dict[Path, str] | None = None,
) -> tuple[list[Path], list[str]]:
    """Replace compiler loaders and return their call logs for assertions.

    The ctypes fake uses the requested versions and optional load failures.
    The pathfinder fake can report a different loaded path to test a mismatch
    with the selected toolkit. Neither fake opens a native library.
    """
    attempts: list[Path] = []
    pathfinder_calls: list[str] = []
    failures = failures or {}

    def load_library(path, *, mode=None):
        if mode is not None:
            assert mode == getattr(_toolkit.ctypes, "RTLD_GLOBAL", 0)
        candidate = Path(path)
        attempts.append(candidate)
        if candidate in failures:
            raise OSError(failures[candidate])
        if candidate.name == paths["nvrtc"].name:
            return SimpleNamespace(
                nvrtcVersion=_VersionFunction(
                    nvrtc_version, _toolkit.ctypes.c_int
                )
            )
        if candidate.name == paths["nvjitlink"].name:
            return SimpleNamespace(
                nvJitLinkVersion=_VersionFunction(
                    nvjitlink_version, _toolkit.ctypes.c_uint
                )
            )
        return object()

    def load_with_pathfinder(kind: str):
        pathfinder_calls.append(kind)
        return SimpleNamespace(
            abs_path=str(
                (actual_nvrtc or paths["nvrtc"])
                if kind == "nvrtc"
                else (actual_nvjitlink or paths["nvjitlink"])
            )
        )

    # This fake models paths returned by a finder, including a nonstandard
    # path. It does not exercise native Pathfinder search directories.
    def probe(
        toolkit_root, candidates, headers, wheel_site=None, *, exact=False
    ):
        reported = {
            "nvrtc": (str(paths["nvrtc"]), str(paths["builtins"])),
            "nvJitLink": (str(paths["nvjitlink"]),),
        }
        return [
            alternatives[0] if alternatives else reported[name]
            for name, alternatives in candidates.items()
        ]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    monkeypatch.setattr(_toolkit.ctypes, "CDLL", load_library)
    monkeypatch.setattr(
        cuda.pathfinder,
        "load_nvidia_dynamic_lib",
        load_with_pathfinder,
    )
    return attempts, pathfinder_calls


@pytest.mark.parametrize(
    "os_name,library_dir_name",
    [
        ("posix", "lib"),
        ("nt", "bin"),
        pytest.param(
            "nt",
            "pathfinder-selected/native-dlls",
            id="nonstandard-path-returned-by-mock-finder",
        ),
    ],
)
def test_preload_loads_one_same_root_monolithic_set_and_reuses_exact_handles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    os_name: str,
    library_dir_name: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name=os_name, path=os.path)
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13020, library_dir_name=library_dir_name
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 2),
        nvjitlink_version=(13, 5),
    )

    first = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    second = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert attempts == [paths["builtins"], paths["nvrtc"], paths["nvjitlink"]]
    assert first == second
    assert first.toolkit_version == (13, 2)
    assert first.nvjitlink_version == (13, 5)


@pytest.mark.usefixtures("isolated_windows_pack_linker")
@pytest.mark.parametrize(
    "producer_minor,nvrtc_failure", [(5, False), (6, False), (5, True)]
)
def test_windows_pack_lookup_preserves_jit_linker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    producer_minor: int,
    nvrtc_failure: bool,
) -> None:
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass import _aot_pack, _headers, aot
    from cuda.coop.cutlass._compiler import _nvrtc

    pack = tmp_path / "pack"
    with aot.capture(pack):
        _aot_pack.record(
            "a" * 64, "compute_90", b"ir", {}, (13, producer_minor)
        )
    monkeypatch.setattr(_aot_pack, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13050, library_dir_name="bin"
    )
    monkeypatch.setattr(
        _headers, "_cuda_include_paths", lambda: (paths["include"],)
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 5),
        nvjitlink_version=(13, 5),
        failures={paths["nvrtc"]: "load failed"} if nvrtc_failure else None,
    )
    # Pathfinder caches the first DLL it sees. An unrelated wheel wins
    # unless the package has already loaded the header toolkit's linker.
    find = cuda.pathfinder.load_nvidia_dynamic_lib
    selected = {}

    def load(name):
        if name not in selected:
            if name == "nvJitLink" and paths["nvjitlink"] not in attempts:
                selected[name] = SimpleNamespace(
                    abs_path=str(tmp_path / "wheel.dll")
                )
            else:
                selected[name] = find(name)
        return selected[name]

    monkeypatch.setattr(cuda.pathfinder, "load_nvidia_dynamic_lib", load)
    monkeypatch.setattr(nvjitlink, "version", lambda: (13, 5))
    with aot.use(pack, mode="auto"):
        hit = _aot_pack.lookup("a" * 64, "compute_90", ())
        assert (hit is not None) == (producer_minor == 5)
        assert attempts == [paths["nvjitlink"]]
        if hit is not None:
            assert _aot_pack.lookup("b" * 64, "compute_90", ()) is None
        # A newly available preferred DLL must not replace the resident one.
        monkeypatch.setattr(
            _toolkit,
            "sysconfig",
            SimpleNamespace(get_platform=lambda: "win-amd64"),
        )
        preferred = paths["nvjitlink"].parent / "x64" / paths["nvjitlink"].name
        preferred.parent.mkdir()
        preferred.touch()
        # Both an absent key and incompatible IR fall back to this preloader.
        jit_paths = _headers.resolve_include_paths(start=Path(_nvrtc.__file__))
        assert jit_paths.cuda == (paths["include"],)
        if nvrtc_failure:
            with pytest.raises(
                RuntimeError, match="failed loading same-root NVRTC"
            ):
                _toolkit.preload_toolkit_compiler_libraries(jit_paths.cuda)
            with aot.use(pack, mode="required"):
                assert _aot_pack.lookup("a" * 64, "compute_90", ()) == (
                    b"ir",
                    {},
                    (13, 5),
                    "required",
                )
            return
        libraries = _toolkit.preload_toolkit_compiler_libraries(jit_paths.cuda)
    assert libraries.nvjitlink_path == str(paths["nvjitlink"])
    assert attempts == [paths["nvjitlink"], paths["builtins"], paths["nvrtc"]]


@pytest.mark.usefixtures("isolated_windows_pack_linker")
@pytest.mark.parametrize("jit_first", [False, True])
def test_windows_pack_rejects_cached_linker_from_another_toolkit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, jit_first: bool
) -> None:
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass import _aot_pack, _headers, aot

    key = "a" * 64
    pack = tmp_path / "pack"
    with aot.capture(pack):
        _aot_pack.record(key, "compute_90", b"ir", {}, (13, 5))

    monkeypatch.setattr(_aot_pack, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13050, library_dir_name="bin"
    )
    monkeypatch.setattr(
        _headers, "_cuda_include_paths", lambda: (paths["include"],)
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(13, 5), nvjitlink_version=(13, 5)
    )
    version = Mock(return_value=(13, 5))
    monkeypatch.setattr(nvjitlink, "version", version)

    # Another package loaded a compatible linker before the toolkit preflight.
    foreign = tmp_path / "other" / paths["nvjitlink"].name
    foreign.parent.mkdir()
    foreign.touch()
    find = cuda.pathfinder.load_nvidia_dynamic_lib
    cached = SimpleNamespace(abs_path=str(foreign))

    def load(name):
        return cached if name == "nvJitLink" else find(name)

    diagnostic = "process uses .*other.* for nvJitLink"
    with monkeypatch.context() as patch:
        patch.setattr(cuda.pathfinder, "load_nvidia_dynamic_lib", load)
        if jit_first:
            with pytest.raises(RuntimeError, match=diagnostic):
                _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
        with aot.use(pack, mode="auto"):
            assert _aot_pack.lookup(key, "compute_90", ()) is None
        # A retry must validate the resident path even if the root is claimed.
        with (
            aot.use(pack, mode="required"),
            pytest.raises(aot.PackMissError, match=diagnostic),
        ):
            _aot_pack.lookup(key, "compute_90", ())
        version.assert_not_called()
        if not jit_first:
            with pytest.raises(RuntimeError, match=diagnostic):
                _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    with aot.use(pack, mode="required"):
        assert _aot_pack.lookup(key, "compute_90", ()) == (
            b"ir",
            {},
            (13, 5),
            "required",
        )
    version.assert_called_once_with()
    assert attempts.count(paths["nvjitlink"]) == 1


@pytest.mark.usefixtures("isolated_windows_pack_linker")
@pytest.mark.parametrize(
    "result,diagnostic",
    [
        (subprocess.TimeoutExpired("probe", 30), "probe timed out"),
        (OSError("cannot spawn"), "Cannot start"),
        (subprocess.CompletedProcess("probe", 1, "", "aborted"), "aborted"),
        (subprocess.CompletedProcess("probe", 0, "", ""), "Invalid Windows"),
    ],
)
def test_windows_pack_retries_interrupted_toolkit_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result, diagnostic
) -> None:
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass import _aot_pack, _headers

    monkeypatch.setattr(_aot_pack, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        _toolkit,
        "os",
        SimpleNamespace(name="nt", path=os.path, environ=os.environ),
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13050, library_dir_name="bin"
    )
    monkeypatch.setattr(
        _headers, "_cuda_include_paths", lambda: (paths["include"],)
    )
    probe = _toolkit._windows_compiler_paths
    attempts, calls = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(13, 5), nvjitlink_version=(13, 5)
    )
    monkeypatch.setattr(nvjitlink, "version", lambda: (13, 5))
    with monkeypatch.context() as patch:
        patch.setattr(_toolkit, "_windows_compiler_paths", probe)
        patch.setattr(subprocess, "run", Mock(side_effect=[result]))
        with pytest.raises(RuntimeError, match=diagnostic):
            _aot_pack._consumer_linker_version()
        assert not attempts and not calls

    assert _aot_pack._consumer_linker_version() == (13, 5)
    assert attempts == [paths["nvjitlink"]]


@pytest.mark.usefixtures("isolated_windows_pack_linker")
def test_windows_pack_retries_linker_until_first_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass import _aot_pack, _headers

    monkeypatch.setattr(_aot_pack, "sys", SimpleNamespace(platform="win32"))
    include = tmp_path / "include"
    _write_cuda_header(include, 13020)
    monkeypatch.setattr(_headers, "_cuda_include_paths", lambda: (include,))
    probe = Mock(return_value=(None, "nvJitLink 13.2 is too old"))
    monkeypatch.setattr(_toolkit, "_toolkit_root_candidates", probe)
    monkeypatch.setattr(
        cuda.pathfinder, "load_nvidia_dynamic_lib", lambda _: None
    )
    version = Mock(side_effect=[RuntimeError("linker unavailable"), (13, 5)])
    monkeypatch.setattr(nvjitlink, "version", version)
    with pytest.raises(RuntimeError, match="linker unavailable"):
        _aot_pack._consumer_linker_version()
    assert _aot_pack._consumer_linker_version() == (13, 5)
    assert _aot_pack._consumer_linker_version() == (13, 5)
    assert probe.call_count == version.call_count == 2


@pytest.mark.parametrize(
    "failure,diagnostic",
    [
        ("foreign", "library escapes"),
        ("missing", "missing nvJitLink DLL"),
        ("no-path", "no absolute path for nvJitLink"),
        ("relative", "no absolute path for nvJitLink"),
        ("load-error", "test nvJitLink load failed: René λ"),
        ("old-linker", r"requires nvJitLink 13\.5.*reports 13\.4"),
        ("wrong-major", r"requires nvJitLink 13\.5.*reports 14\.0"),
        ("older-than-headers", r"headers report Toolkit 13\.6.*reports 13\.5"),
        ("wrong-nvrtc", r"headers report Toolkit 13\.2.*NVRTC.*reports 12\.9"),
        ("timeout", r"probe timed out"),
    ],
)
def test_windows_discovery_can_retry_without_loading_into_the_compiler_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
    diagnostic: str,
) -> None:
    monkeypatch.setattr(
        _toolkit,
        "os",
        SimpleNamespace(name="nt", path=os.path, environ=os.environ),
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit René λ",
        13060 if failure == "older-than-headers" else 13020,
        library_dir_name="native/compiler",
    )
    imports = tmp_path / "imports"
    package = imports / "cuda"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    finder = package / "pathfinder" / "__init__.py"
    finder.parent.mkdir()
    finder.write_text(
        """import ctypes
import json
import os
import site
from pathlib import Path
from types import SimpleNamespace

import atexit
print("Harmless startup banner", end="")
atexit.register(print, "Harmless shutdown footer")

def load_nvidia_dynamic_lib(name):
    assert site.PREFIXES == []
    assert 'CUDA_HOME' not in os.environ and 'CONDA_PREFIX' not in os.environ
    assert not os.environ.get('PATH')
    root = Path(os.environ["CUDA_PATH"])
    with (root / "calls.txt").open("a", encoding="utf-8") as calls:
        print(os.getpid(), name, file=calls)
    state = json.loads((root / "paths.json").read_text(encoding="utf-8"))
    path = state[name]
    if path == "load-error":
        raise OSError("test nvJitLink load failed: René λ")
    def version(major, minor):
        is_nvrtc = name == "nvrtc"
        reported = state["nvrtc_version" if is_nvrtc else "version"]
        pointer = ctypes.POINTER(ctypes.c_int if is_nvrtc else ctypes.c_uint)
        ctypes.cast(major, pointer)[0] = reported[0]
        ctypes.cast(minor, pointer)[0] = reported[1]
        return 0
    def open_dll(selected):
        if name == "nvrtc" and Path(selected).name.startswith("nvrtc-builtins"):
            return object()
        assert selected == path
        return SimpleNamespace(nvrtcVersion=version, nvJitLinkVersion=version)
    ctypes.CDLL = open_dll
    return SimpleNamespace(abs_path=path)
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(cuda.pathfinder, "__file__", str(finder))
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "other toolkit"))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "other toolkit"))
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "other conda"))
    version = (13, 6) if failure == "older-than-headers" else (13, 2)
    probe = _toolkit._windows_compiler_paths
    attempts, pathfinder_calls = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=version, nvjitlink_version=(13, 6)
    )
    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)

    foreign = tmp_path / paths["nvjitlink"].name
    foreign.touch()
    bad = {
        "foreign": str(foreign),
        "missing": str(paths["root"] / "missing.dll"),
        "no-path": None,
        "relative": paths["nvjitlink"].name,
        "load-error": "load-error",
    }
    state = paths["root"] / "paths.json"
    discovered = {
        "nvrtc": str(paths["nvrtc"]),
        "nvrtc_version": (12, 9) if failure == "wrong-nvrtc" else version,
        "nvJitLink": bad.get(failure, str(paths["nvjitlink"])),
        "version": {"old-linker": (13, 4), "wrong-major": (14, 0)}.get(
            failure, (13, 5)
        ),
    }
    state.write_text(json.dumps(discovered), encoding="utf-8")
    with monkeypatch.context() as patch:
        if failure == "timeout":

            def timed_out(command, *, timeout, **kwargs):
                assert timeout == _toolkit._WINDOWS_PROBE_TIMEOUT_SECONDS
                raise subprocess.TimeoutExpired(command, timeout)

            patch.setattr(subprocess, "run", timed_out)
        with pytest.raises(RuntimeError, match=diagnostic) as exc:
            _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    # A rejected toolkit still permits standalone replay. Only the timeout
    # leaves discovery unfinished and requires a retry.
    assert isinstance(exc.value, _toolkit._WindowsProbeUnavailable) == (
        failure == "timeout"
    )
    assert str(paths["root"]) in str(exc.value)
    assert not attempts and not pathfinder_calls
    assert _toolkit._PROCESS_TOOLKIT_SELECTION is None

    discovered.update(
        nvJitLink=str(paths["nvjitlink"]),
        version=(13, 6),
        nvrtc_version=version,
    )
    state.write_text(json.dumps(discovered), encoding="utf-8")
    first = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert first == _toolkit.preload_toolkit_compiler_libraries(
        (paths["include"],)
    )
    assert attempts == [paths["builtins"], paths["nvrtc"], paths["nvjitlink"]]
    calls = (
        (paths["root"] / "calls.txt").read_text(encoding="utf-8").splitlines()
    )
    observed = [line.split()[1] for line in calls]
    failed_calls = [] if failure == "timeout" else ["nvrtc"]
    if failure not in ("timeout", "wrong-nvrtc"):
        failed_calls.append("nvJitLink")
    assert observed == [*failed_calls, "nvrtc", "nvJitLink"]
    assert all(int(line.split()[0]) != os.getpid() for line in calls)
    assert os.environ["CUDA_PATH"] == str(tmp_path / "other toolkit")


def test_preload_loads_split_wheel_set_from_one_nvidia_anchor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="posix", path=os.path)
    )
    paths = _write_split_wheel_toolkit(
        tmp_path / "site-packages" / "nvidia",
        12090,
        library_dir_name="lib",
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(12, 9),
        nvjitlink_version=(12, 9),
    )

    libraries = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert attempts == [paths["builtins"], paths["nvrtc"], paths["nvjitlink"]]
    assert libraries.toolkit_version == (12, 9)


@pytest.mark.parametrize(
    "platform_tag,architecture_dir",
    [("win-amd64", "x64"), ("win-arm64", "arm64")],
)
@pytest.mark.parametrize(
    "discovery", ["empty-arch-dir", "wrong-nvrtc-major", "unloadable-builtins"]
)
def test_windows_probe_falls_back_within_the_selected_toolkit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform_tag: str,
    architecture_dir: str,
    discovery: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(
        _toolkit.sysconfig, "get_platform", lambda: platform_tag
    )
    root = tmp_path / "toolkit"
    bin_dir = root / "bin"
    arch_dir = bin_dir / architecture_dir
    arch_dir.mkdir(parents=True)
    wrong_arch = bin_dir / ("x64" if architecture_dir == "arm64" else "arm64")
    wrong_arch.mkdir()
    _library_path(wrong_arch, "nvrtc", 13).touch()
    directory = arch_dir if discovery == "wrong-nvrtc-major" else bin_dir
    correct = _library_path(directory, "nvrtc", 13)
    correct.touch()
    _builtins_path(directory, 13, 4).touch()
    wrong = _library_path(directory, "nvrtc", 12)
    wrong.touch()
    if discovery == "unloadable-builtins":
        wrong = _library_path(arch_dir, "nvrtc", 13)
        wrong.touch()
        _builtins_path(arch_dir, 13, 4).touch()
    opened = []

    def find(name):
        assert name == "nvrtc"
        if discovery == "empty-arch-dir":
            raise RuntimeError("no library in first existing directory")
        return SimpleNamespace(abs_path=str(wrong))

    def load(path):
        selected = Path(path)
        opened.append(selected)
        if selected.name.startswith("nvrtc-builtins"):
            if (
                discovery == "unloadable-builtins"
                and selected.parent == arch_dir
            ):
                raise OSError("broken builtins")
            return object()
        assert selected in (wrong, correct)
        return SimpleNamespace(
            nvrtcVersion=_VersionFunction(
                (12, 9)
                if selected == wrong and discovery == "wrong-nvrtc-major"
                else (13, 4),
                _toolkit.ctypes.c_int,
            )
        )

    monkeypatch.setattr(cuda.pathfinder, "load_nvidia_dynamic_lib", find)
    monkeypatch.setattr(_toolkit.ctypes, "CDLL", load)
    alternatives = [
        (str(candidate), str(_builtins_path(directory, 13, 4)))
        for directory in _toolkit._library_dirs(root)
        if (candidate := _library_path(directory, "nvrtc", 13)).is_file()
    ]
    assert _toolkit._find_windows_compiler_dll(
        "nvrtc", root, (13, 4), alternatives
    ) == (str(correct), str(_builtins_path(directory, 13, 4)))
    expected = [correct, _builtins_path(directory, 13, 4)]
    if discovery == "wrong-nvrtc-major":
        expected = [wrong, *expected]
    if discovery == "unloadable-builtins":
        expected = [wrong, _builtins_path(arch_dir, 13, 4), *expected]
    assert opened == expected


def test_windows_probe_rejects_cuda12_split_wheel_linker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_split_wheel_toolkit(
        tmp_path / "nvidia", 12090, library_dir_name="bin"
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(12, 9), nvjitlink_version=(12, 9)
    )

    def probe(root, candidates, headers, wheel_site=None, *, exact=False):
        return [
            _toolkit._find_windows_compiler_dll(name, root, headers, paths)
            for name, paths in candidates.items()
        ]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    with pytest.raises(
        RuntimeError, match=r"requires nvJitLink 13\.5.*reports 12\.9"
    ):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert paths["nvrtc"] in attempts and paths["nvjitlink"] in attempts
    assert paths["builtins"] in attempts
    assert not _toolkit._EXACT_LIBRARY_HANDLES
    assert _toolkit._PROCESS_TOOLKIT_SELECTION is None


@pytest.mark.parametrize("layout", ["header-only", "monolithic", "split-wheel"])
def test_incomplete_windows_toolkit_is_rejected_before_the_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, layout: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    if layout == "header-only":
        include = tmp_path / "toolkit" / "include"
        _write_cuda_header(include, 13040)
    else:
        write_toolkit = (
            _write_split_wheel_toolkit
            if layout == "split-wheel"
            else _write_complete_toolkit
        )
        paths = write_toolkit(
            tmp_path / "nvidia", 13040, library_dir_name="bin"
        )
        paths["nvjitlink"].unlink()
        include = paths["include"]

    def unexpected(*args):
        pytest.fail("incomplete Windows toolkit reached the Pathfinder probe")

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", unexpected)
    with pytest.raises(RuntimeError, match="missing .*nvJitLink"):
        _toolkit.preload_toolkit_compiler_libraries((include,))
    assert not _toolkit._EXACT_LIBRARY_HANDLES
    assert _toolkit._PROCESS_TOOLKIT_SELECTION is None


@pytest.mark.parametrize(
    "failed_kind", [None, "builtins", "symlinked-builtins", "nvjitlink"]
)
def test_windows_preload_probes_alternatives_only_after_parent_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_kind: str | None
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(_toolkit.sysconfig, "get_platform", lambda: "win-amd64")
    paths = _write_complete_toolkit(
        tmp_path / "nvidia" / "cu13", 13040, library_dir_name="bin/x86_64"
    )
    alternate = {
        name: paths["root"] / "bin" / paths[name].name
        for name in ("builtins", "nvrtc", "nvjitlink")
    }
    for path in alternate.values():
        path.touch()
    expected_builtins = alternate["builtins"]
    if failed_kind == "symlinked-builtins":
        dest = paths["root"] / "private"
        dest.mkdir()
        expected_builtins = alternate["builtins"].rename(
            dest / alternate["builtins"].name
        )
        try:
            alternate["builtins"].symlink_to(expected_builtins)
        except OSError:
            pytest.skip(
                "creating a file symlink requires Windows Developer Mode"
            )
        failed_kind = "builtins"
    expected_nvrtc = (
        alternate["nvrtc"] if failed_kind == "builtins" else paths["nvrtc"]
    )
    expected_linker = (
        alternate["nvjitlink"]
        if failed_kind == "nvjitlink"
        else paths["nvjitlink"]
    )
    failures = (
        {paths[failed_kind]: "unavailable in parent"} if failed_kind else {}
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 4),
        nvjitlink_version=(13, 5),
        actual_nvrtc=expected_nvrtc,
        actual_nvjitlink=expected_linker,
        failures=failures,
    )

    probed = []

    def probe(root, candidates, headers, wheel_site=None, *, exact=False):
        with monkeypatch.context() as patch:
            helper_attempts, _ = _patch_compiler_loaders(
                patch, paths, nvrtc_version=(13, 4), nvjitlink_version=(13, 5)
            )
            load = _toolkit.ctypes.CDLL

            def guard_unused(path):
                if not exact and Path(path) in alternate.values():
                    pytest.fail("loaded an unused DLL during initial discovery")
                return load(path)

            patch.setattr(_toolkit.ctypes, "CDLL", guard_unused)
            result = [
                _toolkit._find_windows_compiler_dll(
                    name, root, headers, files, exact=exact
                )
                for name, files in candidates.items()
            ]
        probed.extend(helper_attempts)
        return result

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    loaded = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert Path(loaded.nvrtc_path) == expected_nvrtc
    assert Path(loaded.nvjitlink_path) == expected_linker
    expected_probe = [paths["nvrtc"], paths["builtins"], paths["nvjitlink"]]
    if failed_kind == "builtins":
        assert Path(loaded.nvrtc_builtins_path) == expected_builtins
        expected_probe.extend((alternate["nvrtc"], expected_builtins))
    elif failed_kind == "nvjitlink":
        expected_probe.append(alternate["nvjitlink"])
    assert probed == expected_probe
    if failed_kind:
        assert paths[failed_kind] in attempts
    failures.clear()
    attempts.clear()
    assert (
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
        == loaded
    )
    assert not attempts


@pytest.mark.parametrize("fallback", [False, True])
def test_windows_symlinked_nvrtc_keeps_its_adjacent_builtins_on_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fallback: bool
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(_toolkit.sysconfig, "get_platform", lambda: "win-amd64")
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13040, library_dir_name="bin"
    )
    original = paths["nvrtc"]
    private = paths["root"] / "private"
    private.mkdir()
    target = original.rename(private / original.name)
    try:
        original.symlink_to(target)
    except OSError:
        pytest.skip("creating a file symlink requires Windows Developer Mode")
    preferred = target
    failures = {paths["nvjitlink"]: "linker unavailable"}
    if fallback:
        arch_dir = original.parent / "x64"
        arch_dir.mkdir()
        preferred = arch_dir / original.name
        preferred.touch()
        first_builtins = arch_dir / paths["builtins"].name
        first_builtins.touch()
        failures[first_builtins] = "preferred builtins unavailable"

    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 4),
        nvjitlink_version=(13, 5),
        actual_nvrtc=target,
        failures=failures,
    )

    def probe(root, candidates, headers, wheel_site=None, *, exact=False):
        with monkeypatch.context() as patch:
            _patch_compiler_loaders(
                patch,
                paths,
                nvrtc_version=(13, 4),
                nvjitlink_version=(13, 5),
                actual_nvrtc=preferred,
            )
            return [
                _toolkit._find_windows_compiler_dll(
                    name, root, headers, groups, exact=exact
                )
                for name, groups in candidates.items()
            ]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    with pytest.raises(RuntimeError, match="linker unavailable"):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert attempts[-3:] == [paths["builtins"], target, paths["nvjitlink"]]
    failures.clear()
    attempts.clear()
    result = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert Path(result.nvrtc_path) == target
    assert Path(result.nvrtc_builtins_path) == paths["builtins"]
    assert attempts == [paths["nvjitlink"]]


@pytest.mark.parametrize("failed_kind", ["nvrtc", "nvjitlink"])
def test_windows_retry_keeps_the_claimed_pair_when_preference_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_kind: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(_toolkit.sysconfig, "get_platform", lambda: "win-amd64")
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13040, library_dir_name="bin"
    )
    preferred = paths["root"] / "bin" / "x64"
    preferred.mkdir()
    other_nvrtc = preferred / paths["nvrtc"].name
    other_builtins = preferred / paths["builtins"].name
    failures = {paths[failed_kind]: "DLL unavailable"}
    if failed_kind == "nvjitlink":
        other_nvrtc.touch()
        other_builtins.touch()
        failures[other_builtins] = "first builtins unavailable"

    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 4),
        nvjitlink_version=(13, 5),
        failures=failures,
    )
    with pytest.raises(RuntimeError, match="DLL unavailable"):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    # A higher-priority pair is now usable, but its same-name builtins cannot
    # replace the image retained by the compiler process on the first call.
    other_nvrtc.touch()
    other_builtins.touch()
    failures.clear()
    attempts.clear()
    if failed_kind == "nvrtc":
        paths["nvrtc"].unlink()
        with pytest.raises(
            RuntimeError, match="previously claimed Windows NVRTC pair"
        ):
            _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
        assert not attempts
        paths["nvrtc"].touch()
    libraries = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert Path(libraries.nvrtc_builtins_path) == paths["builtins"]
    assert Path(libraries.nvrtc_path) == paths["nvrtc"]
    assert attempts == ([paths["nvrtc"]] if failed_kind == "nvrtc" else []) + [
        paths["nvjitlink"]
    ]


@pytest.mark.parametrize(
    "failure,diagnostic",
    [
        ("finder", "lookup unavailable"),
        ("identity", "but the process uses"),
        ("nvrtc-version", r"NVRTC .* reports 13\.3"),
        ("linker-version", r"nvJitLink .* reports 13\.4"),
    ],
)
def test_windows_retry_rechecks_the_resident_linker_after_validation_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
    diagnostic: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(_toolkit.sysconfig, "get_platform", lambda: "win-amd64")
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13040, library_dir_name="bin"
    )
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 3) if failure == "nvrtc-version" else (13, 4),
        nvjitlink_version=(13, 4) if failure == "linker-version" else (13, 5),
    )
    find = cuda.pathfinder.load_nvidia_dynamic_lib

    def first_lookup(name):
        if name == "nvJitLink":
            if failure == "finder":
                raise RuntimeError("lookup unavailable")
            if failure == "identity":
                return SimpleNamespace(
                    abs_path=str(tmp_path / paths["nvjitlink"].name)
                )
        return find(name)

    with monkeypatch.context() as patch:
        patch.setattr(cuda.pathfinder, "load_nvidia_dynamic_lib", first_lookup)
        with pytest.raises(RuntimeError, match=diagnostic):
            _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert attempts == [paths[k] for k in ("builtins", "nvrtc", "nvjitlink")]
    preferred = paths["root"] / "bin" / "x64"
    preferred.mkdir()
    (preferred / paths["nvjitlink"].name).touch()
    attempts.clear()
    if failure.endswith("-version"):
        with pytest.raises(RuntimeError, match=diagnostic):
            _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    else:
        result = _toolkit.preload_toolkit_compiler_libraries(
            (paths["include"],)
        )
        assert Path(result.nvjitlink_path) == paths["nvjitlink"]
    assert not attempts


def test_windows_checks_the_resident_linker_floor_on_a_warm_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    attempts, _ = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(13, 2), nvjitlink_version=(13, 4)
    )

    def probe(root, candidates, headers, wheel_site=None, *, exact=False):
        with monkeypatch.context() as patch:
            _patch_compiler_loaders(
                patch, paths, nvrtc_version=(13, 2), nvjitlink_version=(13, 5)
            )
            return [
                _toolkit._find_windows_compiler_dll(
                    name, root, headers, groups, exact=exact
                )
                for name, groups in candidates.items()
            ]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    for _ in range(2):
        with pytest.raises(
            RuntimeError, match=r"requires nvJitLink 13\.5.*reports 13\.4"
        ):
            _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert attempts == [paths[k] for k in ("builtins", "nvrtc", "nvjitlink")]


@pytest.mark.parametrize("failed_kind", ["builtins", "nvjitlink"])
def test_windows_preload_rediscovers_candidates_after_load_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failed_kind: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13040, library_dir_name="bin"
    )
    failed = paths[failed_kind]
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 4),
        nvjitlink_version=(13, 5),
        failures={failed: "DLL unavailable"},
    )
    with pytest.raises(RuntimeError, match="DLL unavailable"):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    if failed_kind == "builtins":
        assert _toolkit._PROCESS_TOOLKIT_SELECTION is None
        repair = ("builtins", "nvrtc", "nvjitlink")
    else:
        assert _toolkit._PROCESS_TOOLKIT_SELECTION == (
            str(paths["root"]),
            (13, 4),
        )
        assert set(_toolkit._EXACT_LIBRARY_HANDLES) == {
            str(paths["builtins"]),
            str(paths["nvrtc"]),
        }
        repair = ("nvjitlink",)
    loaded = dict(_toolkit._EXACT_LIBRARY_HANDLES)
    repaired = paths["root"] / "lib"
    repaired.mkdir()
    for key in repair:
        paths[key] = paths[key].rename(repaired / paths[key].name)
    attempts.clear()
    libraries = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert Path(libraries.nvjitlink_path) == paths["nvjitlink"]
    assert attempts == [paths[key] for key in repair]
    for path, handle in loaded.items():
        assert _toolkit._EXACT_LIBRARY_HANDLES[path] is handle


@pytest.mark.parametrize(
    "platform_tag,library_directory",
    [("win-amd64", "bin/x86_64"), ("win-arm64", "bin/arm64")],
)
def test_windows_scopes_pathfinder_to_the_selected_wheel_installation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform_tag: str,
    library_directory: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    monkeypatch.setattr(
        _toolkit.sysconfig, "get_platform", lambda: platform_tag
    )
    site = tmp_path / "target"
    paths = _write_complete_toolkit(
        site / "nvidia" / "cu13", 13040, library_dir_name=library_directory
    )
    calls = []

    def probe(root, candidates, headers, wheel_site):
        calls.append((root, tuple(candidates), wheel_site))
        return [files[0] for files in candidates.values()]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    candidates, _ = _toolkit._toolkit_root_candidates(
        paths["include"], major=13, minor=4
    )
    assert candidates is not None
    assert calls == [(paths["root"], ("nvrtc", "nvJitLink"), site)]


@pytest.mark.parametrize("kind", ["builtins", "nvjitlink"])
def test_windows_skips_escaped_alternate_with_valid_same_root_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_complete_toolkit(
        tmp_path / "toolkit", 13040, library_dir_name="bin"
    )
    other = paths["root"] / "lib"
    other.mkdir()
    outside = tmp_path / paths[kind].name
    outside.touch()
    try:
        (other / outside.name).symlink_to(outside)
    except OSError:
        pytest.skip("creating a file symlink requires Windows Developer Mode")
    if kind == "builtins":
        (other / paths["nvrtc"].name).touch()
    attempts, _ = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(13, 4), nvjitlink_version=(13, 5)
    )
    observed = []

    def probe(root, candidates, headers, wheel_site):
        observed.append(candidates)
        return [files[0] for files in candidates.values()]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    _toolkit.preload_toolkit_compiler_libraries((paths["include"],))
    assert observed == [
        {
            "nvrtc": [(str(paths["nvrtc"]), str(paths["builtins"]))],
            "nvJitLink": [(str(paths["nvjitlink"]),)],
        }
    ]
    assert attempts == [
        paths[name] for name in ("builtins", "nvrtc", "nvjitlink")
    ]


@pytest.mark.parametrize("kind", ["nvrtc", "nvjitlink", "builtins"])
def test_windows_rejects_cuda13_component_beside_cuda12_wheels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="nt", path=os.path)
    )
    paths = _write_split_wheel_toolkit(
        tmp_path / "site-packages" / "nvidia", 12090
    )
    foreign = _write_complete_toolkit(paths["root"] / "cu13", 13020)
    probe = {"nvrtc": str(paths["nvrtc"]), "nvjitlink": str(paths["nvjitlink"])}
    if kind == "builtins":
        paths[kind].unlink()
        try:
            paths[kind].symlink_to(foreign[kind])
        except OSError:
            pytest.skip(
                "creating a file symlink requires Windows Developer Mode"
            )
    else:
        probe[kind] = str(foreign[kind])
    attempts, pathfinder_calls = _patch_compiler_loaders(
        monkeypatch, paths, nvrtc_version=(12, 9), nvjitlink_version=(12, 9)
    )
    monkeypatch.setattr(
        _toolkit,
        "_windows_compiler_paths",
        lambda root, names, headers, *args, **kwargs: [
            (probe["nvrtc"], str(paths["builtins"]))
            if name == "nvrtc"
            else (probe["nvjitlink"],)
            for name in names
        ],
    )
    with pytest.raises(RuntimeError, match="library escapes"):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert not attempts and not pathfinder_calls
    assert _toolkit._PROCESS_TOOLKIT_SELECTION is None


@pytest.mark.parametrize(
    "os_name,diagnostic",
    [("nt", "library escapes"), ("posix", "missing nvJitLink")],
)
def test_preload_rejects_split_wheel_components_from_later_nvidia_anchor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    os_name: str,
    diagnostic: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name=os_name, path=os.path)
    )
    first = _write_split_wheel_toolkit(
        tmp_path / "first" / "site-packages" / "nvidia",
        12090,
    )
    second = _write_split_wheel_toolkit(
        tmp_path / "second" / "site-packages" / "nvidia",
        12090,
    )
    if os_name == "posix":
        first["nvjitlink"].unlink()
    probed_roots = []

    def probe(root, candidates, headers, wheel_site=None, *, exact=False):
        probed_roots.append(root)
        if "nvrtc" in candidates:
            return [(str(first["nvrtc"]), str(first["builtins"]))]
        return [(str(second["nvjitlink"]),)]

    monkeypatch.setattr(_toolkit, "_windows_compiler_paths", probe)
    attempts: list[Path] = []
    monkeypatch.setattr(
        _toolkit.ctypes,
        "CDLL",
        lambda path, *, mode: attempts.append(Path(path)),
    )
    monkeypatch.setattr(
        cuda.pathfinder,
        "load_nvidia_dynamic_lib",
        lambda kind: pytest.fail(f"unexpected fallback load for {kind}"),
    )

    with pytest.raises(RuntimeError, match=diagnostic):
        _toolkit.preload_toolkit_compiler_libraries(
            (first["include"], second["include"])
        )

    expected_roots = (
        [first["root"] / "cuda_nvrtc", first["root"] / "nvjitlink"]
        if os_name == "nt"
        else []
    )
    assert probed_roots == expected_roots
    assert attempts == []


def test_preload_rejects_nvrtc_without_adjacent_builtins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "toolkit"
    include_dir = root / "include"
    lib_dir = root / "lib"
    _write_cuda_header(include_dir, 13020)
    lib_dir.mkdir()
    _library_path(lib_dir, "nvrtc", 13).touch()
    _library_path(lib_dir, "nvJitLink", 13).touch()
    monkeypatch.setattr(
        _toolkit,
        "_windows_compiler_paths",
        lambda *args: pytest.fail("unexpected probe without NVRTC builtins"),
    )
    monkeypatch.setattr(
        _toolkit.ctypes,
        "CDLL",
        lambda path, *, mode: pytest.fail(f"unexpected load of {path}"),
    )

    with pytest.raises(RuntimeError, match="without adjacent builtins"):
        _toolkit.preload_toolkit_compiler_libraries((include_dir,))


@pytest.mark.parametrize("os_name", ["posix", "nt"])
def test_preload_stops_if_nvrtc_fails_after_builtins_becomes_global(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, os_name: str
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name=os_name, path=os.path)
    )
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    alternate = paths["root"] / "lib64"
    alternate.mkdir()
    for name in ("nvrtc", "builtins"):
        (alternate / paths[name].name).touch()
    attempts, pathfinder_calls = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 2),
        nvjitlink_version=(13, 2),
        failures={paths["nvrtc"]: "NVRTC load failed"},
    )

    with pytest.raises(
        RuntimeError,
        match="failed loading same-root NVRTC after its builtins library",
    ):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert attempts == [paths["builtins"], paths["nvrtc"]]
    assert pathfinder_calls == []
    assert _toolkit._PROCESS_TOOLKIT_SELECTION == (
        str(paths["root"].resolve()),
        (13, 2),
    )


def test_preload_tries_nvjitlink_candidates_only_within_selected_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # POSIX can try a second filename. Windows Pathfinder selects one DLL.
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name="posix", path=os.path)
    )
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    lib64 = paths["root"] / "lib64"
    lib64.mkdir()
    second_nvjitlink = _library_path(lib64, "nvJitLink", 13)
    second_nvjitlink.touch()
    attempts, _ = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 2),
        nvjitlink_version=(13, 3),
        actual_nvjitlink=second_nvjitlink,
        failures={paths["nvjitlink"]: "first candidate unavailable"},
    )

    libraries = _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert attempts == [
        paths["builtins"],
        paths["nvrtc"],
        paths["nvjitlink"],
        second_nvjitlink,
    ]
    assert libraries.nvjitlink_path == str(second_nvjitlink)


@pytest.mark.parametrize("kind", ["nvrtc", "nvJitLink"])
def test_preload_rejects_pathfinder_library_from_another_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kind: str,
) -> None:
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    version = (13, 2)
    mismatched = (
        tmp_path
        / "other"
        / (paths["nvrtc"].name if kind == "nvrtc" else paths["nvjitlink"].name)
    )
    _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=version,
        nvjitlink_version=version,
        actual_nvrtc=mismatched if kind == "nvrtc" else None,
        actual_nvjitlink=mismatched if kind == "nvJitLink" else None,
    )

    with pytest.raises(
        RuntimeError,
        match=rf"process uses .* for {kind}",
    ):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))


def test_preload_rejects_nvrtc_version_mismatched_with_headers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 1),
        nvjitlink_version=(13, 2),
    )

    with pytest.raises(
        RuntimeError,
        match=(
            r"headers report Toolkit 13\.2, "
            r"but loaded NVRTC .* reports 13\.1"
        ),
    ):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))


@pytest.mark.parametrize("actual_version", [(12, 8), (13, 1)])
def test_preload_rejects_incompatible_same_root_nvjitlink_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    actual_version: tuple[int, int],
) -> None:
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=(13, 2),
        nvjitlink_version=actual_version,
    )

    with pytest.raises(
        RuntimeError,
        match=(
            r"headers report Toolkit 13\.2, but loaded nvJitLink .* reports "
            rf"{actual_version[0]}\.{actual_version[1]}"
        ),
    ):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))


@pytest.mark.parametrize("os_name", ["posix", "nt"])
def test_process_global_toolkit_selection_rejects_a_later_root_or_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    os_name: str,
) -> None:
    monkeypatch.setattr(
        _toolkit, "os", SimpleNamespace(name=os_name, path=os.path)
    )
    first = _write_complete_toolkit(tmp_path / "first", 13040)
    second = _write_complete_toolkit(tmp_path / "second", 13040)
    _patch_compiler_loaders(
        monkeypatch,
        first,
        nvrtc_version=(13, 4),
        nvjitlink_version=(13, 5),
    )
    _toolkit.preload_toolkit_compiler_libraries((first["include"],))

    monkeypatch.setattr(
        _toolkit,
        "_toolkit_root_candidates",
        lambda *args, **kwargs: pytest.fail(
            "probing a different toolkit after selection"
        ),
    )
    with pytest.raises(RuntimeError, match="resolved headers select different"):
        _toolkit.preload_toolkit_compiler_libraries((second["include"],))
    (first["include"] / "cuda_runtime_api.h").write_text(
        "#define CUDART_VERSION 13050\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"resolved headers report 13\.5"):
        _toolkit.preload_toolkit_compiler_libraries((first["include"],))


def test_toolkit_version_rejects_disagreeing_header_roots(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first" / "include"
    second = tmp_path / "second" / "include"
    _write_cuda_header(first, 13020)
    _write_cuda_header(second, 12080)

    with pytest.raises(RuntimeError, match="disagree on Toolkit version"):
        _toolkit.preload_toolkit_compiler_libraries((first, second))


def test_toolkit_version_rejects_unparseable_selected_header(
    tmp_path: Path,
) -> None:
    include_dir = tmp_path / "toolkit" / "include"
    include_dir.mkdir(parents=True)
    (include_dir / "cuda_runtime_api.h").write_text(
        "// no CUDART_VERSION\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="failed parsing CUDART_VERSION"):
        _toolkit.preload_toolkit_compiler_libraries((include_dir,))


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX symbolic links")
def test_preload_rejects_library_symlink_escaping_toolkit_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _write_complete_toolkit(tmp_path / "toolkit", 13020)
    version = (13, 2)
    outside = tmp_path / "outside" / paths["nvjitlink"].name
    outside.parent.mkdir()
    outside.touch()
    paths["nvjitlink"].unlink()
    paths["nvjitlink"].symlink_to(outside)
    attempts, pathfinder_calls = _patch_compiler_loaders(
        monkeypatch,
        paths,
        nvrtc_version=version,
        nvjitlink_version=version,
    )

    with pytest.raises(RuntimeError, match="library escapes"):
        _toolkit.preload_toolkit_compiler_libraries((paths["include"],))

    assert attempts == [paths["builtins"], paths["nvrtc"]]
    assert pathfinder_calls == []
