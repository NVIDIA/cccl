# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import re
import shutil
import stat
import subprocess
import venv
from pathlib import Path

import pytest

from ....support.paths import REPO_ROOT


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _cmake_executable() -> str:
    cmake_exe = shutil.which("cmake")
    assert cmake_exe is not None, "cmake executable is required"
    return cmake_exe


def _toolchain_cmake_args(need_compilers: bool = False) -> list[str]:
    args: list[str] = []
    found_c = None
    found_cxx = None
    if need_compilers:
        c_candidates = (
            [os.environ["CC"]]
            if os.environ.get("CC")
            else ["cc", "gcc", "clang", "cl"]
        )
        cxx_candidates = (
            [os.environ["CXX"]]
            if os.environ.get("CXX")
            else ["c++", "g++", "clang++", "cl"]
        )
        for cand in c_candidates:
            found_c = shutil.which(cand)
            if found_c:
                args.append(f"-DCMAKE_C_COMPILER={found_c}")
                break
        for cand in cxx_candidates:
            found_cxx = shutil.which(cand)
            if found_cxx:
                args.append(f"-DCMAKE_CXX_COMPILER={found_cxx}")
                break

    # On Windows, Ninja requires MSVC/Clang in the environment; fall back to
    # CMake's default Visual Studio generator when compilers were not resolved.
    allow_ninja = (
        os.name != "nt"
        or not need_compilers
        or (found_c is not None and found_cxx is not None)
    )
    gen = os.environ.get("CMAKE_GENERATOR", "")
    if os.environ.get("CMAKE_MAKE_PROGRAM"):
        args.append(f"-DCMAKE_MAKE_PROGRAM={os.environ['CMAKE_MAKE_PROGRAM']}")
    elif gen:
        if "Ninja" in gen:
            for ninja_tool in ("ninja", "ninja-build"):
                found_ninja = shutil.which(ninja_tool)
                if found_ninja:
                    args.append(f"-DCMAKE_MAKE_PROGRAM={found_ninja}")
                    break
        elif gen == "Unix Makefiles" and os.name != "nt":
            for make_tool in ("gmake", "make"):
                found_make = shutil.which(make_tool)
                if found_make:
                    args.append(f"-DCMAKE_MAKE_PROGRAM={found_make}")
                    break
    else:
        found_ninja = None
        if allow_ninja:
            for ninja_tool in ("ninja", "ninja-build"):
                found_ninja = shutil.which(ninja_tool)
                if found_ninja:
                    args.extend(
                        ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={found_ninja}"]
                    )
                    break
        if not found_ninja and os.name != "nt":
            for make_tool in ("gmake", "make"):
                found_make = shutil.which(make_tool)
                if found_make:
                    args.extend(
                        [
                            "-G",
                            "Unix Makefiles",
                            f"-DCMAKE_MAKE_PROGRAM={found_make}",
                        ]
                    )
                    break
    return args


def test_cmake_reconfigures_external_build_inputs(tmp_path):
    cmake_exe = _cmake_executable()
    source = tmp_path / "source"
    build = tmp_path / "build"
    caller = tmp_path / "调用者"
    for directory in (source, build, caller):
        directory.mkdir()

    helper = REPO_ROOT / "tile/cpp/cmake/resolve-build-input.cmake"
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.21)
project(check_build_inputs NONE)
set(CCCL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}")
include("{helper.as_posix()}")
_cuda_coop_tile_resolve_build_input(CUDA_COOP_TILE_SDK_ROOT PATH "SDK")
_cuda_coop_tile_resolve_build_input(
  CUDA_COOP_TILE_INTERFACE_TRANSLATOR FILEPATH "translator")
file(WRITE "${{CMAKE_BINARY_DIR}}/resolved.txt"
  "${{CUDA_COOP_TILE_SDK_ROOT}}\n${{CUDA_COOP_TILE_INTERFACE_TRANSLATOR}}")
""",
        encoding="utf-8",
    )
    for location in (caller / "first", build / "first", caller / "second"):
        (location / "sdk").mkdir(parents=True)
        (location / "translate").touch()

    def configure(selection, *flags):
        env = os.environ | {
            "CUDA_COOP_TILE_SDK_ROOT": f"{selection}/sdk",
            "CUDA_COOP_TILE_INTERFACE_TRANSLATOR": f"{selection}/translate",
        }
        subprocess.run(
            [cmake_exe, "-S", source, "-B", build, *flags],
            env=env,
            cwd=caller,
            check=True,
        )
        return [
            Path(line)
            for line in (build / "resolved.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    first = [build / "first/sdk", build / "first/translate"]
    second = [caller / "second/sdk", caller / "second/translate"]
    assert configure("first") == first
    assert configure("second") == second
    assert configure("second", "-DCUDA_COOP_TILE_SDK_ROOT=first/sdk") == [
        first[0],
        second[1],
    ]
    assert configure(
        "first", "-DCUDA_COOP_TILE_INTERFACE_TRANSLATOR=second/translate"
    ) == [
        first[0],
        second[1],
    ]
    assert configure("first") == [first[0], second[1]]


def test_cmake_requires_only_the_external_translator(tmp_path):
    cmake_exe = _cmake_executable()
    toolchain_args = _toolchain_cmake_args(need_compilers=True)
    env = os.environ.copy()
    for name in (
        "CUDA_COOP_TILE_SDK_ROOT",
        "CUDA_COOP_TILE_INTERFACE_TRANSLATOR",
    ):
        env.pop(name, None)
    raw_entries = [
        entry for entry in env.get("PATH", "").split(os.pathsep) if entry
    ]
    removed_entries = [
        entry
        for entry in raw_entries
        if shutil.which("cuda-tile-translate", path=entry) is not None
    ]
    kept_path = os.pathsep.join(
        entry for entry in raw_entries if entry not in removed_entries
    )
    if os.name != "nt" and any(
        shutil.which(tool, path=entry) is not None
        and shutil.which(tool, path=kept_path) is None
        for entry in removed_entries
        for tool in ("as", "ld", "sh")
    ):
        pytest.skip(
            "cuda-tile-translate shares a PATH directory with "
            "core toolchain utilities"
        )
    env["PATH"] = kept_path
    result = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            tmp_path,
            "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON",
            *toolchain_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "CUDA_COOP_TILE_INTERFACE_TRANSLATOR" in _collapse_ws(result.stderr)
    cache = (
        (tmp_path / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    )
    assert "CUDA_COOP_TILE_SDK_ROOT:PATH=" in cache
    assert "CUDA_COOP_TILE_INTERFACE_TRANSLATOR:FILEPATH=" in cache


def _make_executable(path: Path) -> Path:
    if os.name == "nt" and path.suffix.lower() != ".exe":
        path = path.with_suffix(".exe")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_cmake_discovers_translator_from_path_and_python(tmp_path):
    cmake_exe = _cmake_executable()
    toolchain_args = _toolchain_cmake_args()
    source = tmp_path / "source"
    source.mkdir()
    helper = REPO_ROOT / "tile/cpp/cmake/resolve-build-input.cmake"
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.21)
project(check_translator_discovery NONE)
set(CCCL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}")
include("{helper.as_posix()}")
_cuda_coop_tile_resolve_build_input(
  CUDA_COOP_TILE_INTERFACE_TRANSLATOR FILEPATH "translator")
set(_rejected "")
if (NOT CUDA_COOP_TILE_INTERFACE_TRANSLATOR)
  _cuda_coop_tile_discover_translator(
    CUDA_COOP_TILE_INTERFACE_TRANSLATOR
    _rejected
  )
endif()
file(WRITE "${{CMAKE_BINARY_DIR}}/translator.txt"
  "${{CUDA_COOP_TILE_INTERFACE_TRANSLATOR}}")
file(WRITE "${{CMAKE_BINARY_DIR}}/rejected.txt" "${{_rejected}}")
""",
        encoding="utf-8",
    )

    in_source_bin = source / "bin"
    in_source_translator = _make_executable(
        in_source_bin / "cuda-tile-translate"
    )
    path_bin = tmp_path / "path-bin"
    path_translator = _make_executable(path_bin / "cuda-tile-translate")
    explicit_translator = _make_executable(
        tmp_path / "explicit" / "cuda-tile-translate"
    )

    base_path = [
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry and shutil.which("cuda-tile-translate", path=entry) is None
    ]
    env = os.environ.copy()
    for name in (
        "CUDA_COOP_TILE_INTERFACE_TRANSLATOR",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "Python3_ROOT_DIR",
    ):
        env.pop(name, None)

    # When only an in-source translator exists, discovery warns and reports it.
    env_in_source_only = env.copy()
    env_in_source_only["PATH"] = os.pathsep.join(
        [str(in_source_bin), *base_path]
    )
    build_in_source = tmp_path / "build-in-source"
    result_in_source = subprocess.run(
        [
            cmake_exe,
            "-S",
            source,
            "-B",
            build_in_source,
            "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON",
            *toolchain_args,
        ],
        env=env_in_source_only,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Ignoring cuda-tile-translate inside" in _collapse_ws(
        result_in_source.stderr
    )
    assert (build_in_source / "translator.txt").read_text(
        encoding="utf-8"
    ) == ""
    assert (
        Path((build_in_source / "rejected.txt").read_text(encoding="utf-8"))
        == in_source_translator.resolve()
    )

    # In-source PATH entries are skipped in favor of outside-source entries.
    env["PATH"] = os.pathsep.join(
        [str(in_source_bin), str(path_bin), *base_path]
    )
    build_path = tmp_path / "build-path"
    result_path = subprocess.run(
        [
            cmake_exe,
            "-S",
            source,
            "-B",
            build_path,
            "-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON",
            *toolchain_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Ignoring cuda-tile-translate inside" in _collapse_ws(
        result_path.stderr
    )
    assert (
        Path((build_path / "translator.txt").read_text(encoding="utf-8"))
        == path_translator.resolve()
    )

    # Python environment scripts directory wins over PATH even when both exist.
    venv_dir = tmp_path / "venv"
    venv.create(venv_dir, with_pip=False)
    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    scripts_dir = Path(
        subprocess.check_output(
            [
                str(venv_python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('scripts'))",
            ],
            env=env,
            text=True,
        ).strip()
    )
    assert scripts_dir.resolve().is_relative_to(tmp_path.resolve())
    scripts_translator = _make_executable(scripts_dir / "cuda-tile-translate")

    build_py = tmp_path / "build-py"
    subprocess.run(
        [
            cmake_exe,
            "-S",
            source,
            "-B",
            build_py,
            f"-DPython_EXECUTABLE={venv_python}",
            *toolchain_args,
        ],
        env=env,
        check=True,
    )
    assert (
        Path((build_py / "translator.txt").read_text(encoding="utf-8"))
        == scripts_translator.resolve()
    )

    # Active VIRTUAL_ENV (without -DPython_EXECUTABLE or venv scripts on PATH)
    # also discovers the environment scripts directory ahead of PATH.
    env_venv = env.copy()
    env_venv["VIRTUAL_ENV"] = str(venv_dir)
    build_venv = tmp_path / "build-venv"
    subprocess.run(
        [
            cmake_exe,
            "-S",
            source,
            "-B",
            build_venv,
            *toolchain_args,
        ],
        env=env_venv,
        check=True,
    )
    assert (
        Path((build_venv / "translator.txt").read_text(encoding="utf-8"))
        == scripts_translator.resolve()
    )

    # Explicit environment variable takes precedence over Python and PATH.
    env_explicit = env.copy()
    env_explicit["CUDA_COOP_TILE_INTERFACE_TRANSLATOR"] = str(
        explicit_translator
    )
    build_explicit = tmp_path / "build-explicit"
    subprocess.run(
        [
            cmake_exe,
            "-S",
            source,
            "-B",
            build_explicit,
            f"-DPython_EXECUTABLE={venv_python}",
            *toolchain_args,
        ],
        env=env_explicit,
        check=True,
    )
    assert (
        Path((build_explicit / "translator.txt").read_text(encoding="utf-8"))
        == explicit_translator.resolve()
    )


def test_cmake_discovers_cuda_13_5_toolkit(tmp_path):
    cmake_exe = _cmake_executable()
    scratch_args = _toolchain_cmake_args()
    full_args = _toolchain_cmake_args(need_compilers=True)
    source = tmp_path / "source"
    source.mkdir()
    helper = REPO_ROOT / "tile/cpp/cmake/resolve-build-input.cmake"
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.21)
project(check_cuda_discovery NONE)
include("{helper.as_posix()}")
_cuda_coop_tile_discover_cuda_13_5(_cuda_root)
file(WRITE "${{CMAKE_BINARY_DIR}}/cuda_root.txt" "${{_cuda_root}}")
""",
        encoding="utf-8",
    )

    def make_toolkit(root: Path, cudart_version: int) -> Path:
        _make_executable(root / "bin" / "nvcc")
        _make_executable(root / "bin" / "tileiras")
        (root / "include").mkdir(parents=True, exist_ok=True)
        (root / "include" / "cuda_runtime_api.h").write_text(
            f"#define CUDART_VERSION {cudart_version}\n",
            encoding="utf-8",
        )
        return root

    def make_json_only_toolkit(root: Path, version_str: str) -> Path:
        _make_executable(root / "bin" / "nvcc")
        _make_executable(root / "bin" / "tileiras")
        (root / "version.json").write_text(
            f'{{\n  "cuda": {{\n    "version": "{version_str}"\n  }}\n}}\n',
            encoding="utf-8",
        )
        return root

    ctk_13_3 = make_toolkit(tmp_path / "cuda-13.3", 13030)
    ctk_13_6_header_mixed = make_toolkit(tmp_path / "cuda-13.6-hdr", 13060)
    (ctk_13_6_header_mixed / "version.json").write_text(
        "{\n"
        '  "cuda": {"version": "13.6.0"},\n'
        '  "libcublas": {"version": "13.5.1.0"}\n'
        "}\n",
        encoding="utf-8",
    )
    ctk_13_6_json_only_mixed = make_json_only_toolkit(
        tmp_path / "cuda-13.6-json", "13.6.0"
    )
    (ctk_13_6_json_only_mixed / "version.json").write_text(
        "{\n"
        '  "cuda": {"version": "13.6.0"},\n'
        '  "libcublas": {"version": "13.5.1.0"}\n'
        "}\n",
        encoding="utf-8",
    )
    ctk_13_5_path = make_toolkit(tmp_path / "cuda-13.5-path", 13050)
    ctk_13_5_v = make_toolkit(tmp_path / "cuda-13.5-v", 13050)
    ctk_13_5_json = make_json_only_toolkit(
        tmp_path / "cuda-13.5-json", "13.5.37"
    )

    # Shadow any system nvcc by prepending a non-13.5 toolkit bin directory
    # rather than removing PATH entries that may also hold compilers/binutils.
    base_path = [
        str(ctk_13_3 / "bin"),
        *[
            entry
            for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry
        ],
    ]
    env = os.environ.copy()
    for key in (
        "CMAKE_PREFIX_PATH",
        "CMAKE_PROGRAM_PATH",
        "CUDACXX",
        "CMAKE_CUDA_COMPILER",
        "CUDAToolkit_ROOT",
        "CUDA_COOP_TILE_CUDA_ROOT",
        "CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_TOOLKIT_PATH",
        "CUDA_PATH_V13_5",
    ):
        env.pop(key, None)
    env["PATH"] = os.pathsep.join(base_path)
    # Neither a 13.6 header toolkit nor a JSON-only 13.6 toolkit with a 13.5.x
    # component may match as CUDA 13.5.
    env["CUDA_ROOT"] = str(ctk_13_6_header_mixed)
    env["CUDA_HOME"] = str(ctk_13_6_json_only_mixed)
    env["CUDA_TOOLKIT_PATH"] = str(ctk_13_3)
    # Trailing separator (including Windows backslash) is normalized cleanly.
    trailing_sep = "\\" if os.name == "nt" else "/"
    env["CUDA_PATH_V13_5"] = f"{ctk_13_5_v}{trailing_sep}"

    build = tmp_path / "build-discover"
    subprocess.run(
        [cmake_exe, "-S", source, "-B", build, *scratch_args],
        env=env,
        check=True,
    )
    assert (
        Path((build / "cuda_root.txt").read_text(encoding="utf-8"))
        == ctk_13_5_v
    )

    # A CUDA 13.5 nvcc on PATH wins over CUDA_PATH_V13_5 and standard defaults.
    env_path_nvcc = env.copy()
    env_path_nvcc["PATH"] = os.pathsep.join(
        [str(ctk_13_5_path / "bin"), *base_path]
    )
    build_path_nvcc = tmp_path / "build-path-nvcc"
    subprocess.run(
        [cmake_exe, "-S", source, "-B", build_path_nvcc, *scratch_args],
        env=env_path_nvcc,
        check=True,
    )
    assert (
        Path((build_path_nvcc / "cuda_root.txt").read_text(encoding="utf-8"))
        == ctk_13_5_path
    )

    # Windows backslash paths in CUDACXX must not trigger macro escape errors.
    env_win_cudacxx = env.copy()
    env_win_cudacxx["CUDACXX"] = (
        r"C:\Program Files\Nonexistent NVIDIA Toolkit\CUDA\v13.5\bin\nvcc.exe"
    )
    build_win_cudacxx = tmp_path / "build-win-cudacxx"
    subprocess.run(
        [cmake_exe, "-S", source, "-B", build_win_cudacxx, *scratch_args],
        env=env_win_cudacxx,
        check=True,
    )
    assert (
        Path((build_win_cudacxx / "cuda_root.txt").read_text(encoding="utf-8"))
        == ctk_13_5_v
    )

    # A valid explicit CUDA_COOP_TILE_CUDA_ROOT (including version.json-only)
    # wins over CUDA_HOME and a competing 13.5 nvcc on PATH.
    env_good_explicit = env_path_nvcc.copy()
    env_good_explicit["CUDA_HOME"] = str(ctk_13_5_v)
    env_good_explicit["CUDA_COOP_TILE_CUDA_ROOT"] = str(ctk_13_5_json)
    build_good_explicit = tmp_path / "build-good-explicit"
    subprocess.run(
        [cmake_exe, "-S", source, "-B", build_good_explicit, *scratch_args],
        env=env_good_explicit,
        check=True,
    )
    assert (
        Path(
            (build_good_explicit / "cuda_root.txt").read_text(encoding="utf-8")
        )
        == ctk_13_5_json
    )

    if os.name != "nt":
        ctk_colon = make_toolkit(tmp_path / "cuda:13.5", 13050)
        env_colon = env.copy()
        env_colon["CUDA_ROOT"] = f"{ctk_colon}/"
        build_colon = tmp_path / "build-colon"
        subprocess.run(
            [cmake_exe, "-S", source, "-B", build_colon, *scratch_args],
            env=env_colon,
            check=True,
        )
        assert (
            Path((build_colon / "cuda_root.txt").read_text(encoding="utf-8"))
            == ctk_colon
        )

    # Explicit CUDA_COOP_TILE_CUDA_ROOT fails closed even when a valid 13.5
    # nvcc sits on PATH.
    translator = _make_executable(
        tmp_path / "ext-translator" / "cuda-tile-translate"
    )
    env_bad_explicit = env_path_nvcc.copy()
    env_bad_explicit["CUDA_COOP_TILE_CUDA_ROOT"] = str(ctk_13_3)
    env_bad_explicit["CUDA_COOP_TILE_INTERFACE_TRANSLATOR"] = str(translator)
    build_bad_explicit = tmp_path / "build-bad-explicit"
    bad_result = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_bad_explicit,
            *full_args,
        ],
        env=env_bad_explicit,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_result.returncode != 0
    assert "CUDA_COOP_TILE_CUDA_ROOT must name a CUDA 13.5 toolkit" in (
        _collapse_ws(bad_result.stderr)
    )

    # Explicit CUDA_COOP_TILE_CUDA_ROOT is still validated when CUDACXX is set.
    env_bad_with_cudacxx = env_bad_explicit.copy()
    env_bad_with_cudacxx["CUDACXX"] = str(
        _make_executable(ctk_13_5_path / "bin" / "nvcc")
    )
    build_bad_cudacxx = tmp_path / "build-bad-cudacxx"
    bad_cudacxx_result = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_bad_cudacxx,
            *full_args,
        ],
        env=env_bad_with_cudacxx,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cudacxx_result.returncode != 0
    assert "CUDA_COOP_TILE_CUDA_ROOT must name a CUDA 13.5 toolkit" in (
        _collapse_ws(bad_cudacxx_result.stderr)
    )

    # When CUDA compilation is enabled (CUDA_COOP_TILE_BUILD_TESTS=ON),
    # disagreement between CUDA_COOP_TILE_CUDA_ROOT and CUDACXX fails closed.
    env_disagree = env_bad_with_cudacxx.copy()
    env_disagree["CUDA_COOP_TILE_CUDA_ROOT"] = str(ctk_13_5_v)
    build_disagree = tmp_path / "build-disagree-cudacxx"
    disagree_result = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_disagree,
            "-DCUDA_COOP_TILE_BUILD_TESTS=ON",
            *full_args,
        ],
        env=env_disagree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert disagree_result.returncode != 0
    assert "disagrees with the CUDA compiler toolkit" in _collapse_ws(
        disagree_result.stderr
    )


def test_tile_configure_validates_toolkit_selection(tmp_path):
    raw_real_root = os.environ.get("CUDA_COOP_TILE_CUDA_ROOT") or (
        "/usr/local/cuda-13.5"
        if Path("/usr/local/cuda-13.5/bin/tileiras").is_file()
        else None
    )
    if not raw_real_root or not Path(raw_real_root).is_dir():
        pytest.skip("requires a real CUDA 13.5 toolkit for FindCUDAToolkit")
    real_root = Path(raw_real_root).resolve()

    cmake_exe = _cmake_executable()
    full_args = _toolchain_cmake_args(need_compilers=True)
    ext_dir = tmp_path / "ext-translator"
    ext_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        translator = ext_dir / "cuda-tile-translate.cmd"
        translator.write_text(
            "@echo off\r\n"
            'if not "%PYTHONPATH%"=="" exit /b 1\r\n'
            'if not "%PYTHONNOUSERSITE%"=="" exit /b 1\r\n'
            ":loop\r\n"
            'if "%~1"=="" exit /b 1\r\n'
            'if "%~1"=="-o" (type nul > "%~2" & exit /b 0)\r\n'
            "shift\r\n"
            "goto loop\r\n",
            encoding="utf-8",
        )
    else:
        translator = ext_dir / "cuda-tile-translate"
        translator.write_text(
            "#!/bin/sh\n"
            '[ -z "$PYTHONPATH" ] || exit 1\n'
            '[ -z "$PYTHONNOUSERSITE" ] || exit 1\n'
            "while [ $# -gt 0 ]; do\n"
            '  if [ "$1" = "-o" ]; then : > "$2"; exit 0; fi\n'
            "  shift\n"
            "done\n"
            "exit 1\n",
            encoding="utf-8",
        )
        translator.chmod(translator.stat().st_mode | stat.S_IXUSR)
    competing_nvcc = _make_executable(tmp_path / "cuda-13.3" / "bin" / "nvcc")

    env = os.environ.copy()
    for key in (
        "CMAKE_PREFIX_PATH",
        "CMAKE_PROGRAM_PATH",
        "CUDACXX",
        "CMAKE_CUDA_COMPILER",
        "CUDAToolkit_ROOT",
        "CUDA_COOP_TILE_CUDA_ROOT",
        "CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_TOOLKIT_PATH",
        "CUDA_PATH_V13_5",
    ):
        env.pop(key, None)
    env["CUDA_ROOT"] = str(real_root)
    env["CUDACXX"] = str(competing_nvcc)
    env["CUDA_COOP_TILE_INTERFACE_TRANSLATOR"] = str(translator)

    # 1. With tests off, discovered CUDA_ROOT configures through FindCUDAToolkit
    # even when CUDACXX and -DCMAKE_CUDA_COMPILER name a competing non-13.5
    # nvcc, preserves the cached CMAKE_CUDA_COMPILER, and clears PYTHONPATH and
    # PYTHONNOUSERSITE when running cuda-tile-translate.
    build_ok = tmp_path / "build-real-ok"
    subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_ok,
            f"-DCMAKE_CUDA_COMPILER={competing_nvcc}",
            *full_args,
        ],
        env=env,
        check=True,
    )
    cache_lines = (
        (build_ok / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    )
    bin_entries = [
        line.split("=", 1)[1]
        for line in cache_lines
        if line.startswith("CUDAToolkit_BIN_DIR:")
    ]
    assert len(bin_entries) == 1
    assert Path(bin_entries[0]).resolve() == (real_root / "bin").resolve()
    compiler_entries = [
        line.split("=", 1)[1]
        for line in cache_lines
        if line.startswith("CMAKE_CUDA_COMPILER:")
    ]
    assert len(compiler_entries) == 1
    assert Path(compiler_entries[0]) == competing_nvcc

    cmake_cmd_entries = [
        line.split("=", 1)[1]
        for line in cache_lines
        if line.startswith("CMAKE_COMMAND:")
    ]
    real_cmake_cmd = cmake_cmd_entries[0] if cmake_cmd_entries else cmake_exe
    isolated_build_env = env | {
        "PYTHONPATH": str(tmp_path / "isolated-build-site"),
        "PYTHONNOUSERSITE": "1",
    }
    subprocess.run(
        [
            real_cmake_cmd,
            "--build",
            build_ok,
            "--target",
            "cuda_coop_tile_interface",
        ],
        env=isolated_build_env,
        check=True,
    )
    assert (build_ok / "cpp" / "cuda_coop_tile.tilebc").is_file()

    # 2. Reconfiguring the cached build directory with a different
    # CUDAToolkit_ROOT fails closed instead of silently reusing the cache.
    other_root = tmp_path / "other-cuda-13.5"
    _make_executable(other_root / "bin" / "tileiras")
    reconfig = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_ok,
            f"-DCUDAToolkit_ROOT={other_root}",
            *full_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reconfig.returncode != 0
    assert "fresh build directory" in _collapse_ws(reconfig.stderr)

    # Reconfiguring a build directory whose first configure cached an older
    # (< 13.5) toolkit and failed also diagnoses the stale cache before
    # FindCUDAToolkit short-circuits on CUDAToolkit_BIN_DIR.
    old_ctk = tmp_path / "cached-cuda-13.3"
    (old_ctk / "bin").mkdir(parents=True, exist_ok=True)
    (old_ctk / "include").mkdir(parents=True, exist_ok=True)
    (old_ctk / "include" / "cuda_runtime.h").write_text(
        "#define CUDART_VERSION 13030\n",
        encoding="utf-8",
    )
    (old_ctk / "version.json").write_text(
        '{\n  "cuda": {"version": "13.3.0"}\n}\n',
        encoding="utf-8",
    )
    build_old_cached = tmp_path / "build-old-cached"
    first_old = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_old_cached,
            f"-DCUDAToolkit_ROOT={old_ctk}",
            *full_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert first_old.returncode != 0
    reconfig_from_old = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            build_old_cached,
            f"-DCUDAToolkit_ROOT={real_root}",
            *full_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reconfig_from_old.returncode != 0
    assert "fresh build directory" in _collapse_ws(reconfig_from_old.stderr)

    # 3. A mistyped CUDAToolkit_ROOT fails closed even when real 13.5 sits on
    # PATH.
    env_with_13_5_path = env.copy()
    env_with_13_5_path["PATH"] = (
        f"{real_root / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    )
    typo_result = subprocess.run(
        [
            cmake_exe,
            "-S",
            REPO_ROOT / "tile",
            "-B",
            tmp_path / "build-typo",
            f"-DCUDAToolkit_ROOT={tmp_path / 'missing-ctk'}",
            *full_args,
        ],
        env=env_with_13_5_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert typo_result.returncode != 0
    assert "CUDAToolkit_ROOT" in _collapse_ws(typo_result.stderr)


def _cmake_version(cmake_bin: str) -> tuple[int, int] | None:
    result = subprocess.run(
        [cmake_bin, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    match = re.search(r"cmake version (\d+)\.(\d+)", result.stdout, re.I)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def test_package_input_check_script_sets_policy_floor(tmp_path):
    raw_candidates = {_cmake_executable()}
    system_cmake = Path("/usr/bin/cmake")
    if system_cmake.is_file() and os.access(system_cmake, os.X_OK):
        raw_candidates.add(str(system_cmake))

    cmake_3x_candidates: list[str] = []
    for candidate in sorted(raw_candidates):
        ver = _cmake_version(candidate)
        if ver is not None and (3, 21) <= ver < (4, 0):
            cmake_3x_candidates.append(candidate)

    if not cmake_3x_candidates:
        pytest.skip(
            "requires CMake 3.21..3.x to exercise unset CMP0057 in script mode"
        )

    check_module = REPO_ROOT / "tile/cpp/cmake/check-package-inputs.cmake"
    install_script = tmp_path / "sim_cmake_install.cmake"
    # Generated cmake_install.cmake scripts in CMake 3.x run with no policy
    # floor set before executing install(CODE) blocks, and including the check
    # module must not leak policy changes into subsequent install rules.
    install_script.write_text(
        f"""set(CCCL_SOURCE_DIR [[{REPO_ROOT.as_posix()}]])
set(SKBUILD_STATE [[editable]])
include([[{check_module.as_posix()}]])
cmake_policy(GET CMP0057 _leaked_cmp0057)
if (NOT "${{_leaked_cmp0057}}" STREQUAL "")
  message(FATAL_ERROR "CMP0057 leaked into caller: ${{_leaked_cmp0057}}")
endif()
cuda_coop_tile_check_native_inputs()
cuda_coop_tile_check_header_inputs()
""",
        encoding="utf-8",
    )
    for cmake_bin in cmake_3x_candidates:
        subprocess.run([cmake_bin, "-P", str(install_script)], check=True)
