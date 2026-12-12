# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import PurePosixPath

import pytest

from ...support.paths import PACKAGE_ROOT, REPO_ROOT


def _build_sdist(source, output):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "-C",
            f"build-dir={output / 'build'}",
            "--outdir",
            str(output),
            str(source),
        ],
        check=True,
    )
    (archive_path,) = output.glob("*.tar.gz")
    return archive_path


def test_sdist_contains_native_sources_and_licenses(tmp_path):
    archive_path = _build_sdist(PACKAGE_ROOT, tmp_path)
    sdk = PurePosixPath("_tile/cpp/tilelib/_vendor")
    sdk_files = {
        "LICENSES/Apache-2.0.txt",
        "LICENSES/NVIDIA.txt",
        "include/linkage_providers/ImplCatalogBuilder.h",
        "include/linkage_providers/TileLinkageProvider.h",
        "include/tile_ir/linkage_provider/LinkageProviderAPI.h",
        "include/tile_ir/linkage_provider/TileIRBytecodeBuilder.h",
        "src/TileIRBytecodeBuilder.cpp",
    }
    with tarfile.open(archive_path) as archive:
        bundled = {}
        for member in archive.getmembers():
            path = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if path.is_relative_to(sdk) and not member.isdir():
                assert member.isfile()
                bundled[str(path.relative_to(sdk))] = archive.extractfile(
                    member
                ).read()
        assert bundled == {
            name: (REPO_ROOT / "tile/cpp/tilelib/_vendor" / name).read_bytes()
            for name in sdk_files
        }
        paths = {
            PurePosixPath(*PurePosixPath(member.name).parts[1:])
            for member in archive.getmembers()
        }
    assert {
        PurePosixPath(name)
        for name in (
            ".gitignore",
            "cmake/tile_backend.py",
            "_tile/cpp/tilelib/coop_linkage_provider.cpp",
            "_tile/cpp/tilelib/interface/cuda_coop_tile.mlir",
            "_cccl/libcudacxx/include/cuda/__cccl_config",
            "_cccl/cub/cub/version.cuh",
            "_cccl/thrust/thrust/version.h",
            "_cccl/LICENSE",
            "_cccl/cub/LICENSE.TXT",
            "_cccl/libcudacxx/LICENSE.TXT",
            "_cccl/thrust/LICENSE",
        )
    } <= paths
    for path in paths:
        if path.is_relative_to(sdk):
            continue
        assert path.name not in {
            "ImplCatalogBuilder.h",
            "TileLinkageProvider.h",
            "LinkageProviderAPI.h",
            "cccl_tile_linkage_provider.h",
            "TileIRBytecodeBuilder.h",
            "TileIRBytecodeBuilder.c",
            "TileIRBytecodeBuilder.cpp",
            "cuda-tile-translate",
            "cuda-tile-translate.exe",
        }
        assert not path.name.startswith(("cutile", "cuda-tile-translate"))
        assert not {"CMakeFiles", "__pycache__", ".venv"} & set(path.parts)


@pytest.mark.skipif(
    not hasattr(tarfile, "data_filter"),
    reason="requires tar extraction filters",
)
def test_repacking_uses_only_the_extracted_sources(tmp_path, capfd):
    archive_path = _build_sdist(PACKAGE_ROOT, tmp_path / "original")
    neighborhood = tmp_path / "neighbors"
    unpacked = neighborhood / "archives"
    with tarfile.open(archive_path) as archive:
        archive.extractall(unpacked, filter="data")
    (source,) = unpacked.iterdir()

    # Put the archive under a Git repository with a different package version.
    for args in (
        ["init"],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@localhost",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-m",
            "fixture",
        ],
        ["-c", "tag.gpgsign=false", "tag", "cuda-coop-tile-v9.8.7"],
    ):
        subprocess.run(
            ["git", "-c", f"core.hooksPath={tmp_path / 'hooks'}", *args],
            cwd=neighborhood,
            check=True,
        )

    adjacent = neighborhood / "tile"
    adjacent.mkdir()
    (adjacent / "neighbor.cuh").write_text("// external fixture")
    repacked = _build_sdist(source, tmp_path / "repacked")
    assert repacked.name == archive_path.name
    with tarfile.open(repacked) as archive:
        names = [member.name for member in archive.getmembers()]
    assert any(n.endswith("/_cccl/cub/cub/version.cuh") for n in names)
    assert any(n.endswith("/_tile/CMakeLists.txt") for n in names)
    assert not any(n.endswith("/neighbor.cuh") for n in names)

    (source / "PKG-INFO").unlink()
    with pytest.raises(subprocess.CalledProcessError):
        _build_sdist(source, tmp_path / "incomplete")
    captured = capfd.readouterr()
    assert "requires PKG-INFO" in captured.out + captured.err


@pytest.mark.parametrize("via_env", [False, True])
def test_sdist_provenance_cannot_be_disabled(tmp_path, via_env):
    cmd = [sys.executable, "-m", "build", "--no-isolation", "--sdist"]
    env = os.environ.copy()
    if via_env:
        env["SKBUILD_SDIST_CMAKE"] = "false"
    else:
        cmd.extend(["-C", "sdist.cmake=false"])
    result = subprocess.run(
        [*cmd, "--outdir", str(tmp_path), str(PACKAGE_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode
    assert "requires sdist.cmake=true" in result.stdout + result.stderr


@pytest.mark.parametrize("symlink_parent", [False, True])
def test_package_checks_git_and_archive_inputs(tmp_path, symlink_parent):
    parent = tmp_path / "physical"
    parent.mkdir()
    if symlink_parent:
        alias = tmp_path / "alias"
        try:
            alias.symlink_to(parent, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")
        parent = alias
    checkout = parent / "checkout"
    include = checkout / "vendor" / "include"
    include.mkdir(parents=True)
    header = include / "version.cuh"
    header.write_text("official")
    if symlink_parent:
        target = checkout / "shared.cuh"
        target.write_text("official")
        (include / "linked.cuh").symlink_to("../../shared.cuh")
    (checkout / ".gitignore").write_text("*.ignored\n")
    helper_path = "tile/cpp/cmake/check-package-inputs.cmake"
    helper = checkout / helper_path
    helper.parent.mkdir(parents=True)
    helper.write_bytes((REPO_ROOT / helper_path).read_bytes())
    native_inputs = [
        checkout / "tile/CMakeLists.txt",
        checkout / "tile/cpp/CMakeLists.txt",
        checkout / "tile/cpp/cmake/install.cmake.in",
        checkout / "tile/cpp/tilelib/provider.cpp",
        checkout / "tile/cpp/tilelib/_vendor/src/TileIRBytecodeBuilder.cpp",
        checkout / "tile/cpp/tilelib/interface/declarations.mlir",
    ]
    for source in native_inputs:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("official")

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=test@localhost",
                "-c",
                "commit.gpgsign=false",
                "-c",
                f"core.hooksPath={tmp_path / 'empty-hooks'}",
                *args,
            ],
            cwd=checkout,
            check=True,
            capture_output=True,
        )

    git("init")
    git("add", ".")
    git("commit", "-m", "Create clean package input")
    # A package root spelled with a trailing /. is still an ordinary directory.
    for directory in (include / ".cache/mypy", include / "__pycache__"):
        directory.mkdir(parents=True)
        (directory / "temporary").touch()
    script = tmp_path / "check.cmake"
    script.write_text(
        "cmake_minimum_required(VERSION 3.21)\n"
        f"set(CCCL_SOURCE_DIR [[{checkout.as_posix()}]])\n"
        f"include([[{helper.as_posix()}]])\n"
        "cuda_coop_tile_check_native_inputs()\n"
        'cuda_coop_tile_check_git_inputs(EXCLUDES "--exclude=.cache" '
        '"--exclude=__pycache__" PATHS vendor/include)\n'
        'cuda_coop_tile_check_payload("${CCCL_SOURCE_DIR}" '
        f"EXCLUDES .cache __pycache__ PATHS [[{include.as_posix()}/.]])\n"
    )

    def check(expected=None):
        r = subprocess.run(
            ["cmake", "-P", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if expected:
            assert r.returncode
            assert expected in r.stderr
        else:
            assert r.returncode == 0, r.stderr

    check()
    if symlink_parent:
        # Only the tracked link brings this target into the checked inputs.
        target.write_text("changed")
        check("modified Tile distribution inputs")
        target.write_text("official")
    for source in native_inputs:
        source.write_text("changed")
        check("modified Tile distribution inputs")
        source.write_text("official")
    header.write_text("changed")
    check("modified Tile distribution inputs")
    git("add", ".")
    check("modified Tile distribution inputs")
    git("commit", "-m", "Update package input")
    ignored = include / "extra.ignored"
    ignored.touch()
    check("untracked Tile distribution inputs")
    ignored.unlink()

    # An unpacked distribution still enforces the SDK and symlink boundary.
    (checkout / ".git").rename(tmp_path / "git-index")
    for name in (
        "LinkageProviderAPI.h",
        "cccl_tile_linkage_provider.h",
        "TileIRBytecodeBuilder.c",
        "TileIRBytecodeBuilder.cpp",
        "ImplCatalogBuilder.h",
        "TileLinkageProvider.h",
        "cuda-tile-translate.exe",
        "cutile-test",
    ):
        extra = include / name
        extra.touch()
        check("preview SDK input")
        extra.unlink()
    external = tmp_path / "outside"
    external.mkdir()
    try:
        (include / "innocent.cuh").symlink_to(
            external, target_is_directory=True
        )
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    check("outside the source tree")
    (include / "innocent.cuh").unlink()
    serializer = (
        checkout / "tile/cpp/tilelib/_vendor/src/TileIRBytecodeBuilder.cpp"
    )
    alias = include / "serializer.cuh"
    alias.symlink_to(serializer)
    check("preview SDK input")
    alias.unlink()
    provider = checkout / "tile/cpp/tilelib/provider.cpp"
    provider.unlink()
    provider.symlink_to(external / "provider.cpp")
    (external / "provider.cpp").write_text("external")
    check("outside the source tree")
    provider.unlink()
    provider.write_text("official")
    include.parent.rename(external / "vendor")
    (checkout / "vendor").symlink_to(
        external / "vendor", target_is_directory=True
    )
    check("outside the source tree")


def test_top_level_checks_before_installing_component_headers(tmp_path):
    source = tmp_path / "src"
    cub = source / "cub/cub/version.cuh"
    cub.parent.mkdir(parents=True)
    cub.write_text("// synthetic CUB header")
    (source / "lib/cmake/cub").mkdir(parents=True)
    sdk = source / "libcudacxx/include/cuda/cccl_tile_linkage_provider.h"
    sdk.parent.mkdir(parents=True)
    sdk.write_text("// synthetic SDK marker")
    shutil.copytree(REPO_ROOT / "cmake/install", source / "cmake/install")
    for name in (
        "cmake/CCCLInstallRules.cmake",
        "tile/cpp/cmake/check-package-inputs.cmake",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, source / name)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.21)\n"
        "project(CCCL LANGUAGES NONE)\n"
        "set(CMAKE_INSTALL_LIBDIR lib)\n"
        "set(CCCL_TOPLEVEL_PROJECT OFF)\n"
        "set(CCCL_ENABLE_TILE_COOP ON)\n"
        'set(CUB_ENABLE_INSTALL_RULES ON CACHE BOOL "")\n'
        "include(cmake/CCCLInstallRules.cmake)\n"
    )
    build = tmp_path / "build"
    prefix = tmp_path / "install"
    subprocess.run(["cmake", "-S", source, "-B", build], check=True)
    install = ["cmake", "--install", build, "--prefix", prefix]
    rejected = subprocess.run(install, capture_output=True, text=True)
    assert rejected.returncode
    assert "preview SDK input" in rejected.stderr
    assert not any(path.is_file() for path in prefix.rglob("*"))

    sdk.unlink()
    subprocess.run(install, check=True)
    assert (prefix / "include/cub/version.cuh").read_bytes() == cub.read_bytes()
