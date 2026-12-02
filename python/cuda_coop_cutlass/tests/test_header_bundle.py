# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check how the wheel build records the source of its bundled headers.

Temporary source trees exercise the real package CMake rules with small
header fixtures. The tests configure the package without building a wheel
or modifying the checkout that runs the tests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).parents[1]


def _require_packaging_tools() -> None:
    required_tools = ("cmake", "git")
    missing_tools = [
        tool for tool in required_tools if shutil.which(tool) is None
    ]
    if missing_tools:
        pytest.skip(
            "required packaging tools are unavailable: "
            + ", ".join(missing_tools)
        )


def _isolated_git_env() -> dict[str, str]:
    """Keep external Git settings and repository paths out of the fixture."""
    env = os.environ.copy()
    for name in (
        "GIT_CEILING_DIRECTORIES",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_WORK_TREE",
    ):
        env.pop(name, None)
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_SYSTEM": os.devnull,
        }
    )
    return env


def _prepare_minimal_cccl_source(source_root: Path) -> Path:
    """Create the source layout needed to configure the real package rules.

    Empty CCCL install rules avoid staging the full header tree. Individual
    tests add only the header paths needed for their provenance check.
    """
    package_root = source_root / "python" / "cuda_coop_cutlass"
    install_rules = source_root / "cmake" / "CCCLInstallRules.cmake"
    package_root.mkdir(parents=True)
    install_rules.parent.mkdir(parents=True)
    shutil.copyfile(
        _PACKAGE_ROOT / "CMakeLists.txt", package_root / "CMakeLists.txt"
    )
    install_rules.touch()
    return package_root


def _initialize_git_repository(source_root: Path, env: dict[str, str]) -> str:
    """Commit the fixture's initial state and return its source revision.

    An empty template directory avoids inherited hooks. Explicit identity and
    signing settings let the temporary repository work without user setup.
    """
    subprocess.run(
        [
            "git",
            "-C",
            source_root,
            "-c",
            "init.templateDir=",
            "init",
            "--quiet",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        ["git", "-C", source_root, "add", "--all"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            "git",
            "-C",
            source_root,
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=cuda-coop packaging test",
            "-c",
            "user.email=cuda-coop-packaging-test@example.invalid",
            "commit",
            "--quiet",
            "--message=initial source",
        ],
        check=True,
        env=env,
    )
    return subprocess.run(
        ["git", "-C", source_root, "rev-parse", "HEAD"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _configure_cuda_coop(
    package_root: Path,
    build_root: Path,
    env: dict[str, str],
    *definitions: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "cmake",
            "-S",
            package_root,
            "-B",
            build_root,
            *definitions,
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )


def _bundle_provenance(build_root: Path) -> dict[str, str]:
    return json.loads(
        (build_root / "cccl-bundle-provenance.json").read_text(encoding="utf-8")
    )


def test_sdist_refreshes_inputs_with_wheel_header_install_disabled(tmp_path):
    _require_packaging_tools()
    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    license_text = b"fixture license\n"
    (source_root / "LICENSE").write_bytes(license_text)
    git_env = _isolated_git_env()
    revision = _initialize_git_repository(source_root, git_env)

    staged = package_root / "build" / "sdist-inputs"
    staged.mkdir(parents=True)
    (staged / "cccl-bundle-provenance.json").write_text(
        '{"cccl_source_commit":"stale"}', encoding="utf-8"
    )

    result = _configure_cuda_coop(
        package_root,
        tmp_path / "build",
        git_env,
        "-DSKBUILD_STATE=sdist",
        "-DCUDA_COOP_CUTLASS_INSTALL_HEADER_BUNDLE=OFF",
    )
    result.check_returncode()
    assert _bundle_provenance(staged) == {"cccl_source_commit": revision}
    assert (staged / "LICENSE").read_bytes() == license_text


def test_gitless_archive_does_not_inherit_enclosing_repository_revision(
    tmp_path: Path,
) -> None:
    _require_packaging_tools()

    outer_repository = tmp_path / "outer"
    source_root = outer_repository / "cccl-archive"
    package_root = _prepare_minimal_cccl_source(source_root)
    build_root = tmp_path / "build"

    git_env = _isolated_git_env()

    subprocess.run(
        ["git", "-c", "init.templateDir=", "init", "--quiet", outer_repository],
        check=True,
        env=git_env,
    )
    subprocess.run(
        [
            "git",
            "-C",
            outer_repository,
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=cuda-coop packaging test",
            "-c",
            "user.email=cuda-coop-packaging-test@example.invalid",
            "commit",
            "--quiet",
            "--allow-empty",
            "--message=outer repository",
        ],
        check=True,
        env=git_env,
    )

    result = _configure_cuda_coop(package_root, build_root, git_env)
    result.check_returncode()

    assert _bundle_provenance(build_root) == {"cccl_source_commit": "unknown"}


def test_invalid_git_worktree_cannot_reuse_sdist_provenance(tmp_path):
    _require_packaging_tools()
    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    (source_root / ".git").write_text("invalid git file", encoding="utf-8")
    receipt = package_root / "cccl-bundle-provenance.json"
    receipt.write_text('{"cccl_source_commit":"stale"}', encoding="utf-8")
    git_env = _isolated_git_env()

    build = tmp_path / "build"
    result = _configure_cuda_coop(package_root, build, git_env)
    assert result.returncode != 0
    assert "could not verify the CCCL worktree root" in result.stderr
    result = _configure_cuda_coop(
        package_root,
        build,
        git_env,
        "-DCUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE=ON",
    )
    result.check_returncode()
    assert _bundle_provenance(build) == {"cccl_source_commit": "unknown"}

    (source_root / ".git").unlink()
    result = _configure_cuda_coop(package_root, build, git_env)
    result.check_returncode()
    assert _bundle_provenance(build) == {"cccl_source_commit": "unknown"}


@pytest.mark.parametrize(
    "change,relative_path",
    [
        ("modified", Path("cub/cub/test.cuh")),
        ("untracked", Path("libcudacxx/include/cuda/functional")),
        ("ignored", Path("libcudacxx/include/cuda/hierarchy")),
        ("deleted", Path("cmake/install/cub.cmake")),
        ("modified", Path("cmake/install/cudax.cmake")),
        ("modified", Path("python/cuda_coop_cutlass/pyproject.toml")),
        ("modified", Path("python/cuda_coop_cutlass/CMakeLists.txt")),
    ],
)
def test_changed_header_bundle_fails_closed(
    tmp_path: Path, change: str, relative_path: Path
) -> None:
    _require_packaging_tools()

    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    header = source_root / relative_path
    header.parent.mkdir(parents=True, exist_ok=True)
    if change in {"modified", "deleted"} and not header.exists():
        header.write_text("// original\n", encoding="utf-8")
    elif change == "ignored":
        (source_root / ".gitignore").write_text(
            f"/{relative_path.as_posix()}\n", encoding="utf-8"
        )

    git_env = _isolated_git_env()
    _initialize_git_repository(source_root, git_env)
    if change == "modified":
        with header.open("a", encoding="utf-8") as stream:
            stream.write("\n# modified\n")
    elif change == "deleted":
        header.unlink()
    else:
        header.write_text("// local\n", encoding="utf-8")

    result = _configure_cuda_coop(
        package_root,
        tmp_path / "build",
        git_env,
        f"-DCUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION={'2' * 40}",
    )

    assert result.returncode != 0
    diagnostic = result.stdout + result.stderr
    assert "CCCL header bundle inputs contain local changes" in diagnostic
    assert "CUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE=ON" in diagnostic


@pytest.mark.parametrize(
    "index_flag", [None, "--assume-unchanged", "--skip-worktree"]
)
def test_allow_dirty_header_bundle_forces_unknown_provenance(
    tmp_path: Path, index_flag: str | None
) -> None:
    _require_packaging_tools()

    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    header = source_root / "cub" / "cub" / "test.cuh"
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text("// original\n", encoding="utf-8")
    git_env = _isolated_git_env()
    _initialize_git_repository(source_root, git_env)
    if index_flag:
        subprocess.run(
            [
                "git",
                "update-index",
                index_flag,
                header.relative_to(source_root),
            ],
            cwd=source_root,
            env=git_env,
            check=True,
        )
    header.write_text("// modified\n", encoding="utf-8")

    claimed_revision = "1" * 40
    build_root = tmp_path / "build"
    if index_flag:
        result = _configure_cuda_coop(package_root, build_root, git_env)
        assert result.returncode != 0
        assert "assume-unchanged or skip-worktree" in result.stderr
    result = _configure_cuda_coop(
        package_root,
        build_root,
        git_env,
        "-DCUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE=ON",
        f"-DCUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION={claimed_revision}",
    )
    result.check_returncode()

    assert _bundle_provenance(build_root) == {"cccl_source_commit": "unknown"}


@pytest.mark.parametrize(
    ("relative_path", "is_directory", "bundled"),
    [
        ("cub/cub/linked.cuh", False, True),
        ("cub/cub/semi;linked_directory", True, False),
        ("libcudacxx/include/nv", True, True),
        ("libcudacxx/include", True, True),
        ("cub/cub/unused.txt", False, False),
        ("lib/cmake/cub/unused-header-search.cmake.orig", False, False),
        ("lib/cmake/cub/cub-header-search.cmake.in", False, True),
        ("libcudacxx/include/cuda/std/CMakeLists.txt", False, False),
    ],
)
def test_tracked_symlink_header_bundle_provenance(
    tmp_path: Path, relative_path: str, is_directory: bool, bundled: bool
) -> None:
    _require_packaging_tools()
    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    target = tmp_path / "target"
    if is_directory:
        target.mkdir()
        header = target / "test.cuh"
    else:
        header = target
    header.write_text("// original\n", encoding="utf-8")
    link = source_root / relative_path
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(target, target_is_directory=is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("creating symbolic links requires a Windows privilege")
        raise

    git_env = _isolated_git_env()
    revision = _initialize_git_repository(source_root, git_env)
    header.write_text("// modified\n", encoding="utf-8")
    build = tmp_path / "build"
    result = _configure_cuda_coop(package_root, build, git_env)
    if bundled:
        assert result.returncode != 0
        assert "symbolic link" in result.stderr
        result = _configure_cuda_coop(
            package_root,
            build,
            git_env,
            "-DCUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE=ON",
        )
        revision = "unknown"
    result.check_returncode()
    assert _bundle_provenance(build) == {"cccl_source_commit": revision}


def test_unrelated_dirty_file_preserves_head_revision(tmp_path: Path) -> None:
    _require_packaging_tools()

    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    git_env = _isolated_git_env()
    revision = _initialize_git_repository(source_root, git_env)
    unrelated = source_root / "docs" / "notes.md"
    unrelated.parent.mkdir()
    unrelated.write_text("local notes\n", encoding="utf-8")

    build_root = tmp_path / "build"
    result = _configure_cuda_coop(package_root, build_root, git_env)
    result.check_returncode()

    assert _bundle_provenance(build_root) == {"cccl_source_commit": revision}


def test_explicit_worktree_revision_must_match_head(tmp_path: Path) -> None:
    _require_packaging_tools()
    source_root = tmp_path / "cccl"
    package_root = _prepare_minimal_cccl_source(source_root)
    git_env = _isolated_git_env()
    revision = _initialize_git_repository(source_root, git_env)
    build = tmp_path / "build"
    result = _configure_cuda_coop(
        package_root,
        build,
        git_env,
        "-DCUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION=other",
    )
    assert result.returncode != 0
    assert "must match the full Git HEAD commit" in result.stderr
    result = _configure_cuda_coop(
        package_root,
        build,
        git_env,
        f"-DCUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION={revision}",
    )
    result.check_returncode()
    assert _bundle_provenance(build) == {"cccl_source_commit": revision}


def test_gitless_archive_accepts_explicit_source_revision(
    tmp_path: Path,
) -> None:
    _require_packaging_tools()

    source_root = tmp_path / "cccl-archive"
    package_root = _prepare_minimal_cccl_source(source_root)
    git_env = _isolated_git_env()
    revision = "v1.2.3+archive"
    build_root = tmp_path / "build"
    result = _configure_cuda_coop(
        package_root,
        build_root,
        git_env,
        f"-DCUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION={revision}",
    )
    result.check_returncode()

    assert _bundle_provenance(build_root) == {"cccl_source_commit": revision}
