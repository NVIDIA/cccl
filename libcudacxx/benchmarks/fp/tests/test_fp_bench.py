# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Unit tests of fp_bench.py: the build-tree layout and the CMake cache reading.

pytest -q libcudacxx/benchmarks/fp/tests
"""

import os
import subprocess

import fp_bench


def test_preset_build_dir_follows_the_presets(monkeypatch):
    monkeypatch.delenv("CCCL_BUILD_INFIX", raising=False)
    assert fp_bench.preset_build_dir("/src") == os.path.join(
        "/src", "build", "libcudacxx-benchmark"
    )
    monkeypatch.setenv("CCCL_BUILD_INFIX", "cuda13.0-gcc14")
    assert fp_bench.preset_build_dir("/src") == os.path.join(
        "/src", "build", "cuda13.0-gcc14", "libcudacxx-benchmark"
    )
    monkeypatch.setenv("CCCL_BUILD_INFIX", "")
    assert fp_bench.preset_build_dir("/src") == os.path.join(
        "/src", "build", "libcudacxx-benchmark"
    )


def test_cache_vars(tmp_path):
    assert fp_bench.cache_vars(str(tmp_path)) == {}
    (tmp_path / "CMakeCache.txt").write_text(
        "// comment\nCMAKE_CUDA_ARCHITECTURES:STRING=native\nOTHER:BOOL=ON\n"
        "CMAKE_HOME_DIRECTORY:INTERNAL=/src/cccl\nCPM_DIRECTORY:INTERNAL=/src/cccl/cmake\n"
    )
    assert fp_bench.cache_vars(str(tmp_path)) == {
        "CMAKE_CUDA_ARCHITECTURES": "native",
        "CMAKE_HOME_DIRECTORY": "/src/cccl",
        "CPM_DIRECTORY": "/src/cccl/cmake",
    }


def test_tree_is_current_checks_the_checkout_and_cpm_directory(tmp_path):
    (tmp_path / "build.ninja").write_text("")
    root = str(tmp_path / "cccl")
    (tmp_path / "cccl").mkdir()
    have = {"CMAKE_HOME_DIRECTORY": root, "CPM_DIRECTORY": root + "/cmake"}
    assert fp_bench.tree_is_current(have, root, str(tmp_path))
    # a tree made with another cmake, or one this host does not have, is not current
    mine = fp_bench.shutil.which("cmake") or "/usr/bin/cmake"
    major, minor, patch = fp_bench.cmake_version(mine).split(".")
    version = {
        "CMAKE_CACHE_MAJOR_VERSION": major,
        "CMAKE_CACHE_MINOR_VERSION": minor,
        "CMAKE_CACHE_PATCH_VERSION": patch,
    }
    assert fp_bench.cache_cmake_version(version) == f"{major}.{minor}.{patch}"
    assert fp_bench.cache_cmake_version({"CMAKE_CACHE_MAJOR_VERSION": major}) is None
    assert fp_bench.tree_is_current(
        {**have, **version, "CMAKE_COMMAND": mine}, root, str(tmp_path)
    )
    assert not fp_bench.tree_is_current(
        {**have, **version, "CMAKE_COMMAND": "/nonexistent/bin/cmake"},
        root,
        str(tmp_path),
    )
    assert not fp_bench.tree_is_current(
        {**have, **version, "CMAKE_CACHE_MAJOR_VERSION": "1", "CMAKE_COMMAND": mine},
        root,
        str(tmp_path),
    )
    # the source recorded under a symlinked path still names this checkout
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "cccl")
    assert fp_bench.tree_is_current(
        {**have, "CMAKE_HOME_DIRECTORY": str(link)}, root, str(tmp_path)
    )
    # but CPM's cached directory must be the one its module is included from now, or the
    # regeneration fails with "Unknown CMake command CPMAddPackage"
    assert not fp_bench.tree_is_current(
        {**have, "CPM_DIRECTORY": "/elsewhere/cccl/cmake"}, root, str(tmp_path)
    )
    # another checkout, no cache, or a cache without a generated build: not current
    assert not fp_bench.tree_is_current(have, str(tmp_path / "other"), str(tmp_path))
    assert not fp_bench.tree_is_current({}, root, str(tmp_path))
    assert not fp_bench.tree_is_current(have, root, str(tmp_path / "nowhere"))


def test_families_lists_the_cu_files(tmp_path):
    src = tmp_path / "libcudacxx" / "benchmarks" / "bench" / "fp" / "fpmp"
    src.mkdir(parents=True)
    for name in ("arith.cu", "trig.cu", "fpmp_bench.cuh"):
        (src / name).write_text("")
    assert fp_bench.families(str(tmp_path), "fpmp", None) == ["arith", "trig"]
    assert fp_bench.families(str(tmp_path), "fpmp", ["trig"]) == ["trig"]


def test_storage_probes(tmp_path):
    # a small fake checkout: the read probe returns a per-file figure and touches only headers
    hdr = tmp_path / "libcudacxx" / "include" / "cuda" / "std" / "__bit"
    hdr.mkdir(parents=True)
    for i in range(3):
        (hdr / f"h{i}.h").write_text("// header\n")
    assert fp_bench.probe_reads(str(tmp_path)) >= 0.0
    assert fp_bench.probe_reads(str(tmp_path / "nowhere")) == 0.0
    # the write probe leaves nothing behind
    assert fp_bench.probe_writes(str(tmp_path), count=3) >= 0.0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["libcudacxx"]


def test_fs_type_of_root_is_known_on_linux():
    if not os.path.exists("/proc/mounts"):
        return
    assert fp_bench.fs_type("/") != ""
    assert fp_bench.fs_type("/definitely/not/a/mount/point") == fp_bench.fs_type("/")


def _git_env():
    """The environment of the helpers' own git calls. Under a hook or `git rebase --exec` the
    inherited GIT_DIR names the checkout, and `git -C tmp` would then write to it. Only the
    variables that locate a repository go: the tests set GIT_CONFIG_GLOBAL themselves."""
    return {k: v for k, v in os.environ.items() if k not in fp_bench.GIT_LOCAL_ENV}


def _git(repo, *args):
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        env=_git_env(),
    )


def _commit(repo, path, text, author="me"):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    _git(repo, "add", path)
    _git(
        repo,
        "-c",
        f"user.name={author}",
        "-c",
        f"user.email={author}@example.com",
        "commit",
        "-q",
        "-m",
        text,
    )


def _sha(repo, rev="HEAD"):
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", rev],
        check=True,
        capture_output=True,
        text=True,
        env=_git_env(),
    ).stdout.strip()


def test_ref_distance_counts_library_commits_on_each_side(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/a.h", "a")
    base = _sha(tmp_path)
    _commit(
        tmp_path, "libcudacxx/include/cuda/__fp/b.h", "b"
    )  # merged into main meanwhile
    _commit(
        tmp_path, "libcudacxx/include/cuda/std/simd.h", "s"
    )  # the library, but not the fp part
    main = _sha(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "feature", base)
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/c.h", "c")  # the author's
    _commit(tmp_path, "libcudacxx/benchmarks/d.cu", "d")  # not the library
    # the ref is ahead of the branch's base: its library commit is not the author's
    assert fp_bench.ref_distance(str(tmp_path), main) == (base, 1, 1)
    # the ref is the base itself: nothing of the ref's is missing
    assert fp_bench.ref_distance(str(tmp_path), base) == (base, 1, 0)
    # the ref is the checkout: no difference at all
    assert fp_bench.ref_distance(str(tmp_path), _sha(tmp_path)) == (
        _sha(tmp_path),
        0,
        0,
    )


def test_ref_distance_of_unrelated_histories_is_none(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for r in (a, b):
        r.mkdir()
        _git(r, "init", "-q", "-b", "main")
        _commit(r, "libcudacxx/include/cuda/__fp/x.h", r.name)
    _git(a, "fetch", "-q", str(b), "main")
    assert fp_bench.ref_distance(str(a), _sha(a, "FETCH_HEAD")) is None


def test_warn_ref_distance_messages(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(fp_bench, "log", lines.append)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", "me")
    _git(tmp_path, "config", "user.email", "me@example.com")
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/a.h", "a", author="other")
    base = _sha(tmp_path)
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/b.h", "b", author="other")
    main = _sha(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "feature", base)
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/c.h", "c")  # mine
    # the ref has an fp library commit the checkout lacks
    fp_bench.warn_ref_distance(str(tmp_path), "up/main", main)
    assert (
        len(lines) == 1
        and "[WARN]" in lines[0]
        and f"--compare-ref {base[:10]}" in lines[0]
    )
    lines.clear()
    # the commit the branch started from, with only my own fp library commit on top: quiet
    fp_bench.warn_ref_distance(str(tmp_path), "base", base)
    assert lines == []
    assert fp_bench.foreign_library_commits(str(tmp_path), base) == 0


def test_a_stale_ref_is_noted_by_the_authors_of_the_commits_it_lacks(
    tmp_path, monkeypatch
):
    lines = []
    monkeypatch.setattr(fp_bench, "log", lines.append)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", "me")
    _git(tmp_path, "config", "user.email", "me@example.com")
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/a.h", "a", author="other")
    stale = _sha(tmp_path)
    _commit(
        tmp_path, "libcudacxx/include/cuda/__fp/b.h", "b", author="other"
    )  # merged since
    _commit(tmp_path, "libcudacxx/include/cuda/__fp/c.h", "c")  # mine
    _commit(
        tmp_path, "libcudacxx/include/cuda/std/simd.h", "s", author="other"
    )  # not fp
    assert fp_bench.ref_distance(str(tmp_path), stale)[1:] == (2, 0)
    assert fp_bench.foreign_library_commits(str(tmp_path), stale) == 1
    fp_bench.warn_ref_distance(str(tmp_path), "origin/main", stale)
    assert len(lines) == 1 and "[NOTE]" in lines[0] and "stale" in lines[0]
    # without a configured user nothing can be told apart
    _git(tmp_path, "config", "--unset", "user.name")
    _git(tmp_path, "config", "--unset", "user.email")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    assert fp_bench.foreign_library_commits(str(tmp_path), stale) == 0


def test_a_tree_made_again_for_this_checkout_keeps_its_architectures(tmp_path):
    root = str(tmp_path / "cccl")
    os.makedirs(root)
    have = {"CMAKE_HOME_DIRECTORY": root, "CMAKE_CUDA_ARCHITECTURES": "80;90"}
    assert fp_bench.kept_architectures(have, root) == "80;90"
    # the tree of another checkout says nothing about this one, nor does a tree without any
    assert fp_bench.kept_architectures(have, str(tmp_path / "other")) == ""
    assert fp_bench.kept_architectures({"CMAKE_HOME_DIRECTORY": root}, root) == ""


def test_cuda_flags_keep_those_of_the_environment():
    class Args:
        cuda_flags = "-DX=1"
        device_fp128 = "off"

    assert (
        fp_bench.cuda_flags(Args, {"CUDAFLAGS": " -ccbin  g++-12 "})
        == "-ccbin g++-12 -DX=1 -DFPMP_SWEEP_FP128_REFERENCE=0"
    )
    assert fp_bench.cuda_flags(Args, {}) == "-DX=1 -DFPMP_SWEEP_FP128_REFERENCE=0"
    Args.cuda_flags, Args.device_fp128 = "", "auto"
    assert fp_bench.cuda_flags(Args, {}) == ""


def test_the_ref_tree_moves_to_another_ref_over_its_own_overlay(tmp_path, monkeypatch):
    """The overlay leaves the worktree's support headers modified; a second reference that
    changes one of them must still check out."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    header = "libcudacxx/test/support/fpmp/ops.h"
    _commit(repo, header, "first")
    _commit(repo, "libcudacxx/benchmarks/fp/fp_table.py", "tool")
    first = _sha(repo)
    _commit(repo, header, "second")
    second = _sha(repo)
    _commit(repo, header, "the checkout's own")  # what the overlay carries
    monkeypatch.setattr(fp_bench, "warn_ref_distance", lambda *a: None)
    out = tmp_path / "out"
    src = fp_bench.ref_tree(str(repo), str(out), first)
    assert (out / "ref" / "src" / header).read_text() == "the checkout's own"
    # what is in the worktree outside the overlay is left alone
    (out / "ref" / "src" / "notes.txt").write_text("kept")
    assert fp_bench.ref_tree(str(repo), str(out), second) == src
    assert _sha(out / "ref" / "src") == second
    assert (out / "ref" / "src" / header).read_text() == "the checkout's own"
    assert (out / "ref" / "src" / "notes.txt").read_text() == "kept"


def test_the_program_a_cache_names_is_not_run(tmp_path):
    """Whether a tree can be reused is decided from what its cache records: the cmake it
    names is checked to exist, never executed."""
    (tmp_path / "build.ninja").write_text("")
    root = str(tmp_path / "cccl")
    (tmp_path / "cccl").mkdir()
    marker = tmp_path / "ran"
    named = tmp_path / "cmake"
    named.write_text(f"#!/bin/sh\ntouch {marker}\necho cmake version 9.9.9\n")
    named.chmod(0o755)
    have = {
        "CMAKE_HOME_DIRECTORY": root,
        "CPM_DIRECTORY": root + "/cmake",
        "CMAKE_COMMAND": str(named),
    }
    assert fp_bench.tree_is_current(have, root, str(tmp_path))
    assert not marker.exists()


def test_git_ignores_the_repository_an_inherited_environment_names(
    tmp_path, monkeypatch
):
    """Under a hook or `git rebase --exec`, GIT_DIR and GIT_WORK_TREE name the checkout; the
    clean-up of the reference worktree must not run there."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    header = "libcudacxx/test/support/fpmp/ops.h"
    _commit(repo, header, "first")
    _commit(repo, "libcudacxx/benchmarks/fp/fp_table.py", "tool")
    first = _sha(repo)
    _commit(repo, header, "second")
    second = _sha(repo)
    # what a clean-up in the checkout itself would destroy: an edit and a file of its own
    (repo / header).write_text("an uncommitted edit")
    scratch = repo / "libcudacxx" / "benchmarks" / "scratch.txt"
    scratch.write_text("untracked")
    monkeypatch.setattr(fp_bench, "warn_ref_distance", lambda *a: None)
    out = tmp_path / "out"
    fp_bench.ref_tree(str(repo), str(out), first)
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    fp_bench.ref_tree(str(repo), str(out), second)
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert _sha(out / "ref" / "src") == second
    assert (repo / header).read_text() == "an uncommitted edit"
    assert scratch.read_text() == "untracked"


def test_a_cmake_that_does_not_run_costs_no_build_tree(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "build.ninja").write_text("")
    root = str(tmp_path / "cccl")
    os.makedirs(root)
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\nCMAKE_CUDA_ARCHITECTURES:STRING=80;90\n"
    )
    ok = fp_bench.configure(
        root, str(build), str(tmp_path), "", "/nonexistent/cmake", "", "", ""
    )
    assert not ok
    assert (build / "CMakeCache.txt").exists() and (build / "build.ninja").exists()
