# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Identify the headers that a compiler cache entry depends on.

The include search order and file contents both affect compilation. Clean Git
trees provide a fast content identifier. Other directories need a recursive
content hash, including the targets of symbolic links. File timestamps alone
cannot detect every header change.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


class HeaderIdentityError(RuntimeError):
    """Raised when an include root cannot be fingerprinted safely."""


@dataclass(frozen=True)
class IncludeRootIdentity:
    """Record one include root's path, content digest, and hashing method.

    ``method`` distinguishes a clean Git tree from a recursive file walk.
    ``duration_ns`` measures discovery and hashing work for performance
    reports; it is not part of the cache identity.
    """

    path: str
    method: str
    digest: str
    duration_ns: int


@dataclass(frozen=True)
class IncludeDirsIdentity:
    """Combine include roots in the order the compiler searches them.

    ``digest`` includes each root's path, method, and content digest.
    Reordering roots can select a different header with the same name, so
    order matters. The walk count and elapsed time help diagnose the cost of
    cache lookups.
    """

    roots: tuple[IncludeRootIdentity, ...]
    digest: str
    recursive_walks: int
    duration_ns: int


def _find_git_root(root: Path) -> Path | None:
    """Find the nearest enclosing Git checkout or worktree."""

    for candidate in (root, *root.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Run a Git query with literal paths and return its status."""

    return subprocess.run(
        ["git", "--literal-pathspecs", "-C", str(repo), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def _git_include_root_identities(
    repo: Path,
    roots: tuple[Path, ...],
) -> dict[Path, str]:
    """Use Git tree IDs only where the working files match tracked content.

    Check the requested roots together for edits, extra files, and index flags
    that can hide changes. If those checks fail, return no identities so the
    caller hashes files instead. Exclude roots with tracked symbolic links:
    Git records the link text but does not identify its target's contents.
    """

    relatives = tuple(root.relative_to(repo) for root in roots)
    pathspecs = tuple(
        "." if not relative.parts else relative.as_posix()
        for relative in relatives
    )
    status = _run_git(
        repo,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignored=matching",
        "--ignore-submodules=none",
        "--",
        *pathspecs,
    )
    if status.returncode != 0 or status.stdout:
        return {}

    index_entries = _run_git(repo, "ls-files", "-v", "-z", "--", *pathspecs)
    if index_entries.returncode != 0 or not index_entries.stdout:
        return {}
    for entry in index_entries.stdout.split(b"\0"):
        if entry and entry[:1] != b"H":
            # `S` marks skip-worktree; lowercase marks assume-unchanged.
            return {}

    staged_entries = _run_git(
        repo, "ls-files", "--stage", "-z", "--", *pathspecs
    )
    if staged_entries.returncode != 0 or not staged_entries.stdout:
        return {}
    symlinked_roots: set[Path] = set()
    for entry in staged_entries.stdout.split(b"\0"):
        if not entry:
            continue
        metadata, separator, path = entry.partition(b"\t")
        fields = metadata.split()
        if separator != b"\t" or len(fields) != 3 or fields[2] != b"0":
            return {}
        if fields[0] != b"120000":
            continue
        tracked_path = path.decode("utf-8", errors="surrogateescape")
        for root, relative in zip(roots, relatives):
            relative_path = relative.as_posix()
            if (
                not relative.parts
                or tracked_path == relative_path
                or tracked_path.startswith(f"{relative_path}/")
            ):
                symlinked_roots.add(root)

    result: dict[Path, str] = {}
    non_root_relatives = tuple(
        relative for relative in relatives if relative.parts
    )
    tree_oids: dict[str, bytes] = {}
    if non_root_relatives:
        tree = _run_git(
            repo,
            "ls-tree",
            "-d",
            "-z",
            "HEAD",
            "--",
            *(relative.as_posix() for relative in non_root_relatives),
        )
        if tree.returncode != 0:
            return {}
        for record in tree.stdout.split(b"\0"):
            if not record:
                continue
            metadata, separator, path = record.partition(b"\t")
            fields = metadata.split()
            if separator != b"\t" or len(fields) != 3 or fields[1] != b"tree":
                return {}
            tree_oids[path.decode("utf-8", errors="surrogateescape")] = fields[
                2
            ]

    repository_tree: bytes | None = None
    if any(not relative.parts for relative in relatives):
        tree = _run_git(repo, "rev-parse", "--verify", "HEAD^{tree}")
        if tree.returncode != 0:
            return {}
        repository_tree = tree.stdout.strip()

    for root, relative in zip(roots, relatives):
        tree_oid = (
            repository_tree
            if not relative.parts
            else tree_oids.get(relative.as_posix())
        )
        if (
            tree_oid is None
            or len(tree_oid) not in (40, 64)
            or re.fullmatch(rb"[0-9a-f]+", tree_oid) is None
        ):
            return {}
        if root in symlinked_roots:
            continue
        digest = hashlib.sha256()
        digest.update(b"git-tree-v1\0")
        digest.update(tree_oid)
        result[root] = digest.hexdigest()
    return result


def _recursive_include_root_identity(root: Path) -> str:
    """Hash names and contents in a stable order, following symbolic links.

    Include link text and reachable target contents because either can change
    what the compiler reads. Mark broken links and directory cycles, and
    reject special files whose contents cannot be hashed as ordinary headers.
    """

    digest = hashlib.sha256()
    digest.update(b"recursive-content-v3\0")

    def update_path(relative: Path) -> None:
        """Prefix each path with its length to keep names distinct."""

        encoded = relative.as_posix().encode("utf-8", errors="surrogateescape")
        digest.update(str(len(encoded)).encode("ascii"))
        digest.update(b":")
        digest.update(encoded)
        digest.update(b"\0")

    def hash_file(path: Path) -> None:
        """Hash the file in chunks and record its size and digest."""

        content_digest = hashlib.sha256()
        content_length = 0
        with path.open("rb") as header:
            while chunk := header.read(1024 * 1024):
                content_length += len(chunk)
                content_digest.update(chunk)
        digest.update(str(content_length).encode("ascii"))
        digest.update(b":")
        digest.update(content_digest.digest())

    def visit(
        directory: Path,
        relative: Path,
        ancestors: frozenset[Path],
    ) -> None:
        """Visit entries by name and stop cycles through directory links."""

        resolved_directory = directory.resolve()
        if resolved_directory in ancestors:
            digest.update(b"directory-cycle\0")
            return
        ancestors = ancestors | {resolved_directory}
        with os.scandir(directory) as scanned:
            entries = sorted(scanned, key=lambda entry: os.fsencode(entry.name))
        for entry in entries:
            if entry.name in {".git", "__pycache__"}:
                continue
            entry_path = Path(entry.path)
            entry_relative = relative / entry.name
            update_path(entry_relative)
            if entry.is_symlink():
                digest.update(b"symlink\0")
                target = os.readlink(entry.path)
                digest.update(
                    target.encode("utf-8", errors="surrogateescape")
                    if isinstance(target, str)
                    else target
                )
                digest.update(b"\0")
                try:
                    target_path = entry_path.resolve(strict=True)
                except OSError:
                    digest.update(b"broken\0")
                    continue
                if target_path.is_dir():
                    digest.update(b"target-directory\0")
                    visit(target_path, entry_relative, ancestors)
                elif target_path.is_file():
                    digest.update(b"target-file\0")
                    hash_file(target_path)
                else:
                    raise HeaderIdentityError(
                        f"Unsupported special include path: {target_path}"
                    )
            elif entry.is_dir(follow_symlinks=False):
                digest.update(b"directory\0")
                visit(entry_path, entry_relative, ancestors)
            elif entry.is_file(follow_symlinks=False):
                digest.update(b"file\0")
                hash_file(entry_path)
            else:
                raise HeaderIdentityError(
                    f"Unsupported special include path: {entry_path}"
                )

    visit(root, Path(), frozenset())
    return digest.hexdigest()


def include_dirs_identity(
    include_dirs: Iterable[str], *, use_git: bool = True
) -> IncludeDirsIdentity:
    """Build a cache identity for the compiler's ordered include directories.

    Resolve every directory before hashing it. Use Git tree IDs where possible
    and walk the remaining directories, then combine the results in input
    order. Raise :class:`HeaderIdentityError` for missing directories or
    unreadable files so the cache key cannot omit those headers.

    Set ``use_git=False`` to compute the same per-root content digests for
    a checkout and a copy without Git metadata. The aggregate digest still
    includes the paths. Timing fields do not affect either digest.
    """

    started_ns = time.perf_counter_ns()
    resolved_roots = tuple(
        Path(include_dir).expanduser().resolve() for include_dir in include_dirs
    )
    for root in resolved_roots:
        if not root.is_dir():
            raise HeaderIdentityError(
                f"Provider include path is not a directory: {root}"
            )
    if not resolved_roots:
        digest = hashlib.sha256(b"ordered-include-roots-v3\0none").hexdigest()
        return IncludeDirsIdentity(
            roots=(),
            digest=digest,
            recursive_walks=0,
            duration_ns=max(0, time.perf_counter_ns() - started_ns),
        )

    root_durations_ns = dict.fromkeys(resolved_roots, 0)
    roots_by_repo: dict[Path, list[Path]] = {}
    if use_git:
        for root in resolved_roots:
            if (repo := _find_git_root(root)) is not None:
                roots_by_repo.setdefault(repo, []).append(root)
    git_identities: dict[Path, str] = {}
    for repo, roots in roots_by_repo.items():
        git_started_ns = time.perf_counter_ns()
        try:
            repo_identities = _git_include_root_identities(repo, tuple(roots))
        except OSError:
            repo_identities = {}
        git_identities.update(repo_identities)
        git_duration_ns = max(0, time.perf_counter_ns() - git_started_ns)
        per_root_duration_ns = git_duration_ns // len(roots)
        for root in roots:
            root_durations_ns[root] += per_root_duration_ns

    root_identities: list[IncludeRootIdentity] = []
    recursive_walks = 0
    for root in resolved_roots:
        method = "git-tree"
        root_digest = git_identities.get(root)
        if root_digest is None:
            method = "recursive-content"
            recursive_walks += 1
            recursive_started_ns = time.perf_counter_ns()
            try:
                root_digest = _recursive_include_root_identity(root)
            except OSError as exc:
                raise HeaderIdentityError(
                    f"Failed fingerprinting provider include path: {root}"
                ) from exc
            root_durations_ns[root] += max(
                0,
                time.perf_counter_ns() - recursive_started_ns,
            )
        root_identities.append(
            IncludeRootIdentity(
                path=str(root),
                method=method,
                digest=root_digest,
                duration_ns=root_durations_ns[root],
            )
        )

    aggregate_digest = hashlib.sha256()
    aggregate_digest.update(b"ordered-include-roots-v3\0")
    for index, identity in enumerate(root_identities):
        aggregate_digest.update(str(index).encode("ascii"))
        aggregate_digest.update(b"\0")
        aggregate_digest.update(
            identity.path.encode("utf-8", errors="surrogateescape")
        )
        aggregate_digest.update(b"\0")
        aggregate_digest.update(identity.method.encode("ascii"))
        aggregate_digest.update(b"\0")
        aggregate_digest.update(identity.digest.encode("ascii"))
        aggregate_digest.update(b"\0")
    return IncludeDirsIdentity(
        roots=tuple(root_identities),
        digest=aggregate_digest.hexdigest(),
        recursive_walks=recursive_walks,
        duration_ns=max(0, time.perf_counter_ns() - started_ns),
    )


__all__ = [
    "HeaderIdentityError",
    "IncludeDirsIdentity",
    "IncludeRootIdentity",
    "include_dirs_identity",
]
