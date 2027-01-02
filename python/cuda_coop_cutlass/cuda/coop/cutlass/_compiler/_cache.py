# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


"""Write compiled LTO-IR atomically and verify cached contents before reuse."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import stat
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from cutlass.base_dsl.common import DSLRuntimeError

from ._layout import _validate_storage_layout
from ._types import ScratchLayout

if os.name == "nt":
    import msvcrt
else:
    import fcntl


CACHE_DIR_ENV = "CUDA_COOP_CUTLASS_PROVIDER_CACHE_DIR"

_PACK_STORAGE_ERRORS = (
    errno.ENOSPC,
    errno.EROFS,
    getattr(errno, "EDQUOT", errno.ENOSPC),
)

_SOURCE_CACHE: dict[str, _CachedBundle] = {}
_MANAGED_BUNDLE_PATHS: set[str] = set()
_STATE_LOCK = threading.RLock()
_ARTIFACT_LOCKS: dict[str, threading.RLock] = {}
_ACTIVE_ARTIFACT_LOCK_FDS: set[int] = set()


@dataclass(frozen=True)
class _CachedBundle:
    """Pair an LTO-IR artifact with the layouts from its compilation.

    Size and digest validate the artifact's bytes. ``layouts_by_expression``
    stores compiler-query results rather than caller keys, so a new trace can
    reuse the bundle with its own requirement identities.
    """

    path: str
    artifact_size: int | None = None
    artifact_sha256: str | None = None
    layouts_by_expression: dict[str, ScratchLayout] = field(
        default_factory=dict
    )


def _acquire_state_lock_before_fork() -> None:
    _STATE_LOCK.acquire()


def _release_state_lock_after_fork() -> None:
    _STATE_LOCK.release()


def _reset_locks_after_fork() -> None:
    """Discard inherited lock state without unlocking the parent process.

    Close inherited artifact descriptors and create new thread locks in the
    child. A parent-owned lock context must not release its lock from the
    child.
    """

    global _ACTIVE_ARTIFACT_LOCK_FDS, _ARTIFACT_LOCKS, _STATE_LOCK
    for descriptor in _ACTIVE_ARTIFACT_LOCK_FDS:
        try:
            os.close(descriptor)
        except OSError:
            pass
    _ACTIVE_ARTIFACT_LOCK_FDS = set()
    _STATE_LOCK = threading.RLock()
    _ARTIFACT_LOCKS = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_acquire_state_lock_before_fork,
        after_in_parent=_release_state_lock_after_fork,
        after_in_child=_reset_locks_after_fork,
    )


def _local_artifact_lock(path: str) -> threading.RLock:
    """Share one in-process lock for aliases of the same artifact path."""

    real_path = os.path.realpath(path)
    with _STATE_LOCK:
        return _ARTIFACT_LOCKS.setdefault(real_path, threading.RLock())


def _close_artifact_lock_descriptor(descriptor: int) -> None:
    """Close and forget a lock descriptor while holding the state lock."""

    with _STATE_LOCK:
        try:
            os.close(descriptor)
        except OSError:
            pass
        finally:
            _ACTIVE_ARTIFACT_LOCK_FDS.discard(descriptor)


@contextmanager
def artifact_lock(path: str, *, scope: str):
    """Serialize one artifact across threads and processes.

    A local reentrant lock protects threads, and a sidecar file lock protects
    processes. Validate the lock file before use. Only the process that
    acquired the descriptor may release it, including when a fork occurs
    inside the context.
    """

    lock_path = f"{path}.lock"
    local_lock = _local_artifact_lock(path)
    with local_lock:
        flags = os.O_CREAT | os.O_RDWR
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor_owner_pid = os.getpid()
        descriptor: int | None = None
        try:
            with _STATE_LOCK:
                descriptor = os.open(lock_path, flags, 0o600)
                _ACTIVE_ARTIFACT_LOCK_FDS.add(descriptor)
            lock_stat = os.fstat(descriptor)
            if not stat.S_ISREG(lock_stat.st_mode):
                raise OSError("provider artifact lock is not a regular file")
            getuid = getattr(os, "getuid", None)
            if getuid is not None and lock_stat.st_uid != getuid():
                raise OSError(
                    "provider artifact lock is not owned by this user"
                )
            if os.name == "nt":
                # An empty file can be locked beyond EOF. Writing the first
                # byte would race another process locking the same range.
                while True:
                    try:
                        msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
                        break
                    except OSError as exc:
                        # The CRT gives up after ten seconds of contention.
                        if exc.errno != errno.EDEADLK:
                            raise
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
        except OSError as exc:
            raise DSLRuntimeError(
                f"Failed locking {scope} provider cache artifact.",
                cause=exc,
            ) from exc
        else:
            try:
                yield
            finally:
                if os.getpid() == descriptor_owner_pid:
                    try:
                        if os.name == "nt":
                            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                        else:
                            fcntl.flock(descriptor, fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            if descriptor is not None and os.getpid() == descriptor_owner_pid:
                _close_artifact_lock_descriptor(descriptor)


def memory_cached_bundle(cache_key: str) -> _CachedBundle | None:
    """Revalidate the file behind a memory entry and discard a stale entry.

    A cached path alone cannot establish that the artifact still exists or has
    the expected contents. Recheck size and digest before returning it.
    """

    with _STATE_LOCK:
        cached = _SOURCE_CACHE.get(cache_key)
    if cached is None:
        return None
    if _cached_artifact_is_valid(cached):
        return cached
    with _STATE_LOCK:
        if _SOURCE_CACHE.get(cache_key) is cached:
            _SOURCE_CACHE.pop(cache_key, None)
    return None


def store_memory_bundle(cache_key: str, cached: _CachedBundle) -> None:
    with _STATE_LOCK:
        _SOURCE_CACHE[cache_key] = cached


def add_managed_bundle_path(path: str) -> None:
    """Remember a provider path for cleanup of persistent link options."""

    with _STATE_LOCK:
        _MANAGED_BUNDLE_PATHS.add(os.path.realpath(path))


def managed_bundle_paths() -> frozenset[str]:
    """List provider bundle paths to remove from persistent link options."""

    with _STATE_LOCK:
        return frozenset(_MANAGED_BUNDLE_PATHS)


def _cache_dir_name() -> str:
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return "cuda_coop_cutlass_provider"
    return f"cuda_coop_cutlass_provider_{getuid()}"


_CACHE_DIR = os.path.join(tempfile.gettempdir(), _cache_dir_name())


def configured_cache_dir() -> str:
    """Resolve the override or default cache directory."""

    cache_dir = os.environ.get(CACHE_DIR_ENV)
    if cache_dir:
        return os.path.abspath(os.path.expanduser(cache_dir))
    return _CACHE_DIR


def ensure_cache_dir(scope: str) -> str:
    """Prepare an owned directory for artifacts and temporary files.

    Reject a symlink or a non-directory at the configured path. Where user IDs
    are available, require ownership by the current user; restrict directory
    permissions before writing artifacts.
    """

    cache_dir = configured_cache_dir()
    try:
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        cache_stat = os.lstat(cache_dir)
        if stat.S_ISLNK(cache_stat.st_mode) or not stat.S_ISDIR(
            cache_stat.st_mode
        ):
            raise DSLRuntimeError(
                f"{scope} provider cache path is not a real directory."
            )
        getuid = getattr(os, "getuid", None)
        if getuid is not None and cache_stat.st_uid != getuid():
            raise DSLRuntimeError(
                f"{scope} provider cache directory is not owned by this user."
            )
        if stat.S_IMODE(cache_stat.st_mode) != 0o700:
            os.chmod(cache_dir, 0o700)
    except OSError as exc:
        raise DSLRuntimeError(
            f"Failed preparing {scope} provider cache directory.",
            cause=exc,
        ) from exc
    return cache_dir


def artifact_path(stem: str, *, scope: str) -> str:
    # Older Windows workers write byte zero before taking their lock. Keep
    # their artifacts and locks separate during an upgrade or rollback.
    suffix = ".v2.ltoir" if os.name == "nt" else ".ltoir"
    return os.path.join(ensure_cache_dir(scope), stem + suffix)


def write_binary_atomic(
    path: str, blob: bytes | bytearray, *, scope: str
) -> None:
    """Flush a temporary file before replacing the cache file.

    Create the temporary file in the configured cache directory. On failure,
    remove it and report the provider scope.
    """

    cache_dir = ensure_cache_dir(scope)
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_dir,
            prefix=".bundle-",
            delete=False,
        ) as f:
            temp_path = f.name
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    except OSError as exc:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        raise DSLRuntimeError(
            f"Failed writing {scope} provider cache artifact.",
            cause=exc,
        ) from exc


def write_text_atomic(path: str, text: str, *, scope: str) -> None:
    write_binary_atomic(path, text.encode("utf-8"), scope=scope)


def _cached_artifact_is_valid(cached: _CachedBundle) -> bool:
    """Check a regular artifact against its recorded size and hash."""

    if (
        cached.artifact_size is None
        or cached.artifact_size <= 0
        or cached.artifact_sha256 is None
    ):
        return False
    try:
        output_stat = os.lstat(cached.path)
        if (
            not stat.S_ISREG(output_stat.st_mode)
            or output_stat.st_size != cached.artifact_size
        ):
            return False
        artifact_digest = hashlib.sha256()
        with open(cached.path, "rb") as artifact_file:
            while chunk := artifact_file.read(1024 * 1024):
                artifact_digest.update(chunk)
    except OSError:
        return False
    return artifact_digest.hexdigest() == cached.artifact_sha256


def materialize_pack_artifact(
    blob: bytes, *, allow_fallback: bool
) -> str | None:
    """Return a stable link path or None to try the ordinary provider cache."""

    digest = hashlib.sha256(blob).hexdigest()
    path = artifact_path(f"aot-{digest}", scope="cuda.coop.cutlass")
    expected = _CachedBundle(path, len(blob), digest)
    try:
        with artifact_lock(path, scope="cuda.coop.cutlass"):
            if not _cached_artifact_is_valid(expected):
                write_binary_atomic(path, blob, scope="cuda.coop.cutlass")
    except DSLRuntimeError as exc:
        # The ordinary cache may already contain a usable artifact. Keep
        # ownership, permissions and other validation failures fatal.
        cause = exc.__cause__
        if (
            not allow_fallback
            or not isinstance(cause, OSError)
            or cause.errno not in _PACK_STORAGE_ERRORS
        ):
            raise
        logging.getLogger(__name__).warning(
            "Cannot write AOT copy %s (%s), trying the provider cache or JIT",
            path,
            cause,
        )
        return None
    return path


def load_bundle(path: str, cache_key: str) -> _CachedBundle | None:
    """Reuse an artifact whose contents and stored layouts pass validation.

    The metadata supplies the expected key, byte size, digest, and layout map.
    Invalid entries are cache misses. The bundle compiler separately checks
    that the layout map contains the complete set of requested expressions.
    """

    try:
        with open(f"{path}.json", encoding="utf-8") as stream:
            metadata = json.load(stream)
        if metadata["cache_key"] != cache_key:
            return None
        layouts = {
            expression: _validate_storage_layout(
                layout["size_in_bytes"],
                layout["alignment"],
                description=expression,
            )
            for expression, layout in metadata.get("layouts", {}).items()
        }
        cached = _CachedBundle(
            path, metadata["size"], metadata["sha256"], layouts
        )
        return cached if _cached_artifact_is_valid(cached) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def publish_bundle(
    path: str,
    cache_key: str,
    blob: bytes,
    *,
    layouts_by_expression: dict[str, ScratchLayout] | None = None,
) -> _CachedBundle:
    """Publish the image before its digest and layout metadata.

    The caller must hold the artifact lock across this operation. Metadata
    records ``layouts_by_expression`` from the same compilation as ``blob``;
    readers can then check both the artifact bytes and requested layout set.
    Each file is replaced atomically. Publishing metadata last lets readers
    reject an incomplete or mismatched pair.
    """

    cached = _CachedBundle(
        path,
        len(blob),
        hashlib.sha256(blob).hexdigest(),
        layouts_by_expression or {},
    )
    write_binary_atomic(path, blob, scope="cuda.coop.cutlass")
    write_text_atomic(
        f"{path}.json",
        json.dumps(
            {
                "cache_key": cache_key,
                "size": len(blob),
                "sha256": cached.artifact_sha256,
                "layouts": {
                    expression: asdict(layout)
                    for expression, layout in (
                        cached.layouts_by_expression.items()
                    )
                },
            },
            sort_keys=True,
        )
        + "\n",
        scope="cuda.coop.cutlass",
    )
    return cached
