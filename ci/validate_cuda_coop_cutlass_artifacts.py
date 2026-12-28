# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validate standalone wheel and source archives without importing them."""

from __future__ import annotations

import argparse
import email.parser
import json
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.specifiers import Specifier
from packaging.utils import canonicalize_name

_PACKAGE = "cuda/coop/cutlass/"
_HEADERS = _PACKAGE + "_headers/"
_LICENSES = {"LICENSE", "cub/LICENSE.TXT", "libcudacxx/LICENSE.TXT", "thrust/LICENSE"}
# Mandatory base dependencies may be unconditional or OS-wide. A supported
# extra by itself contributes no requirement to the base install.
_BASE_PLATFORMS: dict[str | None, tuple[str, ...]] = {None: ("linux", "win32")}
for variable, value, platforms in (
    ("sys_platform", "linux", ("linux",)),
    ("os_name", "posix", ("linux",)),
    ("platform_system", "Linux", ("linux",)),
    ("sys_platform", "win32", ("win32",)),
    ("os_name", "nt", ("win32",)),
    ("platform_system", "Windows", ("win32",)),
    ("extra", "bench", ()),
    ("extra", "cu13", ()),
    ("extra", "test", ()),
):
    _BASE_PLATFORMS[f'{variable} == "{value}"'] = platforms
    _BASE_PLATFORMS[f'"{value}" == {variable}'] = platforms


def _cu13_markers(predicates: tuple[str, ...]) -> set[str]:
    return {
        marker
        for pred in predicates
        for cu13 in ('extra == "cu13"', '"cu13" == extra')
        for marker in (
            f"{pred} and {cu13}",
            f"({pred}) and {cu13}",
            f"{cu13} and {pred}",
            f"{cu13} and ({pred})",
        )
    }


_CU13_WIN32_MARKERS = _cu13_markers(
    (
        'sys_platform == "win32"',
        '"win32" == sys_platform',
        'os_name == "nt"',
        '"nt" == os_name',
        'platform_system == "Windows"',
        '"Windows" == platform_system',
    )
)
_CU13_LINUX_MARKERS = _cu13_markers(
    (
        'sys_platform != "win32"',
        '"win32" != sys_platform',
        'sys_platform == "linux"',
        '"linux" == sys_platform',
        'os_name == "posix"',
        '"posix" == os_name',
        'platform_system == "Linux"',
        '"Linux" == platform_system',
    )
)
_REQUIRED = (
    {
        _PACKAGE + name
        for name in (
            "__init__.py",
            "__init__.pyi",
            "py.typed",
            "_thread_data.py",
            "_thread_data.pyi",
            "_temp_storage.py",
            "_temp_storage.pyi",
            "_compiler/_runtime.py",
            "_compiler/_storage.py",
            "_headers/__init__.py",
        )
    }
    | {
        _HEADERS + "include/" + name
        for name in (
            "cub/block/block_load.cuh",
            "cub/block/block_store.cuh",
            "cub/block/block_reduce.cuh",
            "cub/block/block_scan.cuh",
            "cub/warp/warp_load.cuh",
            "thrust/detail/raw_pointer_cast.h",
            "cuda/std/cstdint",
            "nv/target",
        )
    }
    | {_HEADERS + "cccl-bundle-provenance.json"}
)


def _one(names: set[str], suffix: str) -> str:
    matches = [name for name in names if name.endswith(suffix)]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one {suffix}: {matches}")
    return matches[0]


def _metadata(content: bytes, version: str | None) -> None:
    metadata = email.parser.BytesParser().parsebytes(content)
    if metadata.get("Name") != "cuda-coop-cutlass":
        raise SystemExit("Unexpected standalone distribution name")
    if version is not None and metadata.get("Version") != version:
        raise SystemExit(
            f"Expected distribution version {version}, got {metadata.get('Version')}"
        )
    if metadata.get("Requires-Python") != ">=3.10":
        raise SystemExit("The standalone package requires Python >=3.10")
    if set(metadata.get_all("Provides-Extra", [])) != {"bench", "cu13", "test"}:
        raise SystemExit("Unexpected standalone package extras")
    requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist", [])]
    names = {canonicalize_name(r.name) for r in requirements}
    if any(name == "cuda-coop" or "numba" in name for name in names):
        raise SystemExit("The standalone wheel includes a neutral/Numba dependency")
    for platform, floor in (("linux", "1.2.3"), ("win32", "1.6.1")):
        _base_dependencies(requirements, platform, floor)
    _cu13_dependencies(requirements)


def _cu13_dependencies(requirements: list[Requirement]) -> None:
    nvjitlink = [
        r for r in requirements if canonicalize_name(r.name) == "nvidia-nvjitlink"
    ]
    if not nvjitlink:
        raise SystemExit("Windows [cu13] must require nvidia-nvjitlink>=13.5,<14")
    expected_specs = {Specifier(">=13.5"), Specifier("<14")}
    for requirement in nvjitlink:
        marker = str(requirement.marker) if requirement.marker is not None else None
        if marker not in _CU13_WIN32_MARKERS:
            raise SystemExit(f"Unsupported marker for nvidia-nvjitlink: {marker}")
        if (
            requirement.url is not None
            or requirement.extras
            or not expected_specs <= set(requirement.specifier)
            or "13.5.0" not in requirement.specifier
            or "13.4.92" in requirement.specifier
            or "14.0" in requirement.specifier
        ):
            raise SystemExit("Windows [cu13] must require nvidia-nvjitlink>=13.5,<14")

    expected_extras = {"crt", "cudart", "nvjitlink", "nvrtc"}
    toolkits = [r for r in requirements if canonicalize_name(r.name) == "cuda-toolkit"]
    by_platform: dict[str, Requirement] = {}
    for requirement in toolkits:
        marker = str(requirement.marker) if requirement.marker is not None else None
        if marker in _CU13_LINUX_MARKERS:
            platform = "linux"
        elif marker in _CU13_WIN32_MARKERS:
            platform = "win32"
        else:
            raise SystemExit(f"Unsupported marker for cuda-toolkit: {marker}")
        if platform in by_platform:
            raise SystemExit(f"Multiple [cu13] cuda-toolkit entries for {platform}")
        if requirement.url is not None or requirement.extras != expected_extras:
            raise SystemExit("Unexpected [cu13] cuda-toolkit extras or URL")
        by_platform[platform] = requirement
    if set(by_platform) != {"linux", "win32"}:
        raise SystemExit(
            "Expected [cu13] cuda-toolkit requirements for linux and win32"
        )
    linux_specs = by_platform["linux"].specifier
    if (
        not {Specifier(">=13.1"), Specifier("<13.5")} <= set(linux_specs)
        or "13.4.3" not in linux_specs
        or "13.5.0" in linux_specs
    ):
        raise SystemExit("Linux [cu13] must require cuda-toolkit>=13.1,<13.5")
    win_specs = by_platform["win32"].specifier
    if (
        not {Specifier(">=13.4"), Specifier("<14")} <= set(win_specs)
        or "13.4.3" not in win_specs
        or "13.5.0" not in win_specs
        or "13.6.0" not in win_specs
        or "13.3.1" in win_specs
        or "14.0" in win_specs
    ):
        raise SystemExit("Windows [cu13] must require cuda-toolkit>=13.4,<14")


def _base_dependencies(
    requirements: list[Requirement], platform: str, floor: str
) -> None:
    required = {
        "nvidia-cutlass-dsl",
        "cuda-bindings",
        "cuda-core",
        "cuda-pathfinder",
        "numpy",
        "packaging",
        "typing-extensions",
    }
    base = {}
    pathfinder = []
    for requirement in requirements:
        name = canonicalize_name(requirement.name)
        if name not in required:
            continue
        marker = str(requirement.marker) if requirement.marker is not None else None
        if marker not in _BASE_PLATFORMS:
            raise SystemExit(f"Unsupported marker for {name}: {marker}")
        platforms = _BASE_PLATFORMS[marker]
        if platform not in platforms:
            # Windows CI installs both declared extras. Their Pathfinder
            # constraints must admit the Windows floor, but cannot establish it.
            if (
                platform == "win32"
                and not platforms
                and name == "cuda-pathfinder"
                and (requirement.url is not None or floor not in requirement.specifier)
            ):
                raise SystemExit(
                    f"Windows [cu13,test] must allow cuda-pathfinder {floor}"
                )
            continue
        if name == "cuda-pathfinder":
            if requirement.url is not None:
                raise SystemExit(f"Direct cuda-pathfinder reference on {platform}")
            pathfinder.append(requirement.specifier)
        elif name in base:
            raise SystemExit(f"Multiple base requirements for {name} on {platform}")
        base[name] = requirement
    minimum = Specifier(f">={floor}")
    if not any(minimum in set(specs) for specs in pathfinder) or any(
        floor not in specs for specs in pathfinder
    ):
        raise SystemExit(
            f"cuda-pathfinder dependency on {platform} must require >={floor}"
        )
    if not required <= base.keys():
        raise SystemExit(f"Missing standalone dependencies: {required - base.keys()}")
    expected = Requirement("nvidia-cutlass-dsl[cu13]>=4.9.0,<4.10")
    # Older packaging releases compare Requirement objects by identity.
    compilers = [
        (r.extras, r.specifier, r.marker, r.url)
        for r in requirements
        if canonicalize_name(r.name) == expected.name
    ]
    if compilers != [(expected.extras, expected.specifier, None, None)]:
        raise SystemExit(f"Expected CUTLASS dependency {expected}")


def _provenance(content: bytes, source_commit: str | None) -> None:
    provenance = json.loads(content)
    if (
        set(provenance) != {"cccl_source_commit"}
        or not isinstance(provenance["cccl_source_commit"], str)
        or re.fullmatch(r"[0-9A-Za-z._+-]+", provenance["cccl_source_commit"]) is None
    ):
        raise SystemExit("Invalid bundled-header source revision")
    if source_commit is not None and provenance["cccl_source_commit"] != source_commit:
        raise SystemExit(
            f"Expected bundled headers from {source_commit}, got {provenance}"
        )


def validate_wheel(path: Path, version: str | None, source_commit: str | None) -> None:
    if not path.name.endswith("-py3-none-any.whl"):
        raise SystemExit("cuda-coop-cutlass must produce a py3-none-any wheel")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        _metadata(archive.read(_one(names, ".dist-info/METADATA")), version)
        metadata = email.parser.BytesParser().parsebytes(
            archive.read(_one(names, ".dist-info/WHEEL"))
        )
        if metadata.get("Root-Is-Purelib", "").lower() != "true" or metadata.get_all(
            "Tag", []
        ) != ["py3-none-any"]:
            raise SystemExit("Unexpected standalone wheel platform metadata")
        if missing := _REQUIRED - names:
            raise SystemExit(f"Missing wheel payload: {sorted(missing)}")
        for name in names:
            if name == "cuda/__init__.py" or (
                name.startswith("cuda/coop/") and not name.startswith(_PACKAGE)
            ):
                raise SystemExit(f"Unexpected namespace-parent payload: {name}")
            if any(
                s.lower() in {".so", ".dll", ".a", ".pyd", ".dylib", ".exe"}
                for s in PurePosixPath(name).suffixes
            ):
                raise SystemExit(f"Native binary in universal wheel: {name}")
        licenses = {
            n.split(".dist-info/licenses/", 1)[1]
            for n in names
            if ".dist-info/licenses/" in n
        }
        if missing := _LICENSES - licenses:
            raise SystemExit(f"Missing wheel licenses: {sorted(missing)}")
        _provenance(
            archive.read(_HEADERS + "cccl-bundle-provenance.json"), source_commit
        )


def validate_sdist(path: Path, version: str | None, source_commit: str | None) -> None:
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        roots = {PurePosixPath(m.name).parts[0] for m in members}
        if len(roots) != 1:
            raise SystemExit("The sdist must have exactly one root directory")
        root = roots.pop() + "/"
        names = {m.name[len(root) :] for m in members if m.isfile()}
        required = {
            "pyproject.toml",
            "CMakeLists.txt",
            "LICENSE",
            "README.md",
            "PKG-INFO",
            "cccl-bundle-provenance.json",
            _PACKAGE + "__init__.py",
            "_cccl/cmake/CCCLInstallRules.cmake",
            "_cccl/cmake/install/cub.cmake",
            "_cccl/cub/cub/block/block_load.cuh",
            "_cccl/thrust/thrust/detail/raw_pointer_cast.h",
            "_cccl/libcudacxx/include/cuda/std/cstdint",
        } | {"_cccl/" + license for license in _LICENSES}
        if missing := required - names:
            raise SystemExit(f"Missing self-contained sdist inputs: {sorted(missing)}")
        license_file = archive.extractfile(root + "LICENSE")
        bundle_license = archive.extractfile(root + "_cccl/LICENSE")
        assert license_file is not None and bundle_license is not None
        if license_file.read() != bundle_license.read():
            raise SystemExit("The sdist LICENSE differs from the bundled CCCL license")
        for member in members:
            parts = PurePosixPath(member.name).parts
            if ".." in parts or member.name.startswith("/"):
                raise SystemExit(f"Unsafe sdist path: {member.name}")
            if any(part in {".venv", "__pycache__", ".git"} for part in parts):
                raise SystemExit(f"Generated state in sdist: {member.name}")
        metadata = archive.extractfile(root + "PKG-INFO")
        provenance = archive.extractfile(root + "cccl-bundle-provenance.json")
        assert metadata is not None and provenance is not None
        _metadata(metadata.read(), version)
        _provenance(provenance.read(), source_commit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-tag", help="Require the wheel and sdist for this tag"
    )
    parser.add_argument(
        "--source-commit", help="Require this CCCL commit in both header bundles"
    )
    parser.add_argument("artifacts", type=Path, nargs="+")
    args = parser.parse_args()
    version = None
    if args.release_tag is not None:
        match = re.fullmatch(
            r"cuda-coop-cutlass-v([0-9]+\.[0-9]+\.[0-9]+(?:rc[0-9]+)?)",
            args.release_tag,
        )
        if not match:
            parser.error(
                "expected tag cuda-coop-cutlass-vX.Y.Z or cuda-coop-cutlass-vX.Y.ZrcN"
            )
        version = match.group(1)
        prefix = f"cuda_coop_cutlass-{version}"
        expected = sorted([f"{prefix}-py3-none-any.whl", f"{prefix}.tar.gz"])
        if sorted(path.name for path in args.artifacts) != expected:
            parser.error(f"expected release artifacts {expected}")
    if args.source_commit is not None and not re.fullmatch(
        "[0-9a-f]{40}", args.source_commit
    ):
        parser.error("expected a full Git commit SHA")
    for path in args.artifacts:
        if path.suffix == ".whl":
            validate_wheel(path, version, args.source_commit)
        elif path.name.endswith(".tar.gz"):
            validate_sdist(path, version, args.source_commit)
        else:
            raise SystemExit(f"Unsupported artifact: {path}")


if __name__ == "__main__":
    main()
