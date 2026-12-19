# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise standalone artifact routing and release checks."""

import hashlib
import io
import json
import os
import runpy
import shlex
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml
from packaging.markers import Marker

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def _generate(tmp_path, full=(), lite=(), workflow="pull_request"):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github/actions/workflow-build/build-workflow.py"),
            str(ROOT / "ci/matrix.yaml"),
            "--workflows",
            workflow,
            "--full-build-projects",
            *full,
            "--lite-build-projects",
            *lite,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads((tmp_path / "workflow/workflow.json").read_text())


@pytest.mark.parametrize(
    "schedule,lite,suite_args,test_name,gpus",
    [
        ("pull_request", False, "-suite pr", "Test cuda.coop.cutlass", ["l4"]),
        ("pull_request", True, "-suite smoke", "Test cuda.coop.cutlass smoke", ["l4"]),
        ("weekly", False, "", "Test cuda.coop.cutlass full", ["h100", "l4"]),
    ],
)
def test_runtime_uses_the_cpu_qualified_artifact(
    tmp_path, schedule, lite, suite_args, test_name, gpus
):
    projects = ["cuda_coop_cutlass"]
    workflow = _generate(
        tmp_path, () if lite else projects, projects if lite else (), workflow=schedule
    )
    pairs = [p for g in workflow.values() for p in g.get("two_stage", [])]
    assert len(pairs) == 1
    (producer,) = pairs[0]["producers"]
    consumers = pairs[0]["consumers"]
    python_args = ["-py-version", "3.12"]
    assert shlex.split(producer["command"])[1:] == ["-stage", "compile", *python_args]
    assert producer["gpu_count"] == 0
    assert sorted(job["runner"] for job in consumers) == [
        f"linux-amd64-gpu-{gpu}-latest-1" for gpu in gpus
    ]
    runtime_args = ["-stage", "runtime", *suite_args.split(), *python_args]
    for consumer in consumers:
        assert shlex.split(consumer["command"])[1:] == runtime_args
        assert f"] {test_name}(" in consumer["name"]
        assert producer["cuda"] == consumer["cuda"]
        for field in ("py_version", "cpu", "project"):
            assert (
                producer["origin"]["matrix_job"][field]
                == consumer["origin"]["matrix_job"][field]
            )
    jobs = [producer, *consumers] + [
        j for g in workflow.values() for j in g.get("standalone", [])
    ]
    for job in jobs:
        assert (ROOT / job["command"].split('"')[1]).is_file()
        assert "numba" not in job["command"]
        assert "coexistence" not in job["command"]
        if not job["gpu_count"]:
            assert "] Build cuda.coop.cutlass(" in job["name"]
    assert sum(job["gpu_count"] for job in jobs) == len(gpus)


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/release-wheels.yml",
        ".github/workflows/release-cuda-coop-cutlass.yml",
        "python/cuda_coop_cutlass/cuda/coop/cutlass/_compiler/_runtime.py",
        "python/cuda_coop_cutlass/pyproject.toml",
        "ci/test/test_cuda_coop_cutlass_ci.py",
        "ci/test/test_benchmark_python_project.py",
        "ci/bench/compare_paths.sh",
        "ci/cuda_coop_cutlass_requirements.txt",
        "ci/test_cuda_coop_cutlass.sh",
        "docs/python/coop_cutlass/cutlass_integration_example.py",
        "docs/python/coop_cutlass/debugger_walkthrough.py",
        "ci/validate_cuda_coop_cutlass_artifacts.py",
        "ci/verify_cuda_coop_cutlass_index.py",
    ],
)
def test_standalone_changes_select_only_standalone_project(path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "ci/inspect_changes.py"), "--stdin"],
        input=path + "\n",
        check=True,
        capture_output=True,
        text=True,
    )
    selection = dict(
        line.split("=", 1)
        for line in result.stdout.splitlines()
        if line.startswith(("FULL_BUILD=", "LITE_BUILD="))
    )
    assert selection == {"FULL_BUILD": "cuda_coop_cutlass", "LITE_BUILD": ""}


def test_generic_wheel_workflow_excludes_standalone_package(tmp_path):
    workflow = _generate(tmp_path, ["cuda_coop_cutlass"], workflow="python-wheels")
    assert not workflow


@pytest.mark.parametrize(
    "dependency,replacement,error",
    [
        ("cuda-pathfinder>=1.6.1", "cuda-pathfinder!=1.6.0", "dependency on win32"),
        (
            "cuda-pathfinder>=1.6.1; sys_platform == 'win32'",
            "cuda-pathfinder>=1.6.1; sys_platform == 'win32' and python_version >= '3.11'",
            "Unsupported marker for cuda-pathfinder",
        ),
        (
            "cuda-pathfinder>=1.6.1",
            "cuda-pathfinder>=1.6.1,!=1.6.1",
            "dependency on win32",
        ),
        (
            "numpy",
            "numpy; os_name == 'posix'",
            "Missing standalone dependencies.*numpy",
        ),
        (
            "numpy",
            "numpy; platform_system == 'Linux'",
            "Missing standalone dependencies.*numpy",
        ),
        (
            "numpy",
            "numpy; sys_platform != 'win32' or python_version >= '3.11'",
            "Unsupported marker for numpy",
        ),
        (
            None,
            "cuda-pathfinder<1.6.1; sys_platform == 'win32' and python_version == '3.10'",
            "Unsupported marker for cuda-pathfinder",
        ),
        (
            None,
            "numpy<2; platform_machine == 'aarch64'",
            "Unsupported marker for numpy",
        ),
        (
            None,
            "cuda-pathfinder @ file:///wheels/cuda_pathfinder-1.6.0-py3-none-any.whl "
            "; sys_platform == 'win32'",
            "Direct cuda-pathfinder reference on win32",
        ),
        (None, "packaging<1", "Multiple base requirements for packaging"),
        ("numpy", "numpy; extra == 'test'", "Missing standalone dependencies.*numpy"),
        (None, "cuda-pathfinder>=1.3.4; extra == 'test'", None),
        (
            None,
            "cuda-pathfinder<1.6.1; extra == 'test'",
            "must allow cuda-pathfinder 1.6.1",
        ),
        (
            None,
            "cuda-pathfinder @ file:///wheels/cuda_pathfinder-1.6.0-py3-none-any.whl "
            "; 'cu13' == extra",
            "must allow cuda-pathfinder 1.6.1",
        ),
        (
            "cuda-pathfinder>=1.6.1; sys_platform == 'win32'",
            "cuda-pathfinder>=1.6.1; extra == 'test'",
            "dependency on win32",
        ),
        ("numpy", "numpy; extra == 'bench'", "Missing standalone dependencies.*numpy"),
        (None, "numpy; extra == 'bench'", None),
        (None, "numpy; 'bench' == extra", None),
        (None, "numpy; extra == 'cu13'", None),
        (
            "cuda-pathfinder>=1.6.1; sys_platform == 'win32'",
            "cuda-pathfinder>=1.6.1; os_name == 'nt'",
            None,
        ),
        (
            "cuda-pathfinder>=1.6.1; sys_platform == 'win32'",
            "cuda-pathfinder>=1.6.1; 'win32' == sys_platform",
            None,
        ),
        (None, "numpy; 'test' == extra", None),
        (
            None,
            "cuda-pathfinder<1.6.1; 'win32' == sys_platform and python_version == '3.10'",
            "Unsupported marker for cuda-pathfinder",
        ),
        (
            "nvidia-nvjitlink>=13.5,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "nvidia-nvjitlink>=13.4.92,<14; sys_platform == 'win32' and extra == 'cu13'",
            "Windows \\[cu13\\] must require nvidia-nvjitlink>=13\\.5,<14",
        ),
        (
            "nvidia-nvjitlink>=13.5,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "nvidia-nvjitlink>=13.5,<14; extra == 'cu13'",
            "Unsupported marker for nvidia-nvjitlink",
        ),
        (
            "nvidia-nvjitlink>=13.5,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "nvidia-nvjitlink>=13.5,<14; sys_platform == 'win32' and python_version >= '3.11' and extra == 'cu13'",
            "Unsupported marker for nvidia-nvjitlink",
        ),
        (
            "nvidia-nvjitlink>=13.5,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "nvidia-nvjitlink>=13.5,<14; os_name == 'nt' and 'cu13' == extra",
            None,
        ),
        (
            "nvidia-nvjitlink>=13.5,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "numpy; extra == 'cu13'",
            "Windows \\[cu13\\] must require nvidia-nvjitlink>=13\\.5,<14",
        ),
        (
            "cuda-toolkit[cudart,crt,nvrtc,nvjitlink]>=13.1,<13.5; (sys_platform != 'win32') and extra == 'cu13'",
            "cuda-toolkit[cudart,crt,nvrtc,nvjitlink]>=13.1,<14; (sys_platform != 'win32') and extra == 'cu13'",
            "Linux \\[cu13\\] must require cuda-toolkit>=13\\.1,<13\\.5",
        ),
        (
            "cuda-toolkit[cudart,crt,nvrtc,nvjitlink]>=13.4,<14; (sys_platform == 'win32') and extra == 'cu13'",
            "cuda-toolkit[cudart,crt,nvrtc,nvjitlink]==13.4.*; (sys_platform == 'win32') and extra == 'cu13'",
            "Windows \\[cu13\\] must require cuda-toolkit>=13\\.4,<14",
        ),
    ],
)
def test_artifact_requires_dependencies_on_both_platforms(
    dependency, replacement, error, monkeypatch
):
    # packaging 21.3 compares independently parsed markers by identity.
    monkeypatch.setattr(Marker, "__eq__", object.__eq__)
    monkeypatch.setattr(Marker, "__hash__", object.__hash__)
    validator = runpy.run_path(str(ROOT / "ci/validate_cuda_coop_cutlass_artifacts.py"))
    with (ROOT / "python/cuda_coop_cutlass/pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]

    def extra_requirement(extra, req):
        head, sep, marker = req.partition(";")
        if sep:
            return f"{head.strip()}; ({marker.strip()}) and extra == '{extra}'"
        return f"{req}; extra == '{extra}'"

    fields = [
        f"Name: {project['name']}",
        f"Requires-Python: {project['requires-python']}",
        *(f"Provides-Extra: {extra}" for extra in project["optional-dependencies"]),
        *(f"Requires-Dist: {req}" for req in project["dependencies"]),
        *(
            f"Requires-Dist: {extra_requirement(extra, req)}"
            for extra, reqs in project["optional-dependencies"].items()
            for req in reqs
        ),
    ]
    metadata = "\n".join(fields)
    validator["_metadata"](metadata.encode(), None)
    if dependency is None:
        modified = metadata + f"\nRequires-Dist: {replacement}"
    else:
        target = f"Requires-Dist: {dependency}"
        matches = [i for i, line in enumerate(fields) if line == target] or [
            i for i, line in enumerate(fields) if line.startswith(target)
        ]
        assert len(matches) == 1
        updated = list(fields)
        updated[matches[0]] = updated[matches[0]].replace(
            target, f"Requires-Dist: {replacement}", 1
        )
        modified = "\n".join(updated)
    with pytest.raises(SystemExit, match=error) if error else nullcontext():
        validator["_metadata"](modified.encode(), None)


@pytest.mark.parametrize(
    "version,source,release_line,moved_tag,allowed",
    [
        ("0.1.0rc0", "main", None, False, True),
        ("1.0.0", "main", None, False, True),
        ("0.1.0rc1", "backport", "0.1", False, True),
        ("0.1.0", "backport", "0.1", False, True),
        ("0.1.1", "backport", "0.1", False, True),
        ("0.1.2", "backport", "0.1", False, True),
        ("0.1.3", "backport", "0.1", False, True),
        ("0.2.0rc1", "backport", "0.2", False, True),
        ("0.2.0", "backport", "0.2", False, True),
        ("0.2.1", "backport", "0.2", False, True),
        ("12.10.34rc12", "backport", "12.10", False, True),
        ("0.1.0rc1", "backport", None, False, False),
        ("0.1.3", "backport", "0.2", False, False),
        ("0.2.0rc1", "backport", "0.1", False, False),
        ("0.10.0", "backport", "0.1", False, False),
        ("0.1.00", "backport", "0.1", False, False),
        ("0.1.1", "other", "0.1", False, False),
        ("0.1.1", "backport", "0.1", True, False),
    ],
)
def test_cutlass_release_source(
    tmp_path, version, source, release_line, moved_tag, allowed
):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=tmp_path,
            input="",
            text=True,
        ).strip()

    git("init", "--quiet")
    tree = git("mktree")
    root = git("commit-tree", tree, "-m", "root")
    commits = {
        name: git("commit-tree", tree, "-p", root, "-m", name)
        for name in ("main", "backport", "other")
    }
    branches = {"main": commits["main"]}
    release_branch = f"cuda-coop-cutlass-{release_line or version.rsplit('.', 1)[0]}.x"
    if release_line is not None:
        branches[release_branch] = git(
            "commit-tree", tree, "-p", commits["backport"], "-m", "next backport"
        )
    for name, tip in branches.items():
        git("update-ref", f"refs/heads/{name}", tip)
        git("update-ref", f"refs/remotes/origin/{name}", tip)
    tag = f"cuda-coop-cutlass-v{version}"
    git(
        "tag",
        "--no-sign",
        "-a",
        "-m",
        tag,
        tag,
        commits["other" if moved_tag else source],
    )

    # Run the workflow steps against the same Git graph. The gh stand-in serves
    # the source run and L4 job and resolves tag and comparison API requests.
    gh = r"""
gh() {
  case "$2" in
    */actions/runs/1) jq -nc --arg tag "$TAG" --arg sha "$GITHUB_SHA" \
      '{path:".github/workflows/release-cuda-coop-cutlass.yml",event:"push",
        conclusion:"success",head_branch:$tag,head_sha:$sha,run_attempt:1}' ;;
    */commits/refs/tags/*) git rev-parse "${2#*/commits/}^{commit}" ;;
    */git/ref/heads/*) git show-ref --verify --hash "refs/${2#*/git/ref/}" ;;
    */compare/*) local cmp=${2#*/compare/}; git merge-base "${cmp%...*}" "${cmp#*...}" ;;
    */attempts/1/jobs) jq -nc --arg sha "$DIGEST" \
      '{jobs:[{conclusion:"success", name:("Test CUTLASS wheel "+$sha+" on L4")}]}' ;;
    *) return 2 ;;
  esac
}
"""

    def workflow_step(filename, job, name):
        workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
        return next(
            step["run"]
            for step in workflow["jobs"][job]["steps"]
            if step.get("name") == name
        )

    build = workflow_step(
        "release-cuda-coop-cutlass.yml",
        "distributions",
        "Check the release tag and source branch",
    )
    publish = workflow_step(
        "release-wheels.yml",
        "source",
        "Identify the source run and its qualified CUTLASS wheel",
    )
    output = tmp_path / "output"
    digest = "a" * 64
    env = dict(
        os.environ,
        TAG=tag,
        GITHUB_SHA=commits[source],
        RUN_ID="1",
        GITHUB_REPOSITORY="NVIDIA/cccl",
        GITHUB_OUTPUT=str(output),
        DIGEST=digest,
    )
    for script, ref, expected in (
        (build, f"refs/tags/{tag}", allowed),
        (gh + publish, "refs/heads/main", allowed),
        (gh + publish, f"refs/heads/{release_branch}", False),
    ):
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            cwd=tmp_path,
            env=dict(env, GITHUB_REF=ref),
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == expected, result.stderr
    if allowed:
        assert output.read_text().splitlines() == [
            f"version={version}",
            f"sha256={digest}",
        ]
    else:
        assert not output.exists()


@pytest.mark.parametrize(
    "remote_wheel,remote_sdist,allow_missing,error",
    [
        (b"wrong", None, True, "SHA-256 mismatch"),
        (None, None, False, "Missing from test.pypi.org"),
        (None, None, True, None),
        (b"wheel", None, False, None),
        (b"wheel", b"sdist", True, "Unexpected file"),
    ],
)
def test_release_index_hashes(
    monkeypatch, remote_wheel, remote_sdist, allow_missing, error
):
    wheel = "cuda_coop_cutlass-0.1.0-py3-none-any.whl"
    sdist = "cuda_coop_cutlass-0.1.0.tar.gz"
    files = [
        {"filename": name, "digests": {"sha256": hashlib.sha256(data).hexdigest()}}
        for name, data in ((wheel, remote_wheel), (sdist, remote_sdist))
        if data is not None
    ]

    def index_response(url, timeout):
        assert url == "https://test.pypi.org/pypi/cuda-coop-cutlass/0.1.0/json"
        return io.BytesIO(json.dumps({"urls": files}).encode())

    checker = str(ROOT / "ci/verify_cuda_coop_cutlass_index.py")
    flags = ["--allow-missing"] if allow_missing else []
    digest = hashlib.sha256(b"wheel").hexdigest()
    monkeypatch.setattr(sys, "argv", [checker, "testpypi", "0.1.0", digest, *flags])
    monkeypatch.setattr("urllib.request.urlopen", index_response)
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.raises(SystemExit, match=error) if error else nullcontext():
        runpy.run_path(checker, run_name="__main__")
    assert sleeps == ([10] * 5 if remote_wheel is None and not allow_missing else [])
