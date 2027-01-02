#!/usr/bin/env python3
"""Tests for ci/sass/parse_matrix.py.

Run with: python3 -m pytest ci/sass/test_parse_matrix.py

The resolution of `ctk` and `cxx` is checked against the real ci/matrix.yaml,
because the point of both is to agree with what every other job in that file
means by the same value.
"""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from parse_matrix import (  # noqa: E402
    Workflow,
    main,
    parse_matrix,
    resolve_ctk,
    resolve_cxx,
    touches,
)

MATRIX_PATH = Path(__file__).resolve().parent.parent / "matrix.yaml"


@pytest.fixture(scope="module")
def matrix() -> dict:
    with MATRIX_PATH.open() as f:
        return yaml.safe_load(f)


def test_a_ctk_alias_resolves_to_a_real_version(matrix) -> None:
    """`13.X` follows the newest CTK, so it must not resolve to itself."""
    resolved = resolve_ctk(matrix, "13.X")
    assert resolved in matrix["ctk_versions"]
    assert resolved != "13.X"


def test_an_explicit_ctk_version_is_kept(matrix) -> None:
    assert resolve_ctk(matrix, "12.0") == "12.0"


def test_ctk_version_keys_are_strings(matrix) -> None:
    assert all(isinstance(version, str) for version in matrix["ctk_versions"])


def test_a_numeric_ctk_version_key_is_rejected() -> None:
    matrix = yaml.safe_load("ctk_versions:\n  99.99: {alias: ['99.X']}\n")
    with pytest.raises(ValueError, match="must be quoted strings"):
        resolve_ctk(matrix, "99.X")


def test_a_multi_digit_ctk_minor_resolves() -> None:
    matrix = yaml.safe_load("ctk_versions:\n  '99.99': {alias: ['99.X']}\n")
    assert resolve_ctk(matrix, "99.X") == "99.99"


def test_an_unknown_ctk_is_rejected(matrix) -> None:
    with pytest.raises(KeyError):
        resolve_ctk(matrix, "99.X")


def test_clang_resolves_to_the_llvm_container_tag(matrix) -> None:
    """The image name is not the compiler name, so the tag must be looked up."""
    assert resolve_cxx(matrix, "clang19") == "llvm19"


def test_gcc_keeps_its_name_and_version(matrix) -> None:
    assert resolve_cxx(matrix, "gcc13") == "gcc13"


def test_a_cxx_without_a_version_is_allowed(matrix) -> None:
    """`cxx: 'gcc'` means the newest, and `launch.sh` accepts the bare tag."""
    assert resolve_cxx(matrix, "gcc") == "gcc"


def test_an_unknown_cxx_is_rejected(matrix) -> None:
    with pytest.raises(KeyError):
        resolve_cxx(matrix, "icc19")


def test_the_entry_carries_the_resolved_launch_args() -> None:
    """`launch.sh` is called with these, so the spelling must be exact."""
    row = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, ["cub", "thrust"])[
        "include"
    ][0]
    cuda, host = row["launch_args"].split()[1::2]
    assert row["launch_args"].strip() == f"--cuda {cuda} --host {host}"
    assert cuda[0].isdigit()


def test_the_row_keys_are_the_workflow_inputs() -> None:
    """A key the workflow does not declare is dead, and a missing one breaks it.

    The caller passes every required input of `sass-diff.yml` from the matrix
    row, except `base_ref`, which comes from the `build-workflow` job.
    """
    workflow_path = (
        MATRIX_PATH.parent.parent / ".github" / "workflows" / "sass-diff.yml"
    )
    with workflow_path.open() as f:
        workflow = yaml.safe_load(f)

    # `on` reads as the YAML 1.1 boolean `True`, which is why the key is not "on".
    inputs = workflow[True]["workflow_call"]["inputs"]
    required = {name for name, spec in inputs.items() if spec.get("required")}

    row = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, ["cub", "thrust"])[
        "include"
    ][0]
    assert set(row) == required - {"base_ref"}


def test_the_filters_reach_the_workflow_as_json() -> None:
    """A matrix value cannot hold a list, so the filters are serialized."""
    import json

    row = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, ["cub", "thrust"])[
        "include"
    ][0]
    assert isinstance(json.loads(row["target_filters_json"]), list)


def test_each_project_has_its_own_entry() -> None:
    """The ID names the artifacts and the build directory, so it must be unique."""
    rows = parse_matrix(
        MATRIX_PATH, Workflow.PULL_REQUEST, ["cub", "thrust", "libcudacxx"]
    )["include"]
    assert [(row["id"], row["project"]) for row in rows] == [
        ("cub-benchmarks", "cub"),
        ("thrust-benchmarks", "thrust"),
        ("libcudacxx-fpmp-benchmarks", "libcudacxx"),
    ]


@pytest.mark.parametrize(
    ("projects", "expected_ids"),
    [
        (["cub"], ["cub-benchmarks"]),
        (["thrust"], ["thrust-benchmarks"]),
        (["cub", "thrust"], ["cub-benchmarks", "thrust-benchmarks"]),
        (["libcudacxx"], ["libcudacxx-fpmp-benchmarks"]),
        ([], []),
    ],
)
def test_projects_select_the_entries(projects, expected_ids) -> None:
    """The PR workflow passes the projects that the change affects."""
    rows = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, projects)["include"]
    assert [row["id"] for row in rows] == expected_ids


def test_projects_without_an_entry_are_ignored() -> None:
    """`inspect_changes.py` also reports projects that have no SASS comparison."""
    rows = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, ["cudax", "thrust"])[
        "include"
    ]
    assert [row["id"] for row in rows] == ["thrust-benchmarks"]


def test_a_directory_matches_what_lies_under_it_and_a_file_only_itself() -> None:
    paths = ["dir/", "dir2/file.h", "top"]
    assert touches(paths, ["dir/a/b.h"])
    assert touches(paths, ["dir2/file.h"])
    assert touches(paths, ["top"])
    # a directory is not a prefix of its siblings, and a file is not one of its namesakes
    assert not touches(paths, ["dir_other/a.h", "dir2/file.hpp", "topology.h", "dir"])
    assert not touches(paths, [])


FP_PATHS = {
    "include_path": ["libcudacxx/include/cuda/__fp/"],
    "umbrella": ["libcudacxx/include/cuda/fpmp"],
}


@pytest.mark.parametrize(
    ("changed_files", "expected"),
    [
        # the fp component: library, umbrella headers, benchmark sources, shared sweep headers
        (["libcudacxx/include/cuda/__fp/fpmp_math.h"], True),
        (["libcudacxx/include/cuda/fpmp"], True),
        (["libcudacxx/include/cuda/fpemu"], True),
        (["libcudacxx/include/cuda/fptool"], True),
        (["libcudacxx/benchmarks/bench/fp/fpmp/arith.cu"], True),
        (["libcudacxx/test/support/fpmp/sampling.h"], True),
        (["docs/index.rst", "libcudacxx/include/cuda/__fp/fpmp.h"], True),
        # anything else, however much it moves the SASS of these executables
        (["libcudacxx/include/cuda/std/__algorithm/any_of.h"], False),
        (["libcudacxx/include/cuda/std/__floating_point/fp.h"], False),
        (["libcudacxx/include/cuda/__fp_other.h"], False),
        (["libcudacxx/test/libcudacxx/cuda/utility/basic_any.pass.cpp"], False),
        (["libcudacxx/benchmarks/CMakeLists.txt"], False),
        (["libcudacxx/benchmarks/fp/fp_bench.py"], False),
        (["cub/cub/device/device_for.cuh", "thrust/thrust/reduce.h"], False),
        (["cmake/CCCLBuildCompilerTargets.cmake", "ci/build_common.sh"], False),
        ([], False),
    ],
)
def test_the_fpmp_comparison_runs_only_when_the_fp_component_changes(
    changed_files, expected
) -> None:
    """A compiler, CUB, Thrust or general header change moves the SASS of the fpmp
    benchmarks too, and is not what their comparison is for."""
    rows = parse_matrix(
        MATRIX_PATH, Workflow.PULL_REQUEST, ["libcudacxx"], changed_files
    )["include"]
    assert [row["id"] for row in rows] == (
        ["libcudacxx-fpmp-benchmarks"] if expected else []
    )


def test_entries_without_paths_ignore_the_changed_files() -> None:
    """The CUB and Thrust comparisons are not limited by path."""
    rows = parse_matrix(
        MATRIX_PATH, Workflow.PULL_REQUEST, ["cub", "thrust", "libcudacxx"], []
    )["include"]
    assert [row["id"] for row in rows] == ["cub-benchmarks", "thrust-benchmarks"]


def test_without_changed_files_nothing_is_filtered_by_path() -> None:
    """A run by hand has no PR to take the files from."""
    rows = parse_matrix(MATRIX_PATH, Workflow.PULL_REQUEST, ["libcudacxx"])["include"]
    assert [row["id"] for row in rows] == ["libcudacxx-fpmp-benchmarks"]


def test_the_command_line_reads_the_changed_files(
    tmp_path, monkeypatch, capsys
) -> None:
    import json

    files = tmp_path / "changed.txt"
    for text, expected in (
        ("docs/a.rst\nlibcudacxx/include/cuda/__fp/x.h\n", 1),
        ("libcudacxx/include/cuda/std/x.h\n", 0),
        ("", 0),
    ):
        files.write_text(text)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "parse_matrix.py",
                str(MATRIX_PATH),
                "--projects",
                "libcudacxx",
                "--changed-files",
                str(files),
            ],
        )
        main()
        assert len(json.loads(capsys.readouterr().out)["include"]) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
