# Release Workflows

The three `release-*.yml` workflows are used at various points in the release process:

## 1. `release-create-new.yml`

Begin the release process for a new version. Create branches and update version numbers.

### Start workflow on

- The `branch/{major}.{minor}.x` branch if it exists for the target version, or
- The branch or tag to use as a base when forking the release branch (e.g. `main`)

### Inputs

- `branch_version`: The 'X.Y.Z' version to use for the release branch.
- `main_version`: Optional; If set, a pull request will be created to bump main to this `X.Y.Z` version.

### Actions

- Creates release branch if needed.
- Updates release version directly on github release branch.
- If requested, creates pull request to update main to `main_version`.

## 2. `release-update-rc.yml`

Test and tag a new release candidate from a prepared release branch.

### Start workflow on

The release branch that has been prepared for the release candidate.
The current HEAD commit will be used.

### Inputs

None. The version number is obtained from inspecting the repository state.

### Actions

- Reads the version from a new metadata file written by the update-version.sh script.
- Errors out if the version is already tagged.
- Determines the next rc for this version by inspecting existing tags.
- Runs the `pull_request` workflow to validate the release candidate.
  This can be modified in the future to run a special rc acceptance workflow (sanitizers, benchmarks?).
- Tags the release candidate only if the CI workflow passes.

## `release-finalize`

Tag a final release from an existing release candidate.
Create release artifacts.

### Start workflow on

The release candidate tag to use for the final release.

### Inputs

- `skip_rapids`: Skip the required RAPIDS CI check.

### Actions

- Builds all RAPIDS repositories against the release candidate commit; the release is
  not tagged if this required check fails.
- Parses version info from the provided tag.
- Pushes final release tag
- Generates source and install packages (zips and tgzs)
- Creates draft Github release with auto-generated release notes and source/install archives.

## Publish `cuda-coop-cutlass` to PyPI

The package tag workflow builds and tests a source distribution (sdist) and a
universal wheel. Use `release-wheels.yml` to publish the wheel to each index.

### One-time setup

- In `NVIDIA/cccl`, protect `cuda-coop-cutlass-v*` tags against updates and
  deletion and restrict creation to release maintainers.
- Create the `cuda-coop-cutlass-testpypi` and `cuda-coop-cutlass-pypi`
  GitHub environments. Limit deployments to the `main` branch and configure
  the release reviewers who may approve each upload.
- On each index, configure a GitHub Trusted Publisher for project
  `cuda-coop-cutlass`, owner `NVIDIA`, repository `cccl`, workflow filename
  `release-wheels.yml` and that index's CUTLASS environment name. An
  existing project requires Owner access. For a new project, register a
  pending publisher. [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)

### Build, stage and promote

Before tagging a backport, verify that `release-wheels.yml` on `main`
accepts the matching release branch. GitHub runs the tag builder from
the tagged commit, so backport the reviewed `release-cuda-coop-cutlass.yml`
to that branch and select a commit containing the release-branch ancestry
check before creating the tag.

1. Tag a reviewed commit on `main` or `cuda-coop-cutlass-X.Y.x` with
   `cuda-coop-cutlass-vX.Y.ZrcN` or `cuda-coop-cutlass-vX.Y.Z`.
   For example, `cuda-coop-cutlass-v0.1.0rc1`, `cuda-coop-cutlass-v0.1.0`
   and `cuda-coop-cutlass-v0.1.3` all use the `cuda-coop-cutlass-0.1.x`
   release branch. For `cuda-coop-cutlass-v0.2.0rc1`, the matching branch
   is `cuda-coop-cutlass-0.2.x`.
   Pushing the new tag builds the sdist and the wheel from that sdist. The build
   checks the tag version, bundled-header commit and archive contents, then
   stores the sdist as a CI artifact and the wheel as `wheel-cuda-coop-cutlass`.
   The L4 job installs the wheel with `[cu13]` and runs the scan example
   from the sdist through both CuTe compiler routes.
2. Record the successful tag build's run ID, source SHA and wheel SHA-256
   from the run summary. The L4 job's name records the hash it tested.
   Use the wheel from that run for release QA and any required scans.
   If the tagged commit is reachable only from the release branch, keep
   that branch and its ancestry through the final PyPI verification,
   including any upload retries. The branch can advance by fast-forward.
3. Replace the example tag and build run ID below with the values from
   the release. Dispatch the shared uploader from `main` and approve the
   TestPyPI deployment.

   ```sh
   TAG='cuda-coop-cutlass-v0.1.0rc1'
   BUILD_RUN_ID='12345678901'
   gh workflow run release-wheels.yml -R NVIDIA/cccl --ref main \
     -f run-id="$BUILD_RUN_ID" -f wheel-dst=testpypi
   ```

   After the index check passes, install the TestPyPI wheel in a fresh
   environment. Fetch the package from TestPyPI and resolve its dependencies
   from PyPI:

   ```bash
   version=${TAG#cuda-coop-cutlass-v}
   wheel_dir=$(mktemp -d)
   python -m pip download --no-deps --only-binary=:all: --dest "$wheel_dir" \
     --index-url https://test.pypi.org/simple "cuda-coop-cutlass==$version"
   python -m pip install "$wheel_dir/cuda_coop_cutlass-$version-py3-none-any.whl[cu13]"
   python -m pip check
   python -I python/cuda_coop_cutlass/examples/scan.py
   ```

   Run the example from the tagged checkout on a supported GPU. A final tag
   produces a new version and artifacts, even when it points at the RC commit.
   Stage and qualify the final wheel before promotion.
4. After release approval, repeat the dispatch with `-f wheel-dst=pypi`
   and the **same tag build run ID**. The uploader checks the wheel against
   the successful L4 job and TestPyPI before upload, then checks the
   published filename and SHA-256 on PyPI.

### Recover from an interrupted or conflicting upload

Each uploader dispatch rechecks whether the recorded source SHA is on
`main` or the matching release branch. If deletion or a history rewrite
removed it from the release branch and it is still absent from `main`,
have a release maintainer restore the matching branch to a reviewed
history containing that SHA. Verify ancestry before retrying the original
upload. If the history cannot be restored, stop promotion and qualify a
fresh version from an eligible commit.

If an upload is interrupted, compare the destination index with the wheel
filename and SHA-256 from the build summary. If the wheel is missing or
already matches, retry only `release-wheels.yml` with the original tag
build run ID and destination. After staging on TestPyPI, do not rerun the
tag build. A rerun can replace the GPU-qualified wheel under the same run ID.

If either index reports an unexpected filename or a different hash, stop
promotion. Check the files for that version on both TestPyPI and PyPI against
the original build and notify the release owner. The project owner can yank
the affected release on each index where needed. PyPI reserves uploaded
filenames, even after deletion. Publish the correction under a fresh version
and tag, starting with the tag build and TestPyPI qualification.
[PyPI upload errors](https://docs.pypi.org/publishing/troubleshooting/) and
[yanking a release](https://docs.pypi.org/project-management/yanking/).
