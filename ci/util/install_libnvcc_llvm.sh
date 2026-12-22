#!/usr/bin/env bash

# Installs the conda-forge LLVM, Clang and LLD libraries that libnvcc links
# (c/parallel.v2/src/hostjit/libnvcc/pixi.toml). Prints the directory to pass to
# CMake as LIBNVCC_LLVM_ROOT.

set -euo pipefail

readonly pixi_version=0.87.0
readonly install_dir="${TMPDIR:-/tmp}/libnvcc-llvm"

util_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
libnvcc_dir="${util_dir}/../../c/parallel.v2/src/hostjit/libnvcc"

# The environment is outside the repository: pixi refuses an environment whose
# path changed, and containers mount the repository at different paths.
mkdir -p "${install_dir}"
cp "${libnvcc_dir}/pixi.toml" "${libnvcc_dir}/pixi.lock" "${install_dir}"

{
  "${util_dir}/retry.sh" 5 30 curl -fsSL -o "${install_dir}/pixi.tar.gz" \
    "https://github.com/prefix-dev/pixi/releases/download/v${pixi_version}/pixi-$(uname -m)-unknown-linux-musl.tar.gz"
  tar -xzf "${install_dir}/pixi.tar.gz" -C "${install_dir}"
  "${util_dir}/retry.sh" 5 30 "${install_dir}/pixi" install --locked --manifest-path "${install_dir}/pixi.toml"
} >&2

echo "${install_dir}/.pixi/envs/default"
