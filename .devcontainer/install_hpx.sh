#!/usr/bin/env bash

set -euo pipefail

HPX_VERSION="${HPX_VERSION:-v2.0.0}"
HPX_INSTALL_PREFIX="${HPX_INSTALL_PREFIX:-/opt/hpx}"
HPX_CXX_STANDARD="${HPX_CXX_STANDARD:-20}"

if [[ -f "${HPX_INSTALL_PREFIX}/lib/cmake/HPX/HPXConfig.cmake" ]]; then
  echo "HPX is already installed at ${HPX_INSTALL_PREFIX}"
  exit 0
fi

missing_pkgs=()
for pkg in libhwloc-dev libboost-dev; do
  if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
    missing_pkgs+=("${pkg}")
  fi
done

if [[ ${#missing_pkgs[@]} -ne 0 ]]; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends "${missing_pkgs[@]}"
fi

workdir="$(mktemp -d)"
trap 'rm -rf "${workdir}"' EXIT

git clone --depth 1 --branch "${HPX_VERSION}" https://github.com/TheHPXProject/hpx.git "${workdir}/src"

cmake -S "${workdir}/src" -B "${workdir}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${HPX_INSTALL_PREFIX}" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DHPX_WITH_CXX_STANDARD="${HPX_CXX_STANDARD}" \
  -DHPX_WITH_FETCH_ASIO=ON \
  -DHPX_WITH_MALLOC=system \
  -DHPX_WITH_EXAMPLES=OFF \
  -DHPX_WITH_TESTS=OFF

cmake --build "${workdir}/build" -j "$(nproc)"
sudo cmake --install "${workdir}/build"

echo "HPX ${HPX_VERSION} installed to ${HPX_INSTALL_PREFIX}"
echo "Configure Thrust with: cmake --preset thrust-hpx -DHPX_DIR=${HPX_INSTALL_PREFIX}/lib/cmake/HPX"
