#!/usr/bin/env bash

# shellcheck disable=SC1091

set -e;

if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    echo "::group::Initializing devcontainer..."
fi

devcontainer-utils-post-create-command;
# Install latest sccache client
devcontainer-utils-install-sccache --version rapids;
devcontainer-utils-init-git;
devcontainer-utils-post-attach-command;

# GitHub can require authentication to clone a public repository.
if [[ -n "${GH_TOKEN:-}" ]]; then
    gh auth setup-git;
    # Send the token on the first request: git's retry after a 401 fails with HTTP 400.
    git config --global http.https://github.com/.proactiveAuth basic;
fi

if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    echo "::endgroup::"
fi

if ! dpkg -s ca-certificates > /dev/null 2>&1; then
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        echo "::group::Installing ca-certificates..."
    fi
    sudo apt-get update
    sudo apt-get install -y ca-certificates
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        echo "::endgroup::"
    fi
else
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        echo "::group::Updating ca-certificates..."
    fi
    sudo update-ca-certificates
    if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
        echo "::endgroup::"
    fi
fi

cd /home/coder/cccl/

if test $# -gt 0; then
    exec "$@";
else
    exec /bin/bash -li;
fi
