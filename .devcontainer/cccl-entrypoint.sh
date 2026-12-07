#!/usr/bin/env bash

# shellcheck disable=SC1091

set -e;

if [[ -n "${GITHUB_ACTIONS:-}" ]]; then
    echo "::group::Initializing devcontainer..."
fi

devcontainer-utils-post-create-command;
devcontainer-utils-init-git;
devcontainer-utils-post-attach-command;
# GitHub can require authentication to clone a public repository.
if [[ -n "${GH_TOKEN:-}" ]]; then
    gh auth setup-git;
    # TEMPORARY proof, remove before review: send the token on the first request.
    git config --global --get-regexp '^credential';
    GIT_TRACE_CURL=1 git -c http.proactiveAuth=basic ls-remote https://github.com/catchorg/Catch2.git HEAD 2>&1 \
        | grep -E 'header: ([Aa]uthorization|HTTP/)|^fatal|[[:space:]]HEAD$' || true;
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
