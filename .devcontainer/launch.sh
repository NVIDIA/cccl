#!/usr/bin/env bash

set -euo pipefail

# Ensure the script is being executed in the cccl/ root
cd "$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )/..";

print_help() {
    echo "Usage: $0 [-c|--cuda <CUDA version>] [-H|--host <Host compiler>] [-d|--docker]"
    echo "Launch a development container. If no CUDA version or Host compiler are specified,"
    echo "the top-level devcontainer in .devcontainer/devcontainer.json will be used."
    echo ""
    echo "Options:"
    echo "  -c, --cuda               Specify the CUDA version. E.g., 12.2"
    echo "  --cuda-ext               Use a docker image with extended CTK libraries."
    echo "                           Without --cuda and --host, selects the newest CUDA and gcc."
    echo "  --tidy-ext               Use a docker image with Clang/LLVM development libraries."
    echo "  -H, --host               Specify the host compiler. E.g., gcc12"
    echo "  --extra-devcontainers    Search this directory for named configs before .devcontainer."
    echo "  -d, --docker             Launch the development environment in Docker directly without using VSCode."
    echo "  --gpus gpu-request       GPU devices to add to the container ('all' to pass all GPUs)."
    echo "  -e, --env list           Set additional container environment variables."
    echo "  --ulimit ulimit          Ulimit forwarded to the docker run command."
    echo "  -v, --volume list        Bind mount a volume."
    echo "  -h, --help               Display this help message and exit."
}

# Assign variable one scope above the caller
# Usage: local "$1" && _upvar $1 "value(s)"
# Param: $1  Variable name to assign value to
# Param: $*  Value(s) to assign.  If multiple values, an array is
#            assigned, otherwise a single value is assigned.
# See: http://fvue.nl/wiki/Bash:_Passing_variables_by_reference
_upvar() {
    if unset -v "$1"; then
        if (( $# == 2 )); then
            eval "$1"=\"\$2\";
        else
            # shellcheck disable=SC1083
            eval "$1"=\(\"\${@:2}\"\);
        fi;
    fi
}

parse_options() {
    local -;
    set -euo pipefail;

    # Must disable set -e temporarily. Per man getopt:
    #
    # [getopt -T] generates no output, and sets the error status to 4. Other
    # implementations of getopt(1), and this version if the environment variable
    # GETOPT_COMPATIBLE is set, will return '--' and error status 0.
    set +e
    getopt -T >/dev/null 2>&1
    getopt_ret=$?
    set -e

    if [[ "${getopt_ret}" != '4' ]]; then
      echo "Must use enhanced (GNU) version of getopt which understand long options to use this script."
      echo "Either your version of getopt does not support them or you have GETOPT_COMPATIBLE set."
      exit 1
    fi

    # Read the name of the variable in which to return unparsed arguments
    local UNPARSED="${!#}";
    # Splice the unparsed arguments variable name from the arguments list
    set -- "${@:1:$#-1}";
    # Read the name of the variable in which to return docker run arguments
    local RUN_ARGS="${!#}";
    # Splice the docker run arguments variable name from the arguments list
    set -- "${@:1:$#-1}";

    local OPTIONS=c:e:H:dhv:
    local LONG_OPTIONS=cuda:,cuda-ext,tidy-ext,env:,host:,extra-devcontainers:,gpus:,volume:,ulimit:,docker,help
    # shellcheck disable=SC2155
    local PARSED_OPTIONS="$(getopt -n "$0" -o "${OPTIONS}" --long "${LONG_OPTIONS}" -- "$@")"

    # shellcheck disable=SC2181
    if [[ $? -ne 0 ]]; then
        exit 1
    fi

    eval set -- "${PARSED_OPTIONS}"

    local -a DOCKER_RUN_ARGS=();

    if command -v code > /dev/null 2>&1 ; then
      docker_mode=false
    else
      # no vscode, default to docker
      docker_mode=true
    fi

    while true; do
        case "$1" in
            -c|--cuda)
                cuda_version="$2"
                shift 2
                ;;
            --cuda-ext)
                cuda_ext=true
                shift
                ;;
            --tidy-ext)
                tidy_ext=true
                shift
                ;;
            -e|--env)
                env_vars+=("$1" "$2")
                shift 2
                ;;
            -H|--host)
                host_compiler="$2"
                shift 2
                ;;
            --extra-devcontainers)
                extra_devcontainers="$2"
                shift 2
                ;;
            --gpus)
                gpu_request="$2"
                shift 2
                ;;
            -d|--docker)
                docker_mode=true
                shift
                ;;
            -h|--help)
                print_help
                exit 0
                ;;
            -v|--volume)
                volumes+=("$1" "$2")
                shift 2
                ;;
            --ulimit)
                DOCKER_RUN_ARGS+=("$1" "$2")
                shift 2
                ;;
            --)
                shift
                _upvar "${UNPARSED}" "${@}"
                break
                ;;
            *)
                echo "Invalid option: $1"
                print_help
                exit 1
                ;;
        esac
    done

    _upvar "${RUN_ARGS}" "${DOCKER_RUN_ARGS[@]}"
}

# shellcheck disable=SC2155
launch_docker() {
    local -;
    set -euo pipefail

    if ! docker --version > /dev/null 2>&1 ; then
      echo "Docker launch requires a working installation of docker."
      echo "Ensure that 'docker' is reachable on PATH."
      exit 127
    fi

    ###
    # Read relevant values from devcontainer.json
    ###

    # Read and merge the devcontainer feature and `devcontainer.json` metadata
    # Introduces the `DOCKER_IMAGE`, `ENTRYPOINTS`, `ENV_VARS`, `GPU_REQUEST`,
    # `INITIALIZE_COMMANDS`, `MOUNTS`, `REMOTE_USER`, `RUN_ARGS`, and
    # `WORKSPACE_FOLDER` variables
    # shellcheck disable=SC2312,SC1090
    source <(python3 .devcontainer/launch.py "${path}/devcontainer.json")

    ###
    # Worktree support
    ###

    # In a linked git worktree, `.git` is a file containing
    #   gitdir: <main-repo>/.git/worktrees/<name>
    # an absolute host path. The container only mounts the worktree at
    # /home/coder/cccl, so that gitdir path (and the main .git it links
    # back to via commondir) is unreachable, and every git operation in
    # the container fails. Bind-mount the main .git at its host path so
    # both the absolute gitdir pointer and the relative commondir
    # resolve inside the container.
    if [[ -f .git ]]; then
        local git_common_dir
        git_common_dir="$(cd "$(git rev-parse --git-common-dir)" && pwd)"
        MOUNTS+=(--mount "source=${git_common_dir},target=${git_common_dir},type=bind")

        # The devcontainer mounts ${localWorkspaceFolder}/.config to
        # /home/coder/.config, which in a fresh worktree has no gh/ subdir,
        # so devcontainer-utils-init-git triggers an interactive
        # `gh auth login` device flow on startup. Share the main checkout's
        # .config/gh (where the host's gh auth lives, populated by prior
        # main-checkout container runs) so init-git skips the device flow.
        local main_repo
        main_repo="$(cd "${git_common_dir}/.." && pwd)"
        local main_gh_config="${main_repo}/.config/gh"
        local gh_auth_shared=false
        if [[ -d "${main_gh_config}" ]]; then
            MOUNTS+=(--mount "source=${main_gh_config},target=/home/coder/.config/gh,type=bind")
            gh_auth_shared=true
        fi

        echo "warning: launching from a git worktree." >&2
        echo "         The 'cccl-build' and 'cccl-wheelhouse' docker volumes are" >&2
        echo "         shared across all worktrees and the main checkout, so build" >&2
        echo "         artifacts will collide between them. Avoid running multiple" >&2
        echo "         worktree devcontainers concurrently." >&2
        if ! ${gh_auth_shared}; then
            echo "         The main checkout has no .config/gh/ to share, so" >&2
            echo "         devcontainer-utils-init-git will block on an interactive" >&2
            echo "         'gh auth login' device flow. Launch the main checkout's" >&2
            echo "         devcontainer once and complete the gh login there to" >&2
            echo "         persist auth state, then re-launch this worktree." >&2
        fi
    fi

    ###
    # Run the initialize command(s) before starting the container
    ###

    local init_cmd;
    # shellcheck disable=SC2154
    for init_cmd in "${INITIALIZE_COMMANDS[@]}"; do
        eval "${init_cmd}"
    done

    ###
    # Update run arguments and container environment variables
    ###

    # Always clean up docker containers run via this script.
    RUN_ARGS+=("--rm")

    # Only pass `-it` if the shell is a tty
    if ! ${CI:-'false'} && tty >/dev/null 2>&1 && (exec </dev/tty); then
        RUN_ARGS+=("-it")
    fi

    # Prefer the user-provided --gpus argument
    if test -n "${gpu_request:-}"; then
        RUN_ARGS+=(--gpus "${gpu_request}")
    else
        # Otherwise read and infer from hostRequirements.gpu
        # shellcheck disable=SC2154,SC2153
        RUN_ARGS+=("${GPU_REQUEST[@]}")
    fi

    if test -n "${REMOTE_USER:-}"; then
        case "${REMOTE_USER:-}" in
            root)
                RUN_ARGS+=(-u root:root)
                ;;
            *)
                RUN_ARGS+=(-u root:root)
                ENV_VARS+=(--env NEW_UID="$(id -u)")
                ENV_VARS+=(--env NEW_GID="$(id -g)")
                ENV_VARS+=(--env REMOTE_USER="$REMOTE_USER")
                # shellcheck disable=SC2154
                ENTRYPOINTS+=("${WORKSPACE_FOLDER}/.devcontainer/docker-entrypoint.sh")
                ;;
        esac
    fi

    if test -n "${SSH_AUTH_SOCK:-}" && test -e "${SSH_AUTH_SOCK:-}"; then
        ENV_VARS+=(--env "SSH_AUTH_SOCK=/tmp/ssh-auth-sock")
        MOUNTS+=(--mount "source=${SSH_AUTH_SOCK},target=/tmp/ssh-auth-sock,type=bind")
    fi

    # Append user-provided volumes
    if test -v volumes && test ${#volumes[@]} -gt 0; then
        MOUNTS+=("${volumes[@]}")
    fi

    # Append user-provided envvars
    if test -v env_vars && test ${#env_vars[@]} -gt 0; then
        ENV_VARS+=("${env_vars[@]}")
    fi

    ( # Contain the set -x in a subshell
        if [[ -n ${GITHUB_ACTIONS:-} ]]; then
            echo "::group::Docker run command"
            set -x
        fi
        # shellcheck disable=SC2154
        exec docker run \
          "${RUN_ARGS[@]}" \
          "${run_args[@]}" \
          "${ENV_VARS[@]}" \
          "${MOUNTS[@]}" \
          "${DOCKER_IMAGE}" \
          "${ENTRYPOINTS[@]}" \
          "$@"
    )

    if [[ -n ${GITHUB_ACTIONS:-} ]]; then
        echo "::endgroup::"
    fi
}

launch_vscode() {
    local -;
    set -euo pipefail;

    if ! code --version > /dev/null 2>&1 ; then
      echo "VSCode launch requires a working installation of vscode."
      echo "Ensure that 'code' is reachable on PATH."
      exit 127
    fi

    # Since Visual Studio Code allows only one instance per `devcontainer.json`,
    # this code prepares a unique temporary directory structure for each launch of a devcontainer.
    # By doing so, it ensures that multiple instances of the same environment can be run
    # simultaneously. The script replicates the `devcontainer.json` from the desired CUDA
    # and compiler environment into this temporary directory, adjusting paths to ensure the
    # correct workspace is loaded. A special URL is then generated to instruct VSCode to
    # launch the development container using this temporary configuration.
    local workspace
    workspace="$(basename "$(pwd)")"
    local tmpdir
    tmpdir="$(mktemp -d)/${workspace}"
    mkdir -p "${tmpdir}"
    mkdir -p "${tmpdir}/.devcontainer"
    cp -arL "${path}/devcontainer.json" "${tmpdir}/.devcontainer"
    sed -i "s@\${localWorkspaceFolder}@$(pwd)@g" "${tmpdir}/.devcontainer/devcontainer.json"
    local path="${tmpdir}"
    local hash
    hash="$(echo -n "${path}" | xxd -pu - | tr -d '[:space:]')"
    local url="vscode://vscode-remote/dev-container+${hash}/home/coder/cccl"

    local launch=""
    if type open >/dev/null 2>&1; then
        launch="open"
    elif type xdg-open >/dev/null 2>&1; then
        launch="xdg-open"
    fi

    if [[ -n "${launch}" ]]; then
        echo "Launching VSCode Dev Container URL: ${url}"
        code --new-window "${tmpdir}"
        exec "${launch}" "${url}" >/dev/null 2>&1
    fi
}

main() {
    local -a run_args;
    local -a unparsed;
    parse_options "$@" run_args unparsed;
    set -- "${unparsed[@]}";

    # If no CTK/Host compiler are provided, just use the default environment
    if [[ -z ${cuda_version:-} ]] && [[ -z ${host_compiler:-} ]]; then
        path=".devcontainer"
        # --cuda-ext alone selects the newest CUDA and gcc with an extended devcontainer
        if ${cuda_ext:-false}; then
          path="$(printf '%s\n' .devcontainer/cuda*ext-gcc* | sort -V | tail -n1)"
        fi
    else
        if [[ -z ${cuda_version:-} ]]; then
          echo "Must also provide a CUDA version when specifying the host compiler" >&2
          exit 2
        fi

        if [[ -z ${host_compiler:-} ]]; then
          echo "Must also provide a host compiler when specifying the cuda version" >&2
          exit 2
        fi

        local suffix=""
        if ${cuda_ext:-false}; then
          suffix+="ext"
        fi
        if ${tidy_ext:-false}; then
          suffix+="tidy"
        fi
        local config="cuda${cuda_version}${suffix:-}-${host_compiler}"
        path=".devcontainer/${config}"
        if [[ -n ${extra_devcontainers:-} && -f "${extra_devcontainers}/${config}/devcontainer.json" ]]; then
            echo "Using devcontainer from ${extra_devcontainers}"
            path="${extra_devcontainers}/${config}"
        fi
        if [[ ! -f "${path}/devcontainer.json" ]]; then
            echo "Unknown CUDA [${cuda_version}] compiler [${host_compiler}] combination"
            printf "Requested devcontainer %s/devcontainer.json does not exist in " "${config}"
            if [[ -n ${extra_devcontainers:-} ]]; then
                printf "%s/ or " "${extra_devcontainers}"
            fi
            printf ".devcontainer/\n"
            exit 1
        fi
    fi

    if ${docker_mode:-'false'}; then
        launch_docker "$@"
    else
        launch_vscode
    fi
}

main "$@"
