#!/usr/bin/env bash
set -euo pipefail

# Install Docker for development/education, or only inspect an existing install.
# No project images, Python dependencies, models, or GPU drivers are installed.
# Sources: docs.docker.com/desktop/setup/install/mac-install/
#          docs.docker.com/engine/install/ubuntu/#install-using-the-convenience-script

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }

as_root() {
    if [[ "$EUID" -eq 0 ]]; then
        "$@"
    else
        command -v sudo >/dev/null || fail "An administrator must install Docker on this machine."
        sudo "$@"
    fi
}

setup_temp=""
setup_mount=""
cleanup() {
    if [[ -n "$setup_mount" ]]; then
        hdiutil detach "$setup_mount" >/dev/null 2>&1 || true
    fi
    if [[ -n "$setup_temp" ]]; then
        rm -rf "$setup_temp"
    fi
}
trap cleanup EXIT

find_mac_cli() {
    local app
    for app in /Applications/Docker.app "$HOME/Applications/Docker.app"; do
        if [[ -x "$app/Contents/Resources/bin/docker" ]]; then
            docker_app="$app"
            export PATH="$app/Contents/Resources/bin:$PATH"
            return
        fi
    done
}

install_mac() {
    [[ "$EUID" -ne 0 ]] || fail "Run setup.sh as your normal Mac user, without sudo."
    if [[ -z "$docker_app" ]]; then
        setup_temp="$(mktemp -d)"
        curl -fL "https://desktop.docker.com/mac/main/$docker_arch/Docker.dmg" \
            -o "$setup_temp/Docker.dmg"
        setup_mount="$setup_temp/mount"
        mkdir "$setup_mount"
        hdiutil attach -quiet -nobrowse -mountpoint "$setup_mount" "$setup_temp/Docker.dmg"
        as_root "$setup_mount/Docker.app/Contents/MacOS/install"
        hdiutil detach -quiet "$setup_mount"
        setup_mount=""
        find_mac_cli
    fi
    [[ -n "$docker_app" ]] || fail "Docker Desktop installation did not provide the Docker CLI."
    printf 'Complete Docker Desktop\047s first-run setup in the window that opens.\n'
    open -a "$docker_app"

    # Give the user time to finish Desktop's first-run agreement/startup.
    local timeout="${DOCKER_START_TIMEOUT_SECONDS:-180}"
    local poll_interval="${DOCKER_POLL_INTERVAL_SECONDS:-2}"
    [[ "$timeout" =~ ^[1-9][0-9]*$ ]] || fail "DOCKER_START_TIMEOUT_SECONDS must be positive."
    [[ "$poll_interval" =~ ^[1-9][0-9]*$ ]] || fail "DOCKER_POLL_INTERVAL_SECONDS must be positive."
    local deadline=$((SECONDS + timeout))
    until docker info >/dev/null 2>&1; do
        (( SECONDS < deadline )) || fail "Finish Docker Desktop setup, then rerun bash setup.sh."
        sleep "$poll_interval"
    done
}

install_linux() {
    # Docker's official development installer detects the Linux distribution.
    # Existing Docker installations never reach this function.
    command -v curl >/dev/null || fail "Install curl through your system package manager first."
    command -v systemctl >/dev/null || fail "This host needs administrator/container-runtime setup."
    [[ -f /etc/os-release ]] || fail "Cannot identify this Linux distribution."
    . /etc/os-release
    case "$ID" in
        ubuntu|debian|fedora|centos|rhel) ;;
        *) fail "Automatic installation is not configured for $ID; ask the node administrator." ;;
    esac
    printf 'Installing Docker Engine on %s. Administrator access may be requested.\n' "$ID"
    setup_temp="$(mktemp -d)"
    curl -fsSL https://get.docker.com -o "$setup_temp/install-docker.sh"
    as_root sh "$setup_temp/install-docker.sh"
    as_root systemctl enable --now docker
}

main() {
    local mode="${1:-install}"
    case "$mode" in
        --help|-h)
            printf 'Usage: bash setup.sh [--check]\nInstall Docker, then run hello-world. --check makes no changes.\n'
            return ;;
        install|--check) ;;
        *) fail "Unknown argument: $mode. Use bash setup.sh --help." ;;
    esac

    local os_name cpu_arch docker_arch docker_app=""
    os_name="$(uname -s)"
    cpu_arch="$(uname -m)"
    printf 'Environment: %s / %s\n' "$os_name" "$cpu_arch"
    case "$os_name" in Darwin|Linux) ;; *) fail "Use macOS or Linux; on Windows use WSL2." ;; esac
    case "$cpu_arch" in
        arm64|aarch64) docker_arch=arm64 ;;
        x86_64|amd64) docker_arch=amd64 ;;
        *) fail "Unsupported CPU architecture: $cpu_arch" ;;
    esac
    if [[ "$os_name" == Darwin ]]; then find_mac_cli; fi

    if command -v docker >/dev/null; then
        warn "Docker CLI already exists; skipping installation."
        if [[ "$mode" != --check && "$os_name" == Darwin && -n "$docker_app" ]]; then
            install_mac
        fi
    elif [[ "$mode" == --check ]]; then
        fail "Docker is not installed. Run bash setup.sh to install it."
    elif [[ "$os_name" == Darwin ]]; then
        install_mac
    else
        install_linux
    fi

    local docker_command=(docker)
    if ! docker info >/dev/null 2>&1; then
        # Linux installations may require sudo; do not change user groups.
        if [[ "$os_name" == Linux && "$mode" != --check ]] && as_root docker info >/dev/null; then
            if [[ "$EUID" -ne 0 ]]; then docker_command=(sudo docker); fi
            printf 'Use sudo docker for subsequent commands on this host.\n'
        else
            fail "Docker is installed but unavailable. Start its engine or request access, then rerun."
        fi
    fi
    "${docker_command[@]}" version --format 'Docker client: {{.Client.Version}}; server: {{.Server.Version}}'
    if [[ "$mode" != --check ]]; then
        "${docker_command[@]}" run --rm hello-world
    fi
    printf 'Docker is ready.\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
