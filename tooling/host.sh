#!/bin/sh
set -eu

pull_then_reexec() {
  if [ "$#" -gt 1 ]; then
    echo "usage: ./hk update (no arguments): git pull --ff-only, rebuild the container if its setup changed, sync the venv to uv.lock, restart the stack if it runs" >&2
    exit 2
  fi
  if [ -n "${HK_UPDATED_FROM:-}" ]; then
    return
  fi
  before=$(git rev-parse HEAD)
  if ! git pull --ff-only; then
    echo "hk update: the pull did not fast-forward. merge or rebase onto the remote, then ./hk update again" >&2
    exit 1
  fi
  HK_UPDATED_FROM=$before exec tooling/host.sh update
}

changed_since() {
  since=$1
  shift
  ! git diff --quiet "$since" HEAD -- "$@"
}

if [ -n "${HACKATHON_IN_CONTAINER:-}" ]; then
  case "${1:-}" in
    -c | code | compose)
      echo "hk $1: already inside the container" >&2
      exit 2
      ;;
    update)
      cd "$(dirname "$0")/.."
      pull_then_reexec "$@"
      before=$HK_UPDATED_FROM
      unset HK_UPDATED_FROM
      if changed_since "$before" tooling/Dockerfile 'tooling/compose*.yaml'; then
        echo "hk update: the container setup changed. on the host, ./hk compose build && ./hk compose up -d recreates it (stops a running stack)" >&2
      fi
      uv sync --locked --inexact
      if hk status >/dev/null 2>&1; then
        exec hk restart
      fi
      exit 0
      ;;
  esac
  exec hk "$@"
fi

cd "$(dirname "$0")/.."
if command -v git >/dev/null 2>&1 && git rev-parse --git-dir >/dev/null 2>&1 \
  && [ -z "$(git config --get core.hooksPath || true)" ]; then
  git config core.hooksPath tooling/githooks
  echo "hk: installed the pre-commit hook (tooling/githooks)" >&2
fi
HOST_UID=$(id -u)
HOST_GID=$(id -g)
export HOST_UID HOST_GID

NAME=${HACKATHON_CONTAINER:-hackathon}
IMAGE=hackathon:latest
HACKATHON_RUA_CONFIG=${HACKATHON_RUA_CONFIG:-$HOME/.config/rua}
HACKATHON_SO101_CONFIG=${HACKATHON_SO101_CONFIG:-${SO101_SETUP_DIRECTORY:-$HOME/.config/so101-setup}}
HACKATHON_LIVEKIT=${HACKATHON_LIVEKIT:-$HOME/.livekit}
export HACKATHON_RUA_CONFIG HACKATHON_SO101_CONFIG HACKATHON_LIVEKIT
REAL=0
GPU=${HACKATHON_GPU:-auto}
DEFAULT_URL="http://127.0.0.1:${HACKATHON_WEB_PORT:-9090}/?url=rerun+http://127.0.0.1:${HACKATHON_GRPC_PORT:-9876}/proxy"

usage() {
  cat <<'USAGE'
usage: ./hk [verb] [args]

  (none)        bash in the container, starting it if needed. Ctrl-D returns
  -c <cmd>      run one command in the container
  code          attach VS Code to the container
  compose ...   docker or podman compose with this project's files
  update        git pull, rebuild the container if its setup changed, sync the
                venv to uv.lock, restart the stack if it runs
  web           open the live view in your browser
  <verb>        any other verb runs `hk <verb>` in the container. --web opens
                the browser after it succeeds. ./hk up --help, ./hk down, ...
                `hk --help` in the container lists them all
USAGE
}

detect_engine() {
  case "${HACKATHON_ENGINE:-auto}" in
    docker | podman) echo "$HACKATHON_ENGINE" ;;
    auto)
      if command -v docker >/dev/null 2>&1 && ! docker --version 2>/dev/null | grep -qi podman; then
        echo docker
      elif command -v podman >/dev/null 2>&1; then
        echo podman
      else
        echo "neither docker nor podman is installed" >&2
        exit 1
      fi
      ;;
    *)
      echo "HACKATHON_ENGINE must be docker or podman, got $HACKATHON_ENGINE" >&2
      exit 2
      ;;
  esac
}


nvidia_cdi_spec() {
  for directory in /etc/cdi /var/run/cdi; do
    if grep -qs 'nvidia.com/gpu' "$directory"/*.yaml "$directory"/*.json; then
      return 0
    fi
  done
  return 1
}

gpu_enabled() {
  case "$GPU" in
    1) return 0 ;;
    0) return 1 ;;
    auto) nvidia_cdi_spec ;;
    *)
      echo "HACKATHON_GPU must be auto, 1 or 0, got $GPU" >&2
      exit 2
      ;;
  esac
}

compose() {
  files="-f tooling/compose.yaml -f tooling/compose.$ENGINE.yaml"
  if gpu_enabled; then
    files="$files -f tooling/compose.gpu.yaml"
  fi
  if [ "$REAL" = 1 ]; then
    files="$files -f tooling/compose.real.$ENGINE.yaml"
  fi
  if [ -f .env ]; then
    files="$files --env-file .env"
  fi
  if [ "$ENGINE" = podman ] && command -v podman-compose >/dev/null 2>&1; then
    podman-compose $files "$@"
  else
    "$ENGINE" compose $files "$@"
  fi
}

has_devices() {
  [ "$("$ENGINE" inspect -f '{{.HostConfig.Privileged}}' "$NAME" 2>/dev/null || true)" = "true" ]
}

is_running() {
  [ "$("$ENGINE" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true)" = "true" ]
}

has_image() {
  "$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1
}

do_up() {
  if ! has_image; then
    compose build
  fi
  compose up -d
  "$ENGINE" exec -u dev "$NAME" uv sync --locked
}

ensure_up() {
  if ! is_running; then
    do_up
  elif [ "$("$ENGINE" inspect -f '{{.Image}}' "$NAME")" != "$("$ENGINE" image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null)" ]; then
    echo "hk: $NAME runs an older image than $IMAGE. ./hk compose up -d recreates it (stops a running stack)" >&2
  fi
}

open_url() {
  if [ "$(uname)" = Darwin ] && command -v open >/dev/null 2>&1; then
    open "$1"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$1" >/dev/null 2>&1 &
  else
    echo "no open or xdg-open here, browse to $1"
  fi
}

container_url() {
  if is_running && url=$("$ENGINE" exec -u dev -w /workspace "$NAME" uv run -q hk web 2>/dev/null); then
    echo "$url"
  else
    echo "$DEFAULT_URL"
  fi
}

stack_running() {
  "$ENGINE" exec -u dev -w /workspace "$NAME" uv run -q hk status >/dev/null 2>&1
}

in_container() {
  "$ENGINE" exec $(tty_flags) -u dev -w /workspace "$NAME" "$@"
}

do_update() {
  before=$1
  rebuild=0
  recreate=0
  if ! has_image || changed_since "$before" tooling/Dockerfile; then
    rebuild=1
  fi
  if changed_since "$before" tooling/Dockerfile 'tooling/compose*.yaml'; then
    recreate=1
  fi
  restart=0
  if is_running && in_container hk status >/dev/null 2>&1; then
    restart=1
  fi
  arguments=
  if [ "$recreate" = 1 ] && [ "$restart" = 1 ]; then
    arguments=$(in_container python -c 'import shlex; from hackathon import service; print(shlex.join(service.saved_arguments()))')
    in_container hk down
  fi
  if [ "$rebuild" = 1 ]; then
    compose build
  fi
  if [ "$recreate" = 1 ] || ! is_running; then
    compose up -d
  fi
  in_container uv sync --locked --inexact
  if [ "$restart" = 0 ]; then
    return
  fi
  if [ "$recreate" = 1 ]; then
    in_container bash -c "hk up $arguments"
  else
    in_container hk restart
  fi
}

prepare_real() {
  if [ "$(uname)" = Darwin ] && [ "$ENGINE" = docker ]; then
    echo "Docker on macOS cannot pass USB devices into the container." >&2
    echo "run natively instead: uv sync && uv run hk up --real" >&2
    exit 1
  fi
  mkdir -p "$HACKATHON_RUA_CONFIG" "$HACKATHON_SO101_CONFIG" "$HACKATHON_LIVEKIT"
  if is_running && has_devices; then
    return
  fi
  if is_running && stack_running; then
    echo "--real needs $NAME recreated with USB devices, but a stack runs in it. hk down first." >&2
    exit 1
  fi
  echo "recreating $NAME with access to USB devices, $HACKATHON_RUA_CONFIG, $HACKATHON_SO101_CONFIG and $HACKATHON_LIVEKIT"
  do_up
}

tty_flags() {
  if [ -t 0 ] && [ -t 1 ]; then
    echo "-it"
  else
    echo "-i"
  fi
}

verb=${1:-}

case "$verb" in
  help | -h | --help)
    usage
    exit 0
    ;;
  web)
    ENGINE=$(detect_engine)
    open_url "$(container_url)"
    exit 0
    ;;
  watch)
    # Reads data/ only, so it runs on the host, where its port is reachable.
    if command -v uv >/dev/null 2>&1; then
      exec uv run -q hk "$@"
    fi
    echo "hk watch needs uv on the host; inside the container, a VS Code terminal forwards its port" >&2
    exit 1
    ;;
esac

ENGINE=$(detect_engine)
if is_running && has_devices; then
  REAL=1
fi

case "$verb" in
  compose)
    shift
    compose "$@"
    ;;
  update)
    pull_then_reexec "$@"
    before=$HK_UPDATED_FROM
    unset HK_UPDATED_FROM
    do_update "$before"
    ;;
  "")
    ensure_up
    if [ -t 0 ] && [ -t 1 ]; then
      exec "$ENGINE" exec -it -u dev -w /workspace "$NAME" bash
    fi
    exec "$ENGINE" exec -i -u dev -w /workspace "$NAME" bash -s
    ;;
  -c)
    shift
    if [ $# -eq 0 ]; then
      echo "usage: ./hk -c '<command>' [args]" >&2
      exit 2
    fi
    ensure_up
    command=$1
    shift
    exec "$ENGINE" exec $(tty_flags) -u dev -w /workspace "$NAME" bash -c "$command" bash "$@"
    ;;
  code)
    do_up
    hex=$(printf '{"containerName":"/%s"}' "$NAME" | od -An -tx1 | tr -d ' \n')
    uri="vscode-remote://attached-container+${hex}/workspace"
    if command -v code >/dev/null 2>&1; then
      code --folder-uri "$uri"
    else
      echo "code is not on PATH. in VS Code with the Dev Containers extension, run"
      echo "'Dev Containers: Attach to Running Container...', pick $NAME, open /workspace."
    fi
    ;;
  *)
    web=0
    for argument do
      shift
      case "$argument" in
        --web) web=1 ;;
        --real)
          REAL=1
          set -- "$@" "$argument"
          ;;
        *) set -- "$@" "$argument" ;;
      esac
    done
    if [ "$REAL" = 1 ]; then
      prepare_real
    else
      ensure_up
    fi
    if [ "$web" = 0 ]; then
      exec "$ENGINE" exec $(tty_flags) -u dev -w /workspace "$NAME" uv run -q hk "$@"
    fi
    "$ENGINE" exec $(tty_flags) -u dev -w /workspace "$NAME" uv run -q hk "$@"
    open_url "$(container_url)"
    ;;
esac
