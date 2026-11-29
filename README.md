# Hebbian RUA hackathon

Our rig for the Hebbian x Gemini Robotics and Physical AI Hackathon, built on the
[RUA SDK](https://github.com/Hebbian-Robotics/rua) and Gemini. A MuJoCo SO-101
tabletop scene runs as RUA's simulated arm, so agents are built and rehearsed
before the event. On the day only the RUA station profile changes from the
simulator to the real arm, and agent code, which talks only to RUA, carries over
unchanged.

## First steps

Needs Docker or Podman. On Windows, install Docker Desktop, then turn on WSL
integration for Ubuntu under Settings, Resources, WSL integration. Clone the
repo inside Ubuntu, for example `~/src/hackathon`, not under `/mnt/c` or
Documents. A Windows copy of the folder makes `./hk` fail. Put a Gemini key in
`.env` at the repo root before an agent that looks at the camera:

```sh
GEMINI_API_KEY=...
```

From that repo root:

```sh
./hk                    # shell in the container; the first run builds the image
```

`./hk code` attaches VS Code instead, and needs the Dev Containers extension.
Opening VS Code can fail from Ubuntu when `code` points at the Windows app.
The shell from `./hk` is enough.

Then, at the `dev@...:/workspace$` prompt:

```sh
hk up                   # start the simulated arm in the background
hk scenario sort_pads   # switch scenario
uv run python src/hackathon/agents/blocks_shiny/sort_pads.py
hk down                 # stop the arm
```

`hk hello` drives the arm through enable, a joint move, a pose move, the
gripper, and rehome. The viewer, in a browser on the host:

```text
http://127.0.0.1:9090/?url=rerun+http://127.0.0.1:9876/proxy&renderer=webgl
```

The dish rack is a separate scene. The plate script pinches the plate and both
bowls. `hk check` then scores the plate in the near upper slot and each utensil
in the caddy:

```text
hk scenario dish_rack
uv run python src/hackathon/agents/dish_shiny/dish_rack.py
hk check
```

Ten fresh poses of every dish, or of one kind:

```sh
uv run python -m hackathon.agents.dish_shiny.reliability
uv run python -m hackathon.agents.dish_shiny.reliability --kinds knife --trials 10
```

The stack keeps running until `hk down`, whichever terminal you are in, so the
other terminals are free for anything else. Tab completes verbs, flags,
scenario names and Gemini models, and `hk --help` lists the verbs. `./hk <verb>`
runs any verb from the host.

## Sim assumptions

Cutlery handles are 8–12 mm thick so the SO-101 jaw can close on them. Real handles are thinner; this is a sim choice. The chopstick is one 10 mm stick, not a pair. Mass and friction for every prop are in `scenarios/dish_rack/props.toml`. The utensil cup sits in front of the rack, at (0.280, -0.050), inside the arm's downward reach. The cup that used to sit at the outer end was too far for a drop.

## Updating

```sh
./hk update
```

## Setup

Needs [uv](https://docs.astral.sh/uv/) on Linux x86-64 (glibc 2.39+) or macOS 14+
on Apple Silicon, the platforms RUA ships wheels for. On Windows, use WSL2.

```sh
uv sync
```

Put API keys in a `.env` file at the repo root (ignored by git):

```sh
GEMINI_API_KEY=...
```

## Container

A dev container (`hackathon`) for Linux and Windows WSL2 (macOS untested), on
Docker or Podman. The repo is bind-mounted at `/workspace`, so edits on the host
and in the container are the same files.

`./hk` calls `tooling/host.sh`, a POSIX shell script, so the host needs no
Python or bash. `source ./hk` does the same, for `source arena` habits. On the
host, these are its own:

```sh
./hk                    # bash in the container, starting it if needed
./hk -c '<command>'     # one command in the container
./hk code               # attach VS Code (needs the Dev Containers extension)
./hk compose <args>     # compose with this project's files: up -d, down, build, ps, logs
./hk update             # pull, rebuild the container if needed, sync the venv, restart
./hk web                # open the live view in your browser
```

Every other verb runs `hk <verb>` in the container, starting the container
first if needed, and `--web` opens the browser once it succeeds. After a change
to `tooling/Dockerfile`, run `./hk compose build` and `./hk compose up -d`.

`./hk` uses Docker, or Podman when Docker is missing or is the Podman shim
(`HACKATHON_ENGINE=docker|podman` picks one). Both run the same image from
`tooling/Dockerfile` and `tooling/compose.yaml`, plus one engine file:

- `compose.docker.yaml` runs as your UID and GID, which the image is built with.
- `compose.podman.yaml` adds `userns_mode: keep-id` so rootless Podman maps you to
  the same user, and labels the mount for SELinux.

Either way, files created in the container are owned by your user. The venv
lives in a volume, not in the repo, so a host `.venv` is never touched.

Ports 8792 (RUA station), 8781 (camera snapshots), 9090 (Rerun web viewer) and
9876 (Rerun data stream) are published on 127.0.0.1. Without a GPU, the robot
camera frames render on the CPU through EGL on Mesa llvmpipe.

GPU: `./hk` adds `tooling/compose.gpu.yaml` (the CDI device `nvidia.com/gpu=all`,
on Docker and Podman alike) when an NVIDIA CDI spec exists in `/etc/cdi` or
`/var/run/cdi`. The robot cameras then render on the GPU instead of the CPU.
`HACKATHON_GPU=0` runs without it, `HACKATHON_GPU=1` forces it. Set up the
toolkit on Ubuntu, then run `./hk compose up -d`:

```sh
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
sudo systemctl restart docker
```

Notes:

- On WSL, clone the repo inside the WSL filesystem (for example `~/src/hackathon`),
  not under `/mnt/c`. Bind mounts from the Windows drive are slow and break file
  watching and permissions. With Docker Desktop, enable that Ubuntu distro under
  Settings, Resources, WSL integration, or `./hk` reports that `docker` is missing.
- With docker-ce inside WSL (no Docker Desktop), set the VS Code setting
  `dev.containers.executeInWSL` to `true` before `./hk code`. With Podman, set
  `dev.containers.dockerPath` to `podman`.

## The stack

The stack is a RUA station plus the MuJoCo SO-101 scene, one per user, running in
the background:

```sh
hk up                  # start it, returns once it is ready
hk status              # running?, scenario, URLs, arm state
hk logs -f             # its log
hk scenario sort_pads  # switch scenario (restarts the stack)
hk restart             # down and up with the same flags
hk down
```

`hk up --foreground` runs it in the terminal instead, until Ctrl-C. If that
terminal dies, `hk status` and `hk down` still find the stack.

The Rerun viewer runs as its own process next to the stack and outlives
`hk restart` and `hk scenario`, so one browser tab follows every switch (sim,
`--real`, any scenario) without a reload. Each run starts a fresh recording,
so objects of the previous scenario disappear. `hk down` stops the viewer too.

`hk up --web` (or `hk web` once it runs) opens the [Rerun](https://rerun.io) web
viewer: the 3D scene drawn by your browser, both robot cameras, joint plots and
the scenario. Without recording it shows only the live state and the last 10 s of
joints. `--record` also saves the run as `data/runs/<time>.rrd` (about 25 MB per
minute) with full history, which `uv run rerun data/runs/<time>.rrd` replays later.
`--no-rerun` turns Rerun off. Natively the same works with `uv run hk up`.
Recordings, station traces and snapshots go to `data/` (gitignored).

Defaults for these flags live in `hackathon.toml` at the repo root. A
`HACKATHON_<NAME>` environment variable (for example `HACKATHON_RECORD=1` in
`.env`) overrides the file, and a flag overrides both:

```toml
scenario = "blocks"
profile = "so101-sim-only-no-real-arm"
rerun = true
record = false

[ports]
web = 9090
grpc = 9876
http = 8792
media = 8781

[real]
profile = "auto"
cameras = []
simulate = false
```

To run a second container next to yours (for example to test), set
`HACKATHON_CONTAINER` and the host ports `HACKATHON_HTTP_PORT`,
`HACKATHON_MEDIA_PORT`, `HACKATHON_WEB_PORT` and `HACKATHON_GRPC_PORT` before
`./hk`.

`hk hello --snapshots data/hello` also saves both camera frames. `hello` and
`snapshot` find the running stack's station on their own, or use
`$HEBBIAN_STATION_URL`. The station is reachable from the host at
http://127.0.0.1:8792, so agents can run natively against the container's stack.
Run the stack in only one place at a time: while the container is up, it holds
host ports 8792, 8781, 9090 and 9876.

The cameras reach agents as `sim_top` (fixed, top-down) and `sim_wrist`. The
Menagerie SO-101 model is fetched once at a pinned commit into
`~/.cache/hackathon/menagerie`.

## Real robot

The agent only talks to the RUA station, so the same code drives a physical
SO-101. Register the arm on the host first: its USB serial needs an
`arms/<serial>/` entry in your so101-arm-configs checkout (see RUA's
`docs/so101-calibration.md`), and `rua so101-discover` must list it as
`registered`. With `profile = "auto"` the station picks the registered arm and
its wrist camera on its own. To name cameras, run `rua camera-devices` and set
`[real]`, for example:

```toml
[real]
profile = "auto"
cameras = ["top=4"]
```

and start it like the simulator:

```sh
./hk up --real --web
```

On the host, `--real` recreates the container privileged, with `/dev` (serial and video
devices), `~/.config/rua` and the arm registry passed in (run
`rua so101-discover` inside it to check the arm is seen), and the
container keeps them until `./hk compose down`. Rerun mirrors the arm from the
station's measured joints (about 10 updates a second) and shows every camera
the station serves, the auto-detected wrist camera included. Docker on macOS cannot pass USB devices, so on a Mac run natively:
`uv run hk up --real`. Podman support for `--real` is untested.

The station takes each arm's setup and calibration from a checkout of
[so101-arm-configs](https://github.com/Hebbian-Robotics/so101-arm-configs),
`~/.config/so101-setup` unless `SO101_SETUP_DIRECTORY` or
`HACKATHON_SO101_CONFIG` names another. It runs with local cameras only, so it
needs no LiveKit credentials and serves no phone cameras or LiveKit video.

Without hardware, `--simulate` drives RUA's no-physics stand-in through the
real profile.

## Scenarios

A scenario is a folder under `scenarios/` with a `scenario.toml`. `hk scenario`
lists them and marks the running one, `hk scenario sort_pads` restarts the stack
on it, and `hk up --scenario <path>` loads any scenario folder.

```toml
description = "Three blocks and three colored pads."
instructions = "Put each block on the pad of the same color."
mjcf = "props.xml"          # optional, extra MJCF from this folder

[[objects]]
name = "red"
shape = "box"               # box, sphere or cylinder
size = [0.03, 0.03, 0.03]   # box: x y z, sphere: diameter, cylinder: diameter height
rgba = [0.85, 0.15, 0.15, 1.0]
pos = [0.3, -0.1]           # x y resting on the table, or x y z
fixed = false               # true: no free joint
collide = true              # false: visual only, like a target pad
```

`objects` and `mjcf` build the scene. Every other key is free-form metadata
(instructions, tasks, success criteria) that is kept as is, shown in the Rerun
scenario tab and available to agents as `hackathon.scenario.load(name).meta`.
Bodies from the MJCF file are named `<scenario>/<name>`.

## Development

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

CI runs the same checks on every push and pull request.

## License

MIT for this code. RUA, MuJoCo and the MuJoCo Menagerie SO-101 model keep their
own licenses.
