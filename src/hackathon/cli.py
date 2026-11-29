"""`hk` command line: run the rehearsal stack and its checks."""

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from dotenv import load_dotenv

from hackathon import scenario as scenarios
from hackathon.settings import REPO_ROOT, Settings, data_directory, load_settings

if TYPE_CHECKING:
    from hackathon.sim.rerun_scene import RerunConfig

SOURCES = "flag, else $HACKATHON_{}, else hackathon.toml"
CONTEXT = {"help_option_names": ["-h", "--help"], "max_content_width": 100}
EXPECTED_ERRORS = (ValueError, TimeoutError, ConnectionError, RuntimeError)


class ScenarioType(click.ParamType):
    """A scenario name under scenarios/, or a path to a scenario folder or toml."""

    name = "scenario"

    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> scenarios.Scenario:
        if isinstance(value, scenarios.Scenario):
            return value
        try:
            return scenarios.load(value)
        except ValueError as error:
            self.fail(str(error), param, ctx)


class AgentType(click.ParamType):
    """An agent package under hackathon/agents."""

    name = "agent"

    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> str:
        from hackathon.agent import names

        if value not in names():
            self.fail(
                f"no agent {value!r}, available: {', '.join(names())}", param, ctx
            )
        return value


class ModelType(click.ParamType):
    """A Gemini model name, completed from the cached model list."""

    name = "model"


class PointType(click.ParamType):
    name = "x,y,z"

    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> tuple[float, float, float]:
        if isinstance(value, tuple):
            return value
        try:
            x, y, z = (float(part) for part in value.split(","))
        except ValueError:
            self.fail(f"expected x,y,z in meters, got {value!r}", param, ctx)
        return (x, y, z)


class Verbs(click.Group):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(self.commands)


Decorator = Callable[[Callable[..., Any]], Callable[..., Any]]


def _apply(options: list[Decorator]) -> Decorator:
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        for option in reversed(options):
            function = option(function)
        return function

    return decorate


def _bind_option() -> Decorator:
    return click.option(
        "--bind",
        default=os.environ.get("HACKATHON_BIND", "127.0.0.1"),
        show_default=False,
        help="address the station, media and Rerun servers listen on "
        "(default $HACKATHON_BIND, else 127.0.0.1, the dev container sets 0.0.0.0)",
    )


def _scenario_option(settings: Settings) -> Decorator:
    return click.option(
        "--scenario",
        type=ScenarioType(),
        default=settings.scenario,
        help="scenario name under scenarios/, or a path to a scenario folder or toml "
        f"(now {settings.scenario}: {SOURCES.format('SCENARIO')}, see `hk scenario`)",
    )


def _rerun_options(settings: Settings) -> list[Decorator]:
    return [
        click.option(
            "--rerun/--no-rerun",
            default=settings.rerun,
            help=f"stream to the Rerun viewer (now {settings.rerun}: "
            f"{SOURCES.format('RERUN')})",
        ),
        click.option(
            "--record/--no-record",
            default=settings.record,
            help="save the Rerun stream to data/runs/<time>.rrd "
            f"(now {settings.record}: {SOURCES.format('RECORD')})",
        ),
        click.option(
            "--web-port",
            type=int,
            default=settings.web_port,
            help=f"Rerun web viewer port (now {settings.web_port}: "
            f"{SOURCES.format('WEB_PORT')})",
        ),
        click.option(
            "--grpc-port",
            type=int,
            default=settings.grpc_port,
            help=f"Rerun gRPC port (now {settings.grpc_port}: "
            f"{SOURCES.format('GRPC_PORT')})",
        ),
    ]


def _stack_options(settings: Settings) -> list[Decorator]:
    return [
        click.option(
            "--profile",
            default=settings.profile,
            help=f"RUA station profile (now {settings.profile}: "
            f"{SOURCES.format('PROFILE')})",
        ),
        _bind_option(),
        click.option(
            "--http-port",
            type=int,
            default=settings.http_port,
            help=f"station HTTP port (now {settings.http_port}: "
            f"{SOURCES.format('HTTP_PORT')})",
        ),
        click.option(
            "--media-port",
            type=int,
            default=settings.media_port,
            help=f"station media port (now {settings.media_port}: "
            f"{SOURCES.format('MEDIA_PORT')})",
        ),
        click.option(
            "--work-directory",
            type=click.Path(path_type=Path),
            help="socket directory (default fresh /tmp/rua-*)",
        ),
        _scenario_option(settings),
        *_rerun_options(settings),
        click.option(
            "--real",
            is_flag=True,
            help="drive the physical SO-101 instead of the simulator, profile and "
            "cameras from [real] in hackathon.toml",
        ),
        click.option(
            "--real-profile",
            default=settings.real_profile,
            help="RUA profile for --real: auto, a bundled name or a path "
            f"(now {settings.real_profile}: {SOURCES.format('REAL_PROFILE')})",
        ),
        click.option(
            "--camera",
            "cameras",
            multiple=True,
            help="name=device for --real, repeatable, for example top=/dev/video0 "
            f"(now {list(settings.real_cameras)}: {SOURCES.format('REAL_CAMERAS')})",
        ),
        click.option(
            "--simulate/--no-simulate",
            default=settings.real_simulate,
            help="with --real, drive RUA's no-physics stand-in instead of the servos, "
            f"to test without hardware (now {settings.real_simulate}: "
            f"{SOURCES.format('REAL_SIMULATE')})",
        ),
    ]


def _web_option() -> Decorator:
    return click.option(
        "--web", is_flag=True, help="open the viewer once it is ready (hk web)"
    )


def rerun_config(options: dict[str, Any]) -> "RerunConfig | None":
    from hackathon.sim.rerun_scene import RerunConfig

    if not options["rerun"]:
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return RerunConfig(
        bind=options["bind"],
        grpc_port=options["grpc_port"],
        web_port=options["web_port"],
        record_path=data_directory() / "runs" / f"{stamp}.rrd"
        if options["record"]
        else None,
    )


def run_foreground(
    options: dict[str, Any], settings: Settings, tokens: list[str]
) -> int:
    from hackathon import service
    from hackathon.settings import browse_host

    rerun = rerun_config(options)
    host = browse_host(options["bind"])
    real = options["real"]
    info: dict[str, object] = {
        "scenario": "real" if real else options["scenario"].name,
        "mode": ("real, simulated servos" if options["simulate"] else "real")
        if real
        else "sim",
        "web": rerun.web_url if rerun else None,
        "record": str(rerun.record_path) if rerun and rerun.record_path else None,
        "station": f"http://{host}:{options['http_port']}",
        "media": f"http://{host}:{options['media_port']}",
    }
    with service.registered(tokens):
        if real:
            from hackathon.stack import run_real

            return run_real(
                profile=options["real_profile"],
                cameras=tuple(options["cameras"] or settings.real_cameras),
                simulate=options["simulate"],
                bind=options["bind"],
                http_port=options["http_port"],
                media_port=options["media_port"],
                rerun=rerun,
                on_ready=lambda: service.mark_ready(info),
            )
        from hackathon.stack import run_stack

        return run_stack(
            profile=options["profile"],
            bind=options["bind"],
            http_port=options["http_port"],
            media_port=options["media_port"],
            work_directory=options["work_directory"],
            rerun=rerun,
            scenario=options["scenario"],
            on_ready=lambda: service.mark_ready(info),
        )


def show_logs(follow: bool) -> int:
    from hackathon import service

    path = service.log_file()
    if not path.exists():
        raise click.ClickException(
            f"no log yet at {path}, start the stack with `hk up`"
        )
    if follow:
        os.execvp("tail", ["tail", "-n", "+1", "-f", str(path)])
    print(path.read_text(errors="replace"), end="")
    return 0


def show_web(settings: Settings) -> int:
    import webbrowser

    from hackathon import service
    from hackathon.sim.rerun_scene import RerunConfig

    info = service.ready_info() or {}
    url = (
        info.get("web")
        or RerunConfig(grpc_port=settings.grpc_port, web_port=settings.web_port).web_url
    )
    print(url)
    if not os.environ.get("HACKATHON_IN_CONTAINER") or os.environ.get("BROWSER"):
        webbrowser.open(str(url))
    return 0


def list_scenarios() -> int:
    from hackathon import service

    current = (service.ready_info() or {}).get("scenario")
    for name in scenarios.available():
        marker = "*" if name == current else " "
        print(f"{marker} {name:16s} {scenarios.load(name).description}")
    return 0


def run_solve(
    name: str,
    args: list[str],
    task: str | None,
    model: str | None,
    interactive: bool,
    check: bool = True,
) -> int:
    from hackathon import agent, service

    require_station()
    info = service.ready_info()
    if info is None and (url := os.environ.get("HEBBIAN_STATION_URL")):
        info = {
            "station": url,
            "media": os.environ.get("HEBBIAN_MEDIA_URL", "http://127.0.0.1:8781"),
            "mode": "real",
            "scenario": None,
        }
    if info is None:
        raise click.ClickException("the stack is still starting, see `hk logs -f`")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise click.ClickException("set GEMINI_API_KEY, for example in .env")
    from hackathon.gemini import refresh_models

    refresh_models()
    scenario = scenarios.load(str(info["scenario"])) if info["mode"] == "sim" else None
    task = (
        task
        or (str(scenario.meta.get("instructions", "")) if scenario else "")
        or agent.load(name).task
    )
    if interactive:
        agent.run(name, info, scenario, task, model, args, interactive=True)
        return 0
    if not task:
        raise click.ClickException(
            "give --task, the stack has no scenario instructions"
        )
    print(f"task: {task}", flush=True)
    agent.run(name, info, scenario, task, model, args)
    if scenario is None or not check:
        return 0
    from hackathon.check import report

    try:
        done, lines = report()
    except RuntimeError as error:
        print(f"no check: {error}")
        return 0
    print("\n".join(lines))
    print("solved" if done else "not solved")
    return 0 if done else 1


def require_station() -> None:
    from hackathon import service

    if os.environ.get("HEBBIAN_STATION_URL") or service.running_pid() is not None:
        return
    raise click.ClickException("no stack running, start one with `hk up`")


def build_cli(settings: Settings, tokens: list[str]) -> click.Group:
    @click.group(
        cls=Verbs,
        context_settings=CONTEXT,
        help="Run the hackathon stack and drive the SO-101.",
    )
    def cli() -> None:
        pass

    @cli.command(
        short_help="start the stack (station + scene, or --real arm) in the background",
        help="Start `rua serve` and the MuJoCo scene (or the physical arm with --real) "
        "in the background, and return once it is ready. One stack per user. Without "
        "flags while a stack runs, prints its status.",
    )
    @_web_option()
    @click.option(
        "--foreground",
        is_flag=True,
        help="run in this terminal instead, Ctrl-C stops it",
    )
    @_apply(_stack_options(settings))
    def up(web: bool, foreground: bool, **options: Any) -> int:
        from hackathon import service

        if foreground:
            return run_foreground(options, settings, tokens)
        code = service.start(tokens)
        return show_web(settings) if code == 0 and web else code

    @cli.command(
        short_help="stop the stack and the viewer, the container keeps running",
        help="Ctrl-C the stack, SIGTERM it after 40 s, and report if it survives. "
        "Then stop the Rerun viewer.",
    )
    def down() -> int:
        from hackathon import service

        return service.down()

    @cli.command(
        short_help="down, then up, with the last flags unless given new ones",
        help="Stop the stack and start it again, with these flags or, without flags, "
        "the ones it last ran with. The Rerun viewer keeps running, so an open tab "
        "follows along.",
    )
    @_web_option()
    @_apply(_stack_options(settings))
    def restart(web: bool, **options: Any) -> int:
        from hackathon import service

        code = service.restart(tokens)
        return show_web(settings) if code == 0 and web else code

    @cli.command(
        short_help="list scenarios, or switch to one",
        help="Without a name, list the scenarios under scenarios/. With a name, restart "
        "the stack on it, keeping its other flags.",
    )
    @click.argument("scenario", type=ScenarioType(), required=False)
    def scenario(scenario: scenarios.Scenario | None) -> int:
        from hackathon import service

        if scenario is None:
            return list_scenarios()
        return service.switch_scenario(tokens[0])

    @cli.command(
        short_help="whether the stack runs, its scenario, URLs and arm state",
        help="Exit code 0 when a stack runs, 3 when none does.",
    )
    def status() -> int:
        from hackathon import service

        return service.status()

    @cli.command(short_help="the stack's log, -f follows it", help="Print the log.")
    @click.option("-f", "--follow", is_flag=True, help="keep following it")
    def logs(follow: bool) -> int:
        return show_logs(follow)

    @cli.command(
        short_help="open the Rerun viewer, or print its URL",
        help="Print the viewer URL and open it in a browser. In the container that "
        "works through $BROWSER, which VS Code terminals set.",
    )
    def web() -> int:
        return show_web(settings)

    @cli.command(
        short_help="live page of the newest agent run: frames, steps, output",
        help="Serve a page showing the newest run under data/agents as it happens: "
        "the camera frames it saved, its steps, its scene graph and its output. It "
        "follows a new run as soon as one starts. Ctrl-C stops it.",
    )
    @click.option("--port", type=int, default=8790, show_default=True)
    @_bind_option()
    def watch(port: int, bind: str) -> int:
        import webbrowser

        from hackathon.settings import browse_host
        from hackathon.watch import serve

        url = f"http://{browse_host(bind)}:{port}/"
        print(f"watching agent runs at {url}, Ctrl-C stops", flush=True)
        if not os.environ.get("HACKATHON_IN_CONTAINER") or os.environ.get("BROWSER"):
            webbrowser.open(url)
        with contextlib.suppress(KeyboardInterrupt):
            serve(bind, port)
        return 0

    @cli.command(
        short_help="enable, joint move, pose move, gripper, rehome",
        help="Drive the arm through the step-one checks, against the running stack or "
        "$HEBBIAN_STATION_URL.",
    )
    @click.option(
        "--target",
        type=PointType(),
        default="0.22,0,0.10",
        help="tool position for the pose move, in meters (default 0.22,0,0.10)",
    )
    @click.option(
        "--snapshots",
        type=click.Path(path_type=Path),
        help="also save camera frames into this directory",
    )
    def hello(target: tuple[float, float, float], snapshots: Path | None) -> int:
        from hackathon.rehearse import hello

        require_station()
        asyncio.run(hello(target, snapshots))
        return 0

    @cli.command(
        short_help="run an agent from hackathon/agents on the running stack",
        help="Run the Agent of hackathon/agents/NAME (default simple, Gemini with "
        "RUA's robot tools) with the lease held, the arm enabled and a metered Gemini "
        "client. ARGS go to the agent untouched. TASK defaults to the scenario's "
        "instructions. With --interactive, each line typed runs as a task, Enter alone "
        "runs TASK. Prints Gemini calls, tokens and cost at the end, also after Ctrl-C, "
        "then the ground-truth check on the simulator.",
        context_settings={"ignore_unknown_options": True},
    )
    @click.argument("name", type=AgentType(), required=False, default="simple")
    @click.argument("args", nargs=-1, type=click.UNPROCESSED)
    @click.option("--task", help="task text, default the scenario's instructions")
    @click.option(
        "--model", type=ModelType(), help="Gemini model, default the agent's own"
    )
    @click.option(
        "-i",
        "--interactive",
        is_flag=True,
        help="read tasks from the terminal, one per line, until Ctrl-D",
    )
    def solve(
        name: str,
        args: tuple[str, ...],
        task: str | None,
        model: str | None,
        interactive: bool,
    ) -> int:
        return run_solve(name, list(args), task, model, interactive)

    @cli.command(
        short_help="look from the saved camera poses and build the scene graph",
        help="Move the arm through the camera poses in hackathon/observe_poses.toml, "
        "take a wrist frame at each, and build the scene graph from them with Gemini: "
        "items on the table, plates standing in the rack with their lean, and on the "
        "real rack where the rack is. Agents call the same hackathon.observe.observe(). "
        "`hk observe save NAME [NOTE]` stores the arm's current pose as NAME; "
        "`hk observe poses` lists them.",
    )
    @click.argument("args", nargs=-1)
    @click.option("--model", type=ModelType(), help="Gemini model, default hydrogen")
    def observe(args: tuple[str, ...], model: str | None) -> int:
        return run_solve("observe", list(args), "/observe", model, False, check=False)

    @cli.command(
        short_help="check the running scenario against simulator ground truth",
        help="Sorting: each block's offset from the pad named <block>_pad. Dish rack: "
        "whether the plate stands upright in the near upper slot, and whether each "
        "utensil is inside the caddy. Exit code 0 when every checked item is in place, "
        "1 otherwise.",
    )
    def check() -> int:
        from hackathon.check import report

        done, lines = report()
        print("\n".join(lines))
        print("solved" if done else "not solved")
        return 0 if done else 1

    @cli.command(
        short_help="print the dish-rack scene graph from simulator ground truth",
        help="Items, designated places, their relations and the unmet goal, built "
        "from the running dish_rack simulation (hackathon.scene_graph).",
    )
    @click.option("--json", "as_json", is_flag=True, help="print the saved JSON form")
    def graph(as_json: bool) -> int:
        import json

        from hackathon.scene_graph import from_ground_truth
        from hackathon.service import objects_file

        try:
            record = json.loads(objects_file().read_text())
        except FileNotFoundError as error:
            raise click.ClickException(
                "no simulator ground truth, start a sim stack with `hk up`"
            ) from error
        built = from_ground_truth(scenarios.load(record["scenario"]), record)
        print(built.to_json() if as_json else built.describe())
        return 0

    @cli.command(
        short_help="save every camera's current frame as JPEG",
        help="Save each available camera's frame as <name>.jpg.",
    )
    @click.argument("directory", type=click.Path(path_type=Path))
    def snapshot(directory: Path) -> int:
        from hackathon.rehearse import snapshot

        require_station()
        asyncio.run(snapshot(directory))
        return 0

    @cli.command(
        short_help="serve only the scene to a station you started with `rua serve`",
        help="Connect the scene to a station started with "
        "`rua serve --profile so101-sim-only-no-real-arm --work-directory DIR`.",
    )
    @click.argument("work_directory", type=click.Path(path_type=Path))
    @_bind_option()
    @_scenario_option(settings)
    @_apply(_rerun_options(settings))
    def sim(work_directory: Path, scenario: scenarios.Scenario, **options: Any) -> int:
        from hackathon.sim.simulator import Simulator, serve

        serve(work_directory, Simulator(scenario), rerun=rerun_config(options))
        return 0

    @cli.command(hidden=True, help="Print the bash completion script.")
    def completion() -> int:
        from hackathon.completion import bash

        print(bash(cli), end="")
        return 0

    return cli


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    load_dotenv(REPO_ROOT / ".env", override=False)
    try:
        settings = load_settings()
    except ValueError as error:
        print(f"hk: {error}", file=sys.stderr)
        return 2
    tokens = [token for token in argv[1:] if token not in ("--foreground", "--web")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("OpenGL", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cli = build_cli(settings, tokens)
    try:
        result = cli.main(args=argv, prog_name="hk", standalone_mode=False)
    except click.ClickException as error:
        error.show()
        return error.exit_code
    except click.Abort:
        return 130
    except EXPECTED_ERRORS as error:
        print(f"hk: {error}", file=sys.stderr)
        return 1
    return result if isinstance(result, int) else 0
