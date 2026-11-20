# Policies

One package per solution: `hackathon/policy/<name>/`. Run one on the running
stack with

```sh
hk solve [<name>] [-i] [--task TEXT] [--model MODEL] [ARGS...]
```

`<name>` tab-completes from the packages here and defaults to `simple`, which
passes the task to Gemini with RUA's robot tools. `--task` defaults to the
scenario's `instructions`. `-i` holds the lease and reads one task per line
until Ctrl-D, Enter alone runs `--task`, Ctrl-C stops the running one. The
solver instance lives for the whole session. Everything else goes to the solver
untouched.

## The Solver class

A package exposes its solver as `SOLVER` in its `__init__.py`:

```python
from hackathon.solver import Solver


class MySolver(Solver):
    """One line, what it does."""

    model = "gemini-4-carbon"  # default Gemini model, --model overrides it
    cameras = ("sim_top",)  # cameras the lease requires

    async def solve(self, task: str) -> None: ...


SOLVER = MySolver
```

`hk solve` builds the solver with a `Context` and awaits `solve(task)` in its
own event loop. `self.context` holds:

| Field | What it is |
|---|---|
| `station` | RUA `StationClient`, connected |
| `lease` | RUA `Lease`, held, with the arm enabled; `lease.arm("follower")` moves it |
| `scenario` | the running `Scenario` in the simulator, `None` on the real arm |
| `gemini` | `hackathon.gemini.Gemini` for `context.gemini.model` |
| `record` | a fresh folder, `data/policy/<name>/<time>/`, for anything the run saves |
| `args` | the forwarded ARGS, to parse as the solver likes |

The harness takes care of the rest:

- it checks the stack and the Gemini key;
- it rehomes the arm when `solve` returns, raises or is interrupted;
- it prints Gemini calls, tokens and cost at the end, also after Ctrl-C, and
  saves that line as `usage.txt` in the record;
- on the simulator, it prints the ground-truth check (`hk check`).

## Gemini

Make every Gemini call through `context.gemini`, so it counts toward the cost:

- `await gemini.ask(contents, Schema)` returns one answer parsed into a pydantic
  `Schema`;
- `await gemini.generate(contents, config)` returns the raw response, for
  loops such as RUA's `GeminiRobotTools`:

```python
from hebbian_rua import RobotTools
from hebbian_rua.gemini import GeminiRobotTools

robot = RobotTools(self.context.station, self.context.lease, "follower", ["sim_top"])
tools = GeminiRobotTools(robot)
response = await self.context.gemini.generate(messages, config)
turn = await tools.execute(response)
```

Both retry timeouts and transient errors.

## Shared modules

- `hackathon.camera`: image pixel to table point through a camera's pose.
- `hackathon.grasp`: SO-101 grasp geometry and scripted pick and place.
- `hackathon.check`: simulator ground truth for sorting scenarios.
