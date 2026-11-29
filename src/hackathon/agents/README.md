# Agents

One package per solution: `hackathon/agents/<name>/`. Run one on the running
stack with

```sh
hk solve [<name>] [-i] [--task TEXT] [--model MODEL] [ARGS...]
```

`<name>` tab-completes from the packages here and defaults to `simple`, which
passes the task to Gemini with RUA's robot tools. `--task` defaults to the
scenario's `instructions`. `--model` tab-completes from the models the API
listed at the last `hk solve`, refreshed daily. `-i` holds the lease and reads
one task per line until Ctrl-D, Enter alone runs `--task`, Ctrl-C stops the
running one. The agent instance lives for the whole session. Everything else
goes to the agent untouched.

## The Agent class

A package exposes its agent as `AGENT` in its `__init__.py`:

```python
from hackathon.agent import Agent


class MyAgent(Agent):
    """One line, what it does."""

    model = "gemini-4-hydrogen"  # default Gemini model, --model overrides it
    cameras = ("sim_top",)  # cameras the lease requires

    async def solve(self, task: str) -> None: ...


AGENT = MyAgent
```

`hk solve` builds the agent with a `Context` and awaits `solve(task)` in its
own event loop. `self.context` holds:

| Field | What it is |
|---|---|
| `station` | RUA `StationClient`, connected |
| `lease` | RUA `Lease`, held, with the arm enabled; `lease.arm("arm")` moves it |
| `scenario` | the running `Scenario` in the simulator, `None` on the real arm |
| `gemini` | `hackathon.gemini.Gemini` for `context.gemini.model` |
| `record` | a fresh folder, `data/agents/<name>/<time>/`, for anything the run saves |
| `args` | the forwarded ARGS, to parse as the agent likes |

The harness takes care of the rest:

- it checks the stack and the Gemini key;
- it rehomes the arm when `solve` returns, raises or is interrupted;
- it prints Gemini calls, tokens and cost (from `hackathon/prices.py`, left out
  for a model without a price) at the end, also after Ctrl-C, and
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
from hebbian_rua.client.llm.gemini import GeminiRobotTools

robot = RobotTools(self.context.station, self.context.lease, "arm", ["sim_top"])
tools = GeminiRobotTools(robot)
response = await self.context.gemini.generate(messages, config)
turn = await tools.execute(response)
```

Both retry timeouts and transient errors.

## Shared modules

- `hackathon.camera`: image pixel to table point through a camera's pose.
- `hackathon.grasp`: SO-101 grasp geometry and scripted pick and place.
- `hackathon.check`: simulator ground truth for sorting scenarios.
- `hackathon.kb`: the shared object knowledge base in `kb/objects/`: per object
  and task, the conditioning that worked (what to grab, where on it, approach,
  grip, a checklist, tool rest points relative to the grasp), never base-frame
  coordinates. `render` gives the text for a model's context. `hk solve teach -i`
  fills it: `/keep` after a one-shot run that worked, `/keep TASK` after guided
  steps.
