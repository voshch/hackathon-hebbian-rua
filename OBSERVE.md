# hk observe: the scene graph from the wrist camera

`hk observe` moves the arm through a few saved camera poses, takes a wrist-camera
frame at each, and builds a scene graph from them. The graph holds:

- the items on the tray or table, with their positions;
- the plates standing in the rack, with their slot and lean;
- which slots, baskets and caddy are free, and which lean a new plate needs in each slot;
- what the arm should move next.

Agents get the same graph by calling `observe()` from Python. yinasaurus's place
agent reads it with `--slots-from=teammate`.

One observe with three poses took 15 s in the simulator (6 Gemini calls, about
$0.04). With the five saved now, expect about 20 s and 10 calls (not measured yet). observe's own calls run at low thinking; at the
model's default thinking the same observe took 110 s.

## 1. Start a stack

Simulator, with plates standing in the rack:

```bash
hk up --scenario dish_rack_lean      # or: hk scenario dish_rack_lean (stack already up)
```

Real arm: name the wrist camera so its name ends in `wrist`. observe looks for a
camera with that name.

```bash
hk up --real --camera wrist=/dev/video0
```

Gemini needs `GEMINI_API_KEY` in `.env`.

## 2. Check the camera poses

```bash
hk observe poses
```

```text
over_tray: [0.0, -1.17, 0.29, 1.6, -1.522]
tray_left: [-1.0, -1.1, 0.1, 1.6, -1.52]
rack: [-0.714, -1.236, 0.131, 1.6, -1.52]
front: [0.3, -1.72, 0.24, 1.6, -1.52]
right: [0.8, -1.1, 0.1, 1.6, -1.52]
```

The poses live in `src/hackathon/observe_poses.toml` and are visited in file order.
Joints are radians: pan, shoulder lift, elbow, wrist flex, wrist roll.

| Pose | What it sees |
|---|---|
| `over_tray` | camera 0.26 m up over the middle of the tray, looking down, tilted 16° forward (8 cm higher than first saved, which saw a single bowl on the real arm) |
| `tray_left` | camera 0.29 m up looking down over the left of the tray: cutlery, cups, bowls, the deep bowl in front of the tray |
| `rack` | estimated from the real-arm screencast of 2026-11-29: the best view of the real rack came 22% of the way from `tray_left` to `front`. Check it on the arm and re-save it with `hk observe save rack` |
| `front` | arm leaned back, camera 0.30 m up looking forward and down: the far half of the tray and the rack's slots |
| `right` | camera 0.29 m up looking down to the right: the right of the tray, the caddy and, in the simulator, the rack |

To add or replace a pose, jog the arm to it (the web viewer, `hk solve -i`, or by
hand on the real arm), then:

```bash
hk observe save rack "high over the rack, sees both standing plates"
```

A pose is useful when:

- **For the rack:** the camera looks across the rack, so the slots run left to right
  in the frame. Looking down the rack's length hides each plate behind the one in
  front (73-80% overlap).
- **The yellow jaws** cover the bottom quarter of every frame. Keep what matters
  above them.
- **Items on the table** are placed best from straight above.
- **A plate standing behind another** needs a high view over the rack. From `front`
  it shows only as a sliver, and its lean comes out unknown. Pose
  `(0.9, -0.29, -0.84, 1.6, -1.57)` read both plates within 0.4° in the simulator.

## 3. Run it

When each frame is taken:

1. The arm moves to the pose, its fastest joint at 0.5 rad/s.
2. The arm's joints are read every 0.1 s until two readings in a row differ by less
   than 0.002 rad: the arm has stopped.
3. Frames are fetched until one was taken at least 0.2 s after the arm stopped.
   Cameras that do not report when a frame was taken get a 0.5 s pause instead,
   and the first frame fetched is thrown away.
4. Each pose logs `<pose>: frame N s after the move`.

On the real arm, tune these at the top of `src/hackathon/observe.py`: `SPEED`,
`STILL_RADIANS`, `AFTER_STILL_SECONDS`, `SETTLE_SECONDS`. If frames come out
blurred, lower `SPEED` or raise `AFTER_STILL_SECONDS`.


In a second terminal, start the live view first if you want it:

```bash
hk watch            # http://127.0.0.1:8790
```

Then:

```bash
hk observe
```

```text
  camera (front): plate standing in rack.slot_1, lean +14.2 deg (box fit 2.1 px)
observe 1 (11 s, 2 poses): dish at (0.209, 0.019, 0.008) yaw 0, fork at (0.270, 0.108, 0.008) yaw 95, ...
item dish_2 at (0.230, -0.173, 0.156) yaw 0 [camera]
in(dish_2, rack.slot_1)
leans_toward(dish_2, rack.slot_2 (+14 deg))
overhangs(dish_2, rack.slot_2 by 14 mm)
needs_lean(rack.slot_2, toward the next slot)
holds(rack.caddy, 0/6)
goal unmet: fork -> caddy, bowl_deep -> basket, dish -> slot, cup_handle -> basket
next move: ('fork', 'rack.caddy')
```

How to read it:

| Fact | Meaning |
|---|---|
| `in(x, place)` | where an item is: tray, a slot, a basket, the caddy, or table |
| `leans_toward(plate, slot (±deg))` | the plate's top tips toward that slot; + is toward higher slot numbers |
| `overhangs(plate, slot by mm)` | how far its top rim reaches over the neighbouring slot |
| `needs_lean(slot, direction)` | a plate set into that slot must lean that way, or it hits a neighbour |
| `blocked(slot, ...)` | plates lean into the slot from both sides; nothing fits |
| `blocked(item, reason)` | the arm cannot reach the item or its destination (`next_move` with a reach check) |
| `holds(place, n/cap)` | how full a place is |
| `goal unmet` | items not yet where they belong |
| `next move` | the item and place the graph picks next |

Each run saves to `data/agents/observe/<time>/`:

| File | What |
|---|---|
| `01_<pose>.jpg` | the wrist frame from each pose |
| `01_<pose>_fit.jpg` | that frame with each fitted plate drawn on it and the leans each slot needs |
| `01_graph.json` | the graph; `SceneGraph.from_json` loads it |
| `steps.jsonl`, `output.log` | what `hk watch` shows |

## 4. Use it from an agent

### In `hk solve` (the default agent)

The default agent, `simple`, has a `scene_graph` tool next to RUA's robot tools and
`reach`. Gemini calls it when it needs to know what is where. The tool runs one
observe and returns:

- the graph as text and as facts;
- the suggested next move.

The graph lives for the whole session, so `hk solve -i` remembers it from one
instruction to the next.

```bash
hk solve --task "Which rack slot can take another plate, and how must that plate lean?"
```

```text
scene_graph {}
finished: rack.slot_2 (as well as rack.slot_3 and rack.slot_4, all currently 0/1;
rack.slot_1 holds dish_2 1/1) can take another plate. rack.slot_2 requires the plate
to lean toward the next slot (rack.slot_3), matching the +16 deg lean of dish_2 in
rack.slot_1 ...
```

That run listed slot 4 as free even though a plate stands there: the camera could
not fit that hidden plate, and the graph dropped it. Fixed since: an unfitted plate
now stays in its slot with its lean unknown.

### In your own agent

Make the graph once and call `observe()` at every step. The graph remembers:

- items keep their id and failed attempts from look to look;
- items the arm put in the rack stay where it put them;
- standing plates are fitted again every look.

```python
from hackathon.agent import Agent
from hackathon.observe import observe
from hackathon.scene_graph import SceneGraph, dish_rack_places


class MyAgent(Agent):
    async def solve(self, task: str) -> None:
        graph = SceneGraph(
            dish_rack_places(self.context.scenario)
        )  # SceneGraph([]) on the real rack
        for step in range(1, 10):
            await observe(
                self.context, graph, step, plate=(0.140, 0.008)
            )  # plate=None on the real rack
            move = graph.next_move()
            if move is None:
                return
            item, place = move
            ...  # pick item, put it in place
            graph.placed(
                item.id, place, upright=item.kind == "dish"
            )  # or graph.failed(item.id)
```

`observe()` returns the arm home at the end. Pass `home=` to use your own recovery.
`rack_ducanh` is the full example: it adds reach checks, picks and retries.

The place agent reads the latest saved graph:

```bash
hk observe
uv run python -m hackathon.agents.place.run --scenario dish_rack --slots-from=teammate --pick-from=stub
```

For now `place.run` only prints the slots and the held item it was handed; it does
not move the arm yet.

Slot ids are those of their truth stub (`upper_slot_0..3`, `caddy`, `bay_near`,
`bay_far`, `grid_center`). A slot is `occupied` when the graph would not put a plate
there.

## 5. On the real rack

The real rack is the white wire one: six loops, five slots, caddy at the loop 1 end.
When the graph has no slots yet, observe finds the rack itself, from all frames
together:

1. Gemini names the loops each frame shows, numbered from the caddy end, with where
   their two legs meet the table.
2. Every loop's centre, from any frame, goes into one straight-line fit.
3. The fit gives where loop 1 stands, the direction the slots run, and the pitch.
4. The same question asks for the corners of the caddy's top opening and of the
   grey mat that each frame shows. The caddy goes where its corners were seen,
   at `CADDY_RIM_Z` (0.10 m, measure it) above the table, rather than where the rack
   model assumes. The mat becomes the box around its seen corners, and from then
   on only sightings on the mat count.

A frame that shows only part of the rack still counts. In the real-arm screencast of
2026-11-29, one frame showed loops 4–6 and another loops 2–4, and no single frame
showed both ends.

```text
  rack from <n> loop sightings (<pose> <k>, ...): loop 1 at (<x>, <y>), slots along <heading> deg (used <snapped>), pitch <N> mm (calibrated 29), loops off the line by <M> mm
```

(This is the line's form; the fit has not run on the real arm yet.) A large "off the
line" means frames disagree about the loop numbers or positions.

- **Poses on your table:** the poses were chosen in the simulator, where the rack
  stands to the right. On the real table in that screencast, the rack sits ahead of
  the arm, and from `front` it is hidden behind the jaws. Jog the arm until the rack
  is in the upper part of the wrist view, then `hk observe save front`.

- **Rack direction:** the rack is snapped to the nearest robot axis, because places
  are axis-aligned boxes. Set the rack down square to the robot, with its slots
  running left to right as the robot sees them.
- **Sizes:** they come from phone photos and may be 15% off. Measure the loop pitch,
  the loop height and the plate diameter and thickness with a ruler, and set
  `PITCH`, `LOOP_HEIGHT` and `PLATE` at the top of `src/hackathon/real_rack.py`.
  The pitch observe prints is a cross-check.
- **Camera mount:** camera positions come from the SO-101 model's joints and its
  wrist camera mount. If items land a few centimetres off on the real arm, check the
  joint zeroes and the mount first.

## 6. When something goes wrong

| Message | What to do |
|---|---|
| `cannot reach the <pose> pose` | The pose is out of reach or at a joint limit. Re-save it with `hk observe save`. |
| `no wrist camera, the station has [...]` | Start the stack with a camera whose name ends in `wrist`. |
| `rack: fewer than two loops seen in all frames` | The frames together show fewer than two numbered loops. Add or re-save a pose that sees the rack above the jaws. |
| `lean unknown (box fit N px)` | The plate is mostly hidden, often behind another plate. Its slot still counts as taken. Add a higher rack pose. |
| Nothing found, extra Gemini calls | Check `hk status`: the stack may be on another scenario, such as `blocks`. |
| `Gemini: 504` | The model timed out; the call is retried twice. Run again. |
| `missing(item, not seen since look N)` | The camera saw it before but not in the latest look: it was moved, taken or hidden. `next_move` skips it; a later sighting near the same place brings it back. |
| `<dish>: not seen in its slot any more, dropped` | A plate the graph had in a slot was not there in a look that saw that slot. If it lies elsewhere, the next look adds it again. |
