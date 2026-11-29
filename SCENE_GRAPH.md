# Scene graph: what was built and how it works

The robot keeps a scene graph of the dish-rack task, built from its wrist camera:

- what is on the tray or table, and where;
- which rack slot, basket or caddy each thing is in;
- how each standing plate leans, and so which lean a new plate needs in each slot;
- what is still out of place, and what to move next.

The default agent (`hk solve`, also `-i`) can ask for this graph. `rack_ducanh` uses
it to rack items by itself. The place agent takes its destination slots from it.

For a step-by-step guide to running it, see [OBSERVE.md](OBSERVE.md).

## What was built

| Piece | File | What it does |
|---|---|---|
| Scene graph | `src/hackathon/scene_graph.py` | Items and places, relations computed from geometry, goal, next move with reach checks, memory across looks, plate lean |
| Plate lean from a camera | `src/hackathon/lean.py` | Finds a standing plate's slot and lean from its box in any camera with a known pose |
| Wrist-camera pose | `src/hackathon/camera.py` (`Camera.on_arm`) | Where the wrist camera is, from the arm's measured joints (SO-101 model) |
| Observe | `src/hackathon/observe.py`, `observe_poses.toml` | Visits the saved camera poses, asks Gemini about each frame, merges the answers into the graph |
| `hk observe` | `src/hackathon/agents/observe/` | One observe from the command line; `save NAME` stores the arm's current pose |
| Default agent tool | `src/hackathon/agents/simple/agent.py` | A `scene_graph` tool for Gemini, and a `/scene` command for `hk solve -i` |
| Racking agent | `src/hackathon/agents/rack_ducanh/` | Observe and choose with the graph, then pick and place through the `teach` agent, keeping what worked (from the racker branch); `watch` keeps rescanning, `scripted` uses the old motions (simulator) |
| Real rack | `src/hackathon/real_rack.py` | The white wire rack and wooden plates, measured from photos; finding the rack in camera frames |
| Place agent slots | `src/hackathon/agents/place/adapters.py` | `--slots-from=teammate` reads the latest observed graph |
| Ground-truth graph | `hk graph` | The same graph built from the simulator's own state, for comparison |
| Live view | `hk watch` (`src/hackathon/watch.py`) | Web page showing the newest run's frames, steps, graph and output |
| Simulator gripper | `src/hackathon/sim/scene.py` (`GRIPPER_OFFSET`) | A closed gripper brings the jaw tips together. Before, they stayed 14.8 mm apart, so a 12 mm handle slipped |
| Scenarios | `scenarios/dish_rack_reach`, `scenarios/dish_rack_lean` | Cutlery moved within reach; two thin plates standing in the rack, leaning |

## Architecture

```mermaid
flowchart LR
  poses["observe_poses.toml<br/>saved camera poses"] --> observe
  subgraph observe["observe()"]
    move["move to a pose"] --> frame["wrist frame +<br/>measured joints"]
    frame --> cam["Camera.on_arm<br/>(forward kinematics)"]
    frame --> gem["Gemini, low thinking,<br/>while the arm moves on"]
    gem --> items["items: points →<br/>table positions"]
    gem --> plates["plates: boxes →<br/>slot + lean (lean.fit)"]
    gem --> rack["real rack: loop ends →<br/>rack position"]
    cam --> items & plates & rack
  end
  items & plates & rack --> merge["merge: one sighting per item,<br/>best fit per slot"]
  merge --> graph[("SceneGraph<br/>items · places · memory")]
  graph --> facts["relations, unmet goal,<br/>next_move()"]
  facts --> simple["simple agent:<br/>scene_graph tool, /scene"]
  facts --> racker["rack_ducanh:<br/>pick and place loop"]
  graph --> place["place agent:<br/>slots_from_teammate"]
  graph --> watch["hk observe / hk watch:<br/>record files, live page"]
  racker -- "picked / placed / failed" --> graph
```

### The graph

- **Places** are axis-aligned boxes. Each has a group (tray, slot, basket, caddy), a
  capacity, and for slots the wire height. The simulator's come from the scenario
  (`dish_rack_places`); the real rack's from `real_rack.places()`.
- **Items** have a kind, a variant and a position. A standing plate also has the
  direction of its top edge. Kinds: dish, bowl (shallow or deep), cup (with handle or
  without), fork, spoon, knife, chopstick. `kind_of()` maps names such as "mug" or
  "teaspoon" to a kind and variant.
- **Relations are computed** from that geometry each time they are asked for:
  - `in`, `is upright`, `on_top_of`, `holds n/cap`;
  - for standing plates: `leans_toward`, `overhangs`, `clashes_with`;
  - for slots: `needs_lean`, or `blocked` when plates lean in from both sides;
  - for items: `blocked` with the reason, when the arm cannot reach them.
- **The goal** is a table of destinations: dish → slot, bowl and cup → basket,
  cutlery → caddy. Dishes must stand upright.
- **`next_move(reach)`** picks one unmet item and a free destination, in this order:
  cutlery, bowls, dishes, cups. It skips items covered by something, items that failed
  twice, and items or places the reach check rules out. A slot is free only when it
  is empty and its neighbours leave room for a plate.

### Memory across looks

`graph.observe(sightings)` merges one look into what the graph already knows:

- A sighting of the same kind and variant within 5 cm of a known item counts as that
  item. It keeps the item's id and failed attempts.
- A sighting of a kind that matches nothing nearby takes over an item of that kind
  the look did not see, wherever it is: the item was moved, for instance dropped by
  a failed pick. It keeps its id and failed attempts, so a dropped fork is not
  retried without limit. Items the arm placed are never taken over this way, and a
  standing plate is never matched with a lying one.
- Anything else becomes a new item. Items not seen in a look stay in the graph as
  `missing` ("not seen since look N"). `next_move` skips them, so the arm is not
  sent to an empty spot. A failed pick or place makes its item `missing` until a
  look finds it again.
- Sightings on a slot, basket or caddy are dropped. From these views the camera
  cannot tell what height they sit at, so the graph's memory decides what is in the
  rack.
- Standing plates are the exception: they are fitted again on every look.
- The arm's own results update the graph: `picked`, `placed` and `failed`. After
  two failures an item is skipped.
- A standing dish that a look should have seen in its slot and did not is dropped.
  That covers a plate the arm reported as placed that is not there, and one that
  fell. If it lies somewhere else, the next look adds it again.

### Perception

- **Camera pose:** each frame's camera pose is computed from the joints the arm
  reports, through the SO-101 model's wrist camera mount. Image points become table
  positions by intersecting their ray with a plane at the item's typical height
  (handle top for cutlery, rim height for plates, bowls and cups). Cutlery direction
  comes from projecting two points along it, which handles a tilted camera.
- **Taking a frame:** the arm moves at up to 0.5 rad/s, waits until its joints stop
  changing, and uses a frame the camera took at least 0.2 s after that (cameras
  without capture times: a 0.5 s pause).
- **Concurrency:** each frame goes to Gemini as soon as it is taken, so the answers
  arrive while the arm moves to the next pose and back home. Questions are asked at
  low thinking.
  - At the model's default thinking, one observe took 110 s; at low thinking, 10–12 s.
  - Stopping an observe (Ctrl-C) cancels its Gemini calls and its move home.
- **Duplicates:** two frames can see the same item, and can name the same plate
  differently. Sightings within 3 cm of each other are one item, and the one seen
  most from above is kept.
- **Only the mat's items:** the prompt asks only for what lies on the grey mat or
  tray, and leaves out the bare table around it (cans, bottles, boxes, cables), the
  rack, the caddy and what is in them. Once the mat has been seen, a sighting off it
  is dropped as well.
- **Plates only in the rack:** a frame is asked about standing plates only when a
  slot is in view. A plate's box must lie where the rack shows in that frame.

### Plate lean

- **The fit:** a standing plate is modelled as a disc whose bottom rim sits in a
  slot and whose plane tips along the rack. For every slot and lean angle, the disc
  is projected through the camera, and its outline is compared with the plate's box
  from Gemini. The best match gives the slot and a signed lean: + tips the top toward
  higher slot numbers.
- **Constraints on the fit:**
  - The box edge nearest the camera may be hidden by a wire or another plate; the
    far edge must match.
  - A leaning plate rests on the top of the wire it leans toward. That fixes where
    its foot is.
  - A plate running out of the frame is compared with the frame-cut outline.
- **Rejected fits:** when the box matches no pose (more than 20 px off; usually a
  plate hidden behind another), the plate stays upright in its slot with lean
  unknown, so the slot still counts as taken.
- **What it tells the next plate:** a plate leaning into a neighbour slot sets the
  direction a plate placed there must lean (`needs_lean`). Plates leaning in from
  both sides block the slot.

### The real rack

- **Shape:** a white wire frame with six upright loops, so five slots, and the
  cutlery caddy on the loop 1 end.
- **Sizes:** in `real_rack.py`, taken from the phone photos in `data/real_imgs`.
  - Loop pitch: 29 mm.
  - Loop height: 80 mm.
  - Plates: 128 mm across, 15 mm thick.
  - The ratios between these are measured; the absolute scale rests on one can and
    may be 15% off.
- **Finding the rack:** on the real arm, the first observe asks Gemini which loops
  each frame shows and where they stand. Every loop's centre on the table, from all
  frames, goes into one straight-line fit: loop 1's position, the slot direction
  (snapped to the nearest robot axis) and the pitch. The pitch is printed next to
  the calibrated one, with how far the loops sit off the fitted line.
- **Photos:** `python -m hackathon.real_rack <photos>` builds the graph from phone
  photos, which have no camera model. The rack's own loops serve as the ruler there.

### Racking with teach (`rack_ducanh`)

The idea comes from the racker branch: the scene graph decides, and the teach agent
acts and learns. Each step:

1. **Look:** observe updates the graph.
2. **Choose:** `next_move` picks the item and its destination: which slot, and the
   lean a plate needs there.
3. **Pick:** teach gets the graph's facts as context (where the item is), then
   "pick up the <item>". The
   pick counts only if, when the gripper closes fully, RUA reports the jaws stopped
   on something. The opening alone cannot tell: in a live sim run Gemini said it
   had picked the fork with the gripper at 0.09 while the fork stayed on the tray,
   and a release leaves the gripper at 0.4 with nothing in it.
4. **Place:** "put the <item> in the utensil caddy and release it", "put the
   <item> in the dish rack", or "put the <item> in the drying spot". Each names a
   destination in the knowledge base (`kb/objects/utensil_caddy.json`,
   `dish_rack.json`, `drying_spot.json`), so teach's general place takes it: locate
   over the destination's opening, down until contact, open, up. On the real rack,
   bowls and cups go to the drying spot beside the rack's robot side
   (`real_rack.DRYING`). One fixed wording per destination type, so a kept place
   is reused for the next item of that kind. The context says the item is already
   held (in the first live run Gemini went back to pick it up again), and for the
   caddy it gives a release that reaches it: lift to 130 mm, tilt the jaws 15°
   forward, carry above the caddy, lower to 110 mm, open. Straight down above the
   caddy is out of reach.
5. **Learn:** a pick or place that worked and was new is kept (`/keep`); one that
   failed is dropped (`/drop`) and counts as a failed attempt in the graph.

```bash
hk solve rack_ducanh          # rack until nothing is left
hk solve rack_ducanh watch    # keep looking every 10 s, like racker's idle state
hk solve rack_ducanh steps=1  # one step, then stop
```

## How it fits into `hk solve`

The harness is upstream's: each line goes through the skills router (learned cache,
skills, reach), then the agent.

None of these phrasings matches a skill, so they reach the agent:

- "look at the scene"
- "observe the table"
- "what is on the table"
- "which slot is free"
- "look over the rack"
- "put the fork in the caddy"

In the default agent:

- **`scene_graph` tool:** Gemini calls it when it needs to know what is where. It
  runs one observe and returns the graph, its facts and the next move.
- **`/scene` (or `/observe`):** typed in `hk solve -i`, it looks and prints the graph
  without a Gemini turn. The result is left in the conversation, so the next line can
  use it.
- **Memory:** one graph lives for the whole session, so `-i` remembers between lines.

A three-line `hk solve -i` session on the simulator took 30 s and $0.09:

```text
> /scene
  camera (front): plate standing in rack.slot_1, lean +15.8 deg (box fit 1.4 px)
  camera (front): plate standing in rack.slot_4, lean unknown (box fit 151.1 px)
holds(rack.slot_1, 1/1) ... holds(rack.slot_4, 1/1)
next move: {'item': 'fork at (0.273, 0.103, 0.008) yaw 87', 'place': 'rack.caddy'}
> Without looking again, which item should the arm move first, and where to? Do not move the arm.
finished: ... the arm should move the fork (at 0.273, 0.103, 0.008 m, yaw 87°) from the tray to rack.caddy first.
> Use scene_graph once and tell me how many plates stand in the rack. Do not pick anything up.
scene_graph {}
finished: There are 2 plates standing in the rack: dish_2 in rack.slot_1 and dish_3 in rack.slot_4.
```

## Measured results (simulator)

| What | Result |
|---|---|
| Plate lean, exact boxes (segmentation): top camera, high rack view, `front` pose | within 1.5° of truth, right slot |
| Plate lean, Gemini boxes, high rack view | 16–19° against a true 18.3°; slot and needed leans right every time |
| Plate lean, Gemini boxes, `front` pose | +10 to +16° against +18° over five runs; the plate hidden behind it comes out "lean unknown" |
| Tray items, earlier three-view top-down survey | all 11 found, within 5 mm; cutlery direction within 6° |
| Tray items, the three saved poses | all 11 found; 8 within 5 mm, the fork 9.5 mm, the mug and lunchbox 19 mm (seen only from the side) |
| One observe, three poses | 15 s, 6 Gemini calls, about $0.04 |

Viewpoint matters more than distance. Looking across the rack, with the slots running
left to right in the frame, reads leans about 4 px per degree from any height, and
neighbouring plates overlap 17–19%. Looking along the rack, neighbours overlap 73–80%
and the lean barely shows.

## Limits and open work

- **Real arm:** not run on the real arm yet. Needs:
  - ruler measurements of pitch, loop height and plate size;
  - the rack set down square to the robot;
  - a check that the wrist camera mount and joint zeroes match the SO-101 model.
- **Hidden plates:** a plate standing behind another cannot be read from `front`. A
  higher rack pose fixes it; one that read both plates within 0.4°:
  `hk observe save rack` at (0.9, −0.29, −0.84, 1.6, −1.57).
- **Default agent's own moves:** when Gemini moves things with RUA's tools, the graph
  learns the result at its next `scene_graph` call: a moved item shows as `missing`
  from its old place.
- **`rack_ducanh` with teach:** not run live yet (the stack's lease was in use).
  Each move gives teach a fixed instruction per destination ("pick up the fork",
  "put the fork in the utensil caddy and release it"). The graph's positions and the
  needed lean go along as context. What worked and was new is kept with `/keep`.
  The scripted plate and bowl motions (`scripted`, from `dish_shiny`) still trip in
  the simulator.
- **Caddy and baskets unchecked:** items the arm drops in the caddy or a basket are
  believed. The camera does not look inside them; only standing plates are
  rechecked each look.
- **Labels:** Gemini still confuses shallow and deep bowls, and sometimes calls the
  mug a plain cup. Seen from above, the two simulator bowls are the same size.
- **Cups:** they have no destination on the real rack, which has no basket.
- **Gripper offset:** `GRIPPER_OFFSET` changes how tightly every sim grasp closes,
  including recorded sim demos.
