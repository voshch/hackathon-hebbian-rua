# Place-stage contract

Place only. Slot recognition and picking are out of scope here. Place skills take a **held item** and a **slot pose**, move the arm, release, and return a **PlaceResult**.

Package: `hackathon.agents.place`  
Types: `hackathon.agents.place.types`

---

## What place needs from the **slot** teammate

Hand over a `SlotPose` (or anything your adapter can map into one).

| Field | Required? | Meaning |
| --- | --- | --- |
| `slot_id` | **required** | Stable id, e.g. `upper_slot_0`, `caddy`, `grid_center` |
| `accepts` | **required** | Item kinds allowed in this destination (`plate`, `fork`, …) |
| `x`, `y`, `z` | **required** | World position of the destination frame (metres). For a plate slot: centre of the gap at resting height. For the caddy: centre of the cup opening. For the wire grid: centre of the spot. |
| `yaw` | **required** | World yaw of the destination frame, degrees about +Z. Use `0` if the slot has no preferred heading. |
| `occupied` | **required** | `true` if something is already in this destination |

**Optional from slot teammate:** none for v1. Extra metadata can go in `PlaceRequest.extras` later if we need it.

Place does **not** call Gemini for slots. In sim, `--slots-from=truth` reads the scenario file. Switch to `--slots-from=teammate` when your module is ready (one adapter function).

---

## What place needs from the **pick** teammate

Hand over a `HeldItem` after the grasp has closed and the item is still in the jaws.

| Field | Required? | Meaning |
| --- | --- | --- |
| `item_id` | **required** | Stable id for this object instance |
| `kind` | **required** | `plate` / `bowl` / `cup` / `mug` / cutlery kinds |
| `grasp_type` | **required** | How it was grasped: `rim_pinch`, `under_edge`, `handle_top_down`, `handle_side`, … |
| `tool_at_grasp` | **required** | Tool pose `(x, y, z, yaw)` in world **at the moment of grasp** |
| `item_in_tool` | **required** | Item origin relative to the tool frame while held `(x, y, z, yaw)`. Place computes `tool_target ≈ slot ⊖ item_in_tool`. |
| `rim_side_degrees` | **required for rim grasps** | Outward rim direction used for the pinch (degrees). For handle grasps send `0` or omit (default `90`). |
| `up_axis` | **required** | Item-frame up when the item is right-way-up, default `(0, 0, 1)` |
| `release_mode` | optional | Cutlery only: `flat_drop` (default) or `handle_first` |
| `inverted` | optional | Grid spots only; stub for now, default `false` |
| `confidence` | optional | `0..1`, default `1` |

Place does **not** re-pick and does **not** change pick / reach-limit code. In sim, `--pick-from=stub` attaches the item at a known offset (or runs one existing pinch) so place can be tested alone. Switch to `--pick-from=teammate` via one adapter function.

---

## What place returns: `PlaceResult`

| Field | Always set? | Meaning |
| --- | --- | --- |
| `ok` | yes | Whether the destination check passed |
| `reason` | yes | `ok`, `reach`, `effort_limit`, `dropped`, `not_in_slot`, `not_in_caddy`, `not_in_spot`, `not_upright`, `occupied`, `wrong_kind`, `precondition`, `timeout`, `unknown` |
| `final_item_pose` | when known | Item pose after the attempt |
| `seconds` | yes | Wall time for the skill |
| `detail` | often | Short human note |
| `slot_id` / `item_id` | when known | Echo of the request |

---

## Skills (place side)

| Skill | Kinds | Destination |
| --- | --- | --- |
| `insert_upright_in_slot` | `plate` | Vertical upper rack slots |
| `drop_in_caddy` | fork, spoon, teaspoon, knife, chopstick | Utensil caddy |
| `set_in_central_spot` | plate, bowl, cup, mug | Wire-grid central spot |

Each skill: precondition check → reach check → execute → verify → `PlaceResult`.

---

## Flags (runners)

- `--slots-from=truth|teammate`
- `--pick-from=stub|teammate`

Teammate wiring is two adapter functions; see README after the stubs land.
