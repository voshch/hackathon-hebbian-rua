"""Look from the saved camera poses and build the scene graph.

`hk observe` runs it on its own; an agent run by `hk solve` calls `observe()` for
each look. The arm visits the poses in observe_poses.toml in order. At each one the
wrist camera's pose comes from the measured joints (`Camera.on_arm`), and the frame
goes to Gemini at once, so answers arrive while the arm moves on and goes home:

- items lying on the tray, mat or table: a point each, projected onto the table;
- plates standing in the rack: a box each, fitted for slot and lean (`hackathon.lean`);
- on the real rack, when the graph has no slots yet: which loops each frame sees
  and where they stand; all frames together place the rack
  (`hackathon.real_rack.places`) and measure its pitch.

Sightings from several frames are merged (one per item, the one seen most from
above; one fit per slot, the best one), then matched into the graph, which keeps
what it knew before. A standing dish this look should have seen in its slot and did
not is dropped. Frames, fits and the graph are written to the record.
"""

import asyncio
import io
import json
import math
import time
import tomllib
from collections.abc import Awaitable, Callable
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
from google.genai import types
from PIL import Image
from pydantic import BaseModel

from hackathon import real_rack
from hackathon.camera import Camera
from hackathon.lean import Standing, annotate, ask_quickly, standing_plates
from hackathon.rehearse import ARM
from hackathon.scene_graph import (
    CUTLERY,
    MATCH_METERS,
    Item,
    Place,
    SceneGraph,
    kind_of,
)
from hackathon.sim.assets import so101_directory

POSES = Path(__file__).with_name("observe_poses.toml")
# Taking a frame on the real arm: move gently, wait until the joints stop moving,
# then use a frame the camera took after that. Tune these on the arm.
SPEED = 0.5  # rad/s, the fastest joint during a move to a pose
STILL_RADIANS = 0.002  # joints moving less than this between two reads are still
STILL_POLL_SECONDS = 0.1
STILL_TIMEOUT_SECONDS = 3.0
AFTER_STILL_SECONDS = 0.2  # the frame must be taken at least this long after
FRAME_TIMEOUT_SECONDS = 2.0
SETTLE_SECONDS = 0.5  # cameras that do not stamp frames: wait this long instead
SAME_SPOT_METERS = 0.03
ON_TABLE_Z = 0.008
# Heights Gemini's points are projected at: handle top, plate rim, bowl rim, cup rim.
PLANE_Z = {"plate": 0.02, "dish": 0.02, "bowl": 0.04, "cup": 0.06, "other": 0.04}
HANDLE_Z = 0.013
RACK_MARGIN = 0.01  # sightings this close to a slot, basket or caddy belong to the rack
FRAME_Z = 0.005  # the real rack's wire frame on the table
# The jaws cover the bottom of a frame: about 25% in the simulator, 40% on the arm.
JAWS_FRACTION = 0.4
MAT_MARGIN = 0.03  # sightings this far off the seen mat still count (rims overhang)
RACK_BOX_MARGIN = 0.15  # a plate box may lie this far (of the rack's size) outside it
# A plate fit worse than this (pixels of box mismatch) keeps its slot but not its lean.
MAX_FIT_PX = 20.0

PROMPT = """\
The image is from a camera on a robot's wrist. Dishes and cutlery are set out on a
grey mat (or a tray) next to a dish rack and a black cutlery caddy. The robot
gripper in the foreground (yellow or white) is not an item.
List only the items lying on the mat or tray. Leave out everything else: things on
the bare table around it (cans, bottles, boxes, cables, electronics), the rack, the
caddy, and anything standing in the rack or the caddy.
label: exactly one of plate, shallow bowl, deep bowl, cup with handle,
cup without handle, fork, spoon, teaspoon, knife, chopstick.
point: [y, x] from 0 to 1000, the center for plates, bowls and cups, the middle of
the handle for cutlery.
head_degrees: for cutlery, the direction the head points in the image, 0 is the
right edge, 90 the top edge, from -180 to 180; 0 for everything else."""

LOCATE = """\
The image may show parts of: a grey mat (or tray) with dishes and cutlery on it, a
white wire plate rack (a frame on the table with six upright wire loops), and a
black cutlery caddy (a narrow box with compartments) at one end of the rack.
Points are [y, x] normalized 0-1000.
loops: number the rack's loops 1 to 6 from the caddy end, counting loops that are
out of the image or hidden. For every loop you can see both legs of, give its
number and the two points where its legs meet the frame on the table. Leave out a
loop whose number you cannot tell.
caddy: the corners of the caddy's top opening that you can see.
mat: the corners of the grey mat (or tray) that you can see.
Leave a list empty for anything not in the image."""


class Seen(BaseModel):
    label: str
    point: list[float]
    head_degrees: float


class Look(BaseModel):
    objects: list[Seen]


class LoopFeet(BaseModel):
    number: int
    feet: list[list[float]]


class Loops(BaseModel):
    loops: list[LoopFeet]
    caddy: list[list[float]] = []
    mat: list[list[float]] = []


def latest_graph() -> SceneGraph:
    """The newest scene graph an observe saved (data/agents/<agent>/<run>/NN_graph.json)."""
    from hackathon.settings import data_directory

    saved = sorted(
        (data_directory() / "agents").glob("*/*/*_graph.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not saved:
        raise RuntimeError("no scene graph saved yet: run `hk observe` first")
    return SceneGraph.from_json(saved[-1].read_text())


def load_poses() -> list[tuple[str, list[float]]]:
    """(name, joints) of each saved camera pose, in the order they are visited."""
    poses = tomllib.loads(POSES.read_text()).get("pose", [])
    return [(pose["name"], list(pose["joints"])) for pose in poses]


def save_pose(name: str, joints: list[float], note: str = "") -> None:
    """Add a pose, or replace the one of that name, keeping the file's header."""
    text = POSES.read_text()
    header = text[: text.find("[[pose]]")] if "[[pose]]" in text else text
    poses = tomllib.loads(text).get("pose", [])
    entry = {"name": name, "note": note, "joints": [round(v, 4) for v in joints]}
    poses = [entry if pose["name"] == name else pose for pose in poses]
    if entry not in poses:
        poses.append(entry)
    body = "".join(
        f'\n[[pose]]\nname = "{pose["name"]}"\nnote = "{pose.get("note", "")}"\n'
        f"joints = {json.dumps(pose['joints'])}\n"
        for pose in poses
    )
    POSES.write_text(header.rstrip() + "\n" + body)


@cache
def arm_model() -> mujoco.MjModel:
    """The SO-101 model, for the wrist camera's forward kinematics."""
    return mujoco.MjModel.from_xml_path(str(so101_directory() / "so101.xml"))


async def still_frame(station: object, wrist: str) -> tuple[list[float], bytes, float]:
    """(joints, frame, seconds waited) once the arm has stopped: the joints read the
    same twice in a row, then a frame the camera took after that. Frames without a
    capture time get a fixed wait and the first one fetched is skipped (it may be
    buffered from during the move)."""
    started = time.monotonic()
    arm = station.arm(ARM)  # type: ignore[attr-defined]
    before = list((await arm.state()).measured_joints[:5])
    while time.monotonic() - started < STILL_TIMEOUT_SECONDS:
        await asyncio.sleep(STILL_POLL_SECONDS)
        now = list((await arm.state()).measured_joints[:5])
        if max(abs(a - b) for a, b in zip(now, before, strict=True)) < STILL_RADIANS:
            break
        before = now
    still_ns = time.time_ns()
    deadline = time.monotonic() + FRAME_TIMEOUT_SECONDS
    frame = await station.camera_jpeg(wrist)  # type: ignore[attr-defined]
    if getattr(frame, "captured_at_unix_ns", None) is None:
        await asyncio.sleep(SETTLE_SECONDS)
        frame = await station.camera_jpeg(wrist)  # type: ignore[attr-defined]
    else:
        wanted = still_ns + int(AFTER_STILL_SECONDS * 1e9)
        while frame.captured_at_unix_ns < wanted and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            frame = await station.camera_jpeg(wrist)  # type: ignore[attr-defined]
    return before, frame.jpeg, time.monotonic() - started


async def wrist_camera(station: object) -> str:
    names = await station.camera_names()  # type: ignore[attr-defined]
    wrist = [name for name in names if name.endswith("wrist")]
    if not wrist:
        raise RuntimeError(f"no wrist camera, the station has {names}")
    return wrist[0]


async def observe(
    context: object,
    graph: SceneGraph,
    step: int = 1,
    plate: tuple[float, float] | None = None,
    home: Callable[[], Awaitable[None]] | None = None,
) -> list[str]:
    """Visit the saved poses, merge what the frames show into graph, go home.
    plate: (diameter, thickness) of plates standing in the rack, the real rack's
    when None. home: how to get home, a plain rehome when None. Returns the frame
    names written to the record."""
    started = time.monotonic()
    station, gemini, record = context.station, context.gemini, context.record  # type: ignore[attr-defined]
    hand = context.lease.arm(ARM)  # type: ignore[attr-defined]
    wrist = await wrist_camera(station)
    plate = plate or real_rack.PLATE
    frames: list[tuple[str, bytes, Camera]] = []
    # Background work (Gemini calls, the move home) is cancelled with this call:
    # in `hk solve -i`, Ctrl-C stops a line but the session's loop goes on.
    pending: list[asyncio.Task] = []
    try:
        for name, joints in load_poses():
            moved = await hand.move_to_joints(joints, max_joint_speed=SPEED)
            if not moved.completed:
                raise RuntimeError(f"cannot reach the {name} pose: {moved.detail}")
            joints_now, jpeg, waited = await still_frame(station, wrist)
            print(f"  {name}: frame {waited:.1f} s after the move", flush=True)
            camera = Camera.on_arm(arm_model(), joints_now)
            (record / f"{step:02d}_{name}.jpg").write_bytes(jpeg)
            frames.append((name, jpeg, camera))
            pending.append(asyncio.create_task(_items(gemini, jpeg, camera)))
        going_home = asyncio.create_task(home() if home else _rehome(hand))
        pending.append(going_home)
        if not graph.slots():
            await _place_rack(gemini, graph, frames)
        fits = await asyncio.gather(
            *(
                _plates_in_rack(gemini, jpeg, cam, graph, plate)
                for _, jpeg, cam in frames
            )
        )
        sightings = [
            pair for found in await asyncio.gather(*pending[:-1]) for pair in found
        ]
        await going_home
    except BaseException:
        for task in pending:
            task.cancel()
        raise

    best: dict[str, tuple[Item, Standing, int]] = {}
    for index, found in enumerate(fits):
        for item, fitted in found:
            slot = fitted.slot.name
            if slot not in best or fitted.error < best[slot][1].error:
                best[slot] = (item, fitted, index)
    for index, (name, jpeg, camera) in enumerate(frames):
        mine = [(i, f) for i, f, at in best.values() if at == index]
        if mine:
            (record / f"{step:02d}_{name}_fit.jpg").write_bytes(
                annotate(jpeg, camera, graph, mine, *plate)
            )
    for item, fitted, index in best.values():
        lean = f"lean {fitted.lean:+.1f} deg"
        if fitted.error > MAX_FIT_PX:  # the box fits no pose: likely half hidden
            unsure(item, fitted.slot, plate[0])
            lean = "lean unknown"
        print(
            f"  camera ({frames[index][0]}): plate standing in {fitted.slot.name},"
            f" {lean} (box fit {fitted.error:.1f} px)",
            flush=True,
        )
    seen = [
        item
        for item in unique(sightings)
        if not _in_rack(graph, item) and _on_mat(graph, item)
    ]
    graph.observe(seen + [item for item, _, _ in best.values()])
    for gone in not_in_view_slots(graph, frames, plate[0]):
        print(f"  {gone}: not seen in its slot any more, dropped", flush=True)
    (record / f"{step:02d}_graph.json").write_text(graph.to_json())
    print(
        f"observe {step} ({time.monotonic() - started:.0f} s, {len(frames)} poses): "
        + (", ".join(str(item) for item in seen) or "nothing on the table"),
        flush=True,
    )
    return [f"{step:02d}_{name}.jpg" for name, _, _ in frames]


def not_in_view_slots(
    graph: SceneGraph, frames: list[tuple[str, bytes, Camera]], diameter: float
) -> list[str]:
    """Drop standing dishes this look should have seen and did not: a slot in view
    with no plate fitted in it. That catches a plate the arm reported as placed but
    that is not there, and one that fell; a sighting elsewhere brings it back."""
    in_view = [
        place
        for place in graph.slots()
        if any(_sees(camera, jpeg, place, diameter) for _, jpeg, camera in frames)
    ]
    gone = [
        item.id
        for item in graph.items.values()
        if item.kind == "dish"
        and item.seen != graph.look
        and graph.place_of(item) in in_view
    ]
    for item_id in gone:
        del graph.items[item_id]
    return gone


async def _plates_in_rack(
    gemini: object,
    jpeg: bytes,
    camera: Camera,
    graph: SceneGraph,
    plate: tuple[float, float],
) -> list[tuple[Item, Standing]]:
    """Standing plates in one frame, asked only when a slot is in view, and kept only
    when the box's centre lies where the rack shows in the frame: a frame of the
    tray can make Gemini box a plate lying there as one standing in a rack."""
    if not any(_sees(camera, jpeg, slot, plate[0]) for slot in graph.slots()):
        return []
    size = Image.open(io.BytesIO(jpeg)).size
    corners = np.array(
        [
            [slot.x + dx, slot.y + dy, slot.z_lo + 0.01 + dz]
            for slot in graph.slots()
            for dx in (-slot.size_x / 2, slot.size_x / 2)
            for dy in (-slot.size_y / 2, slot.size_y / 2)
            for dz in (0.0, plate[0])
        ]
    )
    pixels = camera.pixels(corners, size)
    (u0, v0), (u1, v1) = pixels.min(axis=0), pixels.max(axis=0)
    margin_u, margin_v = RACK_BOX_MARGIN * (u1 - u0), RACK_BOX_MARGIN * (v1 - v0)
    found = await standing_plates(gemini, jpeg, camera, graph, *plate)  # type: ignore[arg-type]
    kept = []
    for item, fitted in found:
        assert fitted.box is not None
        u = (fitted.box[0] + fitted.box[2]) / 2
        v = (fitted.box[1] + fitted.box[3]) / 2
        if u0 - margin_u <= u <= u1 + margin_u and v0 - margin_v <= v <= v1 + margin_v:
            kept.append((item, fitted))
        else:
            print("  plate box outside the rack in this frame, ignored", flush=True)
    return kept


def _sees(camera: Camera, jpeg: bytes, slot: Place, diameter: float) -> bool:
    """The middle of a plate standing in the slot is in the frame, above the jaws."""
    width, height = Image.open(io.BytesIO(jpeg)).size
    middle = np.array([[slot.x, slot.y, slot.z_lo + 0.01 + diameter / 2]])
    local = (middle - camera.position) @ camera.rotation
    if -local[0, 2] <= 0:
        return False
    u, v = camera.pixels(middle, (width, height))[0]
    return 0 <= u <= width and 0 <= v <= height * (1 - JAWS_FRACTION)


def unsure(item: Item, slot: Place, diameter: float) -> None:
    """A plate whose box fits no pose: keep it in its slot, upright, lean unknown,
    so the slot still counts as taken."""
    item.x, item.y = slot.x, slot.y
    item.z = slot.z_lo + 0.01 + diameter / 2
    item.top = None


async def _rehome(hand: object) -> None:
    rehomed = await hand.rehome()  # type: ignore[attr-defined]
    if not rehomed.completed:
        raise RuntimeError(f"cannot get home: {rehomed.detail}")


async def _items(
    gemini: object, jpeg: bytes, camera: Camera
) -> list[tuple[Item, float]]:
    """Items lying in one frame, each with its distance in pixels from the frame's
    centre (a duplicate seen nearer the centre wins)."""
    size = Image.open(io.BytesIO(jpeg)).size
    seen = await ask_quickly(
        gemini,  # type: ignore[arg-type]
        [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
        Look,
    )
    found = []
    for item in seen.objects:
        if len(item.point) != 2:
            continue
        kind, variant = kind_of(item.label)
        row, column = item.point
        pixel = (column / 1000 * size[0], row / 1000 * size[1])
        plane = HANDLE_Z if kind in CUTLERY else PLANE_Z.get(kind, 0.04)
        try:
            x, y = camera.table_point(pixel, size, plane)
        except ValueError:
            continue
        yaw = (
            head_yaw(camera, size, pixel, item.head_degrees, plane)
            if kind in CUTLERY
            else 0.0
        )
        off = _from_above(camera, size, pixel)
        found.append((Item("", kind, x, y, ON_TABLE_Z, yaw=yaw, variant=variant), off))
    return found


async def _place_rack(
    gemini: object, graph: SceneGraph, frames: list[tuple[str, bytes, Camera]]
) -> None:
    """Find the real rack from every frame together and give the graph its places.
    Each frame names the loops it sees; each loop's centre on the table, from any
    frame, goes into one straight-line fit (`fit_rack`). The rack is snapped to the
    nearest robot axis (places are axis-aligned boxes)."""
    answers = await asyncio.gather(
        *(
            ask_quickly(
                gemini,  # type: ignore[arg-type]
                [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), LOCATE],
                Loops,
            )
            for _, jpeg, _ in frames
        )
    )
    sightings: list[tuple[int, tuple[float, float]]] = []
    caddy: list[tuple[float, float]] = []
    mat: list[tuple[float, float]] = []
    used = []
    for (name, jpeg, camera), answer in zip(frames, answers, strict=True):
        size = Image.open(io.BytesIO(jpeg)).size
        before = len(sightings)

        caddy += _on_table(camera, size, answer.caddy, real_rack.CADDY_RIM_Z)
        mat += _on_table(camera, size, answer.mat, FRAME_Z)
        for loop in answer.loops:
            if not 1 <= loop.number <= real_rack.LOOPS or len(loop.feet) != 2:
                continue
            feet = [
                camera.table_point(
                    (p[1] / 1000 * size[0], p[0] / 1000 * size[1]), size, FRAME_Z
                )
                for p in loop.feet
                if len(p) == 2
            ]
            if len(feet) == 2:
                sightings.append((loop.number, tuple(np.mean(feet, axis=0))))
        if len(sightings) > before:
            used.append(f"{name} {len(sightings) - before}")
    fitted = fit_rack(sightings)
    if fitted is None:
        print("  rack: fewer than two loops seen in all frames, no slots", flush=True)
        return
    origin, step, spread = fitted
    pitch = float(np.hypot(*step))
    heading = math.degrees(math.atan2(step[1], step[0]))
    snapped = round(heading / 90) * 90
    axis = (
        round(math.cos(math.radians(snapped))),
        round(math.sin(math.radians(snapped))),
    )
    graph.places[:] = real_rack.places(origin, axis)  # type: ignore[arg-type]
    seen = seen_layout(caddy, mat, axis)
    for place in seen:
        graph.places[:] = [
            p
            for p in graph.places
            if p.group != place.group or p.name.startswith("rack.slot")
        ] + [place]
        print(
            f"  {place.name}: seen at ({place.x:.3f}, {place.y:.3f}),"
            f" {place.size_x * 1000:.0f} x {place.size_y * 1000:.0f} mm",
            flush=True,
        )
    print(
        f"  rack from {len(sightings)} loop sightings ({', '.join(used)}):"
        f" loop 1 at ({origin[0]:.3f}, {origin[1]:.3f}),"
        f" slots along {heading:+.0f} deg (used {snapped:+d}),"
        f" pitch {pitch * 1000:.0f} mm (calibrated {real_rack.PITCH * 1000:.0f}),"
        f" loops off the line by {spread * 1000:.0f} mm",
        flush=True,
    )


def _on_table(
    camera: Camera, size: tuple[int, int], points: list[list[float]], height: float
) -> list[tuple[float, float]]:
    """Gemini's [y, x] points (0-1000) as table positions at the given height."""
    return [
        camera.table_point((p[1] / 1000 * size[0], p[0] / 1000 * size[1]), size, height)
        for p in points
        if len(p) == 2
    ]


def seen_layout(
    caddy: list[tuple[float, float]],
    mat: list[tuple[float, float]],
    axis: tuple[int, int],
) -> list[Place]:
    """The caddy and the mat where the frames saw them, replacing the places the rack
    model assumes: the caddy centred on its seen rim corners (its size from
    real_rack.CADDY, long side across the rack), the mat as the box around all its
    seen corners. Nothing for what no frame saw."""
    found = []
    if caddy:
        cx, cy = np.mean(caddy, axis=0)
        along, across = real_rack.CADDY
        size = (along, across) if axis[0] else (across, along)
        found.append(
            Place("rack.caddy", "caddy", float(cx), float(cy), *size, 0.0, 0.12, 6)
        )
    if len(mat) >= 2:
        (x0, y0), (x1, y1) = np.min(mat, axis=0), np.max(mat, axis=0)
        if x1 - x0 > 0.05 and y1 - y0 > 0.05:
            found.append(
                Place(
                    "mat",
                    "tray",
                    float(x0 + x1) / 2,
                    float(y0 + y1) / 2,
                    float(x1 - x0),
                    float(y1 - y0),
                    -0.01,
                    0.08,
                    99,
                )
            )
    return found


def fit_rack(
    sightings: list[tuple[int, tuple[float, float]]],
) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """Loop 1's centre, the step from one loop to the next, and the RMS distance of
    the sightings from that line (metres), from (loop number, centre) sightings
    out of any number of frames: centre = loop 1 + (number - 1) * step. None
    unless two different loops were seen."""
    if len({number for number, _ in sightings}) < 2:
        return None
    rows, values = [], []
    for number, (x, y) in sightings:
        rows += [[1, 0, number - 1, 0], [0, 1, 0, number - 1]]
        values += [x, y]
    design, target = np.array(rows, dtype=float), np.array(values)
    (ox, oy, sx, sy), *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = design @ np.array([ox, oy, sx, sy]) - target
    spread = float(np.sqrt(np.mean(residual[0::2] ** 2 + residual[1::2] ** 2)))
    return (float(ox), float(oy)), (float(sx), float(sy)), spread


def _from_above(
    camera: Camera, size: tuple[int, int], pixel: tuple[float, float]
) -> float:
    """Degrees between the camera's ray to pixel and straight down. Seen more from
    above, an item lands closer to where it is: a tall cup seen from the side is
    placed by its side, not its rim."""
    width, height = size
    focal = (height / 2) / math.tan(math.radians(camera.fovy_degrees) / 2)
    ray = camera.rotation @ np.array(
        [(pixel[0] - width / 2) / focal, -(pixel[1] - height / 2) / focal, -1.0]
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, -ray[2] / np.linalg.norm(ray)))))


def _on_mat(graph: SceneGraph, item: Item) -> bool:
    """Once the camera has seen the mat, only sightings on it count: the prompt asks
    for the mat's items, and this catches what it still lets through."""
    mats = [place for place in graph.places if place.name == "mat"]
    return not mats or any(
        abs(item.x - mat.x) <= mat.size_x / 2 + MAT_MARGIN
        and abs(item.y - mat.y) <= mat.size_y / 2 + MAT_MARGIN
        for mat in mats
    )


def _in_rack(graph: SceneGraph, item: Item) -> bool:
    """A sighting on a slot, basket or caddy: from these heights the camera cannot
    tell what height it sits at, so the graph's memory decides instead."""
    return any(
        abs(item.x - place.x) <= place.size_x / 2 + RACK_MARGIN
        and abs(item.y - place.y) <= place.size_y / 2 + RACK_MARGIN
        for place in graph.places
        if place.group in ("slot", "basket", "caddy")
    )


def head_yaw(
    camera: Camera,
    size: tuple[int, int],
    pixel: tuple[float, float],
    degrees: float,
    plane: float,
) -> float:
    """World yaw (degrees) of a direction drawn in the image at pixel, 0 toward the
    right edge and 90 toward the top: both ends projected onto the table, so a
    tilted camera's perspective is accounted for."""
    step = 20.0
    tip = (
        pixel[0] + step * math.cos(math.radians(degrees)),
        pixel[1] - step * math.sin(math.radians(degrees)),
    )
    x0, y0 = camera.table_point(pixel, size, plane)
    x1, y1 = camera.table_point(tip, size, plane)
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def unique(found: list[tuple[Item, float]]) -> list[Item]:
    """One sighting per item across overlapping frames: same kind and variant within
    MATCH_METERS, or anything within SAME_SPOT_METERS (two frames can name one plate
    differently, and nothing on the tray stacks), is the same item. The sighting
    with the lowest score is kept: the one seen most from above."""
    kept: list[Item] = []
    for item, _ in sorted(found, key=lambda pair: pair[1]):
        if not any(
            (distance := math.dist((other.x, other.y), (item.x, item.y)))
            <= SAME_SPOT_METERS
            or (
                other.kind == item.kind
                and other.variant == item.variant
                and distance <= MATCH_METERS
            )
            for other in kept
        ):
            kept.append(item)
    return kept
