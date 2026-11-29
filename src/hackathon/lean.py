"""Which slot a standing plate is in and how it leans, from its box in a camera image.

A plate standing in the rack is a disc whose bottom rim sits in a slot and whose
plane tips along the rack. For every slot, foot position across the slot and lean
angle, the disc is projected through the camera model and its outline box compared
with the plate's box in the image (from Gemini, or any detector). The best match
gives the slot and a signed lean: positive tips the top toward the next slot.

Perspective is handled by the projection, and no colour threshold is needed, which
matters for wooden plates on a wooden table. The camera model must be right: the
simulator's, or the real camera's calibration.
"""

import io
import math
from dataclasses import dataclass, replace

import numpy as np
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from hackathon.camera import Camera
from hackathon.gemini import Gemini
from hackathon.scene_graph import Item, Place, SceneGraph

# Slots' z_lo sits this far under the board they stand on (dish_rack_places).
FLOOR_BELOW_Z_LO = 0.010
LEANS = np.arange(-35.0, 35.01, 1.0)
FINE = 0.25
FEET = 5
STRAIGHT_DEGREES = 2.0
RIM_POINTS = 32


@dataclass(frozen=True)
class Standing:
    """A plate's fitted pose: its slot, lean in degrees, foot offset across the slot
    in meters, and the remaining box mismatch in pixels."""

    slot: Place
    lean: float
    foot: float
    error: float
    box: tuple[float, float, float, float] | None = None


def disc(
    slot: Place,
    axis: tuple[float, float],
    diameter: float,
    thickness: float,
    lean: float,
    foot: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points of a disc standing in the slot: both rim faces (2 x RIM_POINTS),
    its foot and its top."""
    a = np.array([axis[0], axis[1], 0.0])
    along_slot = np.array([-axis[1], axis[0], 0.0])
    theta = math.radians(lean)
    up = math.sin(theta) * a + math.cos(theta) * np.array([0.0, 0.0, 1.0])
    normal = math.cos(theta) * a - math.sin(theta) * np.array([0.0, 0.0, 1.0])
    foot_point = np.array([slot.x, slot.y, slot.z_lo + FLOOR_BELOW_Z_LO]) + foot * a
    centre = foot_point + diameter / 2 * up
    phi = np.linspace(0.0, 2 * math.pi, RIM_POINTS, endpoint=False)
    rim = centre + diameter / 2 * (
        np.cos(phi)[:, None] * along_slot + np.sin(phi)[:, None] * up
    )
    points = np.vstack((rim + thickness / 2 * normal, rim - thickness / 2 * normal))
    return points, foot_point, foot_point + diameter * up


def outline(
    camera: Camera,
    size: tuple[int, int],
    slot: Place,
    axis: tuple[float, float],
    diameter: float,
    thickness: float,
    lean: float,
    foot: float,
) -> np.ndarray:
    """Image box (u_min, v_min, u_max, v_max) of a disc standing in the slot, cut
    at the frame's edges as the camera cuts it: a plate running out of the frame
    then matches its box there however far it runs past."""
    points, _, _ = disc(slot, axis, diameter, thickness, lean, foot)
    pixels = camera.pixels(points, size)
    box = np.array([*pixels.min(axis=0), *pixels.max(axis=0)])
    return np.clip(box, 0, (*size, *size))


PAST_HIDDEN_EDGE = 0.25  # cost per pixel of reaching past the edge facing the camera


def _image_axis(
    camera: Camera, size: tuple[int, int], slots: list[Place]
) -> tuple[int, bool]:
    """Which box coordinate (0 for u, 1 for v) runs along the rack in the image, and
    whether the box's low edge on it is the one facing the camera."""
    ends = np.array(
        [
            [slots[0].x, slots[0].y, slots[0].z_lo],
            [slots[-1].x, slots[-1].y, slots[-1].z_lo],
        ]
    )
    first, last = camera.pixels(ends, size)
    index = int(abs(last[1] - first[1]) > abs(last[0] - first[0]))
    below = camera.pixels(
        np.array([[camera.position[0], camera.position[1], 0.0]]), size
    )[0]
    middle = (first[index] + last[index]) / 2
    return index, bool(below[index] < middle)


def _mismatch(
    predicted: np.ndarray, target: np.ndarray, index: int, low_faces_camera: bool
) -> float:
    """Pixels of disagreement. Along the rack, the edge facing away from the camera
    must match. The edge facing the camera can be hidden by a wire or a plate in front
    of it, so the model may reach past it (at a small cost) but not fall short."""
    near, far = (index, index + 2) if low_faces_camera else (index + 2, index)
    error = abs(predicted[far] - target[far])
    past = (
        target[near] - predicted[near]
        if near == index
        else predicted[near] - target[near]
    )
    error += PAST_HIDDEN_EDGE * past if past > 0 else -past
    other = 1 - index
    error += abs(predicted[other] - target[other]) + abs(
        predicted[other + 2] - target[other + 2]
    )
    return float(error)


def fit(
    camera: Camera,
    size: tuple[int, int],
    box: tuple[float, float, float, float],
    slots: list[Place],
    axis: tuple[float, float],
    diameter: float,
    thickness: float,
    slot: Place | None = None,
) -> Standing:
    """The slot, lean and foot whose projected outline best explains box
    (u_min, v_min, u_max, v_max), searched coarse then fine. Pass `slot` when it is
    known, for instance the slot the arm just set the plate into."""
    target = np.asarray(box, dtype=float)
    index, low_faces_camera = _image_axis(camera, size, slots)
    best: Standing | None = None
    for candidate in [slot] if slot is not None else slots:
        for lean in LEANS:
            for foot in feet(candidate, axis, thickness, lean):
                predicted = outline(
                    camera, size, candidate, axis, diameter, thickness, lean, foot
                )
                error = _mismatch(predicted, target, index, low_faces_camera)
                if best is None or error < best.error:
                    best = Standing(candidate, float(lean), float(foot), error)
    assert best is not None
    for lean in np.arange(best.lean - 1.0, best.lean + 1.0 + 1e-9, FINE):
        for foot in feet(best.slot, axis, thickness, lean):
            predicted = outline(
                camera, size, best.slot, axis, diameter, thickness, lean, foot
            )
            error = _mismatch(predicted, target, index, low_faces_camera)
            if error < best.error:
                best = Standing(best.slot, float(lean), float(foot), error)
    return best


def feet(
    slot: Place, axis: tuple[float, float], thickness: float, lean: float
) -> list[float]:
    """Where the plate's foot can be across the slot for this lean. A leaning plate
    rests on the top of the wire it leans toward, which fixes its foot; a plate
    standing straight (or a slot of unknown wall height) could be anywhere."""
    gap = abs(axis[0]) * slot.size_x + abs(axis[1]) * slot.size_y
    play = max(0.0, (gap - thickness) / 2)
    if abs(lean) < STRAIGHT_DEGREES or slot.wall <= 0:
        return list(np.linspace(-play, play, FEET))
    theta = math.radians(abs(lean))
    side = 1.0 if lean > 0 else -1.0
    foot = side * (
        gap / 2 - slot.wall * math.tan(theta) - thickness / (2 * math.cos(theta))
    )
    return [float(np.clip(foot, -play, play))]


def as_item(
    standing: Standing,
    axis: tuple[float, float],
    diameter: float,
    thickness: float,
    label: str = "",
) -> Item:
    """The fitted plate as a scene-graph dish: centre, top direction and size."""
    theta = math.radians(standing.lean)
    up = (math.sin(theta) * axis[0], math.sin(theta) * axis[1], math.cos(theta))
    slot = standing.slot
    foot = (
        slot.x + standing.foot * axis[0],
        slot.y + standing.foot * axis[1],
        slot.z_lo + FLOOR_BELOW_Z_LO,
    )
    centre = [f + diameter / 2 * u for f, u in zip(foot, up, strict=True)]
    return Item(
        label,
        "dish",
        centre[0],
        centre[1],
        centre[2],
        upright=True,
        length=diameter,
        height=thickness,
        top=up,
        source="camera",
    )


# From the robot camera: Gemini boxes the standing plates, the fit does the rest.


async def ask_quickly[T: BaseModel](
    gemini: Gemini, contents: list[object], schema: type[T]
) -> T:
    """Gemini's answer parsed into schema, at low thinking: perception questions
    answer in seconds instead of a minute or more at the model's default."""
    response = await gemini.generate(
        contents,
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            ),
        ),
    )
    if not isinstance(response.parsed, schema):
        raise RuntimeError(f"Gemini returned no {schema.__name__}: {response.text}")
    return response.parsed


REMEMBERED_SLACK_PX = 3.0
PROMPT = """\
The image looks down at a dish drying rack from above. List every plate or dish
standing on its edge in the rack, not plates lying flat anywhere. For each give a
tight box [ymin, xmin, ymax, xmax] normalized to 0-1000 around all of it that is
visible."""


class _Box(BaseModel):
    box: list[int]


class _Boxes(BaseModel):
    plates: list[_Box]


async def standing_plates(
    gemini: Gemini,
    jpeg: bytes,
    camera: Camera,
    graph: SceneGraph,
    diameter: float,
    thickness: float,
) -> list[tuple[Item, Standing]]:
    """Plates standing in the rack's slots as the camera sees them, as dishes with
    their lean. A slot the graph remembers a dish in wins over another slot that fits
    only marginally better: from above, a plate behind its neighbour is half hidden."""
    size = Image.open(io.BytesIO(jpeg)).size
    seen = await ask_quickly(
        gemini,
        [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
        _Boxes,
    )
    slots, axis = graph.slots(), graph.slot_axis()
    if axis is None:
        return []
    remembered = {
        place
        for item in graph.items.values()
        if item.kind == "dish" and (place := graph.place_of(item)) in slots
    }
    found = []
    for plate in seen.plates:
        if len(plate.box) != 4:
            continue
        ymin, xmin, ymax, xmax = plate.box
        box = (
            xmin / 1000 * size[0],
            ymin / 1000 * size[1],
            xmax / 1000 * size[0],
            ymax / 1000 * size[1],
        )
        best = fit(camera, size, box, slots, axis, diameter, thickness)
        for slot in remembered - {best.slot}:
            hinted = fit(camera, size, box, slots, axis, diameter, thickness, slot=slot)
            if hinted.error <= best.error + REMEMBERED_SLACK_PX:
                best = hinted
        best = replace(best, box=box)
        found.append((as_item(best, axis, diameter, thickness), best))
    return found


def annotate(
    jpeg: bytes,
    camera: Camera,
    graph: SceneGraph,
    found: list[tuple[Item, Standing]],
    diameter: float,
    thickness: float,
    zoom: int = 4,
) -> bytes:
    """The rack, cropped from the camera frame and enlarged, with what the graph
    decided from it: Gemini's box (yellow), the fitted plate (orange), an arrow from
    foot to top rim, each slot's number with the lean a new plate there needs, and
    the same in words underneath."""
    frame = Image.open(io.BytesIO(jpeg)).convert("RGB")
    size = frame.size
    axis = graph.slot_axis()
    slots = graph.slots()
    if axis is None or not slots:
        return jpeg
    corners = []
    for slot in slots:
        floor = slot.z_lo + FLOOR_BELOW_Z_LO
        for dx in (-slot.size_x / 2, slot.size_x / 2):
            for dz in (0.0, diameter):
                corners.append([slot.x + dx, slot.y, floor + dz])
    pixels = camera.pixels(np.array(corners), size)
    left, top = np.maximum(pixels.min(axis=0) - 40, 0)
    right, bottom = np.minimum(pixels.max(axis=0) + 40, size)
    crop = frame.crop((int(left), int(top), int(right), int(bottom)))
    crop = crop.resize(
        (crop.width * zoom, crop.height * zoom), Image.Resampling.LANCZOS
    )
    draw = ImageDraw.Draw(crop, "RGBA")
    font = ImageFont.load_default(size=22)

    def at(points: np.ndarray) -> list[tuple[float, float]]:
        return [
            ((u - int(left)) * zoom, (v - int(top)) * zoom)
            for u, v in camera.pixels(points, size)
        ]

    words = []
    for number, slot in enumerate(slots, 1):
        floor = slot.z_lo + FLOOR_BELOW_Z_LO
        ((u, v),) = at(np.array([[slot.x + slot.size_x / 2 + 0.008, slot.y, floor]]))
        needed = graph.lean_needed(slot)
        tag, colour = str(number), (30, 30, 30, 255)
        if needed is None:
            tag, colour = f"{number} x", (200, 30, 30, 255)
            words.append(f"slot {number}: blocked, plates lean into it from both sides")
        elif needed:
            tag, colour = (
                f"{number} {'->' if needed > 0 else '<-'}",
                (20, 110, 170, 255),
            )
            toward = "next" if needed > 0 else "previous"
            words.append(
                f"slot {number}: a new plate must lean toward the {toward} slot ({'->' if needed > 0 else '<-'})"
            )
        draw.text(
            (u, v + 6),
            tag,
            fill=colour,
            font=font,
            anchor="mt",
            stroke_width=3,
            stroke_fill=(255, 255, 255, 255),
        )
    for item, standing in found:
        if standing.box is not None:
            u0, v0, u1, v1 = standing.box
            draw.rectangle(
                [
                    (u0 - int(left)) * zoom,
                    (v0 - int(top)) * zoom,
                    (u1 - int(left)) * zoom,
                    (v1 - int(top)) * zoom,
                ],
                outline=(255, 200, 0, 255),
                width=3,
            )
        points, foot, top_point = disc(
            standing.slot, axis, diameter, thickness, standing.lean, standing.foot
        )
        rim = at(points)
        draw.polygon(
            rim[: len(rim) // 2],
            fill=(255, 90, 40, 50),
            outline=(255, 90, 40, 255),
            width=3,
        )
        (fu, fv), (tu, tv) = at(np.array([foot, top_point]))
        draw.line([(fu, fv), (tu, tv)], fill=(255, 255, 255, 255), width=7)
        draw.line([(fu, fv), (tu, tv)], fill=(200, 30, 30, 255), width=4)
        draw.ellipse([tu - 8, tv - 8, tu + 8, tv + 8], fill=(200, 30, 30, 255))
        draw.text(
            (tu, tv - 14),
            f"{standing.lean:+.0f}°",
            fill=(200, 30, 30, 255),
            font=font,
            anchor="mb",
            stroke_width=3,
            stroke_fill=(255, 255, 255, 255),
        )
        number = slots.index(standing.slot) + 1
        neighbour = graph.leans_toward(item)
        line = f"plate in slot {number}: leans {standing.lean:+.0f}°"
        if neighbour is not None:
            line += f" toward slot {slots.index(neighbour) + 1}"
            if (over := graph.overhang(item)) > 0:
                line += f", top rim {over * 1000:.0f} mm over that slot"
        words.insert(0, line)
    legend_height = 34 * len(words) + 50
    sheet = Image.new("RGB", (crop.width, crop.height + legend_height), (255, 255, 255))
    sheet.paste(crop, (0, 0))
    text = ImageDraw.Draw(sheet)
    text.text(
        (14, crop.height + 12),
        "From the camera (yellow: Gemini's box, orange: fitted plate):",
        fill=(90, 100, 110),
        font=font,
    )
    for k, line in enumerate(words):
        text.text((14, crop.height + 46 + 34 * k), line, fill=(20, 30, 40), font=font)
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=92)
    return out.getvalue()
