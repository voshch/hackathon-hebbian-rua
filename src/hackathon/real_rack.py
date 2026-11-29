"""The real plate rack and plates, measured from the photos in data/real_imgs, and
the scene graph of a photo of them.

The rack is a white wire frame on the table with six upright loops; a plate stands
in one of the five gaps between neighbouring loops and leans on the next loop. The
black cutlery caddy hooks onto the end with loop 1. Slots count from that end.

Sizes: the ratios come from the photos (top views 0347-0356 and front views
0340/0342): plate diameter 4.4 loop pitches, loop height 2.75 pitches, loop span
across the rack 2.6 pitches. The absolute scale rests on a 66 mm can in 0342 and is
good to about 15%. Measure the pitch, loop height and plate diameter with a ruler
and change the constants; everything else follows.

A phone photo has no camera model, so a standing plate's lean is solved from image
points instead of `hackathon.lean.fit`: the loops' bases give the rack axis in the
image, the shift between a loop's top and its base gives how far height shows along
that axis, and the plate's foot and top rim then fix the angle. The robot's wrist
camera has a model (`Camera.on_arm`) and uses `lean.fit` with `places()` instead.

    uv run python -m hackathon.real_rack data/real_imgs/IMG_0351.jpg ...
"""

import asyncio
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from hackathon.lean import Standing, as_item, feet
from hackathon.scene_graph import Item, Place, SceneGraph, kind_of

LOOPS = 6
PITCH = 0.029  # loop to loop along the rack
LOOP_HEIGHT = 0.080  # top of a loop above the table
DEPTH = 0.075  # loop span across the rack
WIRE = 0.005
PLATE = (0.128, 0.015)  # diameter, thickness of the wooden plates
CADDY = (0.035, 0.105)  # along, across the rack
CADDY_RIM_Z = 0.10  # height of the caddy's top opening above the table
DRYING = (0.16, 0.12)  # along, across the rack: bowls and cups, beside its robot side
MAX_LEAN = 85.0


def places(
    origin: tuple[float, float] = (0.0, 0.0), axis: tuple[int, int] = (1, 0)
) -> list[Place]:
    """Slots and caddy with loop 1 at origin (meters, on the table) and the slots
    running along axis, one of (1, 0), (-1, 0), (0, 1), (0, -1)."""

    def box(
        along: float, size_along: float, size_across: float
    ) -> tuple[float, float, float, float]:
        x, y = origin[0] + along * axis[0], origin[1] + along * axis[1]
        if axis[0]:
            return x, y, size_along, size_across
        return x, y, size_across, size_along

    slots = [
        Place(
            f"rack.slot_{number}",
            "slot",
            *box((number - 0.5) * PITCH, PITCH - WIRE, DEPTH),
            -0.010,
            0.25,
            1,
            LOOP_HEIGHT,
        )
        for number in range(1, LOOPS)
    ]
    caddy = Place(
        "rack.caddy", "caddy", *box(-CADDY[0] / 2 - WIRE, *CADDY), 0.0, 0.12, 6
    )
    platform = Place(
        "platform", "tray", *box(-0.25, 0.30, 0.30), -0.01, 0.06, 99
    )  # where the items wait; its pose is a stand-in until measured from the robot
    middle = (LOOPS - 1) / 2 * PITCH
    cx, cy = origin[0] + middle * axis[0], origin[1] + middle * axis[1]
    side = (-axis[1], axis[0])
    if side[0] * cx + side[1] * cy > 0:
        side = (-side[0], -side[1])
    offset = DEPTH / 2 + DRYING[1] / 2 + 0.02
    drying = Place(
        "drying_spot",
        "basket",
        cx + side[0] * offset,
        cy + side[1] * offset,
        *((DRYING[0], DRYING[1]) if axis[0] else (DRYING[1], DRYING[0])),
        -0.01,
        0.12,
        4,
    )
    return [platform, *slots, caddy, drying]


def rack_coordinate(bases: np.ndarray, numbers: np.ndarray) -> tuple[np.ndarray, float]:
    """Linear map from image (u, v) to position along the rack in pitches (loop 1 at
    0): distance along the line through the loops' bases, scaled by a fit of loop
    number to it. The bases lie on one line, so only that direction is measured.
    Returns (weights, offset) with s = weights . (u, v) + offset."""
    centre = bases.mean(axis=0)
    _, _, rows = np.linalg.svd(bases - centre)
    direction = rows[0]
    along = (bases - centre) @ direction
    slope, intercept = np.polyfit(along, numbers - 1.0, 1)
    weights = slope * direction
    return weights, float(intercept - weights @ centre)


LOOP_SLACK = (
    0.3  # pitches: loop bases farther off an even spacing than this are guesses
)


def loops_spread(
    loops: list[tuple[int, tuple[float, float], tuple[float, float]]],
) -> float:
    """Largest distance, in pitches, of a loop base from where even spacing along
    one line puts it; inf with fewer than three loops."""
    if len(loops) < 3:
        return math.inf
    numbers = np.array([number for number, _, _ in loops], dtype=float)
    bases = np.array([base for _, base, _ in loops], dtype=float)
    weights, offset = rack_coordinate(bases, numbers)
    return float(np.max(np.abs(bases @ weights + offset - (numbers - 1))))


def solve_lean(
    loops: list[tuple[int, tuple[float, float], tuple[float, float]]],
    foot: tuple[float, float],
    top: tuple[float, float],
    diameter: float = PLATE[0],
) -> tuple[float, float]:
    """(lean degrees, foot position in pitches) of a standing plate from image
    points: loops as (number, base, top of the same leg), the plate's lowest rim
    point and the rim point farthest from it. Positive lean tips the top toward
    higher loop numbers.

    Along the rack, the top rim is diameter * sin(lean) past the foot, and at height
    diameter * cos(lean); the loops show how far a height of LOOP_HEIGHT shifts
    along the rack in this image (perspective), so
        s(top) - s(foot) = D / PITCH * sin(lean) + shift * D / LOOP_HEIGHT * cos(lean)
    """
    numbers = np.array([number for number, _, _ in loops], dtype=float)
    bases = np.array([base for _, base, _ in loops], dtype=float)
    tops = np.array([loop_top for _, _, loop_top in loops], dtype=float)
    weights, offset = rack_coordinate(bases, numbers)
    shift = float(np.mean(tops @ weights - bases @ weights))
    s_foot = float(np.dot(weights, foot) + offset)
    reach = float(np.dot(weights, top) + offset) - s_foot
    angles = np.radians(np.arange(-MAX_LEAN, MAX_LEAN + 1e-9, 0.25))
    predicted = diameter / PITCH * np.sin(angles) + shift * diameter / (
        LOOP_HEIGHT
    ) * np.cos(angles)
    return float(np.degrees(angles[np.argmin(np.abs(predicted - reach))])), s_foot


def standing_plate(
    graph: SceneGraph, lean: float, s_foot: float, plate: tuple[float, float] = PLATE
) -> Item:
    """The plate as a scene-graph dish in the slot its foot is in, resting as
    `lean.feet` says a plate leaning that much must."""
    slots, axis = graph.slots(), graph.slot_axis()
    assert axis is not None
    slot = slots[min(max(math.floor(s_foot), 0), len(slots) - 1)]
    foot = feet(slot, axis, plate[1], lean)
    middle = foot[len(foot) // 2]
    return as_item(Standing(slot, lean, middle, 0.0), axis, *plate, label="")


# The photo pipeline: Gemini points, the lean solve, the graph, a picture.

PROMPT = """\
Photo of a table with a white wire plate rack: a frame on the table with six upright
wire loops, plates standing in the gaps between loops, and a black cutlery caddy
hooked on one end of the rack. Points are [y, x] normalized 0-1000.
loops: the loops you can see. Number them 1 to 6 from the caddy end (if no caddy is
visible, from the end nearest the left or top edge of the image), counting loops
hidden behind plates too, so a visible loop keeps its true number. For each, base:
where one of its two legs meets the frame on the table, and top: the top of that
same leg. Use the same side of the rack for every loop.
plates: every plate standing in the rack or lying on top of it. foot: the middle of
the plate's bottom edge, where it rests in the rack between two loops (estimate it
if a wire or another plate hides it). top: the middle of the plate's top edge, the
part of the rim highest above the table. Seen from above, a plate standing straight
up has foot and top almost on the same point; the more it leans, the farther apart
they are, along the rack. between: the two loop numbers its foot stands between.
things: every plate, bowl, cup, fork, spoon, knife or chopstick that is not standing
in the rack. label: what it is. where: "platform" (the white mat), "caddy", or
"table". point: its centre."""


def _schema() -> type:
    from pydantic import BaseModel

    class Loop(BaseModel):
        number: int
        base: list[float]
        top: list[float]

    class Plate(BaseModel):
        foot: list[float]
        top: list[float]
        between: list[int]

    class Thing(BaseModel):
        label: str
        where: str
        point: list[float]

    class Look(BaseModel):
        loops: list[Loop]
        plates: list[Plate]
        things: list[Thing]

    return Look


def _pixel(point: list[float], size: tuple[int, int]) -> tuple[float, float]:
    return point[1] / 1000 * size[0], point[0] / 1000 * size[1]


def photo_graph(
    look: object, size: tuple[int, int]
) -> tuple[SceneGraph, list[dict], float]:
    """The scene graph of one photo from Gemini's answer, what each plate was
    solved from (for drawing), and how far the loops sit off even spacing."""
    graph = SceneGraph(places())
    loops = [
        (loop.number, _pixel(loop.base, size), _pixel(loop.top, size))
        for loop in look.loops  # type: ignore[attr-defined]
        if len(loop.base) == 2 and len(loop.top) == 2
    ]
    spread = loops_spread(loops)
    trusted = spread <= LOOP_SLACK
    solved = []
    seen = []
    for plate in look.plates:  # type: ignore[attr-defined]
        if len(plate.foot) != 2 or len(plate.top) != 2:
            continue
        foot, top = _pixel(plate.foot, size), _pixel(plate.top, size)
        if trusted:
            lean, s_foot = solve_lean(loops, foot, top)
        else:  # the slot Gemini names, lean unknown (drawn and stored as None)
            lean, s_foot = None, min(plate.between or [1]) - 0.5
        seen.append(standing_plate(graph, lean or 0.0, s_foot))
        solved.append(
            {
                "foot": foot,
                "top": top,
                "lean": lean,
                "s_foot": s_foot,
                "said": plate.between,
            }
        )
    for thing in look.things:  # type: ignore[attr-defined]
        kind, variant = kind_of(thing.label)
        place = graph.place({"caddy": "rack.caddy"}.get(thing.where, "platform"))
        seen.append(
            Item("", kind, place.x, place.y, place.z_lo + 0.01, variant=variant)
        )
    graph.observe(seen)
    for item, plate in zip(graph.items.values(), solved, strict=False):
        plate["id"] = item.id
    return graph, solved, spread


def draw(
    image: Image.Image, look: object, graph: SceneGraph, solved: list[dict]
) -> Image.Image:
    """Loops (numbered), each plate's foot -> top with its lean, and the slots'
    needed leans, on the photo."""
    picture = image.copy()
    pen = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=max(18, image.width // 60))
    size = image.size
    for loop in look.loops:  # type: ignore[attr-defined]
        if len(loop.base) != 2 or len(loop.top) != 2:
            continue
        base, top = _pixel(loop.base, size), _pixel(loop.top, size)
        pen.line([base, top], fill=(0, 200, 255), width=4)
        pen.ellipse(
            [base[0] - 6, base[1] - 6, base[0] + 6, base[1] + 6], fill=(0, 200, 255)
        )
        pen.text(
            (top[0] + 8, top[1] - 8), f"L{loop.number}", fill=(0, 200, 255), font=font
        )
    for plate in solved:
        pen.line([plate["foot"], plate["top"]], fill=(230, 40, 40), width=6)
        x, y = plate["foot"]
        pen.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(230, 40, 40))
        tx, ty = plate["top"]
        pen.text(
            (tx + 10, ty),
            "lean ?" if plate["lean"] is None else f"{plate['lean']:+.0f} deg",
            fill=(255, 255, 255),
            font=font,
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )
    return picture


MODEL = "gemini-4-hydrogen"


async def _main(paths: list[str]) -> None:
    import time

    from dotenv import load_dotenv
    from google.genai import types

    from hackathon.gemini import Gemini
    from hackathon.settings import REPO_ROOT

    load_dotenv(REPO_ROOT / ".env")
    gemini = Gemini(MODEL)
    Look = _schema()
    out = Path(paths[0]).parent / "graphs"
    out.mkdir(exist_ok=True)
    rack = ("in", "leans_toward", "overhangs", "clashes_with", "needs_lean", "blocked")
    started = time.monotonic()

    async def one(path: str) -> None:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        name = Path(path).stem
        try:
            look = await gemini.ask(
                [
                    types.Part.from_bytes(
                        data=buffer.getvalue(), mime_type="image/jpeg"
                    ),
                    PROMPT,
                ],
                Look,
            )
        except Exception as error:
            print(f"== {name}: Gemini failed: {error}"[:200], flush=True)
            return
        graph, solved, spread = photo_graph(look, image.size)
        draw(image, look, graph, solved).save(out / f"{name}_graph.jpg", quality=88)
        facts = [f"{r}({s}, {o})" for r, s, o in graph.relations() if r in rack]
        move = graph.next_move()
        lines = [
            f"== {name} ({time.monotonic() - started:.0f} s; loops off even spacing"
            f" by {spread:.2f} pitches)"
        ]
        for plate in solved:
            lean = "?" if plate["lean"] is None else format(plate["lean"], "+.1f")
            lines.append(
                f"  {plate['id']}: lean {lean} deg, foot at {plate['s_foot']:.2f}"
                f" pitches (Gemini: between loops {plate['said']})"
            )
        lines += [f"  {fact}" for fact in facts]
        lines.append(f"  next: {None if move is None else (move[0].id, move[1].name)}")
        print("\n".join(lines), flush=True)
        (out / f"{name}_graph.json").write_text(
            json.dumps(
                {
                    "look": look.model_dump(),
                    "plates": solved,
                    "facts": graph.relations(),
                    "graph": json.loads(graph.to_json()),
                },
                default=str,
            )
        )

    await asyncio.gather(*(one(path) for path in paths))
    print(
        f"{gemini.model}: {gemini.calls} calls,"
        f" ${gemini.dollars:.4f}, {time.monotonic() - started:.0f} s"
    )


if __name__ == "__main__":
    asyncio.run(_main(sys.argv[1:]))
