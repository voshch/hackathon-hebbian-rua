"""Meshes for the dish-rack props. Z is up and each mesh sits on z = 0.

Cutlery handles are 8-12 mm thick on purpose, so the SO-101 jaw has something to
close on. The local origin is the middle of the handle, on the bottom face.
"""

import math
import re
import tomllib
from pathlib import Path

OUT = Path(__file__).resolve().parent / "meshes"
PROPS = Path(__file__).resolve().parent / "props.toml"
DISHES = Path(__file__).resolve().parent / "dishes.xml"
# Handle cross-section. Real cutlery is thinner than this.
HANDLE_WIDTH = 0.012
HANDLE_THICK = 0.010


def write_obj(
    path: Path,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> None:
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices]
    lines += ["f " + " ".join(str(index + 1) for index in face) for face in faces]
    path.write_text("\n".join(lines) + "\n")


def ring(
    vertices: list[tuple[float, float, float]], radius: float, z: float, count: int
) -> int:
    start = len(vertices)
    for index in range(count):
        angle = 2 * math.pi * index / count
        vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))
    return start


def wall(faces: list[tuple[int, int, int]], lower: int, upper: int, count: int) -> None:
    for index in range(count):
        nxt = (index + 1) % count
        faces.append((lower + index, lower + nxt, upper + nxt))
        faces.append((lower + index, upper + nxt, upper + index))


def cap(
    faces: list[tuple[int, int, int]], center: int, edge: int, count: int, *, up: bool
) -> None:
    for index in range(count):
        nxt = (index + 1) % count
        faces.append(
            (center, edge + index, edge + nxt)
            if up
            else (center, edge + nxt, edge + index)
        )


def annulus(
    faces: list[tuple[int, int, int]], outer: int, inner: int, count: int, *, up: bool
) -> None:
    for index in range(count):
        nxt = (index + 1) % count
        if up:
            faces.append((outer + index, inner + nxt, outer + nxt))
            faces.append((outer + index, inner + index, inner + nxt))
        else:
            faces.append((outer + index, outer + nxt, inner + nxt))
            faces.append((outer + index, inner + nxt, inner + index))


def add_box(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> None:
    start = len(vertices)
    corners = (
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    )
    vertices.extend(corners)
    quads = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    )
    faces.extend((start + a, start + b, start + c) for a, b, c in quads)


def plate(radius: float, rim: float, well: float, count: int = 36) -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    inner = radius * 0.68
    bottom = ring(vertices, radius, 0.0, count)
    top = ring(vertices, radius, well, count)
    lip = ring(vertices, radius, rim, count)
    inner_lip = ring(vertices, inner, rim, count)
    floor = ring(vertices, inner, well, count)
    center = len(vertices)
    vertices.append((0.0, 0.0, well))
    under = len(vertices)
    vertices.append((0.0, 0.0, 0.0))
    wall(faces, bottom, top, count)
    wall(faces, top, lip, count)
    annulus(faces, lip, inner_lip, count, up=True)
    wall(faces, floor, inner_lip, count)
    cap(faces, center, floor, count, up=True)
    cap(faces, under, bottom, count, up=False)
    return vertices, faces


def bowl(
    radius: float, height: float, count: int = 36, layers: int = 8
) -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    thickness = radius * 0.14
    outer: list[int] = []
    inner: list[int] = []
    for layer in range(layers + 1):
        along = layer / layers
        curve = math.sin(along * math.pi / 2)
        rise = height * (1 - math.cos(along * math.pi / 2))
        outward = max(radius * curve, thickness)
        outer.append(ring(vertices, outward, rise, count))
        inner.append(
            ring(
                vertices, max(outward - thickness, thickness * 0.4), rise + 0.001, count
            )
        )
    for layer in range(layers):
        wall(faces, outer[layer], outer[layer + 1], count)
        wall(faces, inner[layer + 1], inner[layer], count)
    annulus(faces, inner[0], outer[0], count, up=False)
    annulus(faces, outer[-1], inner[-1], count, up=True)
    return vertices, faces


def lunchbox() -> tuple[list, list]:
    """9.4 cm by 6.8 cm, 3.4 cm tall. A small bento next to a 13 cm forearm."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    add_box(vertices, faces, -0.045, 0.045, -0.032, 0.032, 0.0, 0.028)
    add_box(vertices, faces, -0.047, 0.047, -0.034, 0.034, 0.026, 0.034)
    return vertices, faces


def _open_cup(
    radius_bottom: float,
    radius_top: float,
    height: float,
    thickness: float,
    count: int = 28,
) -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    outer_bottom = ring(vertices, radius_bottom, 0.0, count)
    outer_top = ring(vertices, radius_top, height, count)
    inner_top = ring(vertices, radius_top - thickness, height, count)
    inner_bottom = ring(
        vertices, max(radius_bottom - thickness, thickness), thickness, count
    )
    center = len(vertices)
    vertices.append((0.0, 0.0, thickness))
    under = len(vertices)
    vertices.append((0.0, 0.0, 0.0))
    wall(faces, outer_bottom, outer_top, count)
    annulus(faces, outer_top, inner_top, count, up=True)
    wall(faces, inner_top, inner_bottom, count)
    cap(faces, center, inner_bottom, count, up=True)
    cap(faces, under, outer_bottom, count, up=False)
    return vertices, faces


def mug() -> tuple[list, list]:
    """5.2 cm across and 7 cm tall, with a handle the jaw can pinch."""
    radius = 0.026
    height = 0.070
    vertices, faces = _open_cup(0.022, radius, height, 0.0035)
    tube = 0.0045
    bend = 0.016
    around = 8
    steps = 14
    rings: list[int] = []
    for step in range(steps + 1):
        angle = math.radians(-50 + 280 * step / steps)
        center_y = radius + bend * math.cos(angle)
        center_z = height * 0.55 + bend * math.sin(angle)
        start = len(vertices)
        for spoke in range(around):
            spoke_angle = 2 * math.pi * spoke / around
            outward = math.cos(spoke_angle)
            along = math.sin(spoke_angle)
            vertices.append(
                (
                    tube * along,
                    center_y + tube * outward * math.cos(angle),
                    center_z + tube * outward * math.sin(angle),
                )
            )
        rings.append(start)
    for step in range(steps):
        wall(faces, rings[step], rings[step + 1], around)
    return vertices, faces


def plastic_cup() -> tuple[list, list]:
    """5.6 cm across the rim and 8 cm tall."""
    return _open_cup(0.020, 0.028, 0.080, 0.0025)


def _rod(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    x0: float,
    x1: float,
    y: float,
    z: float,
    radius: float,
    count: int = 6,
) -> None:
    def add(at_x: float) -> int:
        start = len(vertices)
        for index in range(count):
            angle = 2 * math.pi * index / count
            vertices.append(
                (at_x, y + radius * math.cos(angle), z + radius * math.sin(angle))
            )
        return start

    near = add(x0)
    far = add(x1)
    wall(faces, near, far, count)
    center_near = len(vertices)
    vertices.append((x0, y, z))
    center_far = len(vertices)
    vertices.append((x1, y, z))
    cap(faces, center_near, near, count, up=False)
    cap(faces, center_far, far, count, up=True)


def _handle(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    half_length: float,
    width: float = HANDLE_WIDTH,
    thick: float = HANDLE_THICK,
) -> None:
    """Handle centered on the origin. The head of the utensil continues in +X."""
    half_width = width / 2
    add_box(
        vertices,
        faces,
        -half_length,
        half_length,
        -half_width,
        half_width,
        0.0,
        thick,
    )


def fork() -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    _handle(vertices, faces, 0.028)
    add_box(vertices, faces, 0.024, 0.042, -0.011, 0.011, 0.0, 0.008)
    for offset in (-0.009, -0.003, 0.003, 0.009):
        add_box(
            vertices, faces, 0.040, 0.070, offset - 0.0014, offset + 0.0014, 0.0, 0.006
        )
    return vertices, faces


def knife() -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    _handle(vertices, faces, 0.025)
    add_box(vertices, faces, 0.022, 0.055, -0.010, 0.002, 0.0, 0.004)
    add_box(vertices, faces, 0.052, 0.072, -0.006, 0.000, 0.0, 0.002)
    return vertices, faces


def _spoon(
    handle_half: float, bowl_radius: float, width: float, thick: float
) -> tuple[list, list]:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    _handle(vertices, faces, handle_half, width, thick)
    count = 20
    bowl_center = handle_half + bowl_radius * 0.85
    outer = ring(vertices, bowl_radius, 0.002, count)
    for index in range(count):
        x, y, z = vertices[outer + index]
        vertices[outer + index] = (x + bowl_center, y * 0.8, z)
    lip = len(vertices)
    for index in range(count):
        x, y, _ = vertices[outer + index]
        vertices.append((x, y, thick))
    floor = len(vertices)
    for index in range(count):
        x, y, _ = vertices[outer + index]
        vertices.append((bowl_center + (x - bowl_center) * 0.55, y * 0.55, 0.003))
    center = len(vertices)
    vertices.append((bowl_center, 0.0, 0.003))
    wall(faces, outer, lip, count)
    annulus(faces, lip, floor, count, up=True)
    cap(faces, center, floor, count, up=True)
    return vertices, faces


def spoon() -> tuple[list, list]:
    return _spoon(0.030, 0.016, HANDLE_WIDTH, HANDLE_THICK)


def teaspoon() -> tuple[list, list]:
    return _spoon(0.022, 0.010, 0.010, 0.008)


def chopstick() -> tuple[list, list]:
    """One 10 mm stick. The origin is the middle, which is the grasp point."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    _rod(vertices, faces, -0.055, 0.055, 0.0, 0.00433, 0.005)
    return vertices, faces


def apply_props() -> None:
    """Stamp props.toml mass and friction onto each geom in dishes.xml."""
    props = tomllib.loads(PROPS.read_text(encoding="utf-8"))
    text = DISHES.read_text(encoding="utf-8")
    for name, item in props.items():
        mass = f"{float(item['mass']):.2f}"
        friction = " ".join(f"{float(value):g}" for value in item["friction"])
        updated, count = re.subn(
            rf'(mesh="{name}" mass=")[^"]*(")',
            rf"\g<1>{mass}\2",
            text,
            count=1,
        )
        if count != 1:
            raise SystemExit(f"props.toml names {name}, dishes.xml has no such geom")
        text, count = re.subn(
            rf'(mesh="{name}"[^>]*friction=")[^"]*(")',
            rf"\g<1>{friction}\2",
            updated,
            count=1,
        )
        if count != 1:
            raise SystemExit(f"dishes.xml geom {name} has no friction")
    DISHES.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    shapes = {
        # 11 cm plate, under the 15 cm checklist limit. Rim is 2 cm, so a slot of 2.4 cm holds it upright.
        "deep_plate": plate(0.055, rim=0.020, well=0.006),
        "shallow_bowl": bowl(0.045, 0.032),
        "deep_bowl": bowl(0.042, 0.052),
        "lunchbox": lunchbox(),
        "mug": mug(),
        "plastic_cup": plastic_cup(),
        "fork": fork(),
        "knife": knife(),
        "spoon": spoon(),
        "teaspoon": teaspoon(),
        "chopstick": chopstick(),
    }
    for name, (vertices, faces) in shapes.items():
        write_obj(OUT / f"{name}.obj", vertices, faces)
        xs = [vertex[0] for vertex in vertices]
        ys = [vertex[1] for vertex in vertices]
        zs = [vertex[2] for vertex in vertices]
        print(
            f"{name:14s} x {min(xs):+.3f}..{max(xs):+.3f}  y {min(ys):+.3f}..{max(ys):+.3f}  z {min(zs):+.3f}..{max(zs):+.3f}"
        )
    for stale in ("plate_small", "plate_large", "bowl_small", "bowl_large"):
        path = OUT / f"{stale}.obj"
        if path.exists():
            path.unlink()
    apply_props()


if __name__ == "__main__":
    main()
