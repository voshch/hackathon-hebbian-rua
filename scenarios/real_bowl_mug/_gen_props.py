"""Mug and upside-down bowl for the real-grab replay. Writes props.xml and meshes/bowl_dome.obj."""

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

MUG_XY = (0.2663, 0.2659)
MUG_YAW_DEG = -130.2
BOWL_XY = (0.31, 0.10)

MUG_R = 0.0425
MUG_H = 0.095
WALL = 0.004
BAR = 0.012
HANDLE_OUT = 0.030
HANDLE_Z0 = 0.035
HANDLE_Z1 = 0.095
SEGMENTS = 20


def mug_geoms() -> list[str]:
    out = []
    mid = MUG_R - WALL / 2
    half_len = math.pi * mid / SEGMENTS * 1.08
    for index in range(SEGMENTS):
        angle = 2 * math.pi * index / SEGMENTS
        x, y = mid * math.cos(angle), mid * math.sin(angle)
        out.append(
            f'<geom type="box" size="{WALL / 2:.4f} {half_len:.4f} {MUG_H / 2 - 0.003:.4f}" '
            f'pos="{x:.4f} {y:.4f} {MUG_H / 2 + 0.003:.4f}" euler="0 0 {math.degrees(angle):.2f}" '
            'mass="0.0095" rgba="0.96 0.96 0.94 1" friction="1 0.03 0.003" condim="4"/>'
        )
    out.append(
        f'<geom type="cylinder" size="{MUG_R:.4f} 0.003" pos="0 0 0.003" mass="0.11" '
        'rgba="0.96 0.96 0.94 1" friction="1 0.03 0.003" condim="4"/>'
    )
    bar_x = MUG_R + HANDLE_OUT - BAR / 2
    z_mid = (HANDLE_Z0 + HANDLE_Z1) / 2
    span = HANDLE_Z1 - HANDLE_Z0
    reach = bar_x - MUG_R + 0.003
    out.append(
        f'<geom type="box" size="{BAR / 2:.4f} {BAR / 2:.4f} {(span - BAR) / 2 + BAR / 2:.4f}" '
        f'pos="{bar_x:.4f} 0 {z_mid:.4f}" mass="0.01" rgba="0.96 0.96 0.94 1" friction="1 0.03 0.003" condim="4"/>'
    )
    for z in (HANDLE_Z0 + BAR / 2, HANDLE_Z1 - BAR / 2):
        out.append(
            f'<geom type="box" size="{reach / 2:.4f} {BAR / 2:.4f} {BAR / 2:.4f}" '
            f'pos="{MUG_R - 0.003 + reach / 2:.4f} 0 {z:.4f}" mass="0.01" rgba="0.96 0.96 0.94 1" '
            'friction="1 0.03 0.003" condim="4"/>'
        )
    return out


def dome(count: int = 36, layers: int = 10) -> None:
    height, r_bottom, r_top = 0.060, 0.075, 0.0325
    vertices, faces = [], []
    for layer in range(layers + 1):
        z = height * layer / layers
        r = r_top + (r_bottom - r_top) * math.sqrt(max(0.0, 1 - (z / height) ** 2))
        for index in range(count):
            a = 2 * math.pi * index / count
            vertices.append((r * math.cos(a), r * math.sin(a), z))
    for layer in range(layers):
        for index in range(count):
            nxt = (index + 1) % count
            a, b = layer * count + index, layer * count + nxt
            c, d = (layer + 1) * count + nxt, (layer + 1) * count + index
            faces += [(a, b, c), (a, c, d)]
    for z, base, up in ((0.0, 0, False), (height, layers * count, True)):
        center = len(vertices)
        vertices.append((0.0, 0.0, z))
        for index in range(count):
            nxt = (index + 1) % count
            faces.append(
                (center, base + index, base + nxt) if up else (center, base + nxt, base + index)
            )
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices]
    lines += ["f " + " ".join(str(i + 1) for i in f) for f in faces]
    (HERE / "meshes" / "bowl_dome.obj").write_text("\n".join(lines) + "\n")


def bowl_geoms() -> list[str]:
    out = [
        '<geom type="mesh" mesh="bowl_dome" mass="0.20" rgba="0.36 0.22 0.12 1" '
        'friction="1 0.03 0.003" condim="4"/>'
    ]
    count = 20
    outer, wall, height, z0 = 0.0325, 0.005, 0.010, 0.060
    mid = outer - wall / 2
    half_len = math.pi * mid / count * 1.1
    for index in range(count):
        angle = 2 * math.pi * index / count
        out.append(
            f'<geom type="box" size="{wall / 2:.4f} {half_len:.4f} {height / 2:.4f}" '
            f'pos="{mid * math.cos(angle):.4f} {mid * math.sin(angle):.4f} {z0 + height / 2:.4f}" '
            f'euler="0 0 {math.degrees(angle):.2f}" mass="0.0025" rgba="0.30 0.18 0.10 1" '
            'friction="1 0.03 0.003" condim="4"/>'
        )
    return out


def main() -> None:
    dome()
    lines = [
        "<mujoco>",
        '  <asset><mesh name="bowl_dome" file="meshes/bowl_dome.obj"/></asset>',
        "  <worldbody>",
        f'    <body name="mug" pos="{MUG_XY[0]} {MUG_XY[1]} 0" euler="0 0 {MUG_YAW_DEG}">',
        '      <freejoint name="mug"/>',
        *("      " + g for g in mug_geoms()),
        "    </body>",
        f'    <body name="bowl" pos="{BOWL_XY[0]} {BOWL_XY[1]} 0">',
        '      <freejoint name="bowl"/>',
        *("      " + g for g in bowl_geoms()),
        "    </body>",
        "  </worldbody>",
        "</mujoco>",
    ]
    (HERE / "props.xml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
