#!/usr/bin/env python3
"""Write place_only/utensils.xml from object_catalog.toml."""

from __future__ import annotations

from pathlib import Path

from hackathon.agents.place.catalog import (
    UtensilSpec,
    load_catalog,
    print_balance_report,
)

OUT = Path(__file__).resolve().parents[3] / "scenarios" / "place_only" / "utensils.xml"
# When run from /workspace/scenarios/place_only/_gen_utensils.py:
OUT_LOCAL = Path(__file__).resolve().parent / "utensils.xml"

KINDS = ("fork", "spoon", "teaspoon", "knife", "dessert_fork")
# Park unused utensils off to the side so only the held one matters.
START = {
    "fork": (0.40, 0.20, 0.10),
    "spoon": (0.40, 0.24, 0.10),
    "teaspoon": (0.40, 0.28, 0.10),
    "knife": (0.44, 0.20, 0.10),
    "dessert_fork": (0.44, 0.24, 0.10),
}


def _body(kind: str, spec: UtensilSpec, pos: tuple[float, float, float]) -> str:
    L = spec.total_length_m
    hl = spec.handle_length_m
    hd = spec.head_length_m
    # Half-extents
    hx = spec.handle_width_m / 2
    hy = spec.handle_width_m / 2
    hz = hl / 2
    # Head: width x thickness x length along Z
    wx = spec.head_width_m / 2
    wy = max(spec.head_thickness_m / 2, 0.0005)
    wz = hd / 2
    handle_z = -L / 2 + hl / 2
    head_z = L / 2 - hd / 2
    return f"""
    <body name="{kind}" pos="{pos[0]} {pos[1]} {pos[2]}">
      <freejoint name="{kind}"/>
      <geom name="{kind}_handle" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}"
            pos="0 0 {handle_z:.5f}" mass="{spec.handle_mass_kg:.5f}"
            rgba="0.55 0.35 0.18 1" friction="1 0.05 0.005" condim="4"/>
      <geom name="{kind}_head" type="box" size="{wx:.5f} {wy:.5f} {wz:.5f}"
            pos="0 0 {head_z:.5f}" mass="{spec.head_mass_kg:.5f}"
            rgba="0.75 0.77 0.80 1" friction="1 0.05 0.005" condim="4"/>
    </body>"""


def main() -> None:
    catalog = load_catalog()
    print_balance_report(catalog)
    chunks = [
        '<mujoco model="place_only_utensils">',
        "  <!-- Two-part utensils from object_catalog.toml. Local +Z toward tip. -->",
        "  <worldbody>",
    ]
    for kind in KINDS:
        chunks.append(_body(kind, catalog[kind], START[kind]))
    chunks.append("  </worldbody>")
    chunks.append("</mujoco>")
    text = "\n".join(chunks) + "\n"
    path = OUT_LOCAL if OUT_LOCAL.parent.name == "place_only" else OUT
    # Prefer writing next to this script when placed in scenarios/place_only.
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "scenario.toml").is_file():
        path = script_dir / "utensils.xml"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
